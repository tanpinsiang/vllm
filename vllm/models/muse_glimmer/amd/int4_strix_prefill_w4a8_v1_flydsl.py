# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL RDNA 3.5 (`gfx1151` Strix Halo, 40 CUs / 20 WGPs) Large-M
Prefill (`M >= 512`: 2K / 8K / 32K / 128K prompts) W4A8 & Split-Wave Fused
SwiGLU+Quant v1 (`VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1=0`, default OFF).

Directly targets ALL FIVE measured bottlenecks in shipped `rc1-train7` Strix
Halo prefill (`M = 512, 1024, 1377, 2048, 4096`):
  1. `_STRIX_V2_PINNED` stopped at `M=512`, forcing `gate_up_proj` (`39936x6656`,
     55% of all prefill GEMM FLOPs!) onto **unfused** `w4a8 + fused_silu_quant`
     at `M=1024/1377/2048` (`17.02 GB/chunk` = `~73 ms/chunk` wasted BF16 DRAM!).
  2. `presets.py` set `STRIX_LDS_CAP_KB=48` on 4-wave `STRIX_LARGEM_FUSED_SWIGLU`
     -> capped 64 KiB WGPs to **1 WG = 1 wave/SIMD** (zero latency hiding!).
  3. All 4 projections (`gu`, `down`, `qkv`, `o`) ran separate `planes(qx)`
     (`7.97 GB/chunk = ~34 ms/chunk` pure LPDDR5X waste + 208 launches/chunk).
  4. All 4 projections **double-loaded** every 4-bit weight (`plane=0` & `plane=1`).
  5. `qkv` & `o` at `M=2048` missed `_STRIX_V2_D2_WINNERS` completely and fell
     back to old `int4_prefill_kernels.w4a8` (`32-35 TOPS`).

Two genuinely distinct zero-spill pure-FlyDSL structural engines (`0` HIP C++,
`0` Triton, `0` inline asm, `0` `mark_shape_dynamic`, `0` `s_buffer_load_b256`,
`0` `permlanex16`, `0` spills, `0` `planes(qx)`, `1x` single-load 4-bit weights,
**literal `diff_bytes == 0`** vs live `rc1-train7` `strix` preset):

### Design 1: Native 1-Pass `v_wmma_i32_16x16x16_iu8` Raw-INT8 `A`-LDS + Inline W-Unpack
- Reads raw INT8 `qx [M, K]` directly into XOR-swizzled `16 KiB` (1-stage) or
  `32 KiB` (2-stage DB) `A`-LDS (`0` nibble-split VALU, `0` bank conflicts,
  `1` barrier per `K=256` group!).
- Half the WMMAs (`1` `iu8` vs `2` `iu4`), half the `i32` accumulators (`32`
  VGPRs vs `64`), zero `hi*16+lo` combine, half the group-boundary `v_cvt_f32_i32`
  + `v_fma_f32`, single-load `qw` unpacked via 4 VALU ops amortized over `tm=2..4`.
- **Zero-Extra-LDS Split-Wave Union-LDS Fused SwiGLU (`iu8_sw_split`):**
  `2M x 4N` (`BM=64, BN_out=64`) / `4M x 4N` (`BM=128, BN_out=64`) where
  `wn=0,1` compute Gate & `wn=2,3` compute Up (`<= 128` VGPRs = `12` w/SIMD!),
  then reuse the exact `16/32 KiB` `A`-LDS for `(g_bf, u_bf)` so all 256/512
  threads cooperatively execute exact BF16 `SiLU(g)*u` + coalesced `b128`
  `h_out` stores + 2-op `ds_bpermute` row peaks!

### Design 2: Single-Load Paired-Plane `v_wmma_i32_16x16x16_iu4` Cooperative `A`-LDS
- Zero weight unpack VALU! Inline cooperative `(hi_s4, lo_u4)` nibble-split on
  `qx -> A-LDS` (`16/32 KiB` XOR-swizzled, `0` bank conflicts, `0` `planes(qx)`),
  reusing every loaded 4-bit weight across BOTH `hi` & `lo` planes AND across
  `tm=2` M-tiles, with the exact same zero-extra-LDS split-wave union-LDS SwiGLU!
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.logger import init_logger

from .int4_rdna3_kernels import GROUP

logger = init_logger(__name__)

_MAGIC_BITS = 0x4B400000
_MAGIC = 12582912.0

_builders: dict[tuple, tuple[Callable, int]] = {}
_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter: list[int] = [0]
_witnessed: set[tuple[str, int, int, str]] = set()


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


def reset_cache() -> None:
    _compiled.clear()
    _compile_counter[0] = 0


# ---------------------------------------------------------------------------
# Pure Native FlyDSL Primitives (0 asm, 0 b256, 0 permlanex16, pointer-only)
# ---------------------------------------------------------------------------


def _ty(name: str):
    return {
        "i1": lambda: ir.IntegerType.get_signless(1),
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _at(vec, index: int):
    return llvm.extractelement(vec, _raw(fx.Int32(index)))


def _f32(v) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(v)))


def _fma(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    return fx.Float32(
        llvm.call_intrinsic(
            _ty("f32"), "llvm.fma.f32", [_raw(a), _raw(b), _raw(c)], [], []
        )
    )


def _min_u32(a, b) -> fx.Uint32:
    return fx.Uint32(arith.minui(_raw(fx.Uint32(a)), _raw(fx.Uint32(b))))


def _uniform_u32(v) -> fx.Uint32:
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(fx.Uint32(v))))


def _uniform_i32(v) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(fx.Int32(v))))


def _lds_barrier(_strip: bool = False) -> None:
    if const_expr(not _strip):
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, byte_off):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(fx.Uint32(byte_off)))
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


def _bperm_i32(val_i32, peer_byte_addr: fx.Uint32):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.ds.bpermute",
        [_raw(peer_byte_addr), _raw(val_i32)],
        [],
        [],
    )


def _bperm_f32(x: fx.Float32, peer_byte_addr: fx.Uint32) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(x))
    return fx.Float32(llvm.bitcast(_ty("f32"), _bperm_i32(bits, peer_byte_addr)))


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


def _wmma_iu8_wx(w_a, x_b, acc):
    """A/B-swapped GFX11.5 `iu8` WMMA (16x16x16): unsigned A=W u8, signed B=X s8."""
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _wmma_iu4_wx(w_a, x_b, acc, signed_x: bool):
    """A/B-swapped GFX11.5 `iu4` WMMA (16x16x16): unsigned A=W u4, B=X nibble."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=signed_x, clamp=False
    )


def _unpack_2words(w0, w1, mask_s=None):
    """Unpack two packed u4 words (`int4_rdna3.pack()`) -> `v4i32` of 16 u8 codes."""
    u32 = fx.Uint32
    mask = u32(0x0F0F0F0F) if mask_s is None else mask_s
    a0, a1 = u32(w0), u32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(a0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((a0 >> u32(4)) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(a1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((a1 >> u32(4)) & mask), _raw(fx.Int32(3)))
    return out


def _pair_v2(v4_i32, index: int):
    return llvm.shufflevector(
        _vec(2, "i32"), v4_i32, v4_i32, [2 * index, 2 * index + 1]
    )


def _zeros_v8_i32():
    """Runtime-opaque zero `<8 x i32>` preventing LLVM `V_WMMA_twoaddr` bug."""
    z = _uniform_i32(fx.Int32(_raw(fx.Uint32(fx.block_idx.x) >> fx.Uint32(30))))
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(8):
        vec = llvm.insertelement(vec, _raw(z), _raw(fx.Int32(i)))
    return vec


def _split_qx_v4_to_nibble_v2(qx_v4, mask_s=None, flip_s=None):
    """Split 16 contiguous INT8 bytes (`v4i32`) into `(hi_s4, lo_u4)` `v2i32`."""
    u32 = fx.Uint32
    mask = mask_s if mask_s is not None else _uniform_u32(u32(0x0F0F0F0F))
    flip = flip_s if flip_s is not None else _uniform_u32(u32(0xF0F0F0F0))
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


def _split_qx_v4_to_nibble_v4(qx_v4, mask_s=None, flip_s=None):
    """Pack `[hi_s4 (2x i32), lo_u4 (2x i32)]` into one `v4i32` for single
    `ds_load_b128`.
    """
    u32 = fx.Uint32
    mask = mask_s if mask_s is not None else _uniform_u32(u32(0x0F0F0F0F))
    flip = flip_s if flip_s is not None else _uniform_u32(u32(0xF0F0F0F0))
    d0 = u32(_at(qx_v4, 0))
    d1 = u32(_at(qx_v4, 1))
    d2 = u32(_at(qx_v4, 2))
    d3 = u32(_at(qx_v4, 3))
    hi0 = ((d0 >> u32(4)) & mask) | (d1 & flip)
    hi1 = ((d2 >> u32(4)) & mask) | (d3 & flip)
    lo0 = (d0 & mask) | ((d1 << u32(4)) & flip)
    lo1 = (d2 & mask) | ((d3 << u32(4)) & flip)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(hi0), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw(hi1), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(lo0), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw(lo1), _raw(fx.Int32(3)))
    return out


def _select_f16_from_word(word_i32, odd) -> fx.Float32:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _swiglu_bf16_from_bf16(g_bf_raw, u_bf_raw, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna3` & `strix_largem_iu4_swiglu`."""
    g_bf = _f32(g_bf_raw)
    u_bf = _f32(u_bf_raw)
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


def _rmem_set(rmem, idx: int, val) -> None:
    rmem[idx] = val


def _load_v4_list(rmem, offset: int, count: int):
    return [_load_v4(rmem, offset + i * 4) for i in range_constexpr(count)]


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device).cuda_stream)


def _extra_smem_bytes(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(int(lds_cap_kb), 48) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _strix_prefill_seg_parts(n: int, m: int) -> int:
    """Exact `int4_rdna3` FP32 segment count for `M >= 512` on Strix Halo."""
    if n > 16384:
        return 1
    if m >= 512 and envs.VLLM_ROCM_GLIMMER_INT4_PREFILL:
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
# Pointer-Only Helper Kernels: `reduce_row_peaks` & `peak_act_quant`
# ---------------------------------------------------------------------------


def _get_reduce_peaks_launcher() -> Callable:
    """Zero-LDS, zero-barrier wave32 row-peak reducer (`bperm` butterfly)."""
    key = ("strix_pf_reduce_row_peaks",)
    if key in _builders:
        return _builders[key][0]

    @flyc.kernel(name="strix_pf_reduce_row_peaks", known_block_size=[32, 1, 1])
    def _kernel(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        num_tiles: fx.Int32,
    ):
        u32 = fx.Uint32
        tp_base = _base(tile_peaks)
        rp_base = _base(row_peaks)

        row = u32(fx.block_idx.x)
        lane = u32(fx.thread_idx.x)
        nt = u32(_raw(num_tiles))
        row_off = row * nt

        best = fx.Float32(0.0)
        idx = lane
        while idx < nt:
            v = fx.Float32(
                _load(_gep(tp_base, (row_off + idx) * u32(4)), _ty("f32"), 4)
            )
            best = fx.Float32(llvm.intr_maxnum(_raw(best), _raw(v)))
            idx = idx + u32(32)

        for sh in range_constexpr(5):
            peer = (lane ^ u32(16 >> sh)) << u32(2)
            best = fx.Float32(
                llvm.intr_maxnum(_raw(best), _raw(_bperm_f32(best, peer)))
            )
        if lane == u32(0):
            llvm.store(_raw(best), _gep(rp_base, row * u32(4)), alignment=4)

    @flyc.jit
    def _launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        num_tiles: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(tile_peaks, row_peaks, num_tiles).launch(
            grid=(m, 1, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def strix_pf_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, t = tile_peaks.shape
    out = tile_peaks.new_empty((m, 1), dtype=torch.float32)
    if m == 0:
        return out
    launch = _get_reduce_peaks_launcher()
    _run_compiled(
        ("strix_pf_reduce_row_peaks", tile_peaks.device),
        launch,
        (tile_peaks, out),
        (int(t), int(m), _stream(tile_peaks)),
    )
    return out


def _get_peak_act_quant_launcher(half_n: int, groups_per_wg: int = 13) -> Callable:
    """Pointer-only burst-prefetched exact INT8 quantizer (`diff_bytes == 0`)."""
    key = ("strix_pf_peak_act_quant", half_n, groups_per_wg)
    if key in _builders:
        return _builders[key][0]

    assert half_n % GROUP == 0
    groups = half_n // GROUP
    kname = f"strix_pf_peak_act_quant_k{half_n}_g{groups_per_wg}"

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

        g_blk = _uniform_u32(fx.block_idx.x)
        row = _uniform_u32(fx.block_idx.y)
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

        BURST = 4
        n_bursts = (groups_per_wg + BURST - 1) // BURST
        for bi in range_constexpr(n_bursts):
            lo_i = bi * BURST
            hi_i = min(groups_per_wg, lo_i + BURST)
            h_burst = []
            for gi in range_constexpr(lo_i, hi_i):
                g = g_start + u32(gi)
                g_safe = _min_u32(g, u32(groups - 1))
                h_v4 = _buf_load_v4(
                    h_rsrc, row_h_b + g_safe * u32(512) + lane * u32(16), fx.Int32(0), 0
                )
                h_burst.append(llvm.bitcast(_vec(8, "bf16"), h_v4))
            fx.rocdl.sched_barrier(0)
            for off_i, gi in enumerate(range_constexpr(lo_i, hi_i)):
                g = g_start + u32(gi)
                if g < u32(groups):
                    bf8 = h_burst[off_i]
                    lane_sum = fx.Int32(0)
                    q_words = [fx.Uint32(0), fx.Uint32(0)]
                    for w_i in range_constexpr(2):
                        word = u32(0)
                        for b_i in range_constexpr(4):
                            idx = w_i * 4 + b_i
                            val = _f32(_at(bf8, idx))
                            qf = fx.Float32(llvm.intr_rint(_raw(val / scale)))
                            qf = fx.Float32(
                                llvm.intr_maxnum(_raw(qf), _raw(fx.Float32(-127.0)))
                            )
                            qf = fx.Float32(
                                llvm.intr_minnum(_raw(qf), _raw(fx.Float32(127.0)))
                            )
                            qi = fx.Int32(llvm.fptosi(_ty("i32"), _raw(qf)))
                            lane_sum = lane_sum + qi
                            qb = u32(_raw(qi)) & u32(0xFF)
                            word = word | (qb << u32(b_i * 8))
                        q_words[w_i] = word
                    v2 = llvm.mlir_undef(_vec(2, "i32"))
                    v2 = llvm.insertelement(v2, _raw(q_words[0]), _raw(fx.Int32(0)))
                    v2 = llvm.insertelement(v2, _raw(q_words[1]), _raw(fx.Int32(1)))
                    llvm.call_intrinsic(
                        None,
                        "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
                        [
                            v2,
                            qx_rsrc,
                            _raw(row_q_b + g * u32(256) + lane * u32(8)),
                            _raw(fx.Int32(0)),
                            _raw(fx.Int32(0)),
                        ],
                        [],
                        [],
                    )
                    s_acc = lane_sum
                    for sh in range_constexpr(5):
                        peer = (lane ^ u32(16 >> sh)) << u32(2)
                        s_acc = s_acc + fx.Int32(_bperm_i32(_raw(s_acc), peer))
                    if lane == u32(0):
                        llvm.store(
                            _raw(s_acc),
                            _gep(sx_base, row_sx_b + g * u32(4)),
                            alignment=4,
                        )

    @flyc.jit
    def _launch(
        h_out: fx.Tensor,
        row_peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        g_blocks: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(h_out, row_peaks, qx, xs, sx).launch(
            grid=(g_blocks, m, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def _peak_quant_gpw(m: int, groups: int) -> int:
    if m > 256 and groups % 39 == 0:
        return 39
    return 13


def strix_pf_peak_act_quant(
    h_out: torch.Tensor, row_peaks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, half_n = h_out.shape
    groups = half_n // GROUP
    qx = h_out.new_empty((m, half_n), dtype=torch.int8)
    xs = h_out.new_empty((m,), dtype=torch.float32)
    sx = h_out.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return qx, xs, sx
    gpw = _peak_quant_gpw(m, groups)
    g_blocks = (groups + gpw - 1) // gpw
    launch = _get_peak_act_quant_launcher(half_n, gpw)
    _run_compiled(
        ("strix_pf_peak_act_quant", h_out.device, half_n, gpw),
        launch,
        (h_out, row_peaks, qx, xs, sx),
        (int(g_blocks), int(m), _stream(h_out)),
    )
    return qx, xs, sx


# ---------------------------------------------------------------------------
# Config Tables (Design 1 `iu8` vs Design 2 `iu4`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrixPrefillW4A8Config:
    engine: str  # "iu8_alds" | "iu4_alds" | "iu8_ks_alds" | "iu4_ks_alds" | "iu8_wlds"
    tiles_m: int
    tiles_n: int
    waves_m: int
    waves_n: int
    double_buf: bool = False
    group_n: int = 8
    w_hint: int = 0
    lds_cap_kb: int = 0
    k_stage: int = 256

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn(self) -> int:
        return 16 * self.tiles_n * self.waves_n


@dataclass(frozen=True)
class StrixPrefillSwiGluConfig:
    # "iu8_sw_split" | "iu4_sw_split" | "iu8_ks_sw_split" | "iu4_ks_sw_split" |
    # "iu8_wlds_sw"
    engine: str
    tiles_m: int
    tiles_n: int  # split-wave: N-tiles/wave; wlds_sw: 2*tn_pair (gate+up tiles/wave)
    waves_m: int
    waves_n: int
    double_buf: bool = False
    group_n: int = 8
    w_hint: int = 0
    lds_cap_kb: int = 0
    k_stage: int = 256

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn_out(self) -> int:
        return 16 * self.tiles_n * self.waves_n // 2


STRIX_PREFILL_W4A8_CANDIDATES: dict[str, StrixPrefillW4A8Config] = {
    # --- Design 1b: `stx-60b` Verified K-Stage DB A-LDS `iu8` Winners ---
    "iu8_128x128_2x4_tm4_tn2_k128_db": StrixPrefillW4A8Config(
        "iu8_ks_alds", 4, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "iu8_128x128_2x4_tm4_tn2_k128_db_h2": StrixPrefillW4A8Config(
        "iu8_ks_alds", 4, 2, 2, 4, True, 8, 2, 0, 128
    ),
    "iu8_128x128_2x4_tm4_tn2_k64_db": StrixPrefillW4A8Config(
        "iu8_ks_alds", 4, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "iu8_128x64_2x2_tm4_tn2_k64_db": StrixPrefillW4A8Config(
        "iu8_ks_alds", 4, 2, 2, 2, True, 8, 0, 0, 64
    ),
    # --- Design 2b: Zero-Unpack-VALU Ping-Pong K-Stage DB `[hi,lo]` A-LDS `iu4` ---
    "iu4_64x128_2x4_tm2_tn2_k64_db": StrixPrefillW4A8Config(
        "iu4_ks_alds", 2, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "iu4_64x128_2x4_tm2_tn2_k128_db": StrixPrefillW4A8Config(
        "iu4_ks_alds", 2, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "iu4_96x128_2x4_tm3_tn2_k64_db": StrixPrefillW4A8Config(
        "iu4_ks_alds", 3, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "iu4_96x128_2x4_tm3_tn2_k128_db": StrixPrefillW4A8Config(
        "iu4_ks_alds", 3, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "iu4_64x192_2x4_tm2_tn3_k64_db": StrixPrefillW4A8Config(
        "iu4_ks_alds", 2, 3, 2, 4, True, 8, 0, 0, 64
    ),
    # --- Design 3: Ping-Pong DB Unpacked W-in-LDS `iu8` (0 inner unpack, 8..12
    # WMMAs/k16!) ---
    "wlds_128x128_2x4_tm4_tn2_k64": StrixPrefillW4A8Config(
        "iu8_wlds", 4, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "wlds_128x128_2x4_tm4_tn2_k128": StrixPrefillW4A8Config(
        "iu8_wlds", 4, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "wlds_128x128_2x4_tm4_tn2_k128_h2": StrixPrefillW4A8Config(
        "iu8_wlds", 4, 2, 2, 4, True, 8, 2, 0, 128
    ),
    "wlds_128x128_4x2_tm2_tn4_k64": StrixPrefillW4A8Config(
        "iu8_wlds", 2, 4, 4, 2, True, 8, 0, 0, 64
    ),
    "wlds_128x128_4x2_tm2_tn4_k128": StrixPrefillW4A8Config(
        "iu8_wlds", 2, 4, 4, 2, True, 8, 0, 0, 128
    ),
    "wlds_192x128_4x2_tm3_tn4_k64": StrixPrefillW4A8Config(
        "iu8_wlds", 3, 4, 4, 2, True, 8, 0, 0, 64
    ),
    "wlds_192x128_4x2_tm3_tn4_k128": StrixPrefillW4A8Config(
        "iu8_wlds", 3, 4, 4, 2, True, 8, 0, 0, 128
    ),
    "wlds_96x192_2x4_tm3_tn3_k64": StrixPrefillW4A8Config(
        "iu8_wlds", 3, 3, 2, 4, True, 8, 0, 0, 64
    ),
    "wlds_256x128_4x4_tm4_tn2_k64": StrixPrefillW4A8Config(
        "iu8_wlds", 4, 2, 4, 4, True, 8, 0, 0, 64
    ),
    "wlds_128x64_2x2_tm4_tn2_k128": StrixPrefillW4A8Config(
        "iu8_wlds", 4, 2, 2, 2, True, 8, 0, 0, 128
    ),
}

STRIX_PREFILL_SWIGLU_CANDIDATES: dict[str, StrixPrefillSwiGluConfig] = {
    # --- Design 1b: `stx-60b` Verified K-Stage DB A-LDS `iu8` Split-Wave SwiGLU Winners
    # ---
    "iu8_sw_128x64_2x4_tm4_tn2_k64_db": StrixPrefillSwiGluConfig(
        "iu8_ks_sw_split", 4, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "iu8_sw_128x64_2x4_tm4_tn2_k64_db_h2": StrixPrefillSwiGluConfig(
        "iu8_ks_sw_split", 4, 2, 2, 4, True, 8, 2, 0, 64
    ),
    "iu8_sw_128x64_2x4_tm4_tn2_k64_db_c32": StrixPrefillSwiGluConfig(
        "iu8_ks_sw_split", 4, 2, 2, 4, True, 8, 0, 32, 64
    ),
    "iu8_sw_128x64_2x4_tm4_tn2_k128_db": StrixPrefillSwiGluConfig(
        "iu8_ks_sw_split", 4, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "iu8_sw_128x64_2x4_tm4_tn2_k128_db_h2": StrixPrefillSwiGluConfig(
        "iu8_ks_sw_split", 4, 2, 2, 4, True, 8, 2, 0, 128
    ),
    # --- Design 2b: Zero-Unpack-VALU Ping-Pong K-Stage DB `[hi,lo]` A-LDS `iu4` SwiGLU
    # ---
    "iu4_sw_64x64_2x4_tm2_tn2_k64_db": StrixPrefillSwiGluConfig(
        "iu4_ks_sw_split", 2, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "iu4_sw_64x64_2x4_tm2_tn2_k128_db": StrixPrefillSwiGluConfig(
        "iu4_ks_sw_split", 2, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "iu4_sw_96x64_2x4_tm3_tn2_k64_db": StrixPrefillSwiGluConfig(
        "iu4_ks_sw_split", 3, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "iu4_sw_96x64_2x4_tm3_tn2_k128_db": StrixPrefillSwiGluConfig(
        "iu4_ks_sw_split", 3, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "iu4_sw_64x96_2x4_tm2_tn3_k64_db": StrixPrefillSwiGluConfig(
        "iu4_ks_sw_split", 2, 3, 2, 4, True, 8, 0, 0, 64
    ),
    # --- Design 3: Ping-Pong DB Unpacked W-in-LDS `iu8` In-Reg SwiGLU (8..12
    # WMMAs/k16!) ---
    "wlds_sw_128x64_2x4_tm4_tp1_k64": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 4, 2, 2, 4, True, 8, 0, 0, 64
    ),
    "wlds_sw_128x64_2x4_tm4_tp1_k128": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 4, 2, 2, 4, True, 8, 0, 0, 128
    ),
    "wlds_sw_128x64_2x4_tm4_tp1_k64_h2": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 4, 2, 2, 4, True, 8, 2, 0, 64
    ),
    "wlds_sw_128x64_2x4_tm4_tp1_k128_h2": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 4, 2, 2, 4, True, 8, 2, 0, 128
    ),
    "wlds_sw_128x64_2x4_tm4_tp1_k64_c32": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 4, 2, 2, 4, True, 8, 0, 32, 64
    ),
    "wlds_sw_128x64_4x2_tm2_tp2_k64": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 2, 4, 4, 2, True, 8, 0, 0, 64
    ),
    "wlds_sw_128x64_4x2_tm2_tp2_k128": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 2, 4, 4, 2, True, 8, 0, 0, 128
    ),
    "wlds_sw_192x64_4x2_tm3_tp2_k64": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 3, 4, 4, 2, True, 8, 0, 0, 64
    ),
    "wlds_sw_192x64_4x2_tm3_tp2_k128": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 3, 4, 4, 2, True, 8, 0, 0, 128
    ),
    "wlds_sw_256x64_4x4_tm4_tp1_k64": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 4, 2, 4, 4, True, 8, 0, 0, 64
    ),
    "wlds_sw_96x128_2x4_tm3_tp2_k64": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 3, 4, 2, 4, True, 8, 0, 0, 64
    ),
    "wlds_sw_64x128_2x4_tm2_tp2_k64": StrixPrefillSwiGluConfig(
        "iu8_wlds_sw", 2, 4, 2, 4, True, 8, 0, 0, 64
    ),
}


# ---------------------------------------------------------------------------
# Design 1 & 2 Unified Cooperative A-LDS GEMM Builder (`iu8_alds` & `iu4_alds`)
# ---------------------------------------------------------------------------


def _get_prefill_w4a8_launcher(
    engine: str,
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    double_buf: bool,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    key = (
        "strix_pf_w4a8",
        engine,
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        bool(double_buf),
        group_n,
        seg_parts,
        w_hint,
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert engine in ("iu8_alds", "iu4_alds")
    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (2, 4) and tiles_n in (2,)
    assert waves_m in (2, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    is_iu8 = engine == "iu8_alds"
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    # Raw INT8 A-LDS (iu8) & packed (hi_s4 + lo_u4) A-LDS (iu4) are BOTH BM * 256
    # B/slot!
    SLOT_BYTES = BM * 256
    A_LDS_BYTES = SLOT_BYTES * (2 if double_buf else 1)
    EP_LDS_BYTES = WAVES * tiles_n * 512
    assert A_LDS_BYTES <= 48 * 1024, f"A_LDS={A_LDS_BYTES} exceeds 48 KiB"
    LDS_BYTES = max(A_LDS_BYTES, EP_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    db_tag = "_db" if double_buf else ""
    kname = (
        f"strix_pf_{engine}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"{db_tag}_gn{group_n}_s{seg_parts}_h{w_hint}{bar_tag}{mut_tag}"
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
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        last_row = m_u - u32(1)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))
        n_tiles16 = u32(_raw(n)) >> u32(4)

        # MALL-friendly 2D block swizzle (group_n N-blocks per M-sweep)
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

        # Weight addresses for `tiles_n` contiguous 16-row tiles (`tn=2` = 1 strip32!)
        w_soffs = []
        f_dws = []
        tile_oks = []
        out_tiles = []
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

        # Cooperative A-LDS geometry
        if const_expr(is_iu8):
            a_k16 = tid & u32(15)
            a_r0 = tid >> u32(4)
            ROWS_PER_STEP = THREADS // 16
            A_STEPS = BM // ROWS_PER_STEP
            a_row_g_offs = [
                _min_u32(row0_wg + a_r0 + u32(ri * ROWS_PER_STEP), last_row) * u32(k)
                + a_k16 * u32(16)
                for ri in range_constexpr(A_STEPS)
            ]
            a_lds_wr_offs = [
                ((a_r0 + u32(ri * ROWS_PER_STEP)) << u32(8))
                + ((a_k16 ^ ((a_r0 + u32(ri * ROWS_PER_STEP)) & u32(7))) << u32(4))
                for ri in range_constexpr(A_STEPS)
            ]
            # Per-wave A-LDS read bases (row_loc = wm*BM_WAVE + r*16 + sub)
            a_rd_row_bases = [
                ((wm * u32(BM_WAVE) + u32(r * 16) + sub) << u32(8))
                for r in range_constexpr(tiles_m)
            ]
            a_rd_swiz = (wm * u32(BM_WAVE) + sub) & u32(7)

            def fetch_a_group(g_u: fx.Uint32):
                g_off = _uniform_u32(g_u * u32(GROUP))
                return [
                    _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                    for ri in range_constexpr(A_STEPS)
                ]

            def stage_a_group(vecs, slot: int):
                s_b = slot * SLOT_BYTES
                for ri in range_constexpr(A_STEPS):
                    llvm.store(
                        vecs[ri],
                        _gep(lds_ptr, a_lds_wr_offs[ri] + u32(s_b)),
                        alignment=16,
                    )

            def load_a_k16(slot: int, r: int, k16_idx: int):
                s_b = slot * SLOT_BYTES
                col_sw = (a_rd_swiz ^ u32(k16_idx)) << u32(4)
                return _load(
                    _gep(lds_ptr, a_rd_row_bases[r] + col_sw + u32(s_b)),
                    _vec(4, "i32"),
                    16,
                )
        else:
            # iu4_alds: 8 b32 chunks per row -> THREADS // 8 rows per step
            a_b32 = tid & u32(7)
            a_r0 = tid >> u32(3)
            ROWS_PER_STEP = THREADS // 8
            A_STEPS = BM // ROWS_PER_STEP
            PLANE_STRIDE = BM * 128
            a_row_g_offs = [
                _min_u32(row0_wg + a_r0 + u32(ri * ROWS_PER_STEP), last_row) * u32(k)
                + a_b32 * u32(32)
                for ri in range_constexpr(A_STEPS)
            ]
            a_lds_wr_offs = [
                ((a_r0 + u32(ri * ROWS_PER_STEP)) << u32(7))
                + ((a_b32 ^ ((a_r0 + u32(ri * ROWS_PER_STEP)) & u32(7))) << u32(4))
                for ri in range_constexpr(A_STEPS)
            ]
            a_rd_row_bases = [
                ((wm * u32(BM_WAVE) + u32(r * 16) + sub) << u32(7))
                for r in range_constexpr(tiles_m)
            ]
            a_rd_swiz = (wm * u32(BM_WAVE) + sub) & u32(7)

            def fetch_a_group(g_u: fx.Uint32):
                g_off = _uniform_u32(g_u * u32(GROUP))
                out = []
                for ri in range_constexpr(A_STEPS):
                    q0 = _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                    q1 = _buf_load_v4(qx_rsrc, a_row_g_offs[ri] + u32(16), g_off, 0)
                    out.append((q0, q1))
                return out

            def stage_a_group(pairs, slot: int):
                s_b = slot * SLOT_BYTES
                for ri in range_constexpr(A_STEPS):
                    q0, q1 = pairs[ri]
                    h0, l0 = _split_qx_v4_to_nibble_v2(q0)
                    h1, l1 = _split_qx_v4_to_nibble_v2(q1)
                    v_hi = llvm.shufflevector(_vec(4, "i32"), h0, h1, [0, 1, 2, 3])
                    v_lo = llvm.shufflevector(_vec(4, "i32"), l0, l1, [0, 1, 2, 3])
                    wr = a_lds_wr_offs[ri] + u32(s_b)
                    llvm.store(v_hi, _gep(lds_ptr, wr), alignment=16)
                    llvm.store(
                        v_lo, _gep(lds_ptr, wr + u32(PLANE_STRIDE)), alignment=16
                    )

            def load_a_b32(slot: int, plane: int, r: int, b32_idx: int):
                s_b = slot * SLOT_BYTES + plane * PLANE_STRIDE
                col_sw = (a_rd_swiz ^ u32(b32_idx)) << u32(4)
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
        total = fx.make_rmem_tensor(CELLS if seg_parts > 1 else 1, fx.Float32)
        part.fill(0.0)
        total.fill(0.0)

        w_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)
        mask_s = _uniform_u32(0x0F0F0F0F)
        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        def _compute_group(
            g_u: fx.Uint32, slot: int, has_next_g: bool, g_nxt: fx.Uint32
        ):
            ws_cur, of_cur = fetch_f(g_u)
            w_cur = _load_v4_list(w_buf, 0, tiles_n)
            a_nxt_regs = None
            sx_cur = None

            if const_expr(is_iu8):
                acc = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
                for b32 in range_constexpr(8):
                    if const_expr(b32 < 7):
                        w_nxt = fetch_w(g_u, b32 + 1)
                    else:
                        w_nxt = fetch_w(g_nxt, 0)
                        sx_cur = [
                            _buf_load_i32(
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    if const_expr(
                        (double_buf and b32 == 2)
                        or ((not double_buf) and has_next_g and b32 == 4)
                    ):
                        a_nxt_regs = fetch_a_group(g_nxt)
                    fx.rocdl.sched_barrier(0)

                    # Two K=16 iu8 WMMA steps per loaded K=32 packed 4-bit weight!
                    for t in range_constexpr(2):
                        a_ts = [
                            load_a_k16(slot, r, b32 * 2 + t)
                            for r in range_constexpr(tiles_m)
                        ]
                        for j in range_constexpr(tiles_n):
                            w_u8 = _unpack_2words(
                                _at(w_cur[j], 2 * t), _at(w_cur[j], 2 * t + 1), mask_s
                            )
                            for r in range_constexpr(tiles_m):
                                acc[r][j] = _wmma_iu8_wx(w_u8, a_ts[r], acc[r][j])
                    w_cur = w_nxt
                    fx.rocdl.sched_barrier(0)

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
                            dot_f = fx.Float32(
                                llvm.sitofp(_ty("f32"), _at(acc[r][j], v))
                            )
                            part[cell] = _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            )
            else:
                acc_hi = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
                acc_lo = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
                for b32 in range_constexpr(8):
                    if const_expr(b32 < 7):
                        w_nxt = fetch_w(g_u, b32 + 1)
                    else:
                        w_nxt = fetch_w(g_nxt, 0)
                        sx_cur = [
                            _buf_load_i32(
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    if const_expr(double_buf and b32 == 2):
                        a_nxt_regs = fetch_a_group(g_nxt)
                    fx.rocdl.sched_barrier(0)

                    a_hi = [
                        load_a_b32(slot, 0, r, b32) for r in range_constexpr(tiles_m)
                    ]
                    for t in range_constexpr(2):
                        w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                        for r in range_constexpr(tiles_m):
                            xb_p = _pair_v2(a_hi[r], t)
                            for j in range_constexpr(tiles_n):
                                acc_hi[r][j] = _wmma_iu4_wx(
                                    w_ps[j], xb_p, acc_hi[r][j], True
                                )

                    a_lo = [
                        load_a_b32(slot, 1, r, b32) for r in range_constexpr(tiles_m)
                    ]
                    for t in range_constexpr(2):
                        w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                        for r in range_constexpr(tiles_m):
                            xb_p = _pair_v2(a_lo[r], t)
                            for j in range_constexpr(tiles_n):
                                acc_lo[r][j] = _wmma_iu4_wx(
                                    w_ps[j], xb_p, acc_lo[r][j], False
                                )
                    w_cur = w_nxt
                    fx.rocdl.sched_barrier(0)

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
                            dot_f = fx.Float32(
                                llvm.bitcast(_ty("f32"), _raw(comb))
                            ) - fx.Float32(_MAGIC)
                            part[cell] = _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            )

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for cell in range_constexpr(CELLS):
                        _rmem_set(total, cell, fx.Float32(part[cell]))
                        _rmem_set(part, cell, fx.Float32(0.0))
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for cell in range_constexpr(CELLS):
                            _rmem_set(
                                total,
                                cell,
                                fx.Float32(total[cell]) + fx.Float32(part[cell]),
                            )
                            _rmem_set(part, cell, fx.Float32(0.0))
            return a_nxt_regs

        # Prologue
        a0 = fetch_a_group(u32(0))
        _save_v4_list(w_buf, 0, fetch_w(u32(0), 0))
        stage_a_group(a0, 0)
        _lds_barrier(_strip_barrier)

        if const_expr(double_buf):
            n_pairs = g_eff // 2
            for p_step in range(n_pairs):
                g0 = u32(_raw(p_step)) * u32(2)
                g1 = g0 + u32(1)
                g2 = _min_u32(g0 + u32(2), g_last)
                a1 = _compute_group(g0, 0, True, g1)
                stage_a_group(a1, 1)
                _lds_barrier(_strip_barrier)
                a2 = _compute_group(g1, 1, True, g2)
                stage_a_group(a2, 0)
                _lds_barrier(_strip_barrier)
            if const_expr((g_eff & 1) == 1):
                _compute_group(u32(g_eff - 1), 0, False, g_last)
        else:
            PREFETCH_A_REG = is_iu8 and (A_STEPS <= 8)
            for step in range(g_eff):
                g_u = u32(_raw(step))
                g_nxt = _min_u32(g_u + u32(1), g_last)
                if const_expr(PREFETCH_A_REG):
                    a_n = _compute_group(g_u, 0, True, g_nxt)
                    if g_u < g_last:
                        _lds_barrier(_strip_barrier)
                        stage_a_group(a_n, 0)
                        _lds_barrier(_strip_barrier)
                else:
                    _compute_group(g_u, 0, False, g_nxt)
                    if g_u < g_last:
                        a_iu4 = fetch_a_group(g_nxt)
                        _lds_barrier(_strip_barrier)
                        stage_a_group(a_iu4, 0)
                        _lds_barrier(_strip_barrier)

        # Union-LDS Coalesced `buffer_store_b128` BF16 Epilogue
        _lds_barrier(_strip_barrier)
        res_arr = total if seg_parts > 1 else part
        wave_ep_base = wave * u32(tiles_n * 512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        row_stride_b = u32(_raw(n)) * u32(2)

        for rm in range_constexpr(tiles_m):
            row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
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
                        wave_ep_base
                        + u32(j * 512)
                        + ep_row * u32(32)
                        + ep_hc * u32(16),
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


# ---------------------------------------------------------------------------
# Design 1 & 2 Split-Wave Union-LDS Fused SwiGLU (`iu8_sw_split` & `iu4_sw_split`)
# ---------------------------------------------------------------------------


def _get_prefill_swiglu_launcher(
    engine: str,
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    double_buf: bool,
    group_n: int,
    w_hint: int,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-extra-LDS Split-Wave Fused Gate+Up+SwiGLU+TilePeaks (`seg_parts=1`).

    Lower half of `waves_n` (`wn < waves_n // 2`) computes Gate; upper half
    (`wn >= waves_n // 2`) computes Up! Both share the exact same `BM x 256`
    A-LDS (`4x` A reuse) and `waves_m` share weights in L1$. Epilogue reuses
    the exact `BM * 256 B` A-LDS for `(g_bf, u_bf)` (`BN_out = 64`), then all
    threads cooperatively execute exact BF16 `SiLU(g)*u` + coalesced `b128`
    `h_out` stores + 2-op `ds_bpermute` row-max -> `tile_peaks`!
    """
    key = (
        "strix_pf_swiglu",
        engine,
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        bool(double_buf),
        group_n,
        w_hint,
        bool(single_round),
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert engine in ("iu8_sw_split", "iu4_sw_split")
    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (2, 4) and tiles_n == 2
    assert waves_m in (2, 4) and waves_n == 4

    is_iu8 = engine == "iu8_sw_split"
    groups = k // GROUP
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    BN_OUT = 16 * tiles_n * (waves_n // 2)  # 64
    assert BN_OUT == 64
    CELLS = tiles_m * tiles_n * 8

    SLOT_BYTES = BM * 256  # 16 KiB (BM=64) or 32 KiB (BM=128)
    A_LDS_BYTES = SLOT_BYTES * (2 if double_buf else 1)
    EP_LDS_BYTES = BM * BN_OUT * 2 * 2  # g_bf[BM, 64] + u_bf[BM, 64] = BM * 256 B!
    assert A_LDS_BYTES <= 48 * 1024
    LDS_BYTES = max(A_LDS_BYTES, EP_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    db_tag = "_db" if double_buf else ""
    sr_tag = "_sr1" if single_round else "_sr0"
    kname = (
        f"strix_pf_{engine}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"{db_tag}_gn{group_n}_h{w_hint}{sr_tag}{bar_tag}{mut_tag}"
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
        is_up_w = _uniform_u32(wn >> u32(1))  # 0 for Gate (wn=0,1), 1 for Up (wn=2,3)
        wn_local = _uniform_u32(wn & u32(1))  # 0 or 1 (covers cols 0..31 or 32..63)

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)

        # Gate tiles live in [0..half_tiles16-1]; Up tiles live in
        # [half_tiles16..2*half_tiles16-1]
        w_soffs = []
        f_dws = []
        for j in range_constexpr(tiles_n):
            out_t16 = _min_u32(
                blk_n * u32(4) + wn_local * u32(2) + u32(j),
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

        if const_expr(is_iu8):
            a_k16 = tid & u32(15)
            a_r0 = tid >> u32(4)
            ROWS_PER_STEP = THREADS // 16
            A_STEPS = BM // ROWS_PER_STEP
            a_row_g_offs = [
                _min_u32(row0_wg + a_r0 + u32(ri * ROWS_PER_STEP), last_row) * u32(k)
                + a_k16 * u32(16)
                for ri in range_constexpr(A_STEPS)
            ]
            a_lds_wr_offs = [
                ((a_r0 + u32(ri * ROWS_PER_STEP)) << u32(8))
                + ((a_k16 ^ ((a_r0 + u32(ri * ROWS_PER_STEP)) & u32(7))) << u32(4))
                for ri in range_constexpr(A_STEPS)
            ]
            a_rd_row_bases = [
                ((wm * u32(BM_WAVE) + u32(r * 16) + sub) << u32(8))
                for r in range_constexpr(tiles_m)
            ]
            a_rd_swiz = (wm * u32(BM_WAVE) + sub) & u32(7)

            def fetch_a_group(g_u: fx.Uint32):
                g_off = _uniform_u32(g_u * u32(GROUP))
                return [
                    _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                    for ri in range_constexpr(A_STEPS)
                ]

            def stage_a_group(vecs, slot: int):
                s_b = slot * SLOT_BYTES
                for ri in range_constexpr(A_STEPS):
                    llvm.store(
                        vecs[ri],
                        _gep(lds_ptr, a_lds_wr_offs[ri] + u32(s_b)),
                        alignment=16,
                    )

            def load_a_k16(slot: int, r: int, k16_idx: int):
                s_b = slot * SLOT_BYTES
                col_sw = (a_rd_swiz ^ u32(k16_idx)) << u32(4)
                return _load(
                    _gep(lds_ptr, a_rd_row_bases[r] + col_sw + u32(s_b)),
                    _vec(4, "i32"),
                    16,
                )
        else:
            a_b32 = tid & u32(7)
            a_r0 = tid >> u32(3)
            ROWS_PER_STEP = THREADS // 8
            A_STEPS = BM // ROWS_PER_STEP
            PLANE_STRIDE = BM * 128
            a_row_g_offs = [
                _min_u32(row0_wg + a_r0 + u32(ri * ROWS_PER_STEP), last_row) * u32(k)
                + a_b32 * u32(32)
                for ri in range_constexpr(A_STEPS)
            ]
            a_lds_wr_offs = [
                ((a_r0 + u32(ri * ROWS_PER_STEP)) << u32(7))
                + ((a_b32 ^ ((a_r0 + u32(ri * ROWS_PER_STEP)) & u32(7))) << u32(4))
                for ri in range_constexpr(A_STEPS)
            ]
            a_rd_row_bases = [
                ((wm * u32(BM_WAVE) + u32(r * 16) + sub) << u32(7))
                for r in range_constexpr(tiles_m)
            ]
            a_rd_swiz = (wm * u32(BM_WAVE) + sub) & u32(7)

            def fetch_a_group(g_u: fx.Uint32):
                g_off = _uniform_u32(g_u * u32(GROUP))
                out = []
                for ri in range_constexpr(A_STEPS):
                    q0 = _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                    q1 = _buf_load_v4(qx_rsrc, a_row_g_offs[ri] + u32(16), g_off, 0)
                    out.append((q0, q1))
                return out

            def stage_a_group(pairs, slot: int):
                s_b = slot * SLOT_BYTES
                for ri in range_constexpr(A_STEPS):
                    q0, q1 = pairs[ri]
                    h0, l0 = _split_qx_v4_to_nibble_v2(q0)
                    h1, l1 = _split_qx_v4_to_nibble_v2(q1)
                    v_hi = llvm.shufflevector(_vec(4, "i32"), h0, h1, [0, 1, 2, 3])
                    v_lo = llvm.shufflevector(_vec(4, "i32"), l0, l1, [0, 1, 2, 3])
                    wr = a_lds_wr_offs[ri] + u32(s_b)
                    llvm.store(v_hi, _gep(lds_ptr, wr), alignment=16)
                    llvm.store(
                        v_lo, _gep(lds_ptr, wr + u32(PLANE_STRIDE)), alignment=16
                    )

            def load_a_b32(slot: int, plane: int, r: int, b32_idx: int):
                s_b = slot * SLOT_BYTES + plane * PLANE_STRIDE
                col_sw = (a_rd_swiz ^ u32(b32_idx)) << u32(4)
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
        w_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)
        mask_s = _uniform_u32(0x0F0F0F0F)
        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        def _compute_group(g_u: fx.Uint32, slot: int, g_nxt: fx.Uint32):
            ws_cur, of_cur = fetch_f(g_u)
            w_cur = _load_v4_list(w_buf, 0, tiles_n)
            a_nxt_regs = None
            sx_cur = None

            if const_expr(is_iu8):
                acc = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
                for b32 in range_constexpr(8):
                    if const_expr(b32 < 7):
                        w_nxt = fetch_w(g_u, b32 + 1)
                    else:
                        w_nxt = fetch_w(g_nxt, 0)
                        sx_cur = [
                            _buf_load_i32(
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    if const_expr(
                        (double_buf and b32 == 2) or ((not double_buf) and b32 == 4)
                    ):
                        a_nxt_regs = fetch_a_group(g_nxt)
                    fx.rocdl.sched_barrier(0)

                    for t in range_constexpr(2):
                        a_ts = [
                            load_a_k16(slot, r, b32 * 2 + t)
                            for r in range_constexpr(tiles_m)
                        ]
                        for j in range_constexpr(tiles_n):
                            w_u8 = _unpack_2words(
                                _at(w_cur[j], 2 * t), _at(w_cur[j], 2 * t + 1), mask_s
                            )
                            for r in range_constexpr(tiles_m):
                                acc[r][j] = _wmma_iu8_wx(w_u8, a_ts[r], acc[r][j])
                    w_cur = w_nxt
                    fx.rocdl.sched_barrier(0)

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
                            dot_f = fx.Float32(
                                llvm.sitofp(_ty("f32"), _at(acc[r][j], v))
                            )
                            part[cell] = _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            )
            else:
                acc_hi = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
                acc_lo = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
                for b32 in range_constexpr(8):
                    if const_expr(b32 < 7):
                        w_nxt = fetch_w(g_u, b32 + 1)
                    else:
                        w_nxt = fetch_w(g_nxt, 0)
                        sx_cur = [
                            _buf_load_i32(
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    if const_expr(double_buf and b32 == 2):
                        a_nxt_regs = fetch_a_group(g_nxt)
                    fx.rocdl.sched_barrier(0)

                    a_hi = [
                        load_a_b32(slot, 0, r, b32) for r in range_constexpr(tiles_m)
                    ]
                    for t in range_constexpr(2):
                        w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                        for r in range_constexpr(tiles_m):
                            xb_p = _pair_v2(a_hi[r], t)
                            for j in range_constexpr(tiles_n):
                                acc_hi[r][j] = _wmma_iu4_wx(
                                    w_ps[j], xb_p, acc_hi[r][j], True
                                )

                    a_lo = [
                        load_a_b32(slot, 1, r, b32) for r in range_constexpr(tiles_m)
                    ]
                    for t in range_constexpr(2):
                        w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                        for r in range_constexpr(tiles_m):
                            xb_p = _pair_v2(a_lo[r], t)
                            for j in range_constexpr(tiles_n):
                                acc_lo[r][j] = _wmma_iu4_wx(
                                    w_ps[j], xb_p, acc_lo[r][j], False
                                )
                    w_cur = w_nxt
                    fx.rocdl.sched_barrier(0)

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
                            dot_f = fx.Float32(
                                llvm.bitcast(_ty("f32"), _raw(comb))
                            ) - fx.Float32(_MAGIC)
                            part[cell] = _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            )
            return a_nxt_regs

        # Prologue
        a0 = fetch_a_group(u32(0))
        _save_v4_list(w_buf, 0, fetch_w(u32(0), 0))
        stage_a_group(a0, 0)
        _lds_barrier(_strip_barrier)

        if const_expr(double_buf):
            n_pairs = g_eff // 2
            for p_step in range(n_pairs):
                g0 = u32(_raw(p_step)) * u32(2)
                g1 = g0 + u32(1)
                g2 = _min_u32(g0 + u32(2), g_last)
                a1 = _compute_group(g0, 0, g1)
                stage_a_group(a1, 1)
                _lds_barrier(_strip_barrier)
                a2 = _compute_group(g1, 1, g2)
                stage_a_group(a2, 0)
                _lds_barrier(_strip_barrier)
            if const_expr((g_eff & 1) == 1):
                _compute_group(u32(g_eff - 1), 0, g_last)
        else:
            for step in range(g_eff):
                g_u = u32(_raw(step))
                g_nxt = _min_u32(g_u + u32(1), g_last)
                if const_expr(is_iu8):
                    a_n = _compute_group(g_u, 0, g_nxt)
                    if g_u < g_last:
                        _lds_barrier(_strip_barrier)
                        stage_a_group(a_n, 0)
                        _lds_barrier(_strip_barrier)
                else:
                    _compute_group(g_u, 0, g_nxt)
                    if g_u < g_last:
                        a_iu4 = fetch_a_group(g_nxt)
                        _lds_barrier(_strip_barrier)
                        stage_a_group(a_iu4, 0)
                        _lds_barrier(_strip_barrier)

        # Zero-Extra-LDS Split-Wave Union-LDS Epilogue:
        # Gate waves (wn=0,1) write g_bf[BM, 64] at [0 .. BM*128);
        # Up waves   (wn=2,3) write u_bf[BM, 64] at [BM*128 .. BM*256).
        _lds_barrier(_strip_barrier)
        gu_half_b = u32(BM * 128)
        my_gu_base = is_up_w * gu_half_b
        my_col_base = wn_local * u32(32)

        for rm in range_constexpr(tiles_m):
            row_loc = wm * u32(BM_WAVE) + u32(rm * 16) + sub
            row_g = _min_u32(row0_wg + row_loc, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_g * u32(4)), _ty("f32"), 4))
            row_lds_b = my_gu_base + row_loc * u32(128)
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

        # ALL threads cooperatively compute exact BF16 SiLU(g)*u + coalesced b128
        # stores to h_out + 2-step ds_bpermute row peak across 4 lanes/row!
        EP_ROWS_PER_PASS = THREADS // 4  # 64 (256t) or 128 (512t)
        EP_PASSES = BM // EP_ROWS_PER_PASS  # 1 or 2
        c_grp = tid & u32(3)  # 0..3 -> 16 contiguous BF16 cols per thread!
        r_tid = tid >> u32(2)
        h_stride_b = half_n_u * u32(2)
        col_g_base = blk_n * u32(64) + c_grp * u32(16)

        for ep_p in range_constexpr(EP_PASSES):
            row_loc = r_tid + u32(ep_p * EP_ROWS_PER_PASS)
            row_g = row0_wg + row_loc
            g_off = row_loc * u32(128) + c_grp * u32(32)
            u_off = gu_half_b + g_off
            pk = fx.Float32(0.0)
            for ch in range_constexpr(2):
                g_v4 = _load(_gep(lds_ptr, g_off + u32(ch * 16)), _vec(4, "i32"), 16)
                u_v4 = _load(_gep(lds_ptr, u_off + u32(ch * 16)), _vec(4, "i32"), 16)
                g_bf8 = llvm.bitcast(_vec(8, "bf16"), g_v4)
                u_bf8 = llvm.bitcast(_vec(8, "bf16"), u_v4)
                out_bf8 = llvm.mlir_undef(_vec(8, "bf16"))
                for e in range_constexpr(8):
                    h_bf, h_f = _swiglu_bf16_from_bf16(
                        _at(g_bf8, e), _at(u_bf8, e), single_round
                    )
                    out_bf8 = llvm.insertelement(out_bf8, h_bf, _raw(fx.Int32(e)))
                    ah = fx.Float32(llvm.intr_fabs(_raw(h_f)))
                    pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(ah)))
                out_v4 = llvm.bitcast(_vec(4, "i32"), out_bf8)
                col_c = col_g_base + u32(ch * 8)
                if (row_g < m_u) & (col_c < half_n_u):
                    _buf_store_v4(
                        out_v4, h_rsrc, row_g * h_stride_b + col_c * u32(2), fx.Int32(0)
                    )
            # 2-step intra-wave ds_bpermute max across the 4 lanes owning row_loc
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
# Design 1b & 2b: K-Stage DB A-LDS Engines (`iu8_ks_alds`, `iu4_ks_alds`)
# ---------------------------------------------------------------------------


def _get_prefill_w4a8_ks_launcher(
    engine: str,
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Sub-stage (`k_stage in {64, 128}`) double-buffered A-LDS W4A8 (`iu8_ks_alds` &
    `iu4_ks_alds`).
    """
    key = (
        "strix_pf_w4a8_ks",
        engine,
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
        group_n,
        seg_parts,
        w_hint,
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert engine in ("iu8_ks_alds", "iu4_ks_alds")
    assert k % GROUP == 0 and k >= GROUP
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4, 5, 6) and tiles_n in (2, 3, 4)
    assert waves_m in (2, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    is_iu8 = engine == "iu8_ks_alds"
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    K16_PER_STAGE = k_stage // 16  # 4 or 8
    K16_SHIFT = 2 if k_stage == 64 else 3
    ROW_SHIFT = 6 if k_stage == 64 else 7
    B32_PER_STAGE = k_stage // 32  # 2 or 4
    STAGES_PER_G = GROUP // k_stage  # 4 or 2 (always even!)

    SLOT_BYTES = BM * k_stage
    A_LDS_BYTES = 2 * SLOT_BYTES
    EP_LDS_BYTES = WAVES * 512
    assert A_LDS_BYTES <= 48 * 1024, f"A_LDS={A_LDS_BYTES} exceeds 48 KiB"
    LDS_BYTES = max(A_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"LDS={LDS_BYTES} exceeds 48 KiB"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    eng_tag = "iu8_ks" if is_iu8 else "iu4_ks"
    kname = (
        f"strix_pf_{eng_tag}{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_s{seg_parts}_h{w_hint}{bar_tag}{mut_tag}"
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
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        last_row = m_u - u32(1)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))
        n_tiles16 = u32(_raw(n)) >> u32(4)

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
        flip_s = _uniform_u32(u32(0xF0F0F0F0))

        def fetch_a_stage(g_u: fx.Uint32, s_const: int):
            g_off = _uniform_u32(g_u * u32(GROUP) + u32(s_const * k_stage))
            return [
                _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                for ri in range_constexpr(A_STEPS)
            ]

        def stage_a_stage(vecs, slot: int):
            s_b = slot * SLOT_BYTES
            for ri in range_constexpr(A_STEPS):
                v_st = (
                    vecs[ri]
                    if const_expr(is_iu8)
                    else _split_qx_v4_to_nibble_v4(vecs[ri], mask_s, flip_s)
                )
                woff = a_lds_wr_offs[ri] + u32(s_b)
                if a_step_valid[ri] is None:
                    llvm.store(v_st, _gep(lds_ptr, woff), alignment=16)
                else:
                    if a_step_valid[ri]:
                        llvm.store(v_st, _gep(lds_ptr, woff), alignment=16)

        def load_a_k16(slot: int, r: int, k16_loc: int):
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
        total = fx.make_rmem_tensor(CELLS if seg_parts > 1 else 1, fx.Float32)
        part.fill(0.0)
        total.fill(0.0)

        w_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)
        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        a0 = fetch_a_stage(u32(0), 0)
        _save_v4_list(w_buf, 0, fetch_w(u32(0), 0))
        stage_a_stage(a0, 0)
        _lds_barrier(_strip_barrier)

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            w_cur = _load_v4_list(w_buf, 0, tiles_n)
            ws_cur, of_cur = None, None
            sx_cur = None
            acc = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            acc_lo = (
                acc
                if const_expr(is_iu8)
                else [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
            )

            for s_idx in range_constexpr(STAGES_PER_G):
                slot_cur = s_idx & 1
                slot_nxt = slot_cur ^ 1
                g_pf = g_u if (s_idx + 1 < STAGES_PER_G) else g_nxt
                s_pf = (s_idx + 1) if (s_idx + 1 < STAGES_PER_G) else 0
                a_nxt_regs = fetch_a_stage(g_pf, s_pf)

                for b32_loc in range_constexpr(B32_PER_STAGE):
                    b32 = s_idx * B32_PER_STAGE + b32_loc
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
                    fx.rocdl.sched_barrier(0)

                    for t in range_constexpr(2):
                        a_ts = [
                            load_a_k16(slot_cur, r, b32_loc * 2 + t)
                            for r in range_constexpr(tiles_m)
                        ]
                        for j in range_constexpr(tiles_n):
                            if const_expr(is_iu8):
                                w_u8 = _unpack_2words(
                                    _at(w_cur[j], 2 * t),
                                    _at(w_cur[j], 2 * t + 1),
                                    mask_s,
                                )
                                for r in range_constexpr(tiles_m):
                                    acc[r][j] = _wmma_iu8_wx(w_u8, a_ts[r], acc[r][j])
                            else:
                                w_v2 = _pair_v2(w_cur[j], t)
                                for r in range_constexpr(tiles_m):
                                    acc[r][j] = _wmma_iu4_wx(
                                        w_v2, _pair_v2(a_ts[r], 0), acc[r][j], True
                                    )
                                    acc_lo[r][j] = _wmma_iu4_wx(
                                        w_v2, _pair_v2(a_ts[r], 1), acc_lo[r][j], False
                                    )
                    w_cur = w_nxt
                    fx.rocdl.sched_barrier(0)

                stage_a_stage(a_nxt_regs, slot_nxt)
                _lds_barrier(_strip_barrier)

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
                        if const_expr(is_iu8):
                            dot_i = _at(acc[r][j], v)
                        else:
                            hi_s = arith.shli(_at(acc[r][j], v), _raw(fx.Int32(4)))
                            dot_i = arith.addi(hi_s, _at(acc_lo[r][j], v))
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), dot_i))
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for cell in range_constexpr(CELLS):
                        _rmem_set(total, cell, fx.Float32(part[cell]))
                        _rmem_set(part, cell, fx.Float32(0.0))
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for cell in range_constexpr(CELLS):
                            _rmem_set(
                                total,
                                cell,
                                fx.Float32(total[cell]) + fx.Float32(part[cell]),
                            )
                            _rmem_set(part, cell, fx.Float32(0.0))

        # Wave-Private 512B BF16 Transpose + Coalesced `buffer_store_b128` Epilogue
        res_arr = total if seg_parts > 1 else part
        wave_ep_base = wave * u32(512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        row_stride_b = u32(_raw(n)) * u32(2)

        for rm in range_constexpr(tiles_m):
            row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
            out_row = row0_wave + u32(rm * 16) + ep_row
            for j in range_constexpr(tiles_n):
                tile_lds = wave_ep_base + sub * u32(32)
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
                v4_bf = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * u32(32) + ep_hc * u32(16)),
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


def _get_prefill_swiglu_ks_launcher(
    engine: str,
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
    """Sub-stage (`k_stage in {64, 128}`) DB A-LDS Split-Wave SwiGLU (`iu8_ks_sw_split`
    & `iu4_ks_sw_split`).
    """
    key = (
        "strix_pf_swiglu_ks",
        engine,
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

    assert engine in ("iu8_ks_sw_split", "iu4_ks_sw_split")
    assert k % GROUP == 0 and k >= GROUP
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4, 5, 6) and tiles_n in (2, 3, 4)
    assert waves_m in (2, 4) and waves_n == 4

    is_iu8 = engine == "iu8_ks_sw_split"
    groups = k // GROUP
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    BN_OUT = 16 * tiles_n * (waves_n // 2)  # 64, 96, or 128
    assert BN_OUT in (64, 96, 128)
    CELLS = tiles_m * tiles_n * 8

    K16_PER_STAGE = k_stage // 16
    K16_SHIFT = 2 if k_stage == 64 else 3
    ROW_SHIFT = 6 if k_stage == 64 else 7
    B32_PER_STAGE = k_stage // 32
    STAGES_PER_G = GROUP // k_stage

    CHUNK_ROWS = 16 * waves_m
    SLOT_BYTES = BM * k_stage
    A_LDS_BYTES = 2 * SLOT_BYTES
    EP_LDS_BYTES = CHUNK_ROWS * BN_OUT * 4
    assert A_LDS_BYTES <= 48 * 1024
    LDS_BYTES = max(A_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    sr_tag = "_sr1" if single_round else "_sr0"
    eng_tag = "iu8_sw_ks" if is_iu8 else "iu4_sw_ks"
    kname = (
        f"strix_pf_{eng_tag}{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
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
        is_up_w = _uniform_u32(wn >> u32(1))
        wn_local = _uniform_u32(wn & u32(1))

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
        flip_s = _uniform_u32(u32(0xF0F0F0F0))

        def fetch_a_stage(g_u: fx.Uint32, s_const: int):
            g_off = _uniform_u32(g_u * u32(GROUP) + u32(s_const * k_stage))
            return [
                _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                for ri in range_constexpr(A_STEPS)
            ]

        def stage_a_stage(vecs, slot: int):
            s_b = slot * SLOT_BYTES
            for ri in range_constexpr(A_STEPS):
                v_st = (
                    vecs[ri]
                    if const_expr(is_iu8)
                    else _split_qx_v4_to_nibble_v4(vecs[ri], mask_s, flip_s)
                )
                woff = a_lds_wr_offs[ri] + u32(s_b)
                if a_step_valid[ri] is None:
                    llvm.store(v_st, _gep(lds_ptr, woff), alignment=16)
                else:
                    if a_step_valid[ri]:
                        llvm.store(v_st, _gep(lds_ptr, woff), alignment=16)

        def load_a_k16(slot: int, r: int, k16_loc: int):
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
        w_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)
        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        a0 = fetch_a_stage(u32(0), 0)
        _save_v4_list(w_buf, 0, fetch_w(u32(0), 0))
        stage_a_stage(a0, 0)
        _lds_barrier(_strip_barrier)

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            w_cur = _load_v4_list(w_buf, 0, tiles_n)
            ws_cur, of_cur = None, None
            sx_cur = None
            acc = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            acc_lo = (
                acc
                if const_expr(is_iu8)
                else [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]
            )

            for s_idx in range_constexpr(STAGES_PER_G):
                slot_cur = s_idx & 1
                slot_nxt = slot_cur ^ 1
                g_pf = g_u if (s_idx + 1 < STAGES_PER_G) else g_nxt
                s_pf = (s_idx + 1) if (s_idx + 1 < STAGES_PER_G) else 0
                a_nxt_regs = fetch_a_stage(g_pf, s_pf)

                for b32_loc in range_constexpr(B32_PER_STAGE):
                    b32 = s_idx * B32_PER_STAGE + b32_loc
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
                    fx.rocdl.sched_barrier(0)

                    for t in range_constexpr(2):
                        a_ts = [
                            load_a_k16(slot_cur, r, b32_loc * 2 + t)
                            for r in range_constexpr(tiles_m)
                        ]
                        for j in range_constexpr(tiles_n):
                            if const_expr(is_iu8):
                                w_u8 = _unpack_2words(
                                    _at(w_cur[j], 2 * t),
                                    _at(w_cur[j], 2 * t + 1),
                                    mask_s,
                                )
                                for r in range_constexpr(tiles_m):
                                    acc[r][j] = _wmma_iu8_wx(w_u8, a_ts[r], acc[r][j])
                            else:
                                w_v2 = _pair_v2(w_cur[j], t)
                                for r in range_constexpr(tiles_m):
                                    acc[r][j] = _wmma_iu4_wx(
                                        w_v2, _pair_v2(a_ts[r], 0), acc[r][j], True
                                    )
                                    acc_lo[r][j] = _wmma_iu4_wx(
                                        w_v2, _pair_v2(a_ts[r], 1), acc_lo[r][j], False
                                    )
                    w_cur = w_nxt
                    fx.rocdl.sched_barrier(0)

                stage_a_stage(a_nxt_regs, slot_nxt)
                _lds_barrier(_strip_barrier)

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
                        if const_expr(is_iu8):
                            dot_i = _at(acc[r][j], v)
                        else:
                            hi_s = arith.shli(_at(acc[r][j], v), _raw(fx.Int32(4)))
                            dot_i = arith.addi(hi_s, _at(acc_lo[r][j], v))
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), dot_i))
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

        # Row-Chunked Zero-Extra-LDS Split-Wave Epilogue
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

            if const_expr(BN_OUT == 96):
                c_grp = tid & u32(3)
                r_tid = tid >> u32(2)
                if r_tid < u32(CHUNK_ROWS):
                    wm_ep = r_tid >> u32(4)
                    sub_ep = r_tid & u32(15)
                    row_g = row0_wg + wm_ep * u32(BM_WAVE) + u32(rm * 16) + sub_ep
                    g_off = r_tid * row_lds_stride + c_grp * u32(48)
                    u_off = gu_half_b + g_off
                    pk = fx.Float32(0.0)
                    col_g_base = blk_n * u32(96) + c_grp * u32(24)
                    for ch in range_constexpr(3):
                        g_v4 = _load(
                            _gep(lds_ptr, g_off + u32(ch * 16)), _vec(4, "i32"), 16
                        )
                        u_v4 = _load(
                            _gep(lds_ptr, u_off + u32(ch * 16)), _vec(4, "i32"), 16
                        )
                        g_bf8 = llvm.bitcast(_vec(8, "bf16"), g_v4)
                        u_bf8 = llvm.bitcast(_vec(8, "bf16"), u_v4)
                        out_bf8 = llvm.mlir_undef(_vec(8, "bf16"))
                        for e in range_constexpr(8):
                            h_bf, h_f = _swiglu_bf16_from_bf16(
                                _at(g_bf8, e), _at(u_bf8, e), single_round
                            )
                            out_bf8 = llvm.insertelement(
                                out_bf8, h_bf, _raw(fx.Int32(e))
                            )
                            ah = fx.Float32(llvm.intr_fabs(_raw(h_f)))
                            pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(ah)))
                        out_v4 = llvm.bitcast(_vec(4, "i32"), out_bf8)
                        col_c = col_g_base + u32(ch * 8)
                        if (row_g < m_u) & (col_c < half_n_u):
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
                    for e in range_constexpr(8):
                        h_bf, h_f = _swiglu_bf16_from_bf16(
                            _at(g_bf8, e), _at(u_bf8, e), single_round
                        )
                        out_bf8 = llvm.insertelement(out_bf8, h_bf, _raw(fx.Int32(e)))
                        ah = fx.Float32(llvm.intr_fabs(_raw(h_f)))
                        pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(ah)))
                    out_v4 = llvm.bitcast(_vec(4, "i32"), out_bf8)
                    col_c = col_g_base + u32(ch * 8)
                    if (row_g < m_u) & (col_c < half_n_u):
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
# Design 3: Ping-Pong DB Unpacked W-in-LDS `iu8` (`iu8_wlds` & `iu8_wlds_sw`)
# 0 Inner Weight-Unpack VALU, 0 `planes`, `8..12` WMMAs/k16, In-Reg SwiGLU!
# ---------------------------------------------------------------------------


def _get_prefill_w4a8_wlds_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Ping-pong `k_stage in {64, 128}` DB unpacked W-in-LDS W4A8 (`iu8_wlds`, `<= 48
    KiB` LDS).
    """
    key = (
        "strix_pf_w4a8_wlds",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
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
    assert tiles_m in (2, 3, 4) and tiles_n in (2, 3, 4)
    assert waves_m in (2, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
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
    EP_LDS_BYTES = WAVES * 512
    LDS_BYTES = max(W_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"W-LDS={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_pf_wlds{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_s{seg_parts}_h{w_hint}{bar_tag}{mut_tag}"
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
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)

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
        col_tile_0 = blk_n * u32(TOTAL_TILES) + wn * u32(tiles_n)

        x_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(k)
            for r in range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        f_dws, out_tiles, tile_oks = [], [], []
        for j in range_constexpr(tiles_n):
            raw_t = col_tile_0 + u32(j)
            tile_oks.append(raw_t < max_tiles16)
            safe_t = _min_u32(raw_t, max_tiles16 - u32(1))
            out_tiles.append(safe_t)
            st32 = safe_t >> u32(1)
            sb16 = safe_t & u32(1)
            f_dws.append(
                _uniform_i32(
                    fx.Int32(_raw(st32)) * fx.Int32(groups * 16)
                    + fx.Int32(_raw(sb16)) * fx.Int32(8)
                )
            )

        w_voff = sub * u32(16) + half * u32(8)
        w_unit_soffs, w_lds_panel_offs = [], []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform_u32(wave * u32(B_PER_WAVE) + u32(c))
            u_k32 = _uniform_u32(u // u32(TOTAL_TILES))
            u_ltile = _uniform_u32(u - u_k32 * u32(TOTAL_TILES))
            tl_glob = _min_u32(blk_n * u32(TOTAL_TILES) + u_ltile, max_tiles16 - u32(1))
            w_unit_soffs.append(
                _uniform_u32(
                    (tl_glob >> u32(1)) * u32(16 * k)
                    + u_k32 * u32(512)
                    + (tl_glob & u32(1)) * u32(256)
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
                hold[c * 2 + 0] = fx.Int32(_at(v2, 0))
                hold[c * 2 + 1] = fx.Int32(_at(v2, 1))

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
        total = fx.make_rmem_tensor(CELLS if seg_parts > 1 else 1, fx.Float32)
        total.fill(0.0)

        wfetch_all(u32(0), 0)
        wstore(0)
        _lds_barrier(_strip_barrier)
        wfetch_all(u32(0), 1)

        eff_groups = groups - 1 if (drop_k_mut and groups > 1) else groups
        for step in range(eff_groups):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), u32(groups - 1))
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
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    fx.rocdl.sched_barrier(0)

                    for j in range_constexpr(tiles_n):
                        bw = _load(
                            _gep(lds_ptr, p_off + w_rd_voffs[j]), _vec(4, "i32"), 16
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
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc[r][j], v)))
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for cell in range_constexpr(CELLS):
                        _rmem_set(total, cell, fx.Float32(part[cell]))
                        _rmem_set(part, cell, fx.Float32(0.0))
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for cell in range_constexpr(CELLS):
                            _rmem_set(
                                total,
                                cell,
                                fx.Float32(total[cell]) + fx.Float32(part[cell]),
                            )
                            _rmem_set(part, cell, fx.Float32(0.0))

        # Wave-Private 512B BF16 Transpose + Coalesced `buffer_store_b128` Epilogue
        res_arr = total if seg_parts > 1 else part
        wave_ep_base = wave * u32(512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        row_stride_b = u32(_raw(n)) * u32(2)

        for rm in range_constexpr(tiles_m):
            row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
            out_row = row0_wave + u32(rm * 16) + ep_row
            for j in range_constexpr(tiles_n):
                tile_lds = wave_ep_base + sub * u32(32)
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
                v4_bf = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * u32(32) + ep_hc * u32(16)),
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


def _get_prefill_swiglu_wlds_launcher(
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
    """Ping-pong `k_stage in {64, 128}` DB unpacked W-in-LDS In-Register SwiGLU
    (`iu8_wlds_sw`).
    """
    key = (
        "strix_pf_swiglu_wlds",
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
    assert waves_m in (2, 4) and waves_n in (2, 4)

    groups = k // GROUP
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    assert BM <= THREADS
    TN_PAIR = tiles_n // 2
    BN_OUT_TILES = waves_n * TN_PAIR
    TOTAL_TILES = 2 * BN_OUT_TILES
    CELLS = tiles_m * TN_PAIR * 2 * 8

    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    N_K16 = K_BLK32 * 2
    B_UNITS = K_BLK32 * TOTAL_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    PANEL_BYTES = 512
    STAGE_BYTES = B_UNITS * PANEL_BYTES
    W_LDS_BYTES = 2 * STAGE_BYTES

    EP_BF16_BYTES = WAVES * 512
    EP_PEAK_OFF = EP_BF16_BYTES
    EP_PEAK_BYTES = BM * waves_n * 4
    EP_LDS_BYTES = EP_BF16_BYTES + EP_PEAK_BYTES
    LDS_BYTES = max(W_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"W-LDS-SW={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    sr_tag = "_sr1" if single_round else "_sr0"
    kname = (
        f"strix_pf_wlds_sw{k_stage}_k{k}_tm{tiles_m}_tp{TN_PAIR}_w{waves_m}x{waves_n}"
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

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)
        tile0_wg = blk_n * u32(BN_OUT_TILES)
        wtile0 = wn * u32(TN_PAIR)

        x_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(k)
            for r in range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        f_dws_g, f_dws_u, out_tiles, tile_oks = [], [], [], []
        for j in range_constexpr(TN_PAIR):
            raw_t = tile0_wg + wtile0 + u32(j)
            tile_oks.append(raw_t < half_tiles16)
            tl_g = _min_u32(raw_t, half_tiles16 - u32(1))
            tl_u = _uniform_u32(tl_g + half_tiles16)
            out_tiles.append(tl_g)
            f_dws_g.append(
                _uniform_i32(
                    fx.Int32(_raw(tl_g >> u32(1))) * fx.Int32(groups * 16)
                    + fx.Int32(_raw(tl_g & u32(1))) * fx.Int32(8)
                )
            )
            f_dws_u.append(
                _uniform_i32(
                    fx.Int32(_raw(tl_u >> u32(1))) * fx.Int32(groups * 16)
                    + fx.Int32(_raw(tl_u & u32(1))) * fx.Int32(8)
                )
            )

        w_voff = sub * u32(16) + half * u32(8)
        w_unit_soffs, w_lds_panel_offs = [], []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform_u32(wave * u32(B_PER_WAVE) + u32(c))
            u_k32 = _uniform_u32(u // u32(TOTAL_TILES))
            u_ltile = _uniform_u32(u - u_k32 * u32(TOTAL_TILES))
            u_is_up = _uniform_u32(u_ltile // u32(BN_OUT_TILES))
            u_t = _uniform_u32(u_ltile - u_is_up * u32(BN_OUT_TILES))
            tl_g = _min_u32(tile0_wg + u_t, half_tiles16 - u32(1))
            tl_glob = _uniform_u32(tl_g + u_is_up * half_tiles16)
            w_unit_soffs.append(
                _uniform_u32(
                    (tl_glob >> u32(1)) * u32(16 * k)
                    + u_k32 * u32(512)
                    + (tl_glob & u32(1)) * u32(256)
                )
            )
            w_lds_panel_offs.append(_uniform_u32(u * u32(PANEL_BYTES)))

        w_rd_g_voffs = [
            (wtile0 + u32(j)) * u32(PANEL_BYTES) + sub * u32(16)
            for j in range_constexpr(TN_PAIR)
        ]
        w_rd_u_voffs = [
            (u32(BN_OUT_TILES) + wtile0 + u32(j)) * u32(PANEL_BYTES) + sub * u32(16)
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
                hold[c * 2 + 0] = fx.Int32(_at(v2, 0))
                hold[c * 2 + 1] = fx.Int32(_at(v2, 1))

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
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc_g[r][j], v)))
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )
                ws_u, of_u = _sload_f_pair(ws_ptr, of_ptr, f_dws_u[j] + g_dw_cur)
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_u[v], odd)
                    z_of = _select_f16_from_word(of_u[v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = ((r * TN_PAIR + j) * 2 + 1) * 8 + v
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc_u[r][j], v)))
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

        # In-Register Exact BF16 SwiGLU + Wave-Private 512B Transpose + Coalesced
        # `buffer_store_b128`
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
                    pk = fx.Float32(
                        llvm.intr_maxnum(
                            _raw(pk), _raw(fx.Float32(llvm.intr_fabs(_raw(h_f))))
                        )
                    )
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
        if tid < u32(BM):
            row_g = row0_wg + tid
            if row_g < m_u:
                acc_pk = fx.Float32(0.0)
                for wn_i in range_constexpr(waves_n):
                    p_off = u32(EP_PEAK_OFF) + (tid * u32(waves_n) + u32(wn_i)) * u32(4)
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
# Spec Parser & Public Dispatchers
# ---------------------------------------------------------------------------


def _shape_tag(n: int, k: int) -> str | None:
    return {
        (39936, 6656): "gu",
        (6656, 19968): "down",
        (8704, 6656): "qkv",
        (6656, 4096): "o",
        (202048, 6656): "head",
    }.get((n, k))


@lru_cache(maxsize=8)
def _parse_spec(spec_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in (spec_str or "").split(","):
        tok = tok.strip()
        if not tok or "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        out[k.strip().lower()] = v.strip()
    return out


_M_BUCKETS: tuple[int, ...] = (512, 1024, 1377, 2048)


def _bucket_m(m: int) -> int:
    """Map arbitrary `m >= 512` to its ceiling calibrated bucket (capped at 2048)."""
    for b in _M_BUCKETS:
        if m <= b:
            return b
    return 2048


def _auto_w4a8_name(m: int, n: int, k: int) -> str | None:
    if m < 512 or n % 32 != 0 or k % GROUP != 0:
        return None
    tag = _shape_tag(n, k)
    if tag is None:
        return None
    bm = _bucket_m(m)
    if tag == "qkv" and bm == 512:
        return "iu8_128x64_2x2_tm4_tn2_k64_db"
    return "iu8_128x128_2x4_tm4_tn2_k128_db"


def _auto_swiglu_name(m: int, n: int, k: int) -> str | None:
    if m < 512 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if (n, k) != (39936, 6656):
        return None
    bm = _bucket_m(m)
    if bm == 512:
        return "iu8_sw_128x64_2x4_tm4_tn2_k64_db_c32"
    if bm <= 1377:
        return "iu8_sw_128x64_2x4_tm4_tn2_k64_db_h2"
    return "iu8_sw_128x64_2x4_tm4_tn2_k64_db"


def pick_strix_prefill_w4a8(m: int, n: int, k: int) -> StrixPrefillW4A8Config | None:
    if m < 512 or n % 32 != 0 or k % GROUP != 0:
        return None
    tag = _shape_tag(n, k)
    if tag is None or tag == "gu":
        return None
    spec_raw = (
        getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC", "auto") or "auto"
    ).strip()
    if spec_raw.lower() == "auto":
        name = _auto_w4a8_name(m, n, k)
    else:
        parsed = _parse_spec(spec_raw)
        bm = _bucket_m(m)
        name = (
            parsed.get(f"{tag}:{m}")
            or parsed.get(f"{tag}:{bm}")
            or parsed.get(tag)
            or _auto_w4a8_name(m, n, k)
        )
    if not name or name.lower() == "off":
        return None
    return STRIX_PREFILL_W4A8_CANDIDATES.get(name)


def pick_strix_prefill_swiglu(
    m: int, n: int, k: int
) -> StrixPrefillSwiGluConfig | None:
    if m < 512 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if (n, k) != (39936, 6656):
        return None
    spec_raw = (
        getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC", "auto") or "auto"
    ).strip()
    if spec_raw.lower() == "auto":
        name = _auto_swiglu_name(m, n, k)
    else:
        parsed = _parse_spec(spec_raw)
        bm = _bucket_m(m)
        name = (
            parsed.get(f"gu:{m}")
            or parsed.get(f"gu:{bm}")
            or parsed.get("gu")
            or _auto_swiglu_name(m, n, k)
        )
    if not name or name.lower() == "off":
        return None
    return STRIX_PREFILL_SWIGLU_CANDIDATES.get(name)


def strix_prefill_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixPrefillW4A8Config | None = None,
    seg_parts: int | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> torch.Tensor:
    (m, k), n = qx.shape, ws.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    cfg = config if config is not None else pick_strix_prefill_w4a8(m, n, k)
    assert cfg is not None, f"No STRIX_PREFILL_W4A8_V1 config for M={m}, N={n}, K={k}"
    wkey = ("w4a8", n, k, cfg.engine)
    if wkey not in _witnessed:
        _witnessed.add(wkey)
        logger.info(
            "Strix FlyDSL prefill W4A8 v1 is active "
        "(%s %dx%d -> %s bm=%d bn=%d ks=%d db=%d c=%dK).",
            _shape_tag(n, k) or "custom",
            n,
            k,
            cfg.engine,
            cfg.bm,
            cfg.bn,
            cfg.k_stage,
            int(cfg.double_buf),
            cfg.lds_cap_kb,
        )
    sp = _strix_prefill_seg_parts(n, m) if seg_parts is None else int(seg_parts)
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    grid_total = blocks_m * blocks_n

    if cfg.engine in ("iu8_ks_alds", "iu4_ks_alds"):
        launch, static_lds = _get_prefill_w4a8_ks_launcher(
            cfg.engine,
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    elif cfg.engine == "iu8_wlds":
        launch, static_lds = _get_prefill_w4a8_wlds_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    else:
        launch, static_lds = _get_prefill_w4a8_launcher(
            cfg.engine,
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.double_buf,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    extra_smem = _extra_smem_bytes(static_lds, cfg.lds_cap_kb)
    ckey = (
        "strix_pf_w4a8",
        qx.device,
        cfg.engine,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        bool(cfg.double_buf),
        cfg.k_stage,
        cfg.group_n,
        sp,
        cfg.w_hint,
        bool(_strip_barrier),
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
            int(extra_smem),
            _stream(qx),
        ),
    )
    return y


def strix_prefill_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixPrefillSwiGluConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    cfg = config if config is not None else pick_strix_prefill_swiglu(m, n, k)
    assert cfg is not None, (
        f"No STRIX_PREFILL_W4A8_V1 SwiGLU config for M={m}, N={n}, K={k}"
    )
    wkey = ("swiglu", n, k, cfg.engine)
    if wkey not in _witnessed:
        _witnessed.add(wkey)
        logger.info(
            "Strix FlyDSL prefill SwiGLU v1 is active "
        "(%s %dx%d -> %s bm=%d bn_out=%d ks=%d db=%d c=%dK).",
            _shape_tag(n, k) or "custom",
            n,
            k,
            cfg.engine,
            cfg.bm,
            cfg.bn_out,
            cfg.k_stage,
            int(cfg.double_buf),
            cfg.lds_cap_kb,
        )
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    grid_total = blocks_m * blocks_n

    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    tile_peaks = qx.new_empty((m, blocks_n), dtype=torch.float32)

    if cfg.engine in ("iu8_ks_sw_split", "iu4_ks_sw_split"):
        launch, static_lds = _get_prefill_swiglu_ks_launcher(
            cfg.engine,
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            cfg.w_hint,
            bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    elif cfg.engine == "iu8_wlds_sw":
        launch, static_lds = _get_prefill_swiglu_wlds_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            cfg.w_hint,
            bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    else:
        launch, static_lds = _get_prefill_swiglu_launcher(
            cfg.engine,
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.double_buf,
            cfg.group_n,
            cfg.w_hint,
            bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    extra_smem = _extra_smem_bytes(static_lds, cfg.lds_cap_kb)
    ckey = (
        "strix_pf_swiglu",
        qx.device,
        cfg.engine,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        bool(cfg.double_buf),
        cfg.k_stage,
        cfg.group_n,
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
            int(m),
            int(half_n),
            int(blocks_m),
            int(blocks_n),
            int(grid_total),
            int(extra_smem),
            _stream(qx),
        ),
    )
    row_peaks = strix_pf_reduce_row_peaks(tile_peaks)
    return strix_pf_peak_act_quant(h_out, row_peaks)


def warm_up_strix_prefill_w4a8(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile reachable `gfx1151` M>=512 W4A8 prefill kernels (0 late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    seen: set[tuple[StrixPrefillW4A8Config, int]] = set()
    to_warm: list[tuple[StrixPrefillW4A8Config, int]] = []
    for m_probe in (512, 1024, 1377, 2048):
        cfg = pick_strix_prefill_w4a8(m_probe, n, k)
        if cfg is None:
            continue
        sp = _strix_prefill_seg_parts(n, m_probe)
        if (cfg, sp) not in seen:
            seen.add((cfg, sp))
            to_warm.append((cfg, sp))
    if not to_warm:
        return
    m = 512
    qx = torch.zeros((m, k), dtype=torch.int8, device=qw.device)
    xs = torch.ones((m,), dtype=torch.float32, device=qw.device)
    sx = torch.zeros((m, groups), dtype=torch.int32, device=qw.device)
    for cfg, sp in to_warm:
        strix_prefill_w4a8(qx, xs, sx, qw, ws, off, config=cfg, seg_parts=sp)


def warm_up_strix_prefill_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    warm_single_round: bool = True,
) -> None:
    """Precompile gfx1151 fused SwiGLU prefill kernels for M >= 512."""
    n, groups = ws.shape
    k = groups * GROUP
    seen: set[StrixPrefillSwiGluConfig] = set()
    to_warm: list[StrixPrefillSwiGluConfig] = []
    for m_probe in (512, 1024, 1377, 2048):
        cfg = pick_strix_prefill_swiglu(m_probe, n, k)
        if cfg is not None and cfg not in seen:
            seen.add(cfg)
            to_warm.append(cfg)
    if not to_warm:
        return
    m = 512
    qx = torch.zeros((m, k), dtype=torch.int8, device=qw.device)
    xs = torch.ones((m,), dtype=torch.float32, device=qw.device)
    sx = torch.zeros((m, groups), dtype=torch.int32, device=qw.device)
    for cfg in to_warm:
        for sr in (False, True) if warm_single_round else (False,):
            strix_prefill_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=sr, config=cfg
            )
    # Also precompile the `gpw=13` specialization if ever called with small `m <= 256`.
    half_n = n // 2
    half_groups = half_n // GROUP
    if _peak_quant_gpw(512, half_groups) != _peak_quant_gpw(64, half_groups):
        h_sm = torch.zeros((64, half_n), dtype=torch.bfloat16, device=qw.device)
        rp_sm = torch.ones((64, 1), dtype=torch.float32, device=qw.device)
        strix_pf_peak_act_quant(h_sm, rp_sm)
