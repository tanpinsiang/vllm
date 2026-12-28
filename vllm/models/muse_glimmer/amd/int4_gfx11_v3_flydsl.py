# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-BW & High-TOPS v3 Native FlyDSL 0.5.5 W4A8 + SwiGLU Kernels for GFX11.

Targets both Strix Halo (`gfx1151`, 40 CUs, 256 GB/s LPDDR5X, 32 MB MALL,
~59 TOPS IU4) and RX 7900 XTX (`gfx1100`, 96 CUs, 960 GB/s GDDR6, 96 MB MALL,
~245 TOPS IU4) with ZERO weight repacking (exact `int4_rdna3.pack()` layout),
ZERO HIP C++, ZERO Triton, ZERO inline asm, `sMax <= 128`, ZERO `s_load_b256`,
ZERO spills, ZERO K-loop `vmcnt(0)` stalls, cached `CompiledFunction` dispatch
(`retraces == 0`), and strict bit-exactness (`diff_bytes == 0`) against
baseline `int4_rdna3.w4a8()` + `silu_and_mul_int8_quant`:

1. Family A (`V3-GFX11-STREAM-NPANEL`, `1 <= M <= 16` W4A8):
   - ROCm/plasm PR #144 anti-bandwidth-collapse persistent CU-aligned N-panel
     loop (`80` WGs = 2 WGs/CU on 40-CU `gfx1151`; `192` WGs = 2 WGs/CU on
     96-CU `gfx1100`), `BN = 64` (`4` Wave32s), double-buffered XOR-swizzled
     `qx` LDS (`8 KiB`), `w_hint = 2` (SLC non-allocating on `gfx1151`) so `X`
     stays 100% L1/MALL-hot across consecutive N-panels, `<= 96` VGPRs
     (`16 w/SIMD`), `0` `b256`, `0` K-loop `vmcnt(0)`.

2. Family B (`V3-GFX11-SWIGLU-NPANEL`, `1 <= M <= 16` Fused `gate_up` SwiGLU):
   - Persistent CU-aligned N-panel loop (`BN_OUT = 64` = 64 gate + 64 up cols
     sharing ONE `8 KiB` double-buffered `qx` LDS -> 8x activation reuse),
     ping-pong 2 KiB contiguous `W` bursts, `<= 104` VGPRs, exact BF16 SwiGLU
     (`single_round=False/True`), compact `[M, grid_x]` peaks -> 0-LDS
     `_v3_reduce_row_peaks` + exact IEEE-754 `_v3_peak_act_quant`
     (`parallel=False/True`).

3. Family C (`V3-GFX11-AB-IU4`, `M >= 32` (`32..2048`) W4A8):
   - Lean `gfx11_v3_planes` + 2D wave-tiled double-buffered A+B LDS
     `v_wmma_i32_16x16x16_iu4` (`0` weight unpack, `0` `permlanex16`, 0-bank-
     conflict `ds_store_b128`/`ds_load_b128`, 2-buffer ping-pong `0` K-loop
     `vmcnt(0)`), **ROCm/plasm PR #144 N-panel MALL swizzle (`GROUP_N`)**,
     runtime dynamic `lds_cap_kb` (`smem=extra_smem`, zero recompile),
     `<= 124` VGPRs (`12-16 w/SIMD`), `0` spills, `0` `b256`.

4. Family D (`V3-GFX11-SWIGLU-AB-IU4`, `M >= 32` (`32..2048`) Fused SwiGLU):
   - Directly targets `stx-21`'s `95.77 ms` (`39.5%`) `gate_up` SwiGLU bottleneck
     at `M=64..128` and prefill `M=256..2048`: 2D wave-tiled double-buffered
     A+B LDS `v_wmma_i32_16x16x16_iu4` sharing `qp` LDS across all N-waves AND
     both `gate` and `up` (4x-8x activation reuse + 2x-4x weight reuse),
     N-panel MALL swizzle (`GROUP_N`), `<= 124` VGPRs (`12-16 w/SIMD`),
     coalesced 16B `h_out` store + 1-shuffle row-peak reduction -> exact
     IEEE-754 `_v3_peak_act_quant` (`diff_bytes == 0`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

import vllm.envs as envs
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr

GROUP = 256
_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000
_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

_builders: dict[tuple, tuple[Callable, int]] = {}
_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter: list[int] = [0]


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


def reset_cache() -> None:
    _compiled.clear()
    _builders.clear()
    _compile_counter[0] = 0


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 Low-Level Helpers (ZERO `s_load_b256`, ZERO asm!)
# ---------------------------------------------------------------------------


def _ty(name: str):
    return {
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


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, offset):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(offset, int):
        return llvm.getelementptr(ptr.type, ptr, [], [offset], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(offset))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _gep64(ptr, byte_off_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off_i64, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off_i64], _ty("i8"), flags)
    return llvm.getelementptr(
        ptr.type, ptr, [_raw(byte_off_i64)], [-(2**31)], _ty("i8"), flags
    )


def _load(ptr, ty, align: int):
    return llvm.load(ty, ptr, alignment=align)


def _at(vec, idx: int):
    return llvm.extractelement(vec, _raw(fx.Int32(idx)))


def _f32(val):
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min_u32(a, b):
    return fx.Uint32(arith.minui(_raw(fx.Uint32(a)), _raw(fx.Uint32(b))))


def _uniform(v):
    return fx.Uint32(
        llvm.call_intrinsic(
            _ty("i32"), "llvm.amdgcn.readfirstlane.i32", [_raw(fx.Uint32(v))], [], []
        )
    )


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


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


def _buf_load_f16(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _ty("f16"),
        "llvm.amdgcn.raw.ptr.buffer.load.f16",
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


def _sbuf_load_v4(rsrc, byte_off):
    """Coalesced broadcast 128-bit `buffer_load_b128` (GUARANTEED 0 `s_load_b256`)."""
    u = _uniform(byte_off)
    return _buf_load_v4(rsrc, fx.Uint32(0), u, 0)


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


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
    """GFX11 A/B-swapped 16x16x16 IU8 WMMA: unsigned A=W cols, signed B=X rows."""
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _wmma_iu4(a, b, acc, signed_a: bool):
    """GFX11 native 16x16x16 IU4 WMMA (0 weight unpack, 0 permlanex16!)."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), a, b, acc, sign_a=signed_a, sign_b=False, clamp=False
    )


def _pair_v2(v4, idx: int):
    return llvm.shufflevector(_vec(2, "i32"), v4, v4, [2 * idx, 2 * idx + 1])


def _zeros_v8_i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _unpack_2words(w0, w1):
    mask = fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> 4) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> 4) & mask), _raw(fx.Int32(3)))
    return out


def _select_f16_from_v4pair(lo_v4, hi_v4, idx: int, odd):
    v = lo_v4 if idx < 4 else hi_v4
    slot = idx if idx < 4 else (idx - 4)
    pair = llvm.bitcast(_vec(2, "f16"), _at(v, slot))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _save_v4_list(rmem, offset: int, vecs):
    for i, vec in enumerate(vecs):
        for j in range_constexpr(4):
            rmem[offset + i * 4 + j] = fx.Int32(_at(vec, j))


def _load_v4_list(rmem, offset: int, count: int):
    vecs = []
    for i in range_constexpr(count):
        vec = llvm.mlir_undef(_vec(4, "i32"))
        for j in range_constexpr(4):
            vec = llvm.insertelement(
                vec, _raw(fx.Int32(rmem[offset + i * 4 + j])), _raw(fx.Int32(j))
            )
        vecs.append(vec)
    return vecs


def _seg_parts_for_n(n: int) -> int:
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


def _extra_smem_bytes(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    target = int(lds_cap_kb) * 1024
    return max(0, target - static_lds_bytes)


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device))


def _run_v3(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
) -> None:
    """Compile once and dispatch via cached `CompiledFunction` (`retraces == 0`)."""
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for w in wrapped:
            w.mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return

    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for w in wrapped:
        w.mark_shape_dynamic(0)
    _compile_counter[0] += 1
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


def _arch_name(device: torch.device) -> str:
    try:
        props = torch.cuda.get_device_properties(device)
        arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
        if arch:
            return arch
    except Exception:
        pass
    return "gfx1151"


def _is_strix_device(device: torch.device) -> bool:
    return _arch_name(device) == "gfx1151"


# ---------------------------------------------------------------------------
# Kernel 0: Lean Coalesced Nibble-Plane Splitter (`gfx11_v3_planes`)
# ---------------------------------------------------------------------------


def _get_planes_launcher(k: int) -> Callable:
    key = ("v3_planes", k)
    if key in _builders:
        return _builders[key][0]

    if k % GROUP != 0:
        raise ValueError(
            f"Glimmer gfx11 v3 planes requires k % {GROUP} == 0, got k={k}"
        )
    groups = k // GROUP
    k_steps = k // 512
    g_steps = (groups + 15) // 16
    kname = f"gfx11_v3_planes_k{k}"

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qp: fx.Tensor,
        sf: fx.Tensor,
        m: fx.Int32,
    ):
        u32 = fx.Uint32
        m_u = u32(_raw(m))
        last_r = m_u - u32(1)
        band = u32(fx.block_idx.x)
        tid = u32(fx.thread_idx.x)
        line = tid & u32(15)
        grp_w = tid >> u32(4)  # 0..15

        row = _min_u32(band * u32(16) + line, last_r)
        qx_rsrc = _buf_rsrc(qx)
        qp_rsrc = _buf_rsrc(qp)
        sx_rsrc = _buf_rsrc(sx)
        xs_base = _base(xs)
        sf_base = _base(sf)

        src_voff = row * u32(k) + grp_w * u32(32)
        dst_voff = band * u32(16 * k) + grp_w * u32(512) + line * u32(16)
        mask = u32(0x0F0F0F0F)
        flip = u32(0xF0F0F0F0)

        def _split_and_store(s_off, d_off):
            d_lo = _buf_load_v4(qx_rsrc, src_voff, s_off, 0)
            d_hi = _buf_load_v4(qx_rsrc, src_voff + u32(16), s_off, 0)
            high = llvm.mlir_undef(_vec(4, "i32"))
            low = llvm.mlir_undef(_vec(4, "i32"))
            for half_i in range_constexpr(2):
                data = d_lo if half_i == 0 else d_hi
                for pair in range_constexpr(2):
                    a0 = u32(_at(data, 2 * pair))
                    a1 = u32(_at(data, 2 * pair + 1))
                    sl = _raw(fx.Int32(2 * half_i + pair))
                    w_hi = ((a0 >> u32(4)) & mask) | (a1 & flip)
                    w_lo = (a0 & mask) | ((a1 << u32(4)) & flip)
                    high = llvm.insertelement(high, _raw(w_hi), sl)
                    low = llvm.insertelement(low, _raw(w_lo), sl)
            _buf_store_v4(high, qp_rsrc, dst_voff, d_off)
            _buf_store_v4(low, qp_rsrc, dst_voff + u32(256), d_off)

        for step in range(k_steps):
            st_u = u32(_raw(step))
            _split_and_store(st_u * u32(512), st_u * u32(8192))
        if const_expr(k % 512 != 0):
            # k is a multiple of GROUP (256); odd group counts (e.g., TP2
            # down_proj k=9984 = 39 * 256) leave 256 trailing columns handled
            # by threads 0..127 (grp_w in 0..7).
            tail_s = u32(k_steps * 512)
            tail_d = u32(k_steps * 8192)
            if tid < u32(128):
                _split_and_store(tail_s, tail_d)

        # GFX11 WMMA result slot mapping: row r -> place = (r % 2) * 8 + r // 2.
        place = (line & u32(1)) * u32(8) + (line >> u32(1))
        sf_tile = _gep(sf_base, band * u32((groups + 1) * 64) + place * u32(4))
        sx_row_off = row * u32(groups * 4)
        for step in range_constexpr(g_steps):
            g_idx = u32(step * 16) + grp_w
            if g_idx < u32(groups):
                sv = _buf_load_i32(sx_rsrc, sx_row_off, g_idx * u32(4), 0)
                llvm.store(
                    llvm.sitofp(_ty("f32"), sv),
                    _gep(sf_tile, g_idx * u32(64)),
                    alignment=4,
                )
        if tid < u32(16):
            xv = _load(_gep(xs_base, row * u32(4)), _ty("f32"), 4)
            llvm.store(xv, _gep(sf_tile, u32(groups * 64)), alignment=4)

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qp: fx.Tensor,
        sf: fx.Tensor,
        m: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qp, sf, m).launch(
            grid=(grid_m, 1, 1), block=(256, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def gfx11_v3_planes(
    qx: torch.Tensor, xs: torch.Tensor, sx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split INT8 activations `[M, K]` into GFX11 IU4 nibble planes `(qp, sf)`."""
    m, k = qx.shape
    tiles = (m + 15) // 16
    qp = torch.empty((tiles, 16 * k), dtype=torch.int8, device=qx.device)
    sf = torch.empty(
        (tiles, (k // GROUP + 1) * 16), dtype=torch.float32, device=qx.device
    )
    if m == 0:
        return qp, sf
    launch = _get_planes_launcher(k)
    key = ("v3_planes", _arch_name(qx.device), k)
    _run_v3(
        key,
        launch,
        (
            qx.reshape(-1).view(torch.int32),
            xs.reshape(-1),
            sx.reshape(-1),
            qp.reshape(-1).view(torch.int32),
            sf.reshape(-1),
        ),
        (int(m), int(tiles), _stream(qx)),
    )
    return qp, sf


# ---------------------------------------------------------------------------
# Family A: `V3-GFX11-STREAM-NPANEL` (`1 <= M <= 16` W4A8, Persistent N-Panel)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gfx11V3StreamConfig:
    """Schedule for persistent CU-aligned N-panel W4A8 (`1 <= M <= 16`)."""

    waves_n: int = 4  # BN = 16 * waves_n (default 64 -> 4 waves = 128 threads)
    persistent_wgs: int = 80  # 80 on 40-CU gfx1151 (2/CU), 192 on 96-CU gfx1100
    w_hint: int = 2  # 2 = SLC non-allocating on gfx1151, 0 on gfx1100
    lds_cap_kb: int = 0

    @property
    def bn(self) -> int:
        return 16 * self.waves_n


def _get_gfx11_v3_npanel_w4a8_launcher(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """ROCm/plasm PR #144 anti-bandwidth-collapse persistent N-panel W4A8 (`M<=16`).

    - Persistent grid (`min(n_panels, persistent_wgs)`) walks contiguous N-panels
      so `X` (`<= 106 KB`) remains 100% L1/MALL-hot across panels while weights
      stream non-allocating (`w_hint=2` on Strix Halo).
    - Double-buffered XOR-swizzled `qx` LDS (`8 KiB`), 2-buffer ping-pong
      weight prefetch (`0` K-loop `vmcnt(0)`), TWO `s_buffer_load_b128` for
      scales/offsets (`0` `s_load_b256`), `<= 96` VGPRs (`16 w/SIMD`).
    """
    key = ("v3_npanel_w4a8", k, waves_n, seg_parts, w_hint, _mutant)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    THREADS = 32 * waves_n
    X_CHUNKS = 256  # 16 rows * 16 uint4s (256 B/row) = 4096 B per group
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS
    X_BUF_BYTES = 4096
    LDS_BYTES = max(2 * X_BUF_BYTES, waves_n * 512)
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v3_npanel_w4a8_k{k}_bn{16 * waves_n}_s{seg_parts}_h{w_hint}{mut_tag}"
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
        n_panels: fx.Int32,
        num_wgs: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        y_rsrc = _buf_rsrc(y)
        xs_base = _base(xs)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        np_u = u32(_raw(n_panels))
        nw_u = u32(_raw(num_wgs))
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave_n = _uniform(tid >> u32(5))

        # Contiguous N-panel slice owned by this persistent WG:
        # `p_start = wg * base + min(wg, rem)`, `p_cnt = base + (wg < rem)`
        wg_id = u32(fx.block_idx.x)
        base_p = np_u // nw_u
        rem_p = np_u % nw_u
        extra_before = _min_u32(wg_id, rem_p)
        p_start = wg_id * base_p + extra_before
        p_cnt = base_p + (wg_id < rem_p).select(u32(1), u32(0))

        # Cooperative XOR-swizzled X loader coordinates (invariant across panels!).
        x_voffs = []
        x_lds_offs = []
        for it in range_constexpr(X_ITERS):
            cid = tid + u32(it * THREADS)
            xr = cid >> u32(4)
            xc = cid & u32(15)
            src_r = _min_u32(xr, last_row)
            x_voffs.append(src_r * u32(k) + xc * u32(16))
            swiz_c = xc ^ (xr & u32(15))
            x_lds_offs.append((xr * u32(16) + swiz_c) * u32(16))

        sx_voff = _min_u32(sub, last_row) * u32(groups * 4)
        xs_v = fx.Float32(
            _load(_gep(xs_base, _min_u32(sub, last_row) * u32(4)), _ty("f32"), 4)
        )
        w_voff = half * u32(512) + sub * u32(16)

        def fetch_x(g_u):
            soff = g_u * u32(GROUP)
            return [
                _buf_load_v4(qx_rsrc, x_voffs[it], soff, 0)
                for it in range_constexpr(X_ITERS)
            ]

        def commit_x(buf_b: int, vecs):
            for it in range_constexpr(X_ITERS):
                llvm.store(
                    vecs[it], _gep(lds_ptr, u32(buf_b) + x_lds_offs[it]), alignment=16
                )

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8 if len(ends) > 1 else 1, fx.Float32)
        w_q = fx.make_rmem_tensor(16, fx.Int32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)

        def fetch_w(w_soff_base, g_u):
            soff = w_soff_base + g_u * u32(4096)
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(p * 1024), soff, w_hint)
                for p in range_constexpr(4)
            ]

        def fetch_f(f_byte_base, g_u):
            ob = f_byte_base + g_u * u32(64)
            ws_lo = _sbuf_load_v4(ws_rsrc, ob)
            ws_hi = _sbuf_load_v4(ws_rsrc, ob + u32(16))
            of_lo = _sbuf_load_v4(off_rsrc, ob)
            of_hi = _sbuf_load_v4(off_rsrc, ob + u32(16))
            return ws_lo, ws_hi, of_lo, of_hi

        def run_group_step(w_soff_base, f_byte_base, g_u, lds_slot: int, part, total):
            g_nxt1 = _min_u32(g_u + u32(1), g_last)
            g_nxt2 = _min_u32(g_u + u32(2), g_last)
            w_cur = _load_v4_list(w_q, 0, 4)
            x_pend = _load_v4_list(x_q, 0, X_ITERS)
            ws_lo, ws_hi, of_lo, of_hi = fetch_f(f_byte_base, g_u)
            sx_cur = _buf_load_i32(sx_rsrc, sx_voff, g_u * u32(4), 0)
            fx.rocdl.sched_barrier(0)
            # Issue next-group W + X(g+2) at FIFO tail BEFORE WMMAs!
            w_new = fetch_w(w_soff_base, g_nxt1)
            fx.rocdl.sched_barrier(0)

            dots = _zeros_v8_i32()
            base_lds = u32(lds_slot * X_BUF_BYTES) + sub * u32(256)
            for p in range_constexpr(4):
                wp = w_cur[p]
                m0, m1 = _at(wp, 0), _at(wp, 1)
                m2, m3 = _at(wp, 2), _at(wp, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)

                c0 = u32(4 * p + 0) ^ (sub & u32(15))
                c1 = u32(4 * p + 1) ^ (sub & u32(15))
                c2 = u32(4 * p + 2) ^ (sub & u32(15))
                c3 = u32(4 * p + 3) ^ (sub & u32(15))
                x_k0 = _load(_gep(lds_ptr, base_lds + c0 * u32(16)), _vec(4, "i32"), 16)
                x_k1 = _load(_gep(lds_ptr, base_lds + c1 * u32(16)), _vec(4, "i32"), 16)
                w_k0 = _unpack_2words(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                w_k1 = _unpack_2words(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                dots = _wmma_iu8_wx(w_k0, x_k0, dots)
                dots = _wmma_iu8_wx(w_k1, x_k1, dots)

                x_k2 = _load(_gep(lds_ptr, base_lds + c2 * u32(16)), _vec(4, "i32"), 16)
                x_k3 = _load(_gep(lds_ptr, base_lds + c3 * u32(16)), _vec(4, "i32"), 16)
                w_k2 = _unpack_2words(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                w_k3 = _unpack_2words(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                dots = _wmma_iu8_wx(w_k2, x_k2, dots)
                dots = _wmma_iu8_wx(w_k3, x_k3, dots)
                if const_expr(p == 1):
                    fx.rocdl.sched_barrier(0)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for v in range_constexpr(8):
                w_sc = _select_f16_from_v4pair(ws_lo, ws_hi, v, odd)
                z_of = _select_f16_from_v4pair(of_lo, of_hi, v, odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                part[v] = _fma(w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part[v]))

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for cell in range_constexpr(8):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0.0)
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for cell in range_constexpr(8):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0.0)

            fx.rocdl.sched_barrier(0)
            commit_x((lds_slot ^ 1) * X_BUF_BYTES, x_pend)
            x_new = fetch_x(g_nxt2)
            _save_v4_list(x_q, 0, x_new)
            _save_v4_list(w_q, 0, w_new)
            if const_expr(not no_bar_mut):
                _lds_barrier()

        # Persistent loop over contiguous N-panels (zero wave-tail, X hot in L1/MALL!).
        for p_i in range(fx.Int32(_raw(p_cnt))):
            panel = p_start + u32(_raw(p_i))
            raw_t16 = panel * u32(waves_n) + wave_n
            tile_ok = raw_t16 < max_tiles16
            tile16 = _min_u32(raw_t16, max_tiles16 - u32(1))
            strip32 = tile16 >> u32(1)
            sub16 = tile16 & u32(1)

            w_soff_base = strip32 * u32(16 * k) + sub16 * u32(256)
            f_byte_base = strip32 * u32(groups * 64) + sub16 * u32(32)

            part.fill(0.0)
            total.fill(0.0)

            # Prologue: g=0 into LDS[0] + w_q, g=1 into x_q.
            x0 = fetch_x(u32(0))
            w0 = fetch_w(w_soff_base, u32(0))
            g1 = _min_u32(u32(1), g_last)
            x1 = fetch_x(g1)
            fx.rocdl.sched_barrier(0)
            commit_x(0, x0)
            _save_v4_list(w_q, 0, w0)
            _save_v4_list(x_q, 0, x1)
            if const_expr(not no_bar_mut):
                _lds_barrier()

            pairs = g_eff // 2
            for p_step in range(pairs):
                g0 = u32(_raw(p_step)) * u32(2)
                run_group_step(w_soff_base, f_byte_base, g0, 0, part, total)
                run_group_step(w_soff_base, f_byte_base, g0 + u32(1), 1, part, total)
            if const_expr((g_eff & 1) != 0):
                run_group_step(w_soff_base, f_byte_base, u32(g_eff - 1), 0, part, total)

            # Coalesced 16-byte BF16 epilogue reusing LDS!
            res = total if len(ends) > 1 else part
            wave_lds = wave_n * u32(512)
            row_lds = wave_lds + sub * u32(32)
            for v in range_constexpr(8):
                val = fx.Float32(res[v]) * xs_v
                bf = llvm.fptrunc(_ty("bf16"), _raw(val))
                col_t = u32(2 * v) + half
                llvm.store(bf, _gep(lds_ptr, row_lds + col_t * u32(2)), alignment=2)
            if const_expr(not no_bar_mut):
                _lds_barrier()

            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            v4_bf = _load(
                _gep(lds_ptr, wave_lds + ep_row * u32(32) + ep_hc * u32(16)),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf,
                    y_rsrc,
                    ep_row * (n_u * u32(2))
                    + (tile16 * u32(16) + ep_hc * u32(8)) * u32(2),
                    fx.Int32(0),
                )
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
        n_panels: fx.Int32,
        num_wgs: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n, n_panels, num_wgs).launch(
            grid=(num_wgs, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Family B: `V3-GFX11-SWIGLU-NPANEL` (`1 <= M <= 16` Fused SwiGLU + Peaks)
# ---------------------------------------------------------------------------


def _get_gfx11_v3_npanel_swiglu_launcher(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Persistent CU-aligned N-panel Fused `gate+up` SwiGLU (`1 <= M <= 16`).

    Each persistent WG loops over contiguous output N-panels (`BN_OUT = 16*waves_n`)
    updating a single per-WG running row-peak across ALL panels it owns, emitting
    only `[M, num_wgs]` tile peaks (`<= 80` on Strix Halo, `<= 192` on XTX)!
    """
    key = ("v3_npanel_swiglu", k, waves_n, seg_parts, w_hint, single_round, _mutant)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    THREADS = 32 * waves_n
    X_CHUNKS = 256
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS
    X_BUF_BYTES = 4096
    EP_PEAK_OFF = waves_n * 512
    EP_BYTES = EP_PEAK_OFF + waves_n * 16 * 4
    LDS_BYTES = max(2 * X_BUF_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v3_npanel_swiglu_k{k}_bn{16 * waves_n}"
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
        n_panels: fx.Int32,
        num_wgs: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        h_rsrc = _buf_rsrc(h_out)
        xs_base = _base(xs)
        pk_base = _base(tile_peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        half_n = n_u >> u32(1)
        np_u = u32(_raw(n_panels))
        nw_u = u32(_raw(num_wgs))
        last_row = m_u - u32(1)
        max_out_t16 = half_n >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave_n = _uniform(tid >> u32(5))

        wg_id = u32(fx.block_idx.x)
        base_p = np_u // nw_u
        rem_p = np_u % nw_u
        extra_before = _min_u32(wg_id, rem_p)
        p_start = wg_id * base_p + extra_before
        p_cnt = base_p + (wg_id < rem_p).select(u32(1), u32(0))

        x_voffs = []
        x_lds_offs = []
        for it in range_constexpr(X_ITERS):
            cid = tid + u32(it * THREADS)
            xr = cid >> u32(4)
            xc = cid & u32(15)
            src_r = _min_u32(xr, last_row)
            x_voffs.append(src_r * u32(k) + xc * u32(16))
            swiz_c = xc ^ (xr & u32(15))
            x_lds_offs.append((xr * u32(16) + swiz_c) * u32(16))

        sx_voff = _min_u32(sub, last_row) * u32(groups * 4)
        xs_v = fx.Float32(
            _load(_gep(xs_base, _min_u32(sub, last_row) * u32(4)), _ty("f32"), 4)
        )
        w_voff = half * u32(512) + sub * u32(16)

        def fetch_x(g_u):
            soff = g_u * u32(GROUP)
            return [
                _buf_load_v4(qx_rsrc, x_voffs[it], soff, 0)
                for it in range_constexpr(X_ITERS)
            ]

        def commit_x(buf_b: int, vecs):
            for it in range_constexpr(X_ITERS):
                llvm.store(
                    vecs[it], _gep(lds_ptr, u32(buf_b) + x_lds_offs[it]), alignment=16
                )

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        wg_row_peak = fx.make_rmem_tensor(1, fx.Float32)
        wg_row_peak[0] = fx.Float32(0.0)
        g_part = fx.make_rmem_tensor(8, fx.Float32)
        u_part = fx.make_rmem_tensor(8, fx.Float32)
        tot_sz_b = 8 if len(ends) > 1 else 1
        g_total = fx.make_rmem_tensor(tot_sz_b, fx.Float32)
        u_total = fx.make_rmem_tensor(tot_sz_b, fx.Float32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)
        gw_q = fx.make_rmem_tensor(16, fx.Int32)

        def fetch_w_half(base_s, g_u):
            soff = base_s + g_u * u32(4096)
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(p * 1024), soff, w_hint)
                for p in range_constexpr(4)
            ]

        def fetch_f_half(base_f, g_u):
            ob = base_f + g_u * u32(64)
            return (
                _sbuf_load_v4(ws_rsrc, ob),
                _sbuf_load_v4(ws_rsrc, ob + u32(16)),
                _sbuf_load_v4(off_rsrc, ob),
                _sbuf_load_v4(off_rsrc, ob + u32(16)),
            )

        def run_half_wmma(lds_slot: int, w_vecs):
            dots = _zeros_v8_i32()
            base_lds = u32(lds_slot * X_BUF_BYTES) + sub * u32(256)
            for p in range_constexpr(4):
                wp = w_vecs[p]
                m0, m1 = _at(wp, 0), _at(wp, 1)
                m2, m3 = _at(wp, 2), _at(wp, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)

                c0 = u32(4 * p + 0) ^ (sub & u32(15))
                c1 = u32(4 * p + 1) ^ (sub & u32(15))
                c2 = u32(4 * p + 2) ^ (sub & u32(15))
                c3 = u32(4 * p + 3) ^ (sub & u32(15))
                x_k0 = _load(_gep(lds_ptr, base_lds + c0 * u32(16)), _vec(4, "i32"), 16)
                x_k1 = _load(_gep(lds_ptr, base_lds + c1 * u32(16)), _vec(4, "i32"), 16)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    ),
                    x_k0,
                    dots,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                    ),
                    x_k1,
                    dots,
                )
                x_k2 = _load(_gep(lds_ptr, base_lds + c2 * u32(16)), _vec(4, "i32"), 16)
                x_k3 = _load(_gep(lds_ptr, base_lds + c3 * u32(16)), _vec(4, "i32"), 16)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    ),
                    x_k2,
                    dots,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                    ),
                    x_k3,
                    dots,
                )
            return dots

        def run_swiglu_group(
            gw_base,
            uw_base,
            gf_base,
            uf_base,
            g_u,
            lds_slot: int,
            g_part,
            u_part,
            g_total,
            u_total,
            gw_q,
        ):
            g_nxt1 = _min_u32(g_u + u32(1), g_last)
            g_nxt2 = _min_u32(g_u + u32(2), g_last)
            gw_cur = _load_v4_list(gw_q, 0, 4)
            x_pend = _load_v4_list(x_q, 0, X_ITERS)
            gws_lo, gws_hi, gof_lo, gof_hi = fetch_f_half(gf_base, g_u)
            sx_cur = _buf_load_i32(sx_rsrc, sx_voff, g_u * u32(4), 0)
            fx.rocdl.sched_barrier(0)
            # Issue up(g) weights at FIFO tail while gate(g) WMMAs run!
            uw_cur = fetch_w_half(uw_base, g_u)
            fx.rocdl.sched_barrier(0)

            g_dots = run_half_wmma(lds_slot, gw_cur)
            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for v in range_constexpr(8):
                gw_s = _select_f16_from_v4pair(gws_lo, gws_hi, v, odd)
                gz_o = _select_f16_from_v4pair(gof_lo, gof_hi, v, odd)
                gd = fx.Float32(llvm.sitofp(_ty("f32"), _at(g_dots, v)))
                g_part[v] = _fma(gw_s, _fma(gz_o, sx_f, gd), fx.Float32(g_part[v]))
            fx.rocdl.sched_barrier(0)
            # Issue gate(g+1) at FIFO tail while up(g) WMMAs run!
            gw_nxt = fetch_w_half(gw_base, g_nxt1)
            uws_lo, uws_hi, uof_lo, uof_hi = fetch_f_half(uf_base, g_u)
            fx.rocdl.sched_barrier(0)

            u_dots = run_half_wmma(lds_slot, uw_cur)
            for v in range_constexpr(8):
                uw_s = _select_f16_from_v4pair(uws_lo, uws_hi, v, odd)
                uz_o = _select_f16_from_v4pair(uof_lo, uof_hi, v, odd)
                ud = fx.Float32(llvm.sitofp(_ty("f32"), _at(u_dots, v)))
                u_part[v] = _fma(uw_s, _fma(uz_o, sx_f, ud), fx.Float32(u_part[v]))

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for cell in range_constexpr(8):
                        g_total[cell] = fx.Float32(g_part[cell])
                        u_total[cell] = fx.Float32(u_part[cell])
                        g_part[cell] = fx.Float32(0.0)
                        u_part[cell] = fx.Float32(0.0)
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for cell in range_constexpr(8):
                            g_total[cell] = fx.Float32(g_total[cell]) + fx.Float32(
                                g_part[cell]
                            )
                            u_total[cell] = fx.Float32(u_total[cell]) + fx.Float32(
                                u_part[cell]
                            )
                            g_part[cell] = fx.Float32(0.0)
                            u_part[cell] = fx.Float32(0.0)

            fx.rocdl.sched_barrier(0)
            commit_x((lds_slot ^ 1) * X_BUF_BYTES, x_pend)
            x_new = fetch_x(g_nxt2)
            _save_v4_list(gw_q, 0, gw_nxt)
            _save_v4_list(x_q, 0, x_new)
            if const_expr(not no_bar_mut):
                _lds_barrier()

        for p_i in range(fx.Int32(_raw(p_cnt))):
            panel = p_start + u32(_raw(p_i))
            raw_gt16 = panel * u32(waves_n) + wave_n
            tile_ok = raw_gt16 < max_out_t16
            g_t16 = _min_u32(raw_gt16, max_out_t16 - u32(1))
            u_t16 = g_t16 + max_out_t16

            g_st32, g_sb16 = g_t16 >> u32(1), g_t16 & u32(1)
            u_st32, u_sb16 = u_t16 >> u32(1), u_t16 & u32(1)
            gw_base = g_st32 * u32(16 * k) + g_sb16 * u32(256)
            uw_base = u_st32 * u32(16 * k) + u_sb16 * u32(256)
            gf_base = g_st32 * u32(groups * 64) + g_sb16 * u32(32)
            uf_base = u_st32 * u32(groups * 64) + u_sb16 * u32(32)

            g_part.fill(0.0)
            u_part.fill(0.0)
            g_total.fill(0.0)
            u_total.fill(0.0)

            x0 = fetch_x(u32(0))
            gw0 = fetch_w_half(gw_base, u32(0))
            g1 = _min_u32(u32(1), g_last)
            x1 = fetch_x(g1)
            fx.rocdl.sched_barrier(0)
            commit_x(0, x0)
            _save_v4_list(gw_q, 0, gw0)
            _save_v4_list(x_q, 0, x1)
            if const_expr(not no_bar_mut):
                _lds_barrier()

            pairs = g_eff // 2
            for p_step in range(pairs):
                g0 = u32(_raw(p_step)) * u32(2)
                run_swiglu_group(
                    gw_base,
                    uw_base,
                    gf_base,
                    uf_base,
                    g0,
                    0,
                    g_part,
                    u_part,
                    g_total,
                    u_total,
                    gw_q,
                )
                run_swiglu_group(
                    gw_base,
                    uw_base,
                    gf_base,
                    uf_base,
                    g0 + u32(1),
                    1,
                    g_part,
                    u_part,
                    g_total,
                    u_total,
                    gw_q,
                )
            if const_expr((g_eff & 1) != 0):
                run_swiglu_group(
                    gw_base,
                    uw_base,
                    gf_base,
                    uf_base,
                    u32(g_eff - 1),
                    0,
                    g_part,
                    u_part,
                    g_total,
                    u_total,
                    gw_q,
                )

            g_res = g_total if len(ends) > 1 else g_part
            u_res = u_total if len(ends) > 1 else u_part
            wave_lds = wave_n * u32(512)
            row_lds = wave_lds + sub * u32(32)
            row_pk = fx.Float32(0.0)
            for v in range_constexpr(8):
                g_bf = _f32(
                    llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(g_res[v]) * xs_v))
                )
                u_bf = _f32(
                    llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(u_res[v]) * xs_v))
                )
                exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf)))
                act = g_bf / (fx.Float32(1.0) + exp_v)
                if const_expr(not single_round):
                    act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
                h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf))
                h_f32 = _f32(h_raw)
                col_t = u32(2 * v) + half
                llvm.store(h_raw, _gep(lds_ptr, row_lds + col_t * u32(2)), alignment=2)
                row_pk = fx.Float32(
                    llvm.intr_maxnum(_raw(row_pk), llvm.intr_fabs(_raw(h_f32)))
                )

            peer_pk = fx.gpu.shuffle_xor(row_pk, 16, 32)
            row_pk = fx.Float32(llvm.intr_maxnum(_raw(row_pk), _raw(peer_pk)))
            row_pk = fx.Float32(
                llvm.select(_raw(tile_ok), _raw(row_pk), _raw(fx.Float32(0.0)))
            )
            wg_row_peak[0] = fx.Float32(
                llvm.intr_maxnum(_raw(fx.Float32(wg_row_peak[0])), _raw(row_pk))
            )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            v4_bf = _load(
                _gep(lds_ptr, wave_lds + ep_row * u32(32) + ep_hc * u32(16)),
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
            if const_expr(not no_bar_mut):
                _lds_barrier()

        # Reduce persistent WG's accumulated row-peak across waves -> 1 float/row/WG!
        if half == u32(0):
            llvm.store(
                _raw(fx.Float32(wg_row_peak[0])),
                _gep(lds_ptr, u32(EP_PEAK_OFF) + (wave_n * u32(16) + sub) * u32(4)),
                alignment=4,
            )
        if const_expr(not no_bar_mut):
            _lds_barrier()
        if (wave_n == u32(0)) & (half == u32(0)):
            p_acc = fx.Float32(
                _load(_gep(lds_ptr, u32(EP_PEAK_OFF) + sub * u32(4)), _ty("f32"), 4)
            )
            for wn_j in range_constexpr(1, waves_n):
                p_o = fx.Float32(
                    _load(
                        _gep(
                            lds_ptr, u32(EP_PEAK_OFF) + (u32(wn_j * 16) + sub) * u32(4)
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
        n_panels: fx.Int32,
        num_wgs: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, n_panels, num_wgs
        ).launch(
            grid=(num_wgs, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Family C: `V3-GFX11-AB-IU4` (`M >= 32` 2D Wave-Tiled Double-Buffered A+B LDS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gfx11V3AbIu4Config:
    """Schedule for 2D wave-tiled A+B LDS `v_wmma_i32_16x16x16_iu4` W4A8."""

    bm: int  # 32, 64, or 128
    bn: int  # 64 or 128
    waves_m: int
    waves_n: int
    both_planes: bool = False  # True when TM*TN <= 2 (1x B load!)
    group_n: int = 4  # ROCm/plasm PR #144 N-panel MALL swizzle width
    w_hint: int = 0  # 2 = SLC streaming on wide Strix shapes
    lds_cap_kb: int = 0

    @property
    def waves(self) -> int:
        return self.waves_m * self.waves_n

    @property
    def tm(self) -> int:
        assert self.bm % (16 * self.waves_m) == 0
        return self.bm // (16 * self.waves_m)

    @property
    def tn(self) -> int:
        assert self.bn % (16 * self.waves_n) == 0
        return self.bn // (16 * self.waves_n)


def _get_gfx11_v3_ab_iu4_launcher(
    k: int,
    bm: int,
    bn: int,
    waves_m: int,
    waves_n: int,
    seg_parts: int,
    both_planes: bool,
    group_n: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """2D wave-tiled double-buffered A+B LDS `v_wmma_i32_16x16x16_iu4` W4A8.

    - Consumes `(qp, sf)` from `gfx11_v3_planes` + raw `int4_rdna3.pack()` `(qw, ws,
    off)`.
    - Zero weight unpack, zero `permlanex16`, zero `s_load_b256`, zero K-loop
    `vmcnt(0)`!
    - 0-bank-conflict `ds_store_b128` / broadcast `ds_load_b128` for both `A` and `B`.
    - ROCm/plasm PR #144 N-panel MALL swizzle (`group_n`) keeps each `~1.7-3.4 MB`
      weight panel hot in Strix Halo's 32 MB MALL across ALL M-blocks!
    """
    key = (
        "v3_ab_iu4",
        k,
        bm,
        bn,
        waves_m,
        waves_n,
        seg_parts,
        both_planes,
        group_n,
        w_hint,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    TN = bn // (16 * waves_n)
    CELLS = TM * TN * 8
    N_A_TILES = bm // 16
    N_B_TILES = bn // 16

    # K_STAGE = 64 (= 2 K32 blocks = 4 K16 steps).
    # Each 16-row tile x 2 K32 blocks = 32 uint4 chunks (512 B) per plane.
    A_CHUNKS_1P = N_A_TILES * 32
    A_CHUNKS = (2 * A_CHUNKS_1P) if both_planes else A_CHUNKS_1P
    B_CHUNKS = N_B_TILES * 32
    A_ITERS = (A_CHUNKS + THREADS - 1) // THREADS
    B_ITERS = (B_CHUNKS + THREADS - 1) // THREADS

    A_BUF_BYTES = A_CHUNKS * 16
    B_BUF_BYTES = B_CHUNKS * 16
    STAGE_BYTES = A_BUF_BYTES + B_BUF_BYTES

    # Keep VGPRs <= 124 (12-16 w/SIMD) by parking `total` in LDS when seg_parts > 1 &
    # CELLS >= 32!
    SPILL_TOTAL_LDS = seg_parts > 1 and CELLS >= 32
    TOTAL_LDS_OFF = 2 * STAGE_BYTES
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if SPILL_TOTAL_LDS else 0
    LDS_BYTES = 2 * STAGE_BYTES + TOTAL_LDS_BYTES
    assert LDS_BYTES <= 64 * 1024, f"LDS overflow: {LDS_BYTES}"
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v3_ab_iu4_k{k}_bm{bm}_bn{bn}_w{waves_m}x{waves_n}"
        f"_bp{int(both_planes)}_s{seg_parts}_gn{group_n}_h{w_hint}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        sf: fx.Tensor,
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
        qw_rsrc = _buf_rsrc(qw)
        sf_base = _base(sf)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        y_base = _base(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_tile_m = (m_u + u32(15)) // u32(16) - u32(1)
        max_tiles_n = n_u >> u32(4)

        # ROCm/plasm PR #144 N-panel MALL swizzle:
        # Walk all M-blocks inside each contiguous `group_n`-wide N-panel so
        # weights (~1.7-3.4 MB) stay pinned in the 32 MB MALL across all M!
        blk = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = blk // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = blk - first_n * bm_cnt
        bn_idx = first_n + rem % width_n
        bm_idx = rem // width_n

        row_tile0 = bm_idx * u32(N_A_TILES)
        col_tile0 = bn_idx * u32(N_B_TILES)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        line = lane & u32(15)
        half = lane >> u32(4)
        wave = _uniform(tid >> u32(5))
        wave_m = wave // u32(waves_n)
        wave_n = wave % u32(waves_n)

        # Cooperative A loader coords (`qp` layout: [rt, g, b(0..7), plane(0..1), 16,
        # 16B]).
        a_voffs = []
        a_lds_offs = []
        a_guards = []
        for it in range_constexpr(A_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(A_ITERS * THREADS == A_CHUNKS):
                valid = None
                c = idx
            else:
                valid = idx < u32(A_CHUNKS)
                c = _min_u32(idx, u32(A_CHUNKS - 1))
            if const_expr(both_planes):
                # c in 0..(2*N_A_TILES*32 - 1): [plane(0..1), rt_loc, b_loc(0..1),
                # line(0..15)]
                ln = c & u32(15)
                b_loc = (c >> u32(4)) & u32(1)
                rt_pl = c >> u32(5)
                rt_loc = rt_pl % u32(N_A_TILES)
                pl_i = rt_pl // u32(N_A_TILES)
                rt_g = _min_u32(row_tile0 + rt_loc, last_tile_m)
                a_voffs.append(
                    rt_g * u32(16 * k)
                    + b_loc * u32(512)
                    + pl_i * u32(256)
                    + ln * u32(16)
                )
                a_lds_offs.append(
                    (((pl_i * u32(N_A_TILES) + rt_loc) * u32(2) + b_loc) * u32(16) + ln)
                    * u32(16)
                )
            else:
                ln = c & u32(15)
                b_loc = (c >> u32(4)) & u32(1)
                rt_loc = c >> u32(5)
                rt_g = _min_u32(row_tile0 + rt_loc, last_tile_m)
                a_voffs.append(rt_g * u32(16 * k) + b_loc * u32(512) + ln * u32(16))
                a_lds_offs.append(((rt_loc * u32(2) + b_loc) * u32(16) + ln) * u32(16))
            a_guards.append(valid)

        # Cooperative B loader coords (`qw` layout: [strip32, g, b(0..7), sub16, 16,
        # 16B]).
        b_soffs = []
        b_voffs = []
        b_lds_offs = []
        b_guards = []
        for it in range_constexpr(B_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(B_ITERS * THREADS == B_CHUNKS):
                valid = None
                c = idx
            else:
                valid = idx < u32(B_CHUNKS)
                c = _min_u32(idx, u32(B_CHUNKS - 1))
            ln = c & u32(15)
            b_loc = (c >> u32(4)) & u32(1)
            ct_loc = c >> u32(5)
            ct_g = _min_u32(col_tile0 + ct_loc, max_tiles_n - u32(1))
            st32 = ct_g >> u32(1)
            sb16 = ct_g & u32(1)
            b_soffs.append(st32 * u32(16 * k) + sb16 * u32(256))
            b_voffs.append(b_loc * u32(512) + ln * u32(16))
            b_lds_offs.append(
                u32(A_BUF_BYTES) + ((ct_loc * u32(2) + b_loc) * u32(16) + ln) * u32(16)
            )
            b_guards.append(valid)

        # Per-wave factor & sf addresses (0 `s_load_b256`!).
        f_voffs = []
        tile_oks = []
        out_tiles = []
        for tn_i in range_constexpr(TN):
            raw_ct = col_tile0 + wave_n * u32(TN) + u32(tn_i)
            tile_oks.append(raw_ct < max_tiles_n)
            safe_ct = _min_u32(raw_ct, max_tiles_n - u32(1))
            out_tiles.append(safe_ct)
            st32 = safe_ct >> u32(1)
            sb16 = safe_ct & u32(1)
            f_voffs.append(st32 * u32(groups * 64) + sb16 * u32(32) + line * u32(2))

        sf_ptrs = []
        for tm_i in range_constexpr(TM):
            rt_g = _min_u32(row_tile0 + wave_m * u32(TM) + u32(tm_i), last_tile_m)
            sf_ptrs.append(
                _gep(sf_base, rt_g * u32((groups + 1) * 64) + half * u32(32))
            )

        # Per-wave LDS read bases (broadcast across half=0/1 -> 0 bank conflicts!).
        a_rd_bases = [
            ((wave_m * u32(TM) + u32(tm_i)) * u32(2) * u32(16) + line) * u32(16)
            for tm_i in range_constexpr(TM)
        ]
        b_rd_bases = [
            u32(A_BUF_BYTES)
            + ((wave_n * u32(TN) + u32(tn_i)) * u32(2) * u32(16) + line) * u32(16)
            for tn_i in range_constexpr(TN)
        ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0.0)
        total = fx.make_rmem_tensor(
            CELLS if (len(ends) > 1 and not SPILL_TOTAL_LDS) else 1, fx.Float32
        )
        total.fill(0.0)

        a_qa = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        b_qa = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)
        a_qb = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        b_qb = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)

        def fetch_stage(g_u, ks_const: int, pl_const: int):
            a_soff = g_u * u32(4096) + u32(ks_const * 1024 + pl_const * 256)
            b_soff_add = g_u * u32(4096) + u32(ks_const * 1024)
            av = [
                _buf_load_v4(qp_rsrc, a_voffs[it], a_soff, 0)
                for it in range_constexpr(A_ITERS)
            ]
            bv = [
                _buf_load_v4(qw_rsrc, b_voffs[it], b_soffs[it] + b_soff_add, w_hint)
                for it in range_constexpr(B_ITERS)
            ]
            return av, bv

        def commit_stage(slot_const: int, av, bv):
            sb = u32(slot_const * STAGE_BYTES)
            for it in range_constexpr(A_ITERS):
                if a_guards[it] is None:
                    llvm.store(av[it], _gep(lds_ptr, sb + a_lds_offs[it]), alignment=16)
                else:
                    if a_guards[it]:
                        llvm.store(
                            av[it], _gep(lds_ptr, sb + a_lds_offs[it]), alignment=16
                        )
            for it in range_constexpr(B_ITERS):
                if b_guards[it] is None:
                    llvm.store(bv[it], _gep(lds_ptr, sb + b_lds_offs[it]), alignment=16)
                else:
                    if b_guards[it]:
                        llvm.store(
                            bv[it], _gep(lds_ptr, sb + b_lds_offs[it]), alignment=16
                        )

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        # Prologue: load stage 0 -> LDS[0], issue stage 1 into (a_qa, b_qa).
        av0, bv0 = fetch_stage(u32(0), 0, 0)
        av1, bv1 = fetch_stage(u32(0), 1, 0)
        fx.rocdl.sched_barrier(0)
        commit_stage(0, av0, bv0)
        _save_v4_list(a_qa, 0, av1)
        _save_v4_list(b_qa, 0, bv1)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        def compute_slot_2p(slot_const: int, acc_hi, acc_lo):
            sb = u32(slot_const * STAGE_BYTES)
            for b_loc in range_constexpr(2):
                b_off = u32(b_loc * 256)
                a_h = [
                    _load(
                        _gep(lds_ptr, sb + a_rd_bases[tm_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tm_i in range_constexpr(TM)
                ]
                a_l = [
                    _load(
                        _gep(
                            lds_ptr,
                            sb + u32(A_CHUNKS_1P * 16) + a_rd_bases[tm_i] + b_off,
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    for tm_i in range_constexpr(TM)
                ]
                b_v = [
                    _load(
                        _gep(lds_ptr, sb + b_rd_bases[tn_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tn_i in range_constexpr(TN)
                ]
                for t_k16 in range_constexpr(2):
                    for tm_i in range_constexpr(TM):
                        for tn_i in range_constexpr(TN):
                            acc_hi[tm_i][tn_i] = _wmma_iu4(
                                _pair_v2(a_h[tm_i], t_k16),
                                _pair_v2(b_v[tn_i], t_k16),
                                acc_hi[tm_i][tn_i],
                                True,
                            )
                            acc_lo[tm_i][tn_i] = _wmma_iu4(
                                _pair_v2(a_l[tm_i], t_k16),
                                _pair_v2(b_v[tn_i], t_k16),
                                acc_lo[tm_i][tn_i],
                                False,
                            )

        def compute_slot_1p(slot_const: int, signed_a: bool, acc):
            sb = u32(slot_const * STAGE_BYTES)
            for b_loc in range_constexpr(2):
                b_off = u32(b_loc * 256)
                a_v = [
                    _load(
                        _gep(lds_ptr, sb + a_rd_bases[tm_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tm_i in range_constexpr(TM)
                ]
                b_v = [
                    _load(
                        _gep(lds_ptr, sb + b_rd_bases[tn_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tn_i in range_constexpr(TN)
                ]
                for t_k16 in range_constexpr(2):
                    for tm_i in range_constexpr(TM):
                        for tn_i in range_constexpr(TN):
                            acc[tm_i][tn_i] = _wmma_iu4(
                                _pair_v2(a_v[tm_i], t_k16),
                                _pair_v2(b_v[tn_i], t_k16),
                                acc[tm_i][tn_i],
                                signed_a,
                            )

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)

            if const_expr(both_planes):
                acc_hi = [[_zeros_v8_i32() for _ in range(TN)] for _ in range(TM)]
                acc_lo = [[_zeros_v8_i32() for _ in range(TN)] for _ in range(TM)]

                for ks in range_constexpr(4):
                    cur_slot = ks & 1
                    nxt_slot = cur_slot ^ 1
                    a_p_buf = a_qa if cur_slot == 0 else a_qb
                    b_p_buf = b_qa if cur_slot == 0 else b_qb
                    a_n_buf = a_qb if cur_slot == 0 else a_qa
                    b_n_buf = b_qb if cur_slot == 0 else b_qa
                    av_pend = _load_v4_list(a_p_buf, 0, A_ITERS)
                    bv_pend = _load_v4_list(b_p_buf, 0, B_ITERS)
                    if const_expr(ks + 2 < 4):
                        av_new, bv_new = fetch_stage(g_u, ks + 2, 0)
                    else:
                        av_new, bv_new = fetch_stage(g_nxt, ks - 2, 0)
                    fx.rocdl.sched_barrier(0)
                    compute_slot_2p(cur_slot, acc_hi, acc_lo)
                    fx.rocdl.sched_barrier(0)
                    commit_stage(nxt_slot, av_pend, bv_pend)
                    _save_v4_list(a_n_buf, 0, av_new)
                    _save_v4_list(b_n_buf, 0, bv_new)
                    if const_expr(not no_bar_mut):
                        _lds_barrier()

                # Exact dequant: ((acc_hi << 4) + _MAGIC_BITS) + acc_lo -> f32 - _MAGIC.
                ws_f = [
                    _f32(_buf_load_f16(ws_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                of_f = [
                    _f32(_buf_load_f16(off_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                xsums = [
                    [
                        _load(
                            _gep(sf_ptrs[tm_i], g_u * u32(64) + u32(16 * q)),
                            _vec(4, "f32"),
                            16,
                        )
                        for q in range_constexpr(2)
                    ]
                    for tm_i in range_constexpr(TM)
                ]
                for tm_i in range_constexpr(TM):
                    for tn_i in range_constexpr(TN):
                        sc, zo = ws_f[tn_i], of_f[tn_i]
                        for v in range_constexpr(8):
                            hi_v = u32(_at(acc_hi[tm_i][tn_i], v))
                            lo_v = u32(_at(acc_lo[tm_i][tn_i], v))
                            comb = (hi_v << u32(4)) + u32(_MAGIC_BITS) + lo_v
                            dot = fx.Float32(
                                llvm.bitcast(_ty("f32"), _raw(comb))
                            ) - fx.Float32(_MAGIC)
                            sx_v = fx.Float32(_at(xsums[tm_i][v // 4], v % 4))
                            cell = (tm_i * TN + tn_i) * 8 + v
                            part[cell] = _fma(
                                sc, _fma(zo, sx_v, dot), fx.Float32(part[cell])
                            )
            else:
                acc = [[_zeros_v8_i32() for _ in range(TN)] for _ in range(TM)]

                for st in range_constexpr(8):
                    if const_expr(st == 4):
                        for tm_i in range_constexpr(TM):
                            for tn_i in range_constexpr(TN):
                                tmp = llvm.mlir_undef(_vec(8, "i32"))
                                for v in range_constexpr(8):
                                    val = (
                                        u32(_at(acc[tm_i][tn_i], v)) << u32(4)
                                    ) + u32(_MAGIC_BITS)
                                    tmp = llvm.insertelement(
                                        tmp, _raw(val), _raw(fx.Int32(v))
                                    )
                                acc[tm_i][tn_i] = tmp

                    cur_slot = st & 1
                    nxt_slot = cur_slot ^ 1
                    a_p_buf = a_qa if cur_slot == 0 else a_qb
                    b_p_buf = b_qa if cur_slot == 0 else b_qb
                    a_n_buf = a_qb if cur_slot == 0 else a_qa
                    b_n_buf = b_qb if cur_slot == 0 else b_qa
                    av_pend = _load_v4_list(a_p_buf, 0, A_ITERS)
                    bv_pend = _load_v4_list(b_p_buf, 0, B_ITERS)
                    if const_expr(st + 2 < 8):
                        nx_st = st + 2
                        av_new, bv_new = fetch_stage(g_u, nx_st & 3, nx_st >> 2)
                    else:
                        nx_st = st - 6
                        av_new, bv_new = fetch_stage(g_nxt, nx_st & 3, nx_st >> 2)
                    fx.rocdl.sched_barrier(0)
                    compute_slot_1p(cur_slot, st < 4, acc)
                    fx.rocdl.sched_barrier(0)
                    commit_stage(nxt_slot, av_pend, bv_pend)
                    _save_v4_list(a_n_buf, 0, av_new)
                    _save_v4_list(b_n_buf, 0, bv_new)
                    if const_expr(not no_bar_mut):
                        _lds_barrier()

                ws_f = [
                    _f32(_buf_load_f16(ws_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                of_f = [
                    _f32(_buf_load_f16(off_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                xsums = [
                    [
                        _load(
                            _gep(sf_ptrs[tm_i], g_u * u32(64) + u32(16 * q)),
                            _vec(4, "f32"),
                            16,
                        )
                        for q in range_constexpr(2)
                    ]
                    for tm_i in range_constexpr(TM)
                ]
                for tm_i in range_constexpr(TM):
                    for tn_i in range_constexpr(TN):
                        sc, zo = ws_f[tn_i], of_f[tn_i]
                        for v in range_constexpr(8):
                            word = llvm.bitcast(_ty("f32"), _at(acc[tm_i][tn_i], v))
                            dot = fx.Float32(word) - fx.Float32(_MAGIC)
                            sx_v = fx.Float32(_at(xsums[tm_i][v // 4], v % 4))
                            cell = (tm_i * TN + tn_i) * 8 + v
                            part[cell] = _fma(
                                sc, _fma(zo, sx_v, dot), fx.Float32(part[cell])
                            )

            if const_expr(len(ends) > 1):
                if const_expr(SPILL_TOTAL_LDS):
                    t_base = u32(TOTAL_LDS_OFF) + (wave * u32(CELLS * 32) + lane) * u32(
                        4
                    )
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, t_base + u32(cell * 128)),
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
                                        _gep(lds_ptr, t_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, t_base + u32(cell * 128)),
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

        # Epilogue: write exact BF16 outputs (100% coalesced across lanes 0..15!).
        if const_expr(len(ends) > 1 and SPILL_TOTAL_LDS):
            t_base = u32(TOTAL_LDS_OFF) + (wave * u32(CELLS * 32) + lane) * u32(4)
        for tm_i in range_constexpr(TM):
            xs_vecs = [
                _load(
                    _gep(sf_ptrs[tm_i], u32(groups * 64 + 16 * q)), _vec(4, "f32"), 16
                )
                for q in range_constexpr(2)
            ]
            for v in range_constexpr(8):
                out_row = (
                    (row_tile0 + wave_m * u32(TM) + u32(tm_i)) * u32(16)
                    + u32(2 * v)
                    + half
                )
                if out_row < m_u:
                    xs_s = fx.Float32(_at(xs_vecs[v // 4], v % 4))
                    for tn_i in range_constexpr(TN):
                        if tile_oks[tn_i]:
                            cell = (tm_i * TN + tn_i) * 8 + v
                            if const_expr(len(ends) > 1 and SPILL_TOTAL_LDS):
                                val = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, t_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                            elif const_expr(len(ends) > 1):
                                val = fx.Float32(total[cell])
                            else:
                                val = fx.Float32(part[cell])
                            out_col = out_tiles[tn_i] * u32(16) + line
                            llvm.store(
                                llvm.fptrunc(_ty("bf16"), _raw(val * xs_s)),
                                _gep64(
                                    y_base,
                                    (
                                        fx.Int64(out_row) * fx.Int64(n_u)
                                        + fx.Int64(out_col)
                                    )
                                    * fx.Int64(2),
                                ),
                                alignment=2,
                            )

    @flyc.jit
    def _launch(
        qp: fx.Tensor,
        sf: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_x: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, sf, qw, ws, off, y, m, n, blocks_m, blocks_n).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Family D: `V3-GFX11-SWIGLU-AB-IU4` (`M >= 32` Fused `gate_up` SwiGLU + Peaks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gfx11V3SwiGluAbConfig:
    """Schedule for 2D wave-tiled A+B LDS `iu4` fused `gate_up` SwiGLU (`M >= 32`)."""

    bm: int  # 32 or 64
    bn_out: int  # 64 (64 gate + 64 up = 128 total cols per WG!)
    waves_m: int  # 2 (BM=32) or 4 (BM=64)
    waves_n: int  # 4 (BM=32) or 2 (BM=64)
    both_planes: bool = False  # True for BM=32 (1x B load!)
    group_n: int = 4  # ROCm/plasm PR #144 N-panel MALL swizzle
    w_hint: int = 2  # SLC non-allocating on Strix Halo
    lds_cap_kb: int = 0


def _get_gfx11_v3_swiglu_ab_iu4_launcher(
    k: int,
    bm: int,
    bn_out: int,
    waves_m: int,
    waves_n: int,
    seg_parts: int,
    both_planes: bool,
    group_n: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """2D wave-tiled A+B LDS `v_wmma_i32_16x16x16_iu4` Fused `gate_up` SwiGLU.

    Directly targets `stx-21`'s `95.77 ms` (`39.5%`) `gate_up` SwiGLU hotspot:
    - Shares `qp` double-buffered LDS across all `waves_n` AND both `gate` & `up`
      (4x-8x fewer activation reads than `stx-21`'s register-only `w1x4`!).
    - Shares `qw_gate` & `qw_up` double-buffered LDS across `waves_m` (2x-4x
      fewer weight reads!).
    - Stays `<= 124` VGPRs (`12-16 w/SIMD`) vs `stx-21`'s `190` VGPRs (`8 w/SIMD`).
    - ROCm/plasm PR #144 N-panel MALL swizzle (`group_n`) + `w_hint=2` on Strix.
    - Emits `(h_out [M, N/2] BF16, tile_peaks [M, blocks_n] FP32)` -> exact
      IEEE-754 `_v3_peak_act_quant` (`diff_bytes == 0`).
    """
    key = (
        "v3_swiglu_ab_iu4",
        k,
        bm,
        bn_out,
        waves_m,
        waves_n,
        seg_parts,
        both_planes,
        group_n,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    TN = bn_out // (16 * waves_n)  # output tiles per wave (each has gate + up!)
    assert TM == 1, "SwiGLU AB-IU4 uses TM=1 to guarantee <= 124 VGPRs"
    CELLS = TN * 8
    N_A_TILES = bm // 16
    N_B_TILES = bn_out // 16  # gate tiles == up tiles

    A_CHUNKS_1P = N_A_TILES * 32
    A_CHUNKS = (2 * A_CHUNKS_1P) if both_planes else A_CHUNKS_1P
    B_CHUNKS = N_B_TILES * 32  # per half (gate or up)
    A_ITERS = (A_CHUNKS + THREADS - 1) // THREADS
    B_ITERS = (B_CHUNKS + THREADS - 1) // THREADS

    A_BUF_BYTES = A_CHUNKS * 16
    B_HALF_BYTES = B_CHUNKS * 16
    STAGE_BYTES = A_BUF_BYTES + 2 * B_HALF_BYTES
    # Epilogue peak reduction buffer: [waves_m][waves_n][16 rows] f32 = waves * 64 B.
    EP_PEAK_BYTES = WAVES * 64
    SPILL_TOTAL_LDS = seg_parts > 1 and (2 * CELLS >= 32)
    TOTAL_LDS_OFF = 2 * STAGE_BYTES
    TOTAL_LDS_BYTES = (WAVES * 2 * CELLS * 32 * 4) if SPILL_TOTAL_LDS else 0
    LDS_BYTES = max(2 * STAGE_BYTES + TOTAL_LDS_BYTES, EP_PEAK_BYTES)
    assert LDS_BYTES <= 64 * 1024, f"LDS overflow: {LDS_BYTES}"
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v3_swiglu_ab_iu4_k{k}_bm{bm}_bn{bn_out}_w{waves_m}x{waves_n}"
        f"_bp{int(both_planes)}_s{seg_parts}_gn{group_n}_h{w_hint}_sr{int(single_round)}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        sf: fx.Tensor,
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
        qw_rsrc = _buf_rsrc(qw)
        sf_base = _base(sf)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        h_base = _base(h_out)
        pk_base = _base(tile_peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        half_n = n_u >> u32(1)
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_tile_m = (m_u + u32(15)) // u32(16) - u32(1)
        max_out_t16 = half_n >> u32(4)

        # ROCm/plasm PR #144 N-panel MALL swizzle.
        blk = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = blk // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = blk - first_n * bm_cnt
        bn_idx = first_n + rem % width_n
        bm_idx = rem // width_n

        row_tile0 = bm_idx * u32(N_A_TILES)
        col_tile0 = bn_idx * u32(N_B_TILES)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        line = lane & u32(15)
        half = lane >> u32(4)
        wave = _uniform(tid >> u32(5))
        wave_m = wave // u32(waves_n)
        wave_n = wave % u32(waves_n)

        # Cooperative A loader coords.
        a_voffs, a_lds_offs, a_guards = [], [], []
        for it in range_constexpr(A_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(A_ITERS * THREADS == A_CHUNKS):
                valid, c = None, idx
            else:
                valid = idx < u32(A_CHUNKS)
                c = _min_u32(idx, u32(A_CHUNKS - 1))
            if const_expr(both_planes):
                ln = c & u32(15)
                b_loc = (c >> u32(4)) & u32(1)
                rt_pl = c >> u32(5)
                rt_loc = rt_pl % u32(N_A_TILES)
                pl_i = rt_pl // u32(N_A_TILES)
                rt_g = _min_u32(row_tile0 + rt_loc, last_tile_m)
                a_voffs.append(
                    rt_g * u32(16 * k)
                    + b_loc * u32(512)
                    + pl_i * u32(256)
                    + ln * u32(16)
                )
                a_lds_offs.append(
                    (((pl_i * u32(N_A_TILES) + rt_loc) * u32(2) + b_loc) * u32(16) + ln)
                    * u32(16)
                )
            else:
                ln = c & u32(15)
                b_loc = (c >> u32(4)) & u32(1)
                rt_loc = c >> u32(5)
                rt_g = _min_u32(row_tile0 + rt_loc, last_tile_m)
                a_voffs.append(rt_g * u32(16 * k) + b_loc * u32(512) + ln * u32(16))
                a_lds_offs.append(((rt_loc * u32(2) + b_loc) * u32(16) + ln) * u32(16))
            a_guards.append(valid)

        # Cooperative B loader coords for BOTH gate and up!
        bg_soffs, bu_soffs, b_voffs, bg_lds_offs, bu_lds_offs, b_guards = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for it in range_constexpr(B_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(B_ITERS * THREADS == B_CHUNKS):
                valid, c = None, idx
            else:
                valid = idx < u32(B_CHUNKS)
                c = _min_u32(idx, u32(B_CHUNKS - 1))
            ln = c & u32(15)
            b_loc = (c >> u32(4)) & u32(1)
            ct_loc = c >> u32(5)
            gt_g = _min_u32(col_tile0 + ct_loc, max_out_t16 - u32(1))
            ut_g = gt_g + max_out_t16
            bg_soffs.append((gt_g >> u32(1)) * u32(16 * k) + (gt_g & u32(1)) * u32(256))
            bu_soffs.append((ut_g >> u32(1)) * u32(16 * k) + (ut_g & u32(1)) * u32(256))
            b_voffs.append(b_loc * u32(512) + ln * u32(16))
            off_in_b = ((ct_loc * u32(2) + b_loc) * u32(16) + ln) * u32(16)
            bg_lds_offs.append(u32(A_BUF_BYTES) + off_in_b)
            bu_lds_offs.append(u32(A_BUF_BYTES + B_HALF_BYTES) + off_in_b)
            b_guards.append(valid)

        gf_voffs, uf_voffs, tile_oks, out_tiles = [], [], [], []
        for tn_i in range_constexpr(TN):
            raw_gt = col_tile0 + wave_n * u32(TN) + u32(tn_i)
            tile_oks.append(raw_gt < max_out_t16)
            safe_gt = _min_u32(raw_gt, max_out_t16 - u32(1))
            safe_ut = safe_gt + max_out_t16
            out_tiles.append(safe_gt)
            gf_voffs.append(
                (safe_gt >> u32(1)) * u32(groups * 64)
                + (safe_gt & u32(1)) * u32(32)
                + line * u32(2)
            )
            uf_voffs.append(
                (safe_ut >> u32(1)) * u32(groups * 64)
                + (safe_ut & u32(1)) * u32(32)
                + line * u32(2)
            )

        rt_me = _min_u32(row_tile0 + wave_m, last_tile_m)
        sf_ptr = _gep(sf_base, rt_me * u32((groups + 1) * 64) + half * u32(32))

        a_rd_base = (wave_m * u32(2) * u32(16) + line) * u32(16)
        bg_rd_bases = [
            u32(A_BUF_BYTES)
            + ((wave_n * u32(TN) + u32(tn_i)) * u32(2) * u32(16) + line) * u32(16)
            for tn_i in range_constexpr(TN)
        ]
        bu_rd_bases = [
            u32(A_BUF_BYTES + B_HALF_BYTES)
            + ((wave_n * u32(TN) + u32(tn_i)) * u32(2) * u32(16) + line) * u32(16)
            for tn_i in range_constexpr(TN)
        ]

        g_part = fx.make_rmem_tensor(CELLS, fx.Float32)
        u_part = fx.make_rmem_tensor(CELLS, fx.Float32)
        g_part.fill(0.0)
        u_part.fill(0.0)
        tot_sz = CELLS if (len(ends) > 1 and not SPILL_TOTAL_LDS) else 1
        g_total = fx.make_rmem_tensor(tot_sz, fx.Float32)
        u_total = fx.make_rmem_tensor(tot_sz, fx.Float32)
        g_total.fill(0.0)
        u_total.fill(0.0)

        a_qa = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        bg_qa = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)
        bu_qa = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)
        a_qb = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        bg_qb = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)
        bu_qb = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)

        def fetch_stage(g_u, ks_const: int, pl_const: int):
            a_soff = g_u * u32(4096) + u32(ks_const * 1024 + pl_const * 256)
            b_add = g_u * u32(4096) + u32(ks_const * 1024)
            av = [
                _buf_load_v4(qp_rsrc, a_voffs[it], a_soff, 0)
                for it in range_constexpr(A_ITERS)
            ]
            bgv = [
                _buf_load_v4(qw_rsrc, b_voffs[it], bg_soffs[it] + b_add, w_hint)
                for it in range_constexpr(B_ITERS)
            ]
            buv = [
                _buf_load_v4(qw_rsrc, b_voffs[it], bu_soffs[it] + b_add, w_hint)
                for it in range_constexpr(B_ITERS)
            ]
            return av, bgv, buv

        def commit_stage(slot_const: int, av, bgv, buv):
            sb = u32(slot_const * STAGE_BYTES)
            for it in range_constexpr(A_ITERS):
                if a_guards[it] is None:
                    llvm.store(av[it], _gep(lds_ptr, sb + a_lds_offs[it]), alignment=16)
                else:
                    if a_guards[it]:
                        llvm.store(
                            av[it], _gep(lds_ptr, sb + a_lds_offs[it]), alignment=16
                        )
            for it in range_constexpr(B_ITERS):
                if b_guards[it] is None:
                    llvm.store(
                        bgv[it], _gep(lds_ptr, sb + bg_lds_offs[it]), alignment=16
                    )
                    llvm.store(
                        buv[it], _gep(lds_ptr, sb + bu_lds_offs[it]), alignment=16
                    )
                else:
                    if b_guards[it]:
                        llvm.store(
                            bgv[it], _gep(lds_ptr, sb + bg_lds_offs[it]), alignment=16
                        )
                        llvm.store(
                            buv[it], _gep(lds_ptr, sb + bu_lds_offs[it]), alignment=16
                        )

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        av0, bgv0, buv0 = fetch_stage(u32(0), 0, 0)
        av1, bgv1, buv1 = fetch_stage(u32(0), 1, 0)
        fx.rocdl.sched_barrier(0)
        commit_stage(0, av0, bgv0, buv0)
        _save_v4_list(a_qa, 0, av1)
        _save_v4_list(bg_qa, 0, bgv1)
        _save_v4_list(bu_qa, 0, buv1)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        def compute_2p(slot_const: int, g_hi, g_lo, u_hi, u_lo):
            sb = u32(slot_const * STAGE_BYTES)
            for b_loc in range_constexpr(2):
                bo = u32(b_loc * 256)
                ah = _load(_gep(lds_ptr, sb + a_rd_base + bo), _vec(4, "i32"), 16)
                al = _load(
                    _gep(lds_ptr, sb + u32(A_CHUNKS_1P * 16) + a_rd_base + bo),
                    _vec(4, "i32"),
                    16,
                )
                for tn_i in range_constexpr(TN):
                    bg = _load(
                        _gep(lds_ptr, sb + bg_rd_bases[tn_i] + bo), _vec(4, "i32"), 16
                    )
                    bu = _load(
                        _gep(lds_ptr, sb + bu_rd_bases[tn_i] + bo), _vec(4, "i32"), 16
                    )
                    for tk in range_constexpr(2):
                        g_hi[tn_i] = _wmma_iu4(
                            _pair_v2(ah, tk), _pair_v2(bg, tk), g_hi[tn_i], True
                        )
                        g_lo[tn_i] = _wmma_iu4(
                            _pair_v2(al, tk), _pair_v2(bg, tk), g_lo[tn_i], False
                        )
                        u_hi[tn_i] = _wmma_iu4(
                            _pair_v2(ah, tk), _pair_v2(bu, tk), u_hi[tn_i], True
                        )
                        u_lo[tn_i] = _wmma_iu4(
                            _pair_v2(al, tk), _pair_v2(bu, tk), u_lo[tn_i], False
                        )

        def compute_1p(slot_const: int, signed_a: bool, g_acc, u_acc):
            sb = u32(slot_const * STAGE_BYTES)
            for b_loc in range_constexpr(2):
                bo = u32(b_loc * 256)
                av = _load(_gep(lds_ptr, sb + a_rd_base + bo), _vec(4, "i32"), 16)
                for tn_i in range_constexpr(TN):
                    bg = _load(
                        _gep(lds_ptr, sb + bg_rd_bases[tn_i] + bo), _vec(4, "i32"), 16
                    )
                    bu = _load(
                        _gep(lds_ptr, sb + bu_rd_bases[tn_i] + bo), _vec(4, "i32"), 16
                    )
                    for tk in range_constexpr(2):
                        g_acc[tn_i] = _wmma_iu4(
                            _pair_v2(av, tk), _pair_v2(bg, tk), g_acc[tn_i], signed_a
                        )
                        u_acc[tn_i] = _wmma_iu4(
                            _pair_v2(av, tk), _pair_v2(bu, tk), u_acc[tn_i], signed_a
                        )
                if const_expr(b_loc == 0):
                    fx.rocdl.sched_barrier(0)

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)

            if const_expr(both_planes):
                g_hi = [_zeros_v8_i32() for _ in range(TN)]
                g_lo = [_zeros_v8_i32() for _ in range(TN)]
                u_hi = [_zeros_v8_i32() for _ in range(TN)]
                u_lo = [_zeros_v8_i32() for _ in range(TN)]

                for ks in range_constexpr(4):
                    cur_s = ks & 1
                    nxt_s = cur_s ^ 1
                    ap = _load_v4_list(a_qa if cur_s == 0 else a_qb, 0, A_ITERS)
                    bgp = _load_v4_list(bg_qa if cur_s == 0 else bg_qb, 0, B_ITERS)
                    bup = _load_v4_list(bu_qa if cur_s == 0 else bu_qb, 0, B_ITERS)
                    if const_expr(ks + 2 < 4):
                        an, bgn, bun = fetch_stage(g_u, ks + 2, 0)
                    else:
                        an, bgn, bun = fetch_stage(g_nxt, ks - 2, 0)
                    fx.rocdl.sched_barrier(0)
                    compute_2p(cur_s, g_hi, g_lo, u_hi, u_lo)
                    fx.rocdl.sched_barrier(0)
                    commit_stage(nxt_s, ap, bgp, bup)
                    _save_v4_list(a_qb if cur_s == 0 else a_qa, 0, an)
                    _save_v4_list(bg_qb if cur_s == 0 else bg_qa, 0, bgn)
                    _save_v4_list(bu_qb if cur_s == 0 else bu_qa, 0, bun)
                    if const_expr(not no_bar_mut):
                        _lds_barrier()

                xsums = [
                    _load(_gep(sf_ptr, g_u * u32(64) + u32(16 * q)), _vec(4, "f32"), 16)
                    for q in range_constexpr(2)
                ]
                for tn_i in range_constexpr(TN):
                    gsc = _f32(_buf_load_f16(ws_rsrc, gf_voffs[tn_i], g_u * u32(64), 0))
                    gzo = _f32(
                        _buf_load_f16(off_rsrc, gf_voffs[tn_i], g_u * u32(64), 0)
                    )
                    usc = _f32(_buf_load_f16(ws_rsrc, uf_voffs[tn_i], g_u * u32(64), 0))
                    uzo = _f32(
                        _buf_load_f16(off_rsrc, uf_voffs[tn_i], g_u * u32(64), 0)
                    )
                    for v in range_constexpr(8):
                        sx_v = fx.Float32(_at(xsums[v // 4], v % 4))
                        cell = tn_i * 8 + v
                        gc = (
                            (u32(_at(g_hi[tn_i], v)) << u32(4))
                            + u32(_MAGIC_BITS)
                            + u32(_at(g_lo[tn_i], v))
                        )
                        gd = fx.Float32(
                            llvm.bitcast(_ty("f32"), _raw(gc))
                        ) - fx.Float32(_MAGIC)
                        g_part[cell] = _fma(
                            gsc, _fma(gzo, sx_v, gd), fx.Float32(g_part[cell])
                        )
                        uc = (
                            (u32(_at(u_hi[tn_i], v)) << u32(4))
                            + u32(_MAGIC_BITS)
                            + u32(_at(u_lo[tn_i], v))
                        )
                        ud = fx.Float32(
                            llvm.bitcast(_ty("f32"), _raw(uc))
                        ) - fx.Float32(_MAGIC)
                        u_part[cell] = _fma(
                            usc, _fma(uzo, sx_v, ud), fx.Float32(u_part[cell])
                        )
            else:
                g_acc = [_zeros_v8_i32() for _ in range(TN)]
                u_acc = [_zeros_v8_i32() for _ in range(TN)]

                for st in range_constexpr(8):
                    if const_expr(st == 4):
                        for tn_i in range_constexpr(TN):
                            tg = llvm.mlir_undef(_vec(8, "i32"))
                            tu = llvm.mlir_undef(_vec(8, "i32"))
                            for v in range_constexpr(8):
                                tg = llvm.insertelement(
                                    tg,
                                    _raw(
                                        (u32(_at(g_acc[tn_i], v)) << u32(4))
                                        + u32(_MAGIC_BITS)
                                    ),
                                    _raw(fx.Int32(v)),
                                )
                                tu = llvm.insertelement(
                                    tu,
                                    _raw(
                                        (u32(_at(u_acc[tn_i], v)) << u32(4))
                                        + u32(_MAGIC_BITS)
                                    ),
                                    _raw(fx.Int32(v)),
                                )
                            g_acc[tn_i] = tg
                            u_acc[tn_i] = tu

                    cur_s = st & 1
                    nxt_s = cur_s ^ 1
                    ap = _load_v4_list(a_qa if cur_s == 0 else a_qb, 0, A_ITERS)
                    bgp = _load_v4_list(bg_qa if cur_s == 0 else bg_qb, 0, B_ITERS)
                    bup = _load_v4_list(bu_qa if cur_s == 0 else bu_qb, 0, B_ITERS)
                    if const_expr(st + 2 < 8):
                        nx = st + 2
                        an, bgn, bun = fetch_stage(g_u, nx & 3, nx >> 2)
                    else:
                        nx = st - 6
                        an, bgn, bun = fetch_stage(g_nxt, nx & 3, nx >> 2)
                    fx.rocdl.sched_barrier(0)
                    compute_1p(cur_s, st < 4, g_acc, u_acc)
                    fx.rocdl.sched_barrier(0)
                    commit_stage(nxt_s, ap, bgp, bup)
                    _save_v4_list(a_qb if cur_s == 0 else a_qa, 0, an)
                    _save_v4_list(bg_qb if cur_s == 0 else bg_qa, 0, bgn)
                    _save_v4_list(bu_qb if cur_s == 0 else bu_qa, 0, bun)
                    if const_expr(not no_bar_mut):
                        _lds_barrier()

                xsums = [
                    _load(_gep(sf_ptr, g_u * u32(64) + u32(16 * q)), _vec(4, "f32"), 16)
                    for q in range_constexpr(2)
                ]
                for tn_i in range_constexpr(TN):
                    gsc = _f32(_buf_load_f16(ws_rsrc, gf_voffs[tn_i], g_u * u32(64), 0))
                    gzo = _f32(
                        _buf_load_f16(off_rsrc, gf_voffs[tn_i], g_u * u32(64), 0)
                    )
                    usc = _f32(_buf_load_f16(ws_rsrc, uf_voffs[tn_i], g_u * u32(64), 0))
                    uzo = _f32(
                        _buf_load_f16(off_rsrc, uf_voffs[tn_i], g_u * u32(64), 0)
                    )
                    for v in range_constexpr(8):
                        sx_v = fx.Float32(_at(xsums[v // 4], v % 4))
                        cell = tn_i * 8 + v
                        gd = fx.Float32(
                            llvm.bitcast(_ty("f32"), _at(g_acc[tn_i], v))
                        ) - fx.Float32(_MAGIC)
                        g_part[cell] = _fma(
                            gsc, _fma(gzo, sx_v, gd), fx.Float32(g_part[cell])
                        )
                        ud = fx.Float32(
                            llvm.bitcast(_ty("f32"), _at(u_acc[tn_i], v))
                        ) - fx.Float32(_MAGIC)
                        u_part[cell] = _fma(
                            usc, _fma(uzo, sx_v, ud), fx.Float32(u_part[cell])
                        )

            if const_expr(len(ends) > 1):
                if const_expr(SPILL_TOTAL_LDS):
                    t_base = u32(TOTAL_LDS_OFF) + (
                        wave * u32(2 * CELLS * 32) + lane
                    ) * u32(4)
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(g_part[cell])),
                                _gep(lds_ptr, t_base + u32(cell * 128)),
                                alignment=4,
                            )
                            llvm.store(
                                _raw(fx.Float32(u_part[cell])),
                                _gep(lds_ptr, t_base + u32((CELLS + cell) * 128)),
                                alignment=4,
                            )
                            g_part[cell] = fx.Float32(0.0)
                            u_part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                pg = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, t_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                pu = fx.Float32(
                                    _load(
                                        _gep(
                                            lds_ptr, t_base + u32((CELLS + cell) * 128)
                                        ),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(pg + fx.Float32(g_part[cell])),
                                    _gep(lds_ptr, t_base + u32(cell * 128)),
                                    alignment=4,
                                )
                                llvm.store(
                                    _raw(pu + fx.Float32(u_part[cell])),
                                    _gep(lds_ptr, t_base + u32((CELLS + cell) * 128)),
                                    alignment=4,
                                )
                                g_part[cell] = fx.Float32(0.0)
                                u_part[cell] = fx.Float32(0.0)
                else:
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            g_total[cell] = fx.Float32(g_part[cell])
                            u_total[cell] = fx.Float32(u_part[cell])
                            g_part[cell] = fx.Float32(0.0)
                            u_part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                g_total[cell] = fx.Float32(g_total[cell]) + fx.Float32(
                                    g_part[cell]
                                )
                                u_total[cell] = fx.Float32(u_total[cell]) + fx.Float32(
                                    u_part[cell]
                                )
                                g_part[cell] = fx.Float32(0.0)
                                u_part[cell] = fx.Float32(0.0)

        # Epilogue: exact BF16 SwiGLU + coalesced BF16 store + 16-lane row-peak
        # reduction!
        xs_vecs = [
            _load(_gep(sf_ptr, u32(groups * 64 + 16 * q)), _vec(4, "f32"), 16)
            for q in range_constexpr(2)
        ]
        if const_expr(len(ends) > 1 and SPILL_TOTAL_LDS):
            t_base = u32(TOTAL_LDS_OFF) + (wave * u32(2 * CELLS * 32) + lane) * u32(4)

        row_pks = fx.make_rmem_tensor(8, fx.Float32)
        for v in range_constexpr(8):
            out_row = (row_tile0 + wave_m) * u32(16) + u32(2 * v) + half
            xs_s = fx.Float32(_at(xs_vecs[v // 4], v % 4))
            rp = fx.Float32(0.0)
            for tn_i in range_constexpr(TN):
                cell = tn_i * 8 + v
                if const_expr(len(ends) > 1 and SPILL_TOTAL_LDS):
                    gv = fx.Float32(
                        _load(_gep(lds_ptr, t_base + u32(cell * 128)), _ty("f32"), 4)
                    )
                    uv = fx.Float32(
                        _load(
                            _gep(lds_ptr, t_base + u32((CELLS + cell) * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                elif const_expr(len(ends) > 1):
                    gv = fx.Float32(g_total[cell])
                    uv = fx.Float32(u_total[cell])
                else:
                    gv = fx.Float32(g_part[cell])
                    uv = fx.Float32(u_part[cell])

                g_bf = _f32(llvm.fptrunc(_ty("bf16"), _raw(gv * xs_s)))
                u_bf = _f32(llvm.fptrunc(_ty("bf16"), _raw(uv * xs_s)))
                exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf)))
                act = g_bf / (fx.Float32(1.0) + exp_v)
                if const_expr(not single_round):
                    act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
                h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf))
                h_f32 = _f32(h_raw)
                if (out_row < m_u) & tile_oks[tn_i]:
                    out_col = out_tiles[tn_i] * u32(16) + line
                    llvm.store(
                        h_raw,
                        _gep64(
                            h_base,
                            (fx.Int64(out_row) * fx.Int64(half_n) + fx.Int64(out_col))
                            * fx.Int64(2),
                        ),
                        alignment=2,
                    )
                    rp = fx.Float32(
                        llvm.intr_maxnum(_raw(rp), llvm.intr_fabs(_raw(h_f32)))
                    )
            # Reduce across the 16 column lanes (0..15 / 16..31) in 4 shuffles!
            for sh in range_constexpr(4):
                rp = fx.Float32(
                    llvm.intr_maxnum(
                        _raw(rp), _raw(fx.gpu.shuffle_xor(rp, 1 << sh, 32))
                    )
                )
            row_pks[v] = rp

        # Reduce across `waves_n` via LDS (`waves_m * waves_n * 16` floats).
        if const_expr(not no_bar_mut):
            _lds_barrier()
        if line == u32(0):
            w_pk_base = (wave_m * u32(waves_n) + wave_n) * u32(16)
            for v in range_constexpr(8):
                r_loc = u32(2 * v) + half
                llvm.store(
                    _raw(fx.Float32(row_pks[v])),
                    _gep(lds_ptr, (w_pk_base + r_loc) * u32(4)),
                    alignment=4,
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()
        if (wave_n == u32(0)) & (lane < u32(16)):
            wm_base = wave_m * u32(waves_n * 16)
            p_acc = fx.Float32(
                _load(_gep(lds_ptr, (wm_base + lane) * u32(4)), _ty("f32"), 4)
            )
            for wn_j in range_constexpr(1, waves_n):
                p_o = fx.Float32(
                    _load(
                        _gep(lds_ptr, (wm_base + u32(wn_j * 16) + lane) * u32(4)),
                        _ty("f32"),
                        4,
                    )
                )
                p_acc = fx.Float32(llvm.intr_maxnum(_raw(p_acc), _raw(p_o)))
            pk_row = (row_tile0 + wave_m) * u32(16) + lane
            if pk_row < m_u:
                llvm.store(
                    _raw(p_acc),
                    _gep64(
                        pk_base,
                        (fx.Int64(pk_row) * fx.Int64(bn_cnt) + fx.Int64(bn_idx))
                        * fx.Int64(4),
                    ),
                    alignment=4,
                )

    @flyc.jit
    def _launch(
        qp: fx.Tensor,
        sf: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_x: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qp, sf, qw, ws, off, h_out, tile_peaks, m, n, blocks_m, blocks_n
        ).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Phase-2 Exact IEEE-754 Row-Peak Reducer & Peak-Assisted INT8 Quantizer
# ---------------------------------------------------------------------------


def _get_reduce_peaks_launcher() -> Callable:
    key = ("v3_reduce_peaks",)
    if key in _builders:
        return _builders[key][0]

    @flyc.kernel(name="gfx11_v3_reduce_row_peaks", known_block_size=[32, 1, 1])
    def _kernel(tile_peaks: fx.Tensor, row_peaks: fx.Tensor, peak_tiles: fx.Int32):
        u32 = fx.Uint32
        row = u32(fx.block_idx.x)
        lane = u32(fx.thread_idx.x)
        pt_u = u32(_raw(peak_tiles))
        pk_row = _gep64(_base(tile_peaks), fx.Int64(row) * fx.Int64(pt_u) * fx.Int64(4))

        pk_r = fx.make_rmem_tensor(1, fx.Float32)
        pk_r[0] = fx.Float32(0.0)
        iters = (pt_u + u32(31)) // u32(32)
        for step in range(fx.Int32(_raw(iters))):
            idx = u32(_raw(step)) * u32(32) + lane
            if idx < pt_u:
                val = fx.Float32(_load(_gep(pk_row, idx * u32(4)), _ty("f32"), 4))
                pk_r[0] = fx.Float32(
                    llvm.intr_maxnum(_raw(fx.Float32(pk_r[0])), _raw(val))
                )

        pk = fx.Float32(pk_r[0])
        for sh in range_constexpr(5):
            pk = fx.Float32(
                llvm.intr_maxnum(_raw(pk), _raw(fx.gpu.shuffle_xor(pk, 1 << sh, 32)))
            )
        if lane == u32(0):
            llvm.store(_raw(pk), _gep(_base(row_peaks), row * u32(4)), alignment=4)

    @flyc.jit
    def _launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        m: fx.Int32,
        peak_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(tile_peaks, row_peaks, peak_tiles).launch(
            grid=(m, 1, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def _get_peak_quant_launcher(
    k: int, groups_per_wg: int, _mutant: str | None = None
) -> Callable:
    """Zero-LDS, zero-barrier exact IEEE-754 `v / scale` + `rint` INT8 quantizer."""
    key = ("v3_peak_quant", k, groups_per_wg, _mutant)
    if key in _builders:
        return _builders[key][0]

    groups = k // GROUP
    rcp_mut = _mutant == "rcp_div"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"gfx11_v3_peak_quant_k{k}_gpw{groups_per_wg}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        peak_tiles: fx.Int32,
    ):
        u32 = fx.Uint32
        wg_g = u32(fx.block_idx.x)
        row = u32(fx.block_idx.y)
        lane = u32(fx.thread_idx.x)
        pt_u = u32(_raw(peak_tiles))

        h_base = _base(h)
        pk_base = _base(peaks)
        qx_base = _base(qx)
        xs_base = _base(xs)
        sx_base = _base(sx)

        h_chunks = []
        for j in range_constexpr(groups_per_wg):
            g = wg_g * u32(groups_per_wg) + u32(j)
            g_safe = (
                g if (groups % groups_per_wg == 0) else _min_u32(g, u32(groups - 1))
            )
            h_chunks.append(
                _load(
                    _gep64(
                        h_base,
                        (
                            fx.Int64(row) * fx.Int64(k)
                            + fx.Int64(g_safe * u32(GROUP) + lane * u32(8))
                        )
                        * fx.Int64(2),
                    ),
                    _vec(8, "bf16"),
                    2,
                )
            )

        pk_row = _gep64(pk_base, fx.Int64(row) * fx.Int64(pt_u) * fx.Int64(4))
        pk_r = fx.make_rmem_tensor(1, fx.Float32)
        pk_r[0] = fx.Float32(0.0)
        iters = (pt_u + u32(31)) // u32(32)
        for step in range(fx.Int32(_raw(iters))):
            idx = u32(_raw(step)) * u32(32) + lane
            if idx < pt_u:
                val = fx.Float32(_load(_gep(pk_row, idx * u32(4)), _ty("f32"), 4))
                pk_r[0] = fx.Float32(
                    llvm.intr_maxnum(_raw(fx.Float32(pk_r[0])), _raw(val))
                )
        peak = fx.Float32(pk_r[0])
        for sh in range_constexpr(5):
            peak = fx.Float32(
                llvm.intr_maxnum(
                    _raw(peak), _raw(fx.gpu.shuffle_xor(peak, 1 << sh, 32))
                )
            )

        raw_scale = fx.Float32(
            llvm.intr_maxnum(_raw(peak / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24)))
        )
        scale = _f32(llvm.fptrunc(_ty("f16"), _raw(raw_scale)))
        inv_scale = fx.Float32(1.0) / scale

        if (wg_g == u32(0)) & (lane == u32(0)):
            llvm.store(_raw(scale), _gep(xs_base, row * u32(4)), alignment=4)

        for j in range_constexpr(groups_per_wg):
            g = wg_g * u32(groups_per_wg) + u32(j)
            chunk = h_chunks[j]
            packed_lo = fx.Int32(0)
            packed_hi = fx.Int32(0)
            lane_sum = fx.Int32(0)
            for e in range_constexpr(8):
                vf = _f32(_at(chunk, e))
                quot = (vf * inv_scale) if const_expr(rcp_mut) else (vf / scale)
                qr = fx.Float32(llvm.intr_rint(_raw(quot)))
                qc = fx.Float32(
                    llvm.intr_maxnum(
                        llvm.intr_minnum(_raw(qr), _raw(fx.Float32(127.0))),
                        _raw(fx.Float32(-127.0)),
                    )
                )
                qi = fx.Int32(llvm.fptosi(_ty("i32"), _raw(qc)))
                lane_sum = lane_sum + qi
                byte_v = qi & fx.Int32(0xFF)
                if const_expr(e < 4):
                    packed_lo = packed_lo | (byte_v << fx.Int32(8 * e))
                else:
                    packed_hi = packed_hi | (byte_v << fx.Int32(8 * (e - 4)))

            for sh in range_constexpr(5):
                lane_sum = lane_sum + fx.gpu.shuffle_xor(lane_sum, 1 << sh, 32)

            q_off = fx.Int64(row) * fx.Int64(k) + fx.Int64(
                g * u32(GROUP) + lane * u32(8)
            )
            sx_off = (fx.Int64(row) * fx.Int64(groups) + fx.Int64(g)) * fx.Int64(4)
            if const_expr(groups % groups_per_wg == 0):
                llvm.store(_raw(packed_lo), _gep64(qx_base, q_off), alignment=4)
                llvm.store(
                    _raw(packed_hi), _gep64(qx_base, q_off + fx.Int64(4)), alignment=4
                )
                if lane == u32(0):
                    llvm.store(_raw(lane_sum), _gep64(sx_base, sx_off), alignment=4)
            else:
                if g < u32(groups):
                    llvm.store(_raw(packed_lo), _gep64(qx_base, q_off), alignment=4)
                    llvm.store(
                        _raw(packed_hi),
                        _gep64(qx_base, q_off + fx.Int64(4)),
                        alignment=4,
                    )
                    if lane == u32(0):
                        llvm.store(_raw(lane_sum), _gep64(sx_base, sx_off), alignment=4)

    @flyc.jit
    def _launch(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        peak_tiles: fx.Int32,
        grid_g: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(h, peaks, qx, xs, sx, peak_tiles).launch(
            grid=(grid_g, m, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


# ---------------------------------------------------------------------------
# Curated Schedules & Sweep Tables for Strix Halo (gfx1151) & 7900 XTX (gfx1100)
# ---------------------------------------------------------------------------

GFX11_V3_W4A8_M16_SWEEP: tuple[tuple[str, Gfx11V3StreamConfig], ...] = (
    ("npanel_bn64_80w_h2_c0", Gfx11V3StreamConfig(4, 80, 2, 0)),
    ("npanel_bn64_80w_h2_c48", Gfx11V3StreamConfig(4, 80, 2, 48)),
    ("npanel_bn64_80w_h0_c0", Gfx11V3StreamConfig(4, 80, 0, 0)),
    ("npanel_bn64_192w_h0_c0", Gfx11V3StreamConfig(4, 192, 0, 0)),
    ("npanel_bn128_80w_h2_c48", Gfx11V3StreamConfig(8, 80, 2, 48)),
)

GFX11_V3_W4A8_LARGEM_SWEEP: tuple[tuple[str, Gfx11V3AbIu4Config], ...] = (
    ("ab_32x128_2x4_2p_gn4_h2", Gfx11V3AbIu4Config(32, 128, 2, 4, True, 4, 2, 0)),
    ("ab_64x64_4x2_2p_gn4_h0", Gfx11V3AbIu4Config(64, 64, 4, 2, True, 4, 0, 0)),
    ("ab_64x64_4x2_2p_gn4_h2", Gfx11V3AbIu4Config(64, 64, 4, 2, True, 4, 2, 0)),
    ("ab_64x128_2x4_1p_gn4_h0", Gfx11V3AbIu4Config(64, 128, 2, 4, False, 4, 0, 0)),
    ("ab_64x128_2x4_1p_gn4_h2", Gfx11V3AbIu4Config(64, 128, 2, 4, False, 4, 2, 0)),
    ("ab_64x128_2x4_1p_gn8_h2", Gfx11V3AbIu4Config(64, 128, 2, 4, False, 8, 2, 0)),
    ("ab_64x128_2x4_1p_gn4_h2_c32", Gfx11V3AbIu4Config(64, 128, 2, 4, False, 4, 2, 32)),
    ("ab_128x64_4x2_1p_gn4_h0", Gfx11V3AbIu4Config(128, 64, 4, 2, False, 4, 0, 0)),
    ("ab_128x64_4x2_1p_gn4_h2", Gfx11V3AbIu4Config(128, 64, 4, 2, False, 4, 2, 0)),
)

GFX11_V3_SWIGLU_LARGEM_SWEEP: tuple[tuple[str, Gfx11V3SwiGluAbConfig], ...] = (
    ("sw_32x64_2x4_2p_gn4_h2", Gfx11V3SwiGluAbConfig(32, 64, 2, 4, True, 4, 2, 0)),
    ("sw_32x64_2x4_2p_gn4_h0", Gfx11V3SwiGluAbConfig(32, 64, 2, 4, True, 4, 0, 0)),
    ("sw_64x64_4x2_1p_gn4_h2", Gfx11V3SwiGluAbConfig(64, 64, 4, 2, False, 4, 2, 0)),
    ("sw_64x64_4x2_1p_gn8_h2", Gfx11V3SwiGluAbConfig(64, 64, 4, 2, False, 8, 2, 0)),
    ("sw_64x64_4x2_1p_gn4_h0", Gfx11V3SwiGluAbConfig(64, 64, 4, 2, False, 4, 0, 0)),
    (
        "sw_64x64_4x2_1p_gn4_h2_c32",
        Gfx11V3SwiGluAbConfig(64, 64, 4, 2, False, 4, 2, 32),
    ),
)


# Silicon-qualified on RX 7900 XTX. Gaps fall through to the incumbent v2 route.
_GFX1100_V3_WINNERS = {
    ("swiglu", 19968, 6656): (
        (16, 16, "default"),
        (32, 32, "default"),
        (64, 64, "sw_32x64_2x4_2p_gn4_h2"),
    ),
    ("swiglu", 39936, 6656): ((1, 16, "default"), (32, 32, "default")),
    ("w4a8", 4352, 6656): ((128, 128, "ab_64x64_4x2_2p_gn4_h2"),),
    ("w4a8", 6656, 2048): (
        (256, 512, "default"),
        (1024, 1024, "ab_32x128_2x4_2p_gn4_h2"),
    ),
    ("w4a8", 6656, 4096): ((64, 64, "default"), (256, 256, "default")),
    ("w4a8", 6656, 19968): ((16, 16, "default"),),
    ("w4a8", 8704, 6656): ((64, 128, "default"),),
    ("w4a8", 19968, 6656): (
        (16, 16, "default"),
        (32, 32, "default"),
        (64, 64, "ab_64x64_4x2_2p_gn4_h0"),
    ),
    ("w4a8", 39936, 6656): (
        (16, 16, "default"),
        (32, 32, "ab_32x128_2x4_2p_gn4_h2"),
        (128, 128, "ab_32x128_2x4_2p_gn4_h2"),
        (4096, 8192, "ab_64x128_2x4_1p_gn4_h0"),
    ),
}


def gfx1100_winner_ranges(kind, n, k):
    return _GFX1100_V3_WINNERS.get((kind, n, k), ())


def pick_gfx1100_v3(kind, m, n, k):
    for lo, hi, name in gfx1100_winner_ranges(kind, n, k):
        if lo <= m <= hi:
            if name == "default":
                pick = (
                    pick_gfx11_v3_w4a8_config
                    if kind == "w4a8"
                    else pick_gfx11_v3_swiglu_config
                )
                return pick(m, n, k, is_strix=False)
            sweep = (
                GFX11_V3_W4A8_LARGEM_SWEEP
                if kind == "w4a8"
                else GFX11_V3_SWIGLU_LARGEM_SWEEP
            )
            return dict(sweep)[name]
    return None


def pick_gfx11_v3_w4a8_config(
    m: int, n: int, k: int, *, is_strix: bool
) -> Gfx11V3StreamConfig | Gfx11V3AbIu4Config:
    """Select optimal v3 W4A8 schedule for Strix Halo (40 CU) or 7900 XTX (96 CU).

    Uses strictly open-ended range buckets (never exact-M dicts) so `M=4096`
    and `M=8192+` prefill batches always inherit the optimal tile and LDS cap.
    """
    if m <= 16:
        if is_strix:
            w_hint = 2 if (n >= 16384 or k >= 19968) else 0
            cap = 48 if n >= 16384 else 0
            return Gfx11V3StreamConfig(
                waves_n=4, persistent_wgs=80, w_hint=w_hint, lds_cap_kb=cap
            )
        return Gfx11V3StreamConfig(
            waves_n=4, persistent_wgs=192, w_hint=0, lds_cap_kb=0
        )

    w_hint = 2 if (is_strix and (n >= 16384 or k >= 19968)) else 0
    if m <= 32:
        return Gfx11V3AbIu4Config(32, 128, 2, 4, True, 4, w_hint, 0)
    if m <= 96:
        if n <= 16384:
            return Gfx11V3AbIu4Config(64, 64, 4, 2, True, 4, w_hint, 0)
        return Gfx11V3AbIu4Config(64, 128, 2, 4, False, 4, w_hint, 0)
    # M >= 97 (c64 M=128 & prefill M=256..8192+):
    if n <= 16384:
        cap = 48 if (is_strix and m >= 1024 and k >= 19968) else 0
        return Gfx11V3AbIu4Config(64, 64, 4, 2, True, 4, w_hint, cap)
    cap = 32 if (is_strix and m >= 1024) else 0
    return Gfx11V3AbIu4Config(64, 128, 2, 4, False, 4, w_hint, cap)


def pick_gfx11_v3_swiglu_config(
    m: int, n: int, k: int, *, is_strix: bool
) -> Gfx11V3StreamConfig | Gfx11V3SwiGluAbConfig:
    """Select optimal v3 Fused SwiGLU schedule for Strix Halo or 7900 XTX."""
    if m <= 16:
        if is_strix:
            return Gfx11V3StreamConfig(
                waves_n=4, persistent_wgs=80, w_hint=2, lds_cap_kb=48
            )
        return Gfx11V3StreamConfig(
            waves_n=4, persistent_wgs=192, w_hint=0, lds_cap_kb=0
        )
    w_hint = 2 if is_strix else 0
    if m <= 48:
        return Gfx11V3SwiGluAbConfig(32, 64, 2, 4, True, 4, w_hint, 0)
    cap = 32 if (is_strix and m >= 1024) else 0
    return Gfx11V3SwiGluAbConfig(64, 64, 4, 2, False, 4, w_hint, cap)


# ---------------------------------------------------------------------------
# Public Entrypoints & Startup Warmup (0 Late JIT Guarantee!)
# ---------------------------------------------------------------------------


def gfx11_v3_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: Gfx11V3StreamConfig | Gfx11V3AbIu4Config | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> torch.Tensor:
    """Execute v3 W4A8 matmul on `gfx1151` (Strix Halo) / `gfx1100` (7900 XTX)."""
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y

    is_strix = _is_strix_device(qx.device)
    cfg = config or pick_gfx11_v3_w4a8_config(m, n, k, is_strix=is_strix)
    seg_parts = _seg_parts_for_n(n)
    arch = _arch_name(qx.device)

    if isinstance(cfg, Gfx11V3StreamConfig):
        assert m <= 16, f"Gfx11V3StreamConfig requires M <= 16, got {m}"
        launch, static_lds = _get_gfx11_v3_npanel_w4a8_launcher(
            k, cfg.waves_n, seg_parts, cfg.w_hint, _mutant=_mutant
        )
        n_panels = (n + cfg.bn - 1) // cfg.bn
        num_wgs = min(n_panels, cfg.persistent_wgs)
        cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
        extra_smem = _extra_smem_bytes(static_lds, cap)
        key = ("v3_npanel_w4a8", arch, k, cfg.waves_n, seg_parts, cfg.w_hint, _mutant)
        _run_v3(
            key,
            launch,
            (
                qx.reshape(-1).view(torch.int32),
                xs.reshape(-1),
                sx.reshape(-1),
                qw.reshape(-1).view(torch.int32),
                ws.reshape(-1).view(torch.int32),
                off.reshape(-1).view(torch.int32),
                y.reshape(-1),
            ),
            (int(m), int(n), int(n_panels), int(num_wgs), int(extra_smem), _stream(qx)),
        )
        return y

    qp, sf = gfx11_v3_planes(qx, xs, sx)
    launch, static_lds = _get_gfx11_v3_ab_iu4_launcher(
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        seg_parts,
        cfg.both_planes,
        cfg.group_n,
        cfg.w_hint,
        _mutant=_mutant,
    )
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
    extra_smem = _extra_smem_bytes(static_lds, cap)
    key = (
        "v3_ab_iu4",
        arch,
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        seg_parts,
        cfg.both_planes,
        cfg.group_n,
        cfg.w_hint,
        _mutant,
    )
    _run_v3(
        key,
        launch,
        (
            qp.reshape(-1).view(torch.int32),
            sf.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1),
            off.reshape(-1),
            y.reshape(-1),
        ),
        (
            int(m),
            int(n),
            int(blocks_m),
            int(blocks_n),
            int(blocks_m * blocks_n),
            int(extra_smem),
            _stream(qx),
        ),
    )
    return y


def gfx11_v3_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, peak_tiles = tile_peaks.shape
    out = torch.empty((m, 1), dtype=torch.float32, device=tile_peaks.device)
    if m == 0:
        return out
    launch = _get_reduce_peaks_launcher()
    key = ("v3_reduce_peaks", _arch_name(tile_peaks.device))
    _run_v3(
        key,
        launch,
        (tile_peaks.reshape(-1), out.reshape(-1)),
        (int(m), int(peak_tiles), _stream(tile_peaks)),
    )
    return out


def gfx11_v3_peak_act_quant(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    *,
    groups_per_wg: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = h_out.shape
    groups = k // GROUP
    qx = torch.empty((m, k), dtype=torch.int8, device=h_out.device)
    xs = torch.empty((m,), dtype=torch.float32, device=h_out.device)
    sx = torch.empty((m, groups), dtype=torch.int32, device=h_out.device)
    if m == 0:
        return qx, xs, sx
    gpw = groups_per_wg if groups_per_wg is not None else (2 if groups >= 32 else 1)
    launch = _get_peak_quant_launcher(k, gpw, _mutant=_mutant)
    grid_g = (groups + gpw - 1) // gpw
    key = ("v3_peak_quant", _arch_name(h_out.device), k, gpw, _mutant)
    _run_v3(
        key,
        launch,
        (
            h_out.reshape(-1),
            peaks.reshape(-1),
            qx.reshape(-1),
            xs.reshape(-1),
            sx.reshape(-1),
        ),
        (int(peaks.shape[1]), int(grid_g), int(m), _stream(h_out)),
    )
    return qx, xs, sx


def gfx11_v3_w4a8_swiglu_quant(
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
    config: Gfx11V3StreamConfig | Gfx11V3SwiGluAbConfig | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute v3 Fused `gate_up` W4A8 SwiGLU + exact INT8 quant on GFX11."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )

    is_strix = _is_strix_device(qx.device)
    cfg = config or pick_gfx11_v3_swiglu_config(m, n, k, is_strix=is_strix)
    seg_parts = _seg_parts_for_n(n)
    arch = _arch_name(qx.device)
    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    quant_mut = _mutant if _mutant == "rcp_div" else None
    gemm_mut = _mutant if _mutant != "rcp_div" else None

    if isinstance(cfg, Gfx11V3StreamConfig):
        assert m <= 16
        launch, static_lds = _get_gfx11_v3_npanel_swiglu_launcher(
            k,
            cfg.waves_n,
            seg_parts,
            cfg.w_hint,
            single_round=single_round,
            _mutant=gemm_mut,
        )
        n_panels = (half_n + cfg.bn - 1) // cfg.bn
        num_wgs = min(n_panels, cfg.persistent_wgs)
        tile_peaks = torch.empty((m, num_wgs), dtype=torch.float32, device=qx.device)
        cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
        extra_smem = _extra_smem_bytes(static_lds, cap)
        key = (
            "v3_npanel_swiglu",
            arch,
            k,
            cfg.waves_n,
            seg_parts,
            cfg.w_hint,
            single_round,
            gemm_mut,
        )
        _run_v3(
            key,
            launch,
            (
                qx.reshape(-1).view(torch.int32),
                xs.reshape(-1),
                sx.reshape(-1),
                qw.reshape(-1).view(torch.int32),
                ws.reshape(-1).view(torch.int32),
                off.reshape(-1).view(torch.int32),
                h_out.reshape(-1),
                tile_peaks.reshape(-1),
            ),
            (int(m), int(n), int(n_panels), int(num_wgs), int(extra_smem), _stream(qx)),
        )
    else:
        qp, sf = gfx11_v3_planes(qx, xs, sx)
        launch, static_lds = _get_gfx11_v3_swiglu_ab_iu4_launcher(
            k,
            cfg.bm,
            cfg.bn_out,
            cfg.waves_m,
            cfg.waves_n,
            seg_parts,
            cfg.both_planes,
            cfg.group_n,
            cfg.w_hint,
            single_round=single_round,
            _mutant=gemm_mut,
        )
        blocks_m = (m + cfg.bm - 1) // cfg.bm
        blocks_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
        tile_peaks = torch.empty((m, blocks_n), dtype=torch.float32, device=qx.device)
        cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
        extra_smem = _extra_smem_bytes(static_lds, cap)
        key = (
            "v3_swiglu_ab_iu4",
            arch,
            k,
            cfg.bm,
            cfg.bn_out,
            cfg.waves_m,
            cfg.waves_n,
            seg_parts,
            cfg.both_planes,
            cfg.group_n,
            cfg.w_hint,
            single_round,
            gemm_mut,
        )
        _run_v3(
            key,
            launch,
            (
                qp.reshape(-1).view(torch.int32),
                sf.reshape(-1),
                qw.reshape(-1).view(torch.int32),
                ws.reshape(-1).view(torch.int32),
                off.reshape(-1).view(torch.int32),
                h_out.reshape(-1),
                tile_peaks.reshape(-1),
            ),
            (
                int(m),
                int(n),
                int(blocks_m),
                int(blocks_n),
                int(blocks_m * blocks_n),
                int(extra_smem),
                _stream(qx),
            ),
        )

    if parallel:
        if (
            peak_gather is None
            and quant_mut is None
            and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR
        ):
            from .rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_reduce_peak_quant,
            )

            fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
            if fused_res is not None:
                return fused_res
        local_peaks = gfx11_v3_reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        return gfx11_v3_peak_act_quant(h_out, global_peaks, _mutant=quant_mut)
    return gfx11_v3_peak_act_quant(h_out, tile_peaks, _mutant=quant_mut)


def warm_up_gfx11_v3(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile every reachable v3 W4A8 kernel for `(N, K)` (0 late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    strix = _is_strix_device(device)
    rows = (
        (16, 32, 64, 128)
        if strix
        else sorted(
            {m for lo, hi, _ in gfx1100_winner_ranges("w4a8", n, k) for m in (lo, hi)}
        )
    )
    for m in rows:
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        cfg = None if strix else pick_gfx1100_v3("w4a8", m, n, k)
        gfx11_v3_w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_gfx11_v3_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_round: bool = False,
) -> None:
    """Precompile every reachable v3 Fused SwiGLU kernel for `(N, K)` (0 late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    device = qw.device
    strix = _is_strix_device(device)
    rows = (
        (16, 32, 64)
        if strix
        else sorted(
            {m for lo, hi, _ in gfx1100_winner_ranges("swiglu", n, k) for m in (lo, hi)}
        )
    )
    for m in rows:
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        gfx11_v3_w4a8_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=single_round,
            parallel=parallel,
            config=None if strix else pick_gfx1100_v3("swiglu", m, n, k),
            peak_gather=(lambda lp: torch.cat([lp, lp], dim=-1)) if parallel else None,
        )


_GFX1151_W4A8_WINNERS = {
    (1, 6656, 4096): "npanel_bn64_80w_h2_c48",
    (1, 8704, 6656): "npanel_bn64_80w_h2_c48",
    (16, 6656, 19968): "npanel_bn64_80w_h2_c48",
    (64, 6656, 19968): "ab_32x128_2x4_2p_gn4_h2",
    (64, 39936, 6656): "ab_64x128_2x4_1p_gn4_h0",
    (128, 6656, 4096): "ab_64x64_4x2_2p_gn4_h0",
    (128, 6656, 19968): "ab_64x64_4x2_2p_gn4_h2",
    (128, 39936, 6656): "ab_32x128_2x4_2p_gn4_h2",
}


_GFX1151_SWIGLU_WINNERS = {}


def gfx1151_winner_config(name: str, m: int, *, swiglu: bool = False):
    if name == "default":
        return None
    if swiglu:
        options = GFX11_V3_SWIGLU_LARGEM_SWEEP
    elif m <= 16:
        options = GFX11_V3_W4A8_M16_SWEEP
    else:
        options = GFX11_V3_W4A8_LARGEM_SWEEP
    return dict(options)[name]
