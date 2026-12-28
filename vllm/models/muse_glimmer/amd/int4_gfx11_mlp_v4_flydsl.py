# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ultra-BW Pure Native FlyDSL 0.5.5 W4A8 MLP v4 for GFX1151 & GFX1100.

Targets Strix Halo (`gfx1151`, 40 CUs, LPDDR5X) and RX 7900 XTX (`gfx1100`,
96 CUs, GDDR6) across `M = 1..128+` (TP1 and TP2 `N/2, K/2` shapes) with:
  - 100% Pure Native FlyDSL 0.5.5 (ZERO HIP C++, ZERO Triton, ZERO inline asm,
    ZERO disk weight repacking — exact `int4_rdna3.pack()` layout).
  - Hard RDNA3/3.5 ISA invariants: `sMax <= 128`, `b256 == 0`,
    `permlanex16 == 0`, `0` VGPR/SGPR spills, `0` private/scratch bytes,
    `0` K-loop `vmcnt(0)` stalls.
  - ZERO `planes` kernel launch / `qp`/`sf` global memory round-trip: splits
    INT8 `qx -> (hi_s4, lo_u4)` nibbles on-the-fly in registers inside the
    cooperative LDS loader (and direct register loader for `split_k=4`),
    feeding A/B-swapped `v_wmma_i32_16x16x16_iu4` directly (`0` unpack VALU,
    `0` `permlanex16`, `<= 96` VGPRs = `16 w/SIMD` occupancy).
  - `both_planes = True` ALWAYS on 2D A+B LDS tiles (`1x` weight read from
    DRAM/MALL, `2` barriers/group at `K_STAGE=128`, SMEM `s_buffer_load_b128`
    for `ws`/`off`, coalesced `buffer_store_b128` epilogue, 1-shuffle row-peak
    reduction, and scalar-peak `v4_peak_act_quant`).
  - ROCm/plasm PR #144 anti-bandwidth-collapse persistent CU-aligned N-panels
    (with runtime `persistent_wgs` & `lds_cap_kb`) + barrier-free intra-WG
    `split_k=4` for narrow deep-K shapes (`down_proj` `6656 x 19968` / `9984`).
  - Strict cached `CompiledFunction` dispatch (`retraces == 0`, `0` late JIT).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm import envs

GROUP = 256
_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000

_builders: dict[tuple, tuple[Callable, int]] = {}
_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter: list[int] = [0]
_spec_cache: tuple[str, tuple[tuple, ...]] | None = None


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
# Pure Native FlyDSL 0.5.5 Low-Level Primitives (0 asm, 0 b256, 0 permlane)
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


def _uniform_u32(v) -> fx.Uint32:
    return fx.Uint32(
        llvm.call_intrinsic(
            _ty("i32"),
            "llvm.amdgcn.readfirstlane.i32",
            [_raw(fx.Uint32(v))],
            [],
            [],
        )
    )


def _uniform_i32(v) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(
            _ty("i32"),
            "llvm.amdgcn.readfirstlane.i32",
            [_raw(fx.Int32(v))],
            [],
            [],
        )
    )


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _sload8(ptr, dw_offset):
    """Load 16 FP16 factors via two FlyDSL 0.5.5 `s_buffer_load_b128` (0 b256)."""
    off = _uniform_i32(dw_offset)
    lo = fx.rocdl.s_buffer_load(ptr, off, count=4)
    hi = fx.rocdl.s_buffer_load(ptr, _uniform_i32(off + fx.Int32(4)), count=4)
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


def _sload1(ptr, dw_offset) -> fx.Int32:
    """Single 32-bit scalar buffer load (`s_buffer_load_b32`)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=1))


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


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _bpermute_xor16_i32(val_i32, lane_u32):
    """Cross-half lane exchange via `ds_bpermute_b32` (`permlanex16 == 0`)."""
    addr = (fx.Uint32(lane_u32) ^ fx.Uint32(16)) * fx.Uint32(4)
    return fx.Int32(
        llvm.call_intrinsic(
            _ty("i32"), "llvm.amdgcn.ds.bpermute", [_raw(addr), _raw(val_i32)], [], []
        )
    )


def _bpermute_xor16_f32(val_f32, lane_u32):
    """Cross-half FP32 lane exchange via `ds_bpermute_b32` (`permlanex16 == 0`)."""
    bits = llvm.bitcast(_ty("i32"), _raw(val_f32))
    exch = _bpermute_xor16_i32(bits, lane_u32)
    return fx.Float32(llvm.bitcast(_ty("f32"), _raw(exch)))


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _wmma_iu4_wx(w_a, x_b, acc, signed_x: bool):
    """GFX11 A/B-swapped 16x16x16 IU4 WMMA (`A = W u4`, `B = X s4/u4`).

    Lane `l` (`sub = l % 16`, `half = l // 16`) holds activation row `sub`
    and, in slot `v` (`0..7`), output column `2 * v + half`.
    ZERO weight unpack, ZERO `permlanex16`!
    """
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=signed_x, clamp=False
    )


def _pair_v2(v4, idx: int):
    return llvm.shufflevector(_vec(2, "i32"), v4, v4, [2 * idx, 2 * idx + 1])


def _zeros_v8_i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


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


def _select_f16_from_word(word_i32, odd):
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _swiglu_bf16(g_acc, u_acc, xs_v, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna3.w4a8()` + `fuse_mlp_flydsl`."""
    g_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(g_acc) * xs_v)))
    u_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(u_acc) * xs_v)))
    exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf16)))
    act = g_bf16 / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
    h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf16))
    return h_raw, _f32(h_raw)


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


def _save_words8(rmem, offset: int, words8):
    for j in range_constexpr(8):
        rmem[offset + j] = fx.Int32(words8[j])


def _load_words8(rmem, offset: int):
    return tuple(fx.Int32(rmem[offset + j]) for j in range_constexpr(8))


def _share_u32(groups: int, part, parts: int):
    """Exact group `(first, count)` matching `int4_rdna3_kernels._share`."""
    u32 = fx.Uint32
    if parts == 1:
        return u32(0), u32(groups)
    short, extra = divmod(groups, parts)
    first = part * u32(short) + _min_u32(part, u32(extra))
    more = (part < u32(extra)).select(u32(1), u32(0))
    return first, u32(short) + more


def _seg_parts(
    n: int,
    k: int,
    m: int | None = None,
    *,
    is_strix: bool = False,
) -> int:
    """Exact `int4_rdna3.w4a8()` FP32 segment count for `(N, K, M)`.

    Mirrors `int4_rdna3._split(n)` plus Strix prefill `M >= 512` single-chain
    reduction (`ends=(G-1,)`) when `VLLM_ROCM_GLIMMER_INT4_PREFILL=1` and
    `VLLM_ROCM_GLIMMER_STRIX_TILES=1`.
    """
    if n > 16384:
        return 1
    if (
        is_strix
        and m is not None
        and m >= 512
        and envs.VLLM_ROCM_GLIMMER_INT4_PREFILL
        and envs.VLLM_ROCM_GLIMMER_STRIX_TILES
        and (n, k) in ((8704, 6656), (6656, 4096), (6656, 19968))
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


def _extra_smem_bytes(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    return max(0, min(int(lds_cap_kb), 64) * 1024 - static_lds_bytes)


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device))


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


def _run_v4(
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


# ---------------------------------------------------------------------------
# Schedule Configs (D1 SwiGLU & D2 down_proj / W4A8)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gfx11MlpV4NPanelConfig:
    """Persistent CU-aligned N-panel pure-IU4 schedule (`1 <= M <= 32`).

    - `split_k == 1`: Double-buffered `X` LDS (on-the-fly nibble split) with
      `K_STAGE=64` weight register pipeline (`1` barrier per `GROUP=256`).
    - `split_k == 4` (W4A8 `seg_parts=4` only): Barrier-free K-loop intra-WG
      K-split (`0` K-loop LDS, `0` K-loop barriers, `416` panels @ `BN=16`!).
    """

    tiles_m: int = 1  # 1 (M <= 16) or 2 (17 <= M <= 32)
    waves_n: int = 4  # BN = 16 * waves_n
    split_k: int = 1  # 1 (LDS-X) or 4 (barrier-free intra-WG K-split, W4A8 only)
    persistent_wgs: int = 40  # 0 = full grid, else min(n_panels, persistent_wgs)
    w_hint: int = 2  # 2 = SLC streaming on Strix, 0 = cache-allocate
    lds_cap_kb: int = 0

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m

    @property
    def bn(self) -> int:
        return 16 * self.waves_n


@dataclass(frozen=True)
class Gfx11MlpV4AbConfig:
    """Zero-`planes` 2D wave-tiled A+B LDS A/B-swapped `iu4` (`M >= 17`).

    Always `both_planes=True` (`1x` weight load from DRAM/MALL!), splitting
    raw `qx -> (hi_s4, lo_u4)` on-the-fly in the cooperative LDS loader!
    """

    bm: int  # 32 or 64
    bn: int  # W4A8: 64 or 128; SwiGLU: bn_out in {32, 64}
    waves_m: int
    waves_n: int
    k_stage: int = 128  # 64 (4 bars/G) or 128 (2 bars/G)
    group_n: int = 4  # ROCm/plasm PR #144 N-panel MALL swizzle width
    w_hint: int = 0  # 0 = MALL-cached across M blocks, 2 = SLC streaming
    lds_cap_kb: int = 0


# ---------------------------------------------------------------------------
# Family 1A: `V4-NPANEL-IU4` W4A8 (`M = 1..32`, `split_k=1`, 0 permlanex16)
# ---------------------------------------------------------------------------


def _get_v4_npanel_w4a8_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    key = ("v4_npanel_w4a8", k, tiles_m, waves_n, seg_parts, w_hint, _mutant)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    X_CHUNKS = R * 16  # 16-byte chunks per group: 256 (M<=16) or 512 (M<=32)
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS
    PLANE_BYTES = R * 128  # 2048 B (M<=16) or 4096 B (M<=32) per nibble plane
    X_BUF_BYTES = 2 * PLANE_BYTES  # 4096 B or 8192 B
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(2 * X_BUF_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4
    CELLS = tiles_m * 8

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v4_npanel_w4a8_k{k}_m{R}_bn{16 * waves_n}"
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
        n_panels: fx.Int32,
        num_wgs: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        off_ptr = _buf_ptr(off)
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
        odd = _raw(half == u32(1))
        wave_n = _uniform_u32(tid >> u32(5))

        wg_id = u32(fx.block_idx.x)
        base_p = np_u // nw_u
        rem_p = np_u % nw_u
        p_start = wg_id * base_p + _min_u32(wg_id, rem_p)
        p_cnt = base_p + (wg_id < rem_p).select(u32(1), u32(0))

        # Cooperative 16B qx loader -> splits into (hi_v2, lo_v2) on-the-fly!
        x_voffs = []
        x_lds_offs = []
        for it in range_constexpr(X_ITERS):
            cid = tid + u32(it * THREADS)
            xr = cid >> u32(4)
            xk16 = cid & u32(15)
            rm_c = xr >> u32(4)
            row16 = xr & u32(15)
            b_c = xk16 >> u32(1)
            hk = xk16 & u32(1)
            src_r = _min_u32(xr, last_row)
            x_voffs.append(src_r * u32(k) + xk16 * u32(16))
            x_lds_offs.append(
                ((rm_c * u32(8) + b_c) * u32(16) + row16) * u32(16) + hk * u32(8)
            )

        sx_voffs = [
            _min_u32(u32(rm * 16) + sub, last_row) * u32(groups * 4)
            for rm in range_constexpr(tiles_m)
        ]
        # Move xs_vals load to epilogue to save VGPRs in K-loop.
        w_voff = sub * u32(16)

        def fetch_x(g_u):
            soff = g_u * u32(GROUP)
            return [
                _buf_load_v4(qx_rsrc, x_voffs[it], soff, 0)
                for it in range_constexpr(X_ITERS)
            ]

        def commit_x(buf_b: int, x_vecs):
            for it in range_constexpr(X_ITERS):
                v_hi, v_lo = _split_qx_v4_to_nibble_v2(x_vecs[it])
                off_lo = u32(buf_b) + x_lds_offs[it]
                llvm.store(v_hi, _gep(lds_ptr, off_lo), alignment=8)
                llvm.store(v_lo, _gep(lds_ptr, off_lo + u32(PLANE_BYTES)), alignment=8)

        def fetch_w_ks(w_soff_base, g_u, ks_const: int):
            soff = w_soff_base + g_u * u32(4096) + u32(ks_const * 1024)
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(bi * 512), soff, w_hint)
                for bi in range_constexpr(2)
            ]

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if len(ends) > 1 else 1, fx.Float32)
        w_q = fx.make_rmem_tensor(8, fx.Int32)  # 2 x v4i32 (K_STAGE=64)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)

        def run_group(
            w_soff_base, f_dw_base, g_u, lds_slot: int, part, total, w_q, x_q
        ):
            g_nxt1 = _min_u32(g_u + u32(1), g_last)
            g_nxt2 = _min_u32(g_u + u32(2), g_last)
            x_pend = _load_v4_list(x_q, 0, X_ITERS)

            ws_cur = _sload8(ws_ptr, f_dw_base + g_u * u32(16))
            of_cur = _sload8(off_ptr, f_dw_base + g_u * u32(16))
            sx_cur = [
                _buf_load_i32(sx_rsrc, sx_voffs[rm], g_u * u32(4), 0)
                for rm in range_constexpr(tiles_m)
            ]

            acc_hi = [_zeros_v8_i32() for _ in range(tiles_m)]
            acc_lo = [_zeros_v8_i32() for _ in range(tiles_m)]
            buf_base = u32(lds_slot * X_BUF_BYTES)

            for ks in range_constexpr(4):
                w_cur = _load_v4_list(w_q, 0, 2)
                if const_expr(ks < 3):
                    w_nxt = fetch_w_ks(w_soff_base, g_u, ks + 1)
                else:
                    w_nxt = fetch_w_ks(w_soff_base, g_nxt1, 0)
                fx.rocdl.sched_barrier(0)
                for bi in range_constexpr(2):
                    b_idx = 2 * ks + bi
                    wv = w_cur[bi]
                    w0 = _pair_v2(wv, 0)
                    w1 = _pair_v2(wv, 1)
                    for rm in range_constexpr(tiles_m):
                        x_off = buf_base + u32((rm * 8 + b_idx) * 256) + sub * u32(16)
                        xh = _load(_gep(lds_ptr, x_off), _vec(4, "i32"), 16)
                        xl = _load(
                            _gep(lds_ptr, x_off + u32(PLANE_BYTES)), _vec(4, "i32"), 16
                        )
                        acc_hi[rm] = _wmma_iu4_wx(w0, _pair_v2(xh, 0), acc_hi[rm], True)
                        acc_hi[rm] = _wmma_iu4_wx(w1, _pair_v2(xh, 1), acc_hi[rm], True)
                        acc_lo[rm] = _wmma_iu4_wx(
                            w0, _pair_v2(xl, 0), acc_lo[rm], False
                        )
                        acc_lo[rm] = _wmma_iu4_wx(
                            w1, _pair_v2(xl, 1), acc_lo[rm], False
                        )
                fx.rocdl.sched_barrier(0)
                _save_v4_list(w_q, 0, w_nxt)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in range_constexpr(tiles_m)
            ]
            for v in range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd)
                for rm in range_constexpr(tiles_m):
                    comb = (
                        (u32(_at(acc_hi[rm], v)) << u32(4))
                        + u32(_MAGIC_BITS)
                        + u32(_at(acc_lo[rm], v))
                    )
                    dot_f = fx.Float32(
                        llvm.bitcast(_ty("f32"), _raw(comb))
                    ) - fx.Float32(_MAGIC)
                    cell = rm * 8 + v
                    part[cell] = _fma(
                        w_sc, _fma(z_of, sx_f[rm], dot_f), fx.Float32(part[cell])
                    )

            if const_expr(len(ends) > 1):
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

            fx.rocdl.sched_barrier(0)
            commit_x((lds_slot ^ 1) * X_BUF_BYTES, x_pend)
            _save_v4_list(x_q, 0, fetch_x(g_nxt2))
            if const_expr(not no_bar_mut):
                _lds_barrier()

        for p_i in range(fx.Int32(_raw(p_cnt))):
            panel = p_start + u32(_raw(p_i))
            raw_t16 = panel * u32(waves_n) + wave_n
            tile_ok = raw_t16 < max_tiles16
            tile16 = _min_u32(raw_t16, max_tiles16 - u32(1))
            strip32 = tile16 >> u32(1)
            sub16 = tile16 & u32(1)

            w_soff_base = strip32 * u32(16 * k) + sub16 * u32(256)
            f_dw_base = strip32 * u32(groups * 16) + sub16 * u32(8)

            part.fill(0.0)
            total.fill(0.0)

            x0 = fetch_x(u32(0))
            w0 = fetch_w_ks(w_soff_base, u32(0), 0)
            x1 = fetch_x(_min_u32(u32(1), g_last))
            fx.rocdl.sched_barrier(0)
            commit_x(0, x0)
            _save_v4_list(w_q, 0, w0)
            _save_v4_list(x_q, 0, x1)
            if const_expr(not no_bar_mut):
                _lds_barrier()

            pairs = g_eff // 2
            for ps in range(pairs):
                g0 = u32(_raw(ps)) * u32(2)
                run_group(w_soff_base, f_dw_base, g0, 0, part, total, w_q, x_q)
                run_group(w_soff_base, f_dw_base, g0 + u32(1), 1, part, total, w_q, x_q)
            if const_expr((g_eff & 1) != 0):
                run_group(
                    w_soff_base, f_dw_base, u32(g_eff - 1), 0, part, total, w_q, x_q
                )

            # Coalesced 16B BF16 epilogue reusing LDS!
            res = total if len(ends) > 1 else part
            wave_lds = wave_n * u32(R * 32)
            for rm in range_constexpr(tiles_m):
                r_loc = u32(rm * 16) + sub
                row_lds = wave_lds + r_loc * u32(32)
                xs_v = fx.Float32(
                    _load(
                        _gep(xs_base, _min_u32(r_loc, last_row) * u32(4)), _ty("f32"), 4
                    )
                )
                for v in range_constexpr(8):
                    bf = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(res[rm * 8 + v]) * xs_v)
                    )
                    col_t = u32(2 * v) + half
                    llvm.store(bf, _gep(lds_ptr, row_lds + col_t * u32(2)), alignment=2)
            if const_expr(not no_bar_mut):
                _lds_barrier()

            ep_row_t = lane >> u32(1)
            ep_hc = lane & u32(1)
            col_b = (tile16 * u32(16) + ep_hc * u32(8)) * u32(2)
            for rm in range_constexpr(tiles_m):
                r_loc = u32(rm * 16) + ep_row_t
                v4_bf = _load(
                    _gep(lds_ptr, wave_lds + r_loc * u32(32) + ep_hc * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                if (r_loc < m_u) & tile_ok:
                    _buf_store_v4(
                        v4_bf, y_rsrc, r_loc * (n_u * u32(2)) + col_b, fx.Int32(0)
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
# Family 1B: `V4-NPANEL-SPLITK4-IU4` (`M = 1..32`, `seg_parts=4`, 0 K-bar!)
# ---------------------------------------------------------------------------


def _get_v4_npanel_splitk4_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Barrier-free K-loop persistent intra-WG SPLIT_K=4 pure-IU4 W4A8.

    Targets narrow deep-K `seg_parts=4` projections (`down_proj` `6656 x 19968`
    & TP2 `6656 x 9984`, `qkv`, `o_proj`):
      - `waves_n=1` (`BN=16`, 4 waves = 128 thr) -> `416` panels for `N=6656`!
      - `0` K-loop LDS, `0` K-loop barriers, `0` `permlanex16`, `0` `b256`!
      - Exact left-to-right `(((s0 + s1) + s2) + s3)` reduction (`diff_bytes=0`).
    """
    key = ("v4_npanel_sk4", k, tiles_m, waves_n, w_hint, _mutant)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    R = 16 * tiles_m
    SPLIT = 4
    THREADS = 32 * waves_n * SPLIT
    CELLS = tiles_m * 8
    RED_BYTES = waves_n * SPLIT * CELLS * 32 * 4
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(RED_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"gfx11_v4_sk4_w4a8_k{k}_m{R}_bn{16 * waves_n}_h{w_hint}{mut_tag}"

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
        ws_ptr = _buf_ptr(ws)
        off_ptr = _buf_ptr(off)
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
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        sp = wave & u32(3)
        wave_n = wave >> u32(2)

        wg_id = u32(fx.block_idx.x)
        base_p = np_u // nw_u
        rem_p = np_u % nw_u
        p_start = wg_id * base_p + _min_u32(wg_id, rem_p)
        p_cnt = base_p + (wg_id < rem_p).select(u32(1), u32(0))

        first_g, cnt_g = _share_u32(groups, sp, SPLIT)
        g_end = first_g + cnt_g - u32(1)

        qx_voffs = [
            _min_u32(u32(rm * 16) + sub, last_row) * u32(k)
            for rm in range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min_u32(u32(rm * 16) + sub, last_row) * u32(groups * 4)
            for rm in range_constexpr(tiles_m)
        ]
        xs_vals = [
            fx.Float32(
                _load(
                    _gep(xs_base, _min_u32(u32(rm * 16) + sub, last_row) * u32(4)),
                    _ty("f32"),
                    4,
                )
            )
            for rm in range_constexpr(tiles_m)
        ]
        w_voff = sub * u32(16)

        def fetch_w_ks(w_soff_base, g_u, ks_const: int):
            soff = w_soff_base + g_u * u32(4096) + u32(ks_const * 1024)
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(bi * 512), soff, w_hint)
                for bi in range_constexpr(2)
            ]

        def fetch_qx_ks(g_u, ks_const: int):
            soff = g_u * u32(GROUP) + u32(ks_const * 64)
            return [
                [
                    _buf_load_v4(qx_rsrc, qx_voffs[rm] + u32(j * 16), soff, 0)
                    for j in range_constexpr(4)
                ]
                for rm in range_constexpr(tiles_m)
            ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        w_q = fx.make_rmem_tensor(8, fx.Int32)

        for p_i in range(fx.Int32(_raw(p_cnt))):
            panel = p_start + u32(_raw(p_i))
            raw_t16 = panel * u32(waves_n) + wave_n
            tile_ok = raw_t16 < max_tiles16
            tile16 = _min_u32(raw_t16, max_tiles16 - u32(1))
            strip32 = tile16 >> u32(1)
            sub16 = tile16 & u32(1)

            w_soff_base = strip32 * u32(16 * k) + sub16 * u32(256)
            f_dw_base = strip32 * u32(groups * 16) + sub16 * u32(8)

            part.fill(0.0)
            _save_v4_list(w_q, 0, fetch_w_ks(w_soff_base, first_g, 0))

            for step in range(fx.Int32(_raw(cnt_g))):
                g_u = first_g + u32(_raw(step))
                g_nxt = _min_u32(g_u + u32(1), g_end)

                ws_cur = _sload8(ws_ptr, f_dw_base + g_u * u32(16))
                of_cur = _sload8(off_ptr, f_dw_base + g_u * u32(16))
                sx_cur = [
                    _buf_load_i32(sx_rsrc, sx_voffs[rm], g_u * u32(4), 0)
                    for rm in range_constexpr(tiles_m)
                ]

                acc_hi = [_zeros_v8_i32() for _ in range(tiles_m)]
                acc_lo = [_zeros_v8_i32() for _ in range(tiles_m)]

                for ks in range_constexpr(3 if drop_k_mut else 4):
                    w_cur = _load_v4_list(w_q, 0, 2)
                    qx_cur = fetch_qx_ks(g_u, ks)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(ks < 3):
                        w_nxt = fetch_w_ks(w_soff_base, g_u, ks + 1)
                    else:
                        w_nxt = fetch_w_ks(w_soff_base, g_nxt, 0)
                    fx.rocdl.sched_barrier(0)

                    for bi in range_constexpr(2):
                        wv = w_cur[bi]
                        w0 = _pair_v2(wv, 0)
                        w1 = _pair_v2(wv, 1)
                        for rm in range_constexpr(tiles_m):
                            h0, l0 = _split_qx_v4_to_nibble_v2(qx_cur[rm][2 * bi])
                            h1, l1 = _split_qx_v4_to_nibble_v2(qx_cur[rm][2 * bi + 1])
                            acc_hi[rm] = _wmma_iu4_wx(w0, h0, acc_hi[rm], True)
                            acc_hi[rm] = _wmma_iu4_wx(w1, h1, acc_hi[rm], True)
                            acc_lo[rm] = _wmma_iu4_wx(w0, l0, acc_lo[rm], False)
                            acc_lo[rm] = _wmma_iu4_wx(w1, l1, acc_lo[rm], False)
                    fx.rocdl.sched_barrier(0)
                    _save_v4_list(w_q, 0, w_nxt)

                sx_f = [
                    fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                    for rm in range_constexpr(tiles_m)
                ]
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[v], odd)
                    z_of = _select_f16_from_word(of_cur[v], odd)
                    for rm in range_constexpr(tiles_m):
                        comb = (
                            (u32(_at(acc_hi[rm], v)) << u32(4))
                            + u32(_MAGIC_BITS)
                            + u32(_at(acc_lo[rm], v))
                        )
                        dot_f = fx.Float32(
                            llvm.bitcast(_ty("f32"), _raw(comb))
                        ) - fx.Float32(_MAGIC)
                        cell = rm * 8 + v
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[rm], dot_f), fx.Float32(part[cell])
                        )

            # Reduce 4 K-split partials in exact order (((s0 + s1) + s2) + s3)!
            red_base = (
                wave_n * u32(SPLIT * CELLS * 32) + sp * u32(CELLS * 32) + lane
            ) * u32(4)
            for cell in range_constexpr(CELLS):
                llvm.store(
                    _raw(fx.Float32(part[cell])),
                    _gep(lds_ptr, red_base + u32(cell * 128)),
                    alignment=4,
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            if sp == u32(0):
                s0_base = (wave_n * u32(SPLIT * CELLS * 32) + lane) * u32(4)
                for cell in range_constexpr(CELLS):
                    acc_s = fx.Float32(part[cell])
                    for p_idx in range_constexpr(1, SPLIT):
                        other = fx.Float32(
                            _load(
                                _gep(
                                    lds_ptr,
                                    s0_base + u32((p_idx * CELLS + cell) * 128),
                                ),
                                _ty("f32"),
                                4,
                            )
                        )
                        acc_s = acc_s + other
                    part[cell] = acc_s
            if const_expr(not no_bar_mut):
                _lds_barrier()

            # Coalesced 16B BF16 epilogue by sp == 0 wave!
            wave_lds = wave_n * u32(R * 32)
            if sp == u32(0):
                for rm in range_constexpr(tiles_m):
                    r_loc = u32(rm * 16) + sub
                    row_lds = wave_lds + r_loc * u32(32)
                    xs_v = xs_vals[rm]
                    for v in range_constexpr(8):
                        bf = llvm.fptrunc(
                            _ty("bf16"), _raw(fx.Float32(part[rm * 8 + v]) * xs_v)
                        )
                        col_t = u32(2 * v) + half
                        llvm.store(
                            bf, _gep(lds_ptr, row_lds + col_t * u32(2)), alignment=2
                        )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            if sp == u32(0):
                ep_row_t = lane >> u32(1)
                ep_hc = lane & u32(1)
                col_b = (tile16 * u32(16) + ep_hc * u32(8)) * u32(2)
                for rm in range_constexpr(tiles_m):
                    r_loc = u32(rm * 16) + ep_row_t
                    v4_bf = _load(
                        _gep(lds_ptr, wave_lds + r_loc * u32(32) + ep_hc * u32(16)),
                        _vec(4, "i32"),
                        16,
                    )
                    if (r_loc < m_u) & tile_ok:
                        _buf_store_v4(
                            v4_bf, y_rsrc, r_loc * (n_u * u32(2)) + col_b, fx.Int32(0)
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
# Family 2: `V4-NPANEL-SWIGLU-IU4` (`M = 1..32`, Pure IU4, 0 permlanex16)
# ---------------------------------------------------------------------------


def _get_v4_npanel_swiglu_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Persistent CU-aligned N-panel pure-IU4 Fused `gate_up + SwiGLU` (`M<=32`).

    - Ping-pong contiguous single-matrix bursts (`gate` K=0..255 then `up` K=0..255)
      so `gate` and `up` DRAM streams NEVER interleave (ROCm/plasm + stx-12 fix).
    - Zero `permlanex16`, zero `_unpack_2words`, zero `b256`, zero inline asm,
      `<= 88-96` VGPRs (`16 w/SIMD` at `M<=16`), coalesced `buffer_store_b128`
      `h_out`, compact `[M, num_wgs]` `tile_peaks`.
    """
    key = (
        "v4_npanel_swiglu",
        k,
        tiles_m,
        waves_n,
        seg_parts,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    X_CHUNKS = R * 16
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS
    PLANE_BYTES = R * 128
    X_BUF_BYTES = 2 * PLANE_BYTES
    EP_PEAK_OFF = waves_n * R * 32
    EP_BYTES = EP_PEAK_OFF + waves_n * R * 4
    LDS_BYTES = max(2 * X_BUF_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4
    CELLS = tiles_m * 8

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    swap_mut = _mutant == "swap_gate_up"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v4_npanel_swiglu_k{k}_m{R}_bn{16 * waves_n}"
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
        ws_ptr = _buf_ptr(ws)
        off_ptr = _buf_ptr(off)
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
        odd = _raw(half == u32(1))
        wave_n = _uniform_u32(tid >> u32(5))

        wg_id = u32(fx.block_idx.x)
        base_p = np_u // nw_u
        rem_p = np_u % nw_u
        p_start = wg_id * base_p + _min_u32(wg_id, rem_p)
        p_cnt = base_p + (wg_id < rem_p).select(u32(1), u32(0))

        x_voffs = []
        x_lds_offs = []
        for it in range_constexpr(X_ITERS):
            cid = tid + u32(it * THREADS)
            xr = cid >> u32(4)
            xk16 = cid & u32(15)
            rm_c = xr >> u32(4)
            row16 = xr & u32(15)
            b_c = xk16 >> u32(1)
            hk = xk16 & u32(1)
            src_r = _min_u32(xr, last_row)
            x_voffs.append(src_r * u32(k) + xk16 * u32(16))
            x_lds_offs.append(
                ((rm_c * u32(8) + b_c) * u32(16) + row16) * u32(16) + hk * u32(8)
            )

        sx_voffs = [
            _min_u32(u32(rm * 16) + sub, last_row) * u32(groups * 4)
            for rm in range_constexpr(tiles_m)
        ]
        xs_vals = [
            fx.Float32(
                _load(
                    _gep(xs_base, _min_u32(u32(rm * 16) + sub, last_row) * u32(4)),
                    _ty("f32"),
                    4,
                )
            )
            for rm in range_constexpr(tiles_m)
        ]
        w_voff = sub * u32(16)

        def fetch_x(g_u):
            soff = g_u * u32(GROUP)
            return [
                _buf_load_v4(qx_rsrc, x_voffs[it], soff, 0)
                for it in range_constexpr(X_ITERS)
            ]

        def commit_x(buf_b: int, x_vecs):
            for it in range_constexpr(X_ITERS):
                v_hi, v_lo = _split_qx_v4_to_nibble_v2(x_vecs[it])
                off_lo = u32(buf_b) + x_lds_offs[it]
                llvm.store(v_hi, _gep(lds_ptr, off_lo), alignment=8)
                llvm.store(v_lo, _gep(lds_ptr, off_lo + u32(PLANE_BYTES)), alignment=8)

        def fetch_w_ks(base_s, g_u, ks_const: int):
            soff = base_s + g_u * u32(4096) + u32(ks_const * 1024)
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(bi * 512), soff, w_hint)
                for bi in range_constexpr(2)
            ]

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        wg_row_peaks = fx.make_rmem_tensor(tiles_m, fx.Float32)
        wg_row_peaks.fill(0.0)
        g_part = fx.make_rmem_tensor(CELLS, fx.Float32)
        u_part = fx.make_rmem_tensor(CELLS, fx.Float32)
        tot_sz = CELLS if len(ends) > 1 else 1
        g_total = fx.make_rmem_tensor(tot_sz, fx.Float32)
        u_total = fx.make_rmem_tensor(tot_sz, fx.Float32)
        w_q = fx.make_rmem_tensor(8, fx.Int32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)

        def run_swiglu_group(
            gw_base,
            uw_base,
            gf_dw,
            uf_dw,
            g_u,
            lds_slot: int,
            g_part,
            u_part,
            g_total,
            u_total,
            w_q,
            x_q,
        ):
            g_nxt1 = _min_u32(g_u + u32(1), g_last)
            g_nxt2 = _min_u32(g_u + u32(2), g_last)
            x_pend = _load_v4_list(x_q, 0, X_ITERS)

            gws = _sload8(ws_ptr, gf_dw + g_u * u32(16))
            gof = _sload8(off_ptr, gf_dw + g_u * u32(16))
            sx_cur = [
                _buf_load_i32(sx_rsrc, sx_voffs[rm], g_u * u32(4), 0)
                for rm in range_constexpr(tiles_m)
            ]

            buf_base = u32(lds_slot * X_BUF_BYTES)

            # Phase A: Pure contiguous gate(g) stream (4 x K64) -> prefetch up(g).
            g_hi = [_zeros_v8_i32() for _ in range(tiles_m)]
            g_lo = [_zeros_v8_i32() for _ in range(tiles_m)]
            for ks in range_constexpr(4):
                w_cur = _load_v4_list(w_q, 0, 2)
                if const_expr(ks < 3):
                    w_nxt = fetch_w_ks(gw_base, g_u, ks + 1)
                else:
                    w_nxt = fetch_w_ks(uw_base, g_u, 0)
                fx.rocdl.sched_barrier(0)
                for bi in range_constexpr(2):
                    b_idx = 2 * ks + bi
                    wv = w_cur[bi]
                    w0, w1 = _pair_v2(wv, 0), _pair_v2(wv, 1)
                    for rm in range_constexpr(tiles_m):
                        x_off = buf_base + u32((rm * 8 + b_idx) * 256) + sub * u32(16)
                        xh = _load(_gep(lds_ptr, x_off), _vec(4, "i32"), 16)
                        xl = _load(
                            _gep(lds_ptr, x_off + u32(PLANE_BYTES)), _vec(4, "i32"), 16
                        )
                        g_hi[rm] = _wmma_iu4_wx(w0, _pair_v2(xh, 0), g_hi[rm], True)
                        g_hi[rm] = _wmma_iu4_wx(w1, _pair_v2(xh, 1), g_hi[rm], True)
                        g_lo[rm] = _wmma_iu4_wx(w0, _pair_v2(xl, 0), g_lo[rm], False)
                        g_lo[rm] = _wmma_iu4_wx(w1, _pair_v2(xl, 1), g_lo[rm], False)
                fx.rocdl.sched_barrier(0)
                _save_v4_list(w_q, 0, w_nxt)

            # Dequantize gate(g) immediately so g_hi/g_lo free 16 VGPRs before Phase B!
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in range_constexpr(tiles_m)
            ]
            for v in range_constexpr(8):
                gw_s = _select_f16_from_word(gws[v], odd)
                gz_o = _select_f16_from_word(gof[v], odd)
                for rm in range_constexpr(tiles_m):
                    cell = rm * 8 + v
                    gc = (
                        (u32(_at(g_hi[rm], v)) << u32(4))
                        + u32(_MAGIC_BITS)
                        + u32(_at(g_lo[rm], v))
                    )
                    gd = fx.Float32(llvm.bitcast(_ty("f32"), _raw(gc))) - fx.Float32(
                        _MAGIC
                    )
                    g_part[cell] = _fma(
                        gw_s, _fma(gz_o, sx_f[rm], gd), fx.Float32(g_part[cell])
                    )

            # Phase B: Pure contiguous up(g) stream (4 x K64) -> prefetch gate(g+1).
            uws = _sload8(ws_ptr, uf_dw + g_u * u32(16))
            uof = _sload8(off_ptr, uf_dw + g_u * u32(16))
            u_hi = [_zeros_v8_i32() for _ in range(tiles_m)]
            u_lo = [_zeros_v8_i32() for _ in range(tiles_m)]
            for ks in range_constexpr(4):
                w_cur = _load_v4_list(w_q, 0, 2)
                if const_expr(ks < 3):
                    w_nxt = fetch_w_ks(uw_base, g_u, ks + 1)
                else:
                    w_nxt = fetch_w_ks(gw_base, g_nxt1, 0)
                fx.rocdl.sched_barrier(0)
                for bi in range_constexpr(2):
                    b_idx = 2 * ks + bi
                    wv = w_cur[bi]
                    w0, w1 = _pair_v2(wv, 0), _pair_v2(wv, 1)
                    for rm in range_constexpr(tiles_m):
                        x_off = buf_base + u32((rm * 8 + b_idx) * 256) + sub * u32(16)
                        xh = _load(_gep(lds_ptr, x_off), _vec(4, "i32"), 16)
                        u_hi[rm] = _wmma_iu4_wx(w0, _pair_v2(xh, 0), u_hi[rm], True)
                        u_hi[rm] = _wmma_iu4_wx(w1, _pair_v2(xh, 1), u_hi[rm], True)
                        xl = _load(
                            _gep(lds_ptr, x_off + u32(PLANE_BYTES)), _vec(4, "i32"), 16
                        )
                        u_lo[rm] = _wmma_iu4_wx(w0, _pair_v2(xl, 0), u_lo[rm], False)
                        u_lo[rm] = _wmma_iu4_wx(w1, _pair_v2(xl, 1), u_lo[rm], False)
                fx.rocdl.sched_barrier(0)
                _save_v4_list(w_q, 0, w_nxt)

            for v in range_constexpr(8):
                uw_s = _select_f16_from_word(uws[v], odd)
                uz_o = _select_f16_from_word(uof[v], odd)
                for rm in range_constexpr(tiles_m):
                    cell = rm * 8 + v
                    uc = (
                        (u32(_at(u_hi[rm], v)) << u32(4))
                        + u32(_MAGIC_BITS)
                        + u32(_at(u_lo[rm], v))
                    )
                    ud = fx.Float32(llvm.bitcast(_ty("f32"), _raw(uc))) - fx.Float32(
                        _MAGIC
                    )
                    u_part[cell] = _fma(
                        uw_s, _fma(uz_o, sx_f[rm], ud), fx.Float32(u_part[cell])
                    )

            if const_expr(len(ends) > 1):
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

            fx.rocdl.sched_barrier(0)
            commit_x((lds_slot ^ 1) * X_BUF_BYTES, x_pend)
            _save_v4_list(x_q, 0, fetch_x(g_nxt2))
            if const_expr(not no_bar_mut):
                _lds_barrier()

        for p_i in range(fx.Int32(_raw(p_cnt))):
            panel = p_start + u32(_raw(p_i))
            raw_gt16 = panel * u32(waves_n) + wave_n
            tile_ok = raw_gt16 < max_out_t16
            g_t16 = _min_u32(raw_gt16, max_out_t16 - u32(1))
            u_t16 = g_t16 + max_out_t16

            if const_expr(swap_mut):
                src_g, src_u = u_t16, g_t16
            else:
                src_g, src_u = g_t16, u_t16

            g_st32, g_sb16 = src_g >> u32(1), src_g & u32(1)
            u_st32, u_sb16 = src_u >> u32(1), src_u & u32(1)
            gw_base = g_st32 * u32(16 * k) + g_sb16 * u32(256)
            uw_base = u_st32 * u32(16 * k) + u_sb16 * u32(256)
            gf_dw = g_st32 * u32(groups * 16) + g_sb16 * u32(8)
            uf_dw = u_st32 * u32(groups * 16) + u_sb16 * u32(8)

            g_part.fill(0.0)
            u_part.fill(0.0)
            g_total.fill(0.0)
            u_total.fill(0.0)

            x0 = fetch_x(u32(0))
            gw0 = fetch_w_ks(gw_base, u32(0), 0)
            x1 = fetch_x(_min_u32(u32(1), g_last))
            fx.rocdl.sched_barrier(0)
            commit_x(0, x0)
            _save_v4_list(w_q, 0, gw0)
            _save_v4_list(x_q, 0, x1)
            if const_expr(not no_bar_mut):
                _lds_barrier()

            pairs = g_eff // 2
            for ps in range(pairs):
                g0 = u32(_raw(ps)) * u32(2)
                run_swiglu_group(
                    gw_base,
                    uw_base,
                    gf_dw,
                    uf_dw,
                    g0,
                    0,
                    g_part,
                    u_part,
                    g_total,
                    u_total,
                    w_q,
                    x_q,
                )
                run_swiglu_group(
                    gw_base,
                    uw_base,
                    gf_dw,
                    uf_dw,
                    g0 + u32(1),
                    1,
                    g_part,
                    u_part,
                    g_total,
                    u_total,
                    w_q,
                    x_q,
                )
            if const_expr((g_eff & 1) != 0):
                run_swiglu_group(
                    gw_base,
                    uw_base,
                    gf_dw,
                    uf_dw,
                    u32(g_eff - 1),
                    0,
                    g_part,
                    u_part,
                    g_total,
                    u_total,
                    w_q,
                    x_q,
                )

            g_res = g_total if len(ends) > 1 else g_part
            u_res = u_total if len(ends) > 1 else u_part
            wave_lds = wave_n * u32(R * 32)
            for rm in range_constexpr(tiles_m):
                r_loc = u32(rm * 16) + sub
                row_lds = wave_lds + r_loc * u32(32)
                xs_v = xs_vals[rm]
                row_pk = fx.Float32(0.0)
                for v in range_constexpr(8):
                    cell = rm * 8 + v
                    h_raw, h_val = _swiglu_bf16(
                        g_res[cell], u_res[cell], xs_v, single_round
                    )
                    col_t = u32(2 * v) + half
                    llvm.store(
                        h_raw, _gep(lds_ptr, row_lds + col_t * u32(2)), alignment=2
                    )
                    row_pk = fx.Float32(
                        llvm.intr_maxnum(_raw(row_pk), llvm.intr_fabs(_raw(h_val)))
                    )
                peer_pk = _bpermute_xor16_f32(row_pk, lane)
                row_pk = fx.Float32(llvm.intr_maxnum(_raw(row_pk), _raw(peer_pk)))
                row_pk = fx.Float32(
                    llvm.select(_raw(tile_ok), _raw(row_pk), _raw(fx.Float32(0.0)))
                )
                wg_row_peaks[rm] = fx.Float32(
                    llvm.intr_maxnum(_raw(fx.Float32(wg_row_peaks[rm])), _raw(row_pk))
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            ep_row_t = lane >> u32(1)
            ep_hc = lane & u32(1)
            col_b = (g_t16 * u32(16) + ep_hc * u32(8)) * u32(2)
            for rm in range_constexpr(tiles_m):
                r_loc = u32(rm * 16) + ep_row_t
                v4_bf = _load(
                    _gep(lds_ptr, wave_lds + r_loc * u32(32) + ep_hc * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                if (r_loc < m_u) & tile_ok:
                    _buf_store_v4(
                        v4_bf, h_rsrc, r_loc * (half_n * u32(2)) + col_b, fx.Int32(0)
                    )
            if const_expr(not no_bar_mut):
                _lds_barrier()

        # Reduce persistent WG's accumulated row peaks across waves -> [M, num_wgs].
        if half == u32(0):
            for rm in range_constexpr(tiles_m):
                r_loc = u32(rm * 16) + sub
                llvm.store(
                    _raw(fx.Float32(wg_row_peaks[rm])),
                    _gep(
                        lds_ptr, u32(EP_PEAK_OFF) + (wave_n * u32(R) + r_loc) * u32(4)
                    ),
                    alignment=4,
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()
        if (wave_n == u32(0)) & (half == u32(0)):
            for rm in range_constexpr(tiles_m):
                r_loc = u32(rm * 16) + sub
                p_acc = fx.Float32(
                    _load(
                        _gep(lds_ptr, u32(EP_PEAK_OFF) + r_loc * u32(4)), _ty("f32"), 4
                    )
                )
                for wn_j in range_constexpr(1, waves_n):
                    p_o = fx.Float32(
                        _load(
                            _gep(
                                lds_ptr,
                                u32(EP_PEAK_OFF) + (u32(wn_j * R) + r_loc) * u32(4),
                            ),
                            _ty("f32"),
                            4,
                        )
                    )
                    p_acc = fx.Float32(llvm.intr_maxnum(_raw(p_acc), _raw(p_o)))
                if r_loc < m_u:
                    llvm.store(
                        _raw(p_acc),
                        _gep(pk_base, (r_loc * nw_u + wg_id) * u32(4)),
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
# Family 3: `V4-AB-IU4-W4A8` (`M >= 17`, Zero-`planes`, `both_planes=True`!)
# ---------------------------------------------------------------------------


def _get_v4_ab_iu4_w4a8_launcher(
    k: int,
    bm: int,
    bn: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    seg_parts: int,
    group_n: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-`planes` 2D wave-tiled A+B LDS A/B-swapped `iu4` W4A8 (`M >= 17`).

    - Eliminates `planes` kernel + `qp`/`sf` global memory writes/reads!
    - ALWAYS `both_planes=True` (`1x` weight load from DRAM/MALL!).
    - `K_STAGE=128` -> ONLY `2` `s_barrier` per `GROUP=256`!
    - SMEM `s_buffer_load_b128` for `ws`/`off` (`0` VGPRs, `0` `b256`).
    - Coalesced `buffer_store_b128` epilogue reusing LDS!
    - ROCm/plasm PR #144 N-panel MALL swizzle (`group_n`).
    """
    key = (
        "v4_ab_iu4_w4a8",
        k,
        bm,
        bn,
        waves_m,
        waves_n,
        k_stage,
        seg_parts,
        group_n,
        w_hint,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k_stage in (64, 128)
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    K_STAGES_PER_G = GROUP // k_stage  # 4 (k_stage=64) or 2 (k_stage=128)
    B_BLOCKS = k_stage // 32  # 2 or 4 K32 blocks per stage
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    TN = bn // (16 * waves_n)
    assert TM == 1, "V4-AB-IU4 uses TM=1 for <= 96-112 VGPRs (12-16 w/SIMD)"
    CELLS = TN * 8
    N_A_TILES = bm // 16
    N_B_TILES = bn // 16

    # A: raw qx 16B chunks = bm * (k_stage / 16) -> split on-the-fly to (hi, lo).
    A_CHUNKS = bm * (k_stage // 16)
    B_CHUNKS = N_B_TILES * B_BLOCKS * 16  # 16B chunks of qw
    A_ITERS = (A_CHUNKS + THREADS - 1) // THREADS
    B_ITERS = (B_CHUNKS + THREADS - 1) // THREADS

    A_PLANE_BYTES = N_A_TILES * B_BLOCKS * 256  # half of A_BUF_BYTES
    A_BUF_BYTES = 2 * A_PLANE_BYTES  # bm * k_stage bytes
    B_BUF_BYTES = B_CHUNKS * 16  # bn * k_stage / 2 bytes
    STAGE_BYTES = A_BUF_BYTES + B_BUF_BYTES
    EP_BYTES = WAVES * TN * 512
    LDS_BYTES = max(2 * STAGE_BYTES, EP_BYTES)
    assert LDS_BYTES <= 64 * 1024, f"LDS overflow: {LDS_BYTES}"
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v4_ab_w4a8_k{k}_bm{bm}_bn{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_s{seg_parts}_gn{group_n}_h{w_hint}{mut_tag}"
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
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        off_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)
        xs_base = _base(xs)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_row = m_u - u32(1)
        max_tiles_n = n_u >> u32(4)

        # ROCm/plasm PR #144 N-panel MALL swizzle.
        blk = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = blk // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = blk - first_n * bm_cnt
        bn_idx = first_n + rem % width_n
        bm_idx = rem // width_n

        row0 = bm_idx * u32(bm)
        col_tile0 = bn_idx * u32(N_B_TILES)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        wave_m = wave // u32(waves_n)
        wave_n = wave % u32(waves_n)

        # Cooperative A loader: raw qx [bm, k_stage] -> [plane, rt, b, 16, 16B].
        K16_PER_STAGE = k_stage // 16  # 4 or 8
        a_voffs, a_lds_offs, a_guards = [], [], []
        for it in range_constexpr(A_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(A_ITERS * THREADS == A_CHUNKS):
                valid, c = None, idx
            else:
                valid = idx < u32(A_CHUNKS)
                c = _min_u32(idx, u32(A_CHUNKS - 1))
            xr = c // u32(K16_PER_STAGE)
            xk16 = c % u32(K16_PER_STAGE)
            rt_loc = xr >> u32(4)
            row16 = xr & u32(15)
            b_loc = xk16 >> u32(1)
            hk = xk16 & u32(1)
            src_r = _min_u32(row0 + xr, last_row)
            a_voffs.append(src_r * u32(k) + xk16 * u32(16))
            a_lds_offs.append(
                ((rt_loc * u32(B_BLOCKS) + b_loc) * u32(16) + row16) * u32(16)
                + hk * u32(8)
            )
            a_guards.append(valid)

        # Cooperative B loader: `qw` [N_B_TILES, B_BLOCKS, 16, 16B].
        b_soffs, b_voffs, b_lds_offs, b_guards = [], [], [], []
        for it in range_constexpr(B_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(B_ITERS * THREADS == B_CHUNKS):
                valid, c = None, idx
            else:
                valid = idx < u32(B_CHUNKS)
                c = _min_u32(idx, u32(B_CHUNKS - 1))
            ln = c & u32(15)
            b_loc = (c >> u32(4)) % u32(B_BLOCKS)
            ct_loc = (c >> u32(4)) // u32(B_BLOCKS)
            ct_g = _min_u32(col_tile0 + ct_loc, max_tiles_n - u32(1))
            st32 = ct_g >> u32(1)
            sb16 = ct_g & u32(1)
            b_soffs.append(_uniform_u32(st32 * u32(16 * k) + sb16 * u32(256)))
            b_voffs.append(b_loc * u32(512) + ln * u32(16))
            b_lds_offs.append(
                u32(A_BUF_BYTES)
                + ((ct_loc * u32(B_BLOCKS) + b_loc) * u32(16) + ln) * u32(16)
            )
            b_guards.append(valid)

        # Wave-uniform factor dword bases (`s_buffer_load_b128`, 0 VGPRs!).
        f_dw_bases, tile_oks, out_tiles = [], [], []
        for tn_i in range_constexpr(TN):
            raw_ct = col_tile0 + wave_n * u32(TN) + u32(tn_i)
            tile_oks.append(raw_ct < max_tiles_n)
            safe_ct = _min_u32(raw_ct, max_tiles_n - u32(1))
            out_tiles.append(safe_ct)
            f_dw_bases.append(
                (safe_ct >> u32(1)) * u32(groups * 16) + (safe_ct & u32(1)) * u32(8)
            )

        my_row = _min_u32(row0 + wave_m * u32(16) + sub, last_row)
        sx_voff = my_row * u32(groups * 4)

        a_rd_base = (wave_m * u32(B_BLOCKS * 16) + sub) * u32(16)
        b_rd_bases = [
            u32(A_BUF_BYTES)
            + ((wave_n * u32(TN) + u32(tn_i)) * u32(B_BLOCKS * 16) + sub) * u32(16)
            for tn_i in range_constexpr(TN)
        ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0.0)
        total = fx.make_rmem_tensor(CELLS if len(ends) > 1 else 1, fx.Float32)
        total.fill(0.0)

        a_q = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        b_q = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)

        def fetch_stage(g_u, ks_const: int):
            a_soff = g_u * u32(GROUP) + u32(ks_const * k_stage)
            b_add = g_u * u32(4096) + u32(ks_const * B_BLOCKS * 512)
            av = [
                _buf_load_v4(qx_rsrc, a_voffs[it], a_soff, 0)
                for it in range_constexpr(A_ITERS)
            ]
            bv = [
                _buf_load_v4(qw_rsrc, b_voffs[it], b_soffs[it] + b_add, w_hint)
                for it in range_constexpr(B_ITERS)
            ]
            return av, bv

        def commit_stage(slot_const: int, av, bv):
            sb = u32(slot_const * STAGE_BYTES)
            for it in range_constexpr(A_ITERS):
                v_hi, v_lo = _split_qx_v4_to_nibble_v2(av[it])
                off_p = sb + a_lds_offs[it]
                if a_guards[it] is None:
                    llvm.store(v_hi, _gep(lds_ptr, off_p), alignment=8)
                    llvm.store(
                        v_lo, _gep(lds_ptr, off_p + u32(A_PLANE_BYTES)), alignment=8
                    )
                else:
                    if a_guards[it]:
                        llvm.store(v_hi, _gep(lds_ptr, off_p), alignment=8)
                        llvm.store(
                            v_lo, _gep(lds_ptr, off_p + u32(A_PLANE_BYTES)), alignment=8
                        )
            for it in range_constexpr(B_ITERS):
                if b_guards[it] is None:
                    llvm.store(bv[it], _gep(lds_ptr, sb + b_lds_offs[it]), alignment=16)
                else:
                    if b_guards[it]:
                        llvm.store(
                            bv[it], _gep(lds_ptr, sb + b_lds_offs[it]), alignment=16
                        )

        def compute_slot(slot_const: int, acc_hi, acc_lo):
            sb = u32(slot_const * STAGE_BYTES)
            for b_loc in range_constexpr(B_BLOCKS):
                bo = u32(b_loc * 256)
                xh = _load(_gep(lds_ptr, sb + a_rd_base + bo), _vec(4, "i32"), 16)
                xl = _load(
                    _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_rd_base + bo),
                    _vec(4, "i32"),
                    16,
                )
                xh0, xh1 = _pair_v2(xh, 0), _pair_v2(xh, 1)
                xl0, xl1 = _pair_v2(xl, 0), _pair_v2(xl, 1)
                for tn_i in range_constexpr(TN):
                    bv = _load(
                        _gep(lds_ptr, sb + b_rd_bases[tn_i] + bo), _vec(4, "i32"), 16
                    )
                    w0, w1 = _pair_v2(bv, 0), _pair_v2(bv, 1)
                    acc_hi[tn_i] = _wmma_iu4_wx(w0, xh0, acc_hi[tn_i], True)
                    acc_hi[tn_i] = _wmma_iu4_wx(w1, xh1, acc_hi[tn_i], True)
                    acc_lo[tn_i] = _wmma_iu4_wx(w0, xl0, acc_lo[tn_i], False)
                    acc_lo[tn_i] = _wmma_iu4_wx(w1, xl1, acc_lo[tn_i], False)
                if const_expr(b_loc == 1):
                    fx.rocdl.sched_barrier(0)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        # Prologue: stage 0 -> LDS[0], stage 1 -> (a_q, b_q).
        av0, bv0 = fetch_stage(u32(0), 0)
        av1, bv1 = fetch_stage(u32(0), 1)
        fx.rocdl.sched_barrier(0)
        commit_stage(0, av0, bv0)
        _save_v4_list(a_q, 0, av1)
        _save_v4_list(b_q, 0, bv1)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)

            ws_cur = [
                _sload8(ws_ptr, f_dw_bases[tn_i] + g_u * u32(16))
                for tn_i in range_constexpr(TN)
            ]
            of_cur = [
                _sload8(off_ptr, f_dw_bases[tn_i] + g_u * u32(16))
                for tn_i in range_constexpr(TN)
            ]
            sx_cur = _buf_load_i32(sx_rsrc, sx_voff, g_u * u32(4), 0)

            acc_hi = [_zeros_v8_i32() for _ in range(TN)]
            acc_lo = [_zeros_v8_i32() for _ in range(TN)]

            for ks in range_constexpr(K_STAGES_PER_G):
                cur_slot = ks & 1
                nxt_slot = cur_slot ^ 1
                av_pend = _load_v4_list(a_q, 0, A_ITERS)
                bv_pend = _load_v4_list(b_q, 0, B_ITERS)
                if const_expr(ks + 2 < K_STAGES_PER_G):
                    av_new, bv_new = fetch_stage(g_u, ks + 2)
                else:
                    av_new, bv_new = fetch_stage(g_nxt, ks + 2 - K_STAGES_PER_G)
                fx.rocdl.sched_barrier(0)
                compute_slot(cur_slot, acc_hi, acc_lo)
                fx.rocdl.sched_barrier(0)
                commit_stage(nxt_slot, av_pend, bv_pend)
                _save_v4_list(a_q, 0, av_new)
                _save_v4_list(b_q, 0, bv_new)
                if const_expr(not no_bar_mut):
                    _lds_barrier()

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for tn_i in range_constexpr(TN):
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[tn_i][v], odd)
                    z_of = _select_f16_from_word(of_cur[tn_i][v], odd)
                    comb = (
                        (u32(_at(acc_hi[tn_i], v)) << u32(4))
                        + u32(_MAGIC_BITS)
                        + u32(_at(acc_lo[tn_i], v))
                    )
                    dot_f = fx.Float32(
                        llvm.bitcast(_ty("f32"), _raw(comb))
                    ) - fx.Float32(_MAGIC)
                    cell = tn_i * 8 + v
                    part[cell] = _fma(
                        w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part[cell])
                    )

            if const_expr(len(ends) > 1):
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

        # Coalesced 16B BF16 epilogue reusing LDS!
        if const_expr(not no_bar_mut):
            _lds_barrier()
        xs_v = fx.Float32(_load(_gep(xs_base, my_row * u32(4)), _ty("f32"), 4))
        res = total if len(ends) > 1 else part
        wave_lds = wave * u32(TN * 512)
        for tn_i in range_constexpr(TN):
            t_lds = wave_lds + u32(tn_i * 512) + sub * u32(32)
            for v in range_constexpr(8):
                bf = llvm.fptrunc(
                    _ty("bf16"), _raw(fx.Float32(res[tn_i * 8 + v]) * xs_v)
                )
                col_t = u32(2 * v) + half
                llvm.store(bf, _gep(lds_ptr, t_lds + col_t * u32(2)), alignment=2)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        ep_row = row0 + wave_m * u32(16) + (lane >> u32(1))
        ep_hc = lane & u32(1)
        ep_r_in_tile = lane >> u32(1)
        for tn_i in range_constexpr(TN):
            v4_bf = _load(
                _gep(
                    lds_ptr,
                    wave_lds
                    + u32(tn_i * 512)
                    + ep_r_in_tile * u32(32)
                    + ep_hc * u32(16),
                ),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_oks[tn_i]:
                col_b = (out_tiles[tn_i] * u32(16) + ep_hc * u32(8)) * u32(2)
                _buf_store_v4(
                    v4_bf, y_rsrc, ep_row * (n_u * u32(2)) + col_b, fx.Int32(0)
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
        grid_x: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n, blocks_m, blocks_n).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Family 4: `V4-SWIGLU-AB-IU4` (`M >= 17`, Zero-`planes`, `both_planes=True`!)
# ---------------------------------------------------------------------------


def _get_v4_swiglu_ab_iu4_launcher(
    k: int,
    bm: int,
    bn_out: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    seg_parts: int,
    group_n: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-`planes` 2D wave-tiled A+B LDS A/B-swapped `iu4` Fused SwiGLU.

    - Directly crushes Strix `c32`/`c64` (`95.77 ms` `gate_up` SwiGLU!) and
      7900 XTX TP1/TP2 `M=32..128`!
    - ALWAYS `both_planes=True` (`1x` weight read from DRAM/MALL vs `v2`/`v3`'s `2x`!).
    - `64x64` (`4x4` waves = `512` thr, `K_STAGE=128`): EVERY thread loads ONLY
      `1` A `b128` + `1` B `b128`, ONLY `2` `s_barrier`/group, `~92` VGPRs
      (`16 w/SIMD`), `4x` B reuse, `8x` A reuse!
    - Coalesced `buffer_store_b128` `h_out` + 1-shuffle row-peak reduction!
    """
    key = (
        "v4_swiglu_ab_iu4",
        k,
        bm,
        bn_out,
        waves_m,
        waves_n,
        k_stage,
        seg_parts,
        group_n,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k_stage in (64, 128)
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    K_STAGES_PER_G = GROUP // k_stage  # 4 or 2
    B_BLOCKS = k_stage // 32  # 2 or 4
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    TN = bn_out // (16 * waves_n)
    assert TM == 1 and TN == 1, "V4-SWIGLU-AB-IU4 uses TM=1, TN=1 for <= 96 VGPRs"
    CELLS = 8
    N_A_TILES = bm // 16
    N_B_TILES = bn_out // 16  # gate tiles == up tiles

    # Unified B load: 2 * N_B_TILES 16-col tiles (gate first, then up).
    A_CHUNKS = bm * (k_stage // 16)
    B_HALF_CHUNKS = N_B_TILES * B_BLOCKS * 16
    B_TOT_CHUNKS = 2 * B_HALF_CHUNKS
    A_ITERS = (A_CHUNKS + THREADS - 1) // THREADS
    B_ITERS = (B_TOT_CHUNKS + THREADS - 1) // THREADS

    A_PLANE_BYTES = N_A_TILES * B_BLOCKS * 256
    A_BUF_BYTES = 2 * A_PLANE_BYTES
    B_HALF_BYTES = B_HALF_CHUNKS * 16
    STAGE_BYTES = A_BUF_BYTES + 2 * B_HALF_BYTES
    EP_PEAK_OFF = WAVES * 512
    EP_BYTES = EP_PEAK_OFF + WAVES * 64
    LDS_BYTES = max(2 * STAGE_BYTES, EP_BYTES)
    assert LDS_BYTES <= 64 * 1024, f"LDS overflow: {LDS_BYTES}"
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    swap_mut = _mutant == "swap_gate_up"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"gfx11_v4_swiglu_ab_k{k}_bm{bm}_bn{bn_out}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_s{seg_parts}_gn{group_n}_h{w_hint}_sr{int(single_round)}{mut_tag}"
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
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        off_ptr = _buf_ptr(off)
        h_rsrc = _buf_rsrc(h_out)
        xs_base = _base(xs)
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
        max_out_t16 = half_n >> u32(4)

        blk = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = blk // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = blk - first_n * bm_cnt
        bn_idx = first_n + rem % width_n
        bm_idx = rem // width_n

        row0 = bm_idx * u32(bm)
        col_tile0 = bn_idx * u32(N_B_TILES)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        wave_m = wave // u32(waves_n)
        wave_n = wave % u32(waves_n)

        K16_PER_STAGE = k_stage // 16
        a_voffs, a_lds_offs, a_guards = [], [], []
        for it in range_constexpr(A_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(A_ITERS * THREADS == A_CHUNKS):
                valid, c = None, idx
            else:
                valid = idx < u32(A_CHUNKS)
                c = _min_u32(idx, u32(A_CHUNKS - 1))
            xr = c // u32(K16_PER_STAGE)
            xk16 = c % u32(K16_PER_STAGE)
            rt_loc = xr >> u32(4)
            row16 = xr & u32(15)
            b_loc = xk16 >> u32(1)
            hk = xk16 & u32(1)
            src_r = _min_u32(row0 + xr, last_row)
            a_voffs.append(src_r * u32(k) + xk16 * u32(16))
            a_lds_offs.append(
                ((rt_loc * u32(B_BLOCKS) + b_loc) * u32(16) + row16) * u32(16)
                + hk * u32(8)
            )
            a_guards.append(valid)

        # Unified wave-balanced B loader across [gate(0..N_B-1), up(N_B..2*N_B-1)].
        b_soffs, b_voffs, b_lds_offs, b_guards = [], [], [], []
        for it in range_constexpr(B_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(B_ITERS * THREADS == B_TOT_CHUNKS):
                valid, c = None, idx
            else:
                valid = idx < u32(B_TOT_CHUNKS)
                c = _min_u32(idx, u32(B_TOT_CHUNKS - 1))
            ln = c & u32(15)
            b_loc = (c >> u32(4)) % u32(B_BLOCKS)
            t_all = (c >> u32(4)) // u32(B_BLOCKS)  # 0 .. 2*N_B_TILES - 1
            is_up = t_all >= u32(N_B_TILES)
            ct_loc = is_up.select(t_all - u32(N_B_TILES), t_all)
            gt_g = _min_u32(col_tile0 + ct_loc, max_out_t16 - u32(1))
            if const_expr(swap_mut):
                ct_g = is_up.select(gt_g, gt_g + max_out_t16)
            else:
                ct_g = is_up.select(gt_g + max_out_t16, gt_g)
            b_soffs.append(
                _uniform_u32(
                    (ct_g >> u32(1)) * u32(16 * k) + (ct_g & u32(1)) * u32(256)
                )
            )
            b_voffs.append(b_loc * u32(512) + ln * u32(16))
            b_lds_offs.append(
                u32(A_BUF_BYTES)
                + ((t_all * u32(B_BLOCKS) + b_loc) * u32(16) + ln) * u32(16)
            )
            b_guards.append(valid)

        raw_gt = col_tile0 + wave_n
        tile_ok = raw_gt < max_out_t16
        safe_gt = _min_u32(raw_gt, max_out_t16 - u32(1))
        safe_ut = safe_gt + max_out_t16
        if const_expr(swap_mut):
            f_gt, f_ut = safe_ut, safe_gt
        else:
            f_gt, f_ut = safe_gt, safe_ut
        gf_dw_base = (f_gt >> u32(1)) * u32(groups * 16) + (f_gt & u32(1)) * u32(8)
        uf_dw_base = (f_ut >> u32(1)) * u32(groups * 16) + (f_ut & u32(1)) * u32(8)

        my_row = _min_u32(row0 + wave_m * u32(16) + sub, last_row)
        sx_voff = my_row * u32(groups * 4)

        a_rd_base = (wave_m * u32(B_BLOCKS * 16) + sub) * u32(16)
        bg_rd_base = u32(A_BUF_BYTES) + (wave_n * u32(B_BLOCKS * 16) + sub) * u32(16)

        g_part = fx.make_rmem_tensor(CELLS, fx.Float32)
        u_part = fx.make_rmem_tensor(CELLS, fx.Float32)
        g_part.fill(0.0)
        u_part.fill(0.0)
        tot_sz = CELLS if len(ends) > 1 else 1
        g_total = fx.make_rmem_tensor(tot_sz, fx.Float32)
        u_total = fx.make_rmem_tensor(tot_sz, fx.Float32)
        g_total.fill(0.0)
        u_total.fill(0.0)

        a_q = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        b_q = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)

        def fetch_stage(g_u, ks_const: int):
            a_soff = g_u * u32(GROUP) + u32(ks_const * k_stage)
            b_add = g_u * u32(4096) + u32(ks_const * B_BLOCKS * 512)
            av = [
                _buf_load_v4(qx_rsrc, a_voffs[it], a_soff, 0)
                for it in range_constexpr(A_ITERS)
            ]
            bv = [
                _buf_load_v4(qw_rsrc, b_voffs[it], b_soffs[it] + b_add, w_hint)
                for it in range_constexpr(B_ITERS)
            ]
            return av, bv

        def commit_stage(slot_const: int, av, bv):
            sb = u32(slot_const * STAGE_BYTES)
            for it in range_constexpr(A_ITERS):
                v_hi, v_lo = _split_qx_v4_to_nibble_v2(av[it])
                off_p = sb + a_lds_offs[it]
                if a_guards[it] is None:
                    llvm.store(v_hi, _gep(lds_ptr, off_p), alignment=8)
                    llvm.store(
                        v_lo, _gep(lds_ptr, off_p + u32(A_PLANE_BYTES)), alignment=8
                    )
                else:
                    if a_guards[it]:
                        llvm.store(v_hi, _gep(lds_ptr, off_p), alignment=8)
                        llvm.store(
                            v_lo, _gep(lds_ptr, off_p + u32(A_PLANE_BYTES)), alignment=8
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

        av0, bv0 = fetch_stage(u32(0), 0)
        av1, bv1 = fetch_stage(u32(0), 1)
        fx.rocdl.sched_barrier(0)
        commit_stage(0, av0, bv0)
        _save_v4_list(a_q, 0, av1)
        _save_v4_list(b_q, 0, bv1)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)

            gws = _sload8(ws_ptr, gf_dw_base + g_u * u32(16))
            gof = _sload8(off_ptr, gf_dw_base + g_u * u32(16))
            uws = _sload8(ws_ptr, uf_dw_base + g_u * u32(16))
            uof = _sload8(off_ptr, uf_dw_base + g_u * u32(16))
            sx_cur = _buf_load_i32(sx_rsrc, sx_voff, g_u * u32(4), 0)

            g_hi = _zeros_v8_i32()
            g_lo = _zeros_v8_i32()
            u_hi = _zeros_v8_i32()
            u_lo = _zeros_v8_i32()

            for ks in range_constexpr(K_STAGES_PER_G):
                cur_slot = ks & 1
                nxt_slot = cur_slot ^ 1
                av_pend = _load_v4_list(a_q, 0, A_ITERS)
                bv_pend = _load_v4_list(b_q, 0, B_ITERS)
                if const_expr(ks + 2 < K_STAGES_PER_G):
                    av_new, bv_new = fetch_stage(g_u, ks + 2)
                else:
                    av_new, bv_new = fetch_stage(g_nxt, ks + 2 - K_STAGES_PER_G)
                fx.rocdl.sched_barrier(0)

                sb = u32(cur_slot * STAGE_BYTES)
                for b_loc in range_constexpr(B_BLOCKS):
                    bo = u32(b_loc * 256)
                    xh = _load(_gep(lds_ptr, sb + a_rd_base + bo), _vec(4, "i32"), 16)
                    xl = _load(
                        _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_rd_base + bo),
                        _vec(4, "i32"),
                        16,
                    )
                    bg = _load(_gep(lds_ptr, sb + bg_rd_base + bo), _vec(4, "i32"), 16)
                    xh0, xh1 = _pair_v2(xh, 0), _pair_v2(xh, 1)
                    xl0, xl1 = _pair_v2(xl, 0), _pair_v2(xl, 1)
                    bg0, bg1 = _pair_v2(bg, 0), _pair_v2(bg, 1)
                    g_hi = _wmma_iu4_wx(bg0, xh0, g_hi, True)
                    g_hi = _wmma_iu4_wx(bg1, xh1, g_hi, True)
                    g_lo = _wmma_iu4_wx(bg0, xl0, g_lo, False)
                    g_lo = _wmma_iu4_wx(bg1, xl1, g_lo, False)
                    bu = _load(
                        _gep(lds_ptr, sb + bg_rd_base + u32(B_HALF_BYTES) + bo),
                        _vec(4, "i32"),
                        16,
                    )
                    bu0, bu1 = _pair_v2(bu, 0), _pair_v2(bu, 1)
                    u_hi = _wmma_iu4_wx(bu0, xh0, u_hi, True)
                    u_hi = _wmma_iu4_wx(bu1, xh1, u_hi, True)
                    u_lo = _wmma_iu4_wx(bu0, xl0, u_lo, False)
                    u_lo = _wmma_iu4_wx(bu1, xl1, u_lo, False)
                    if const_expr(b_loc == 1):
                        fx.rocdl.sched_barrier(0)

                fx.rocdl.sched_barrier(0)
                commit_stage(nxt_slot, av_pend, bv_pend)
                _save_v4_list(a_q, 0, av_new)
                _save_v4_list(b_q, 0, bv_new)
                if const_expr(not no_bar_mut):
                    _lds_barrier()

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for v in range_constexpr(8):
                gw_s = _select_f16_from_word(gws[v], odd)
                gz_o = _select_f16_from_word(gof[v], odd)
                uw_s = _select_f16_from_word(uws[v], odd)
                uz_o = _select_f16_from_word(uof[v], odd)
                gc = (
                    (u32(_at(g_hi, v)) << u32(4)) + u32(_MAGIC_BITS) + u32(_at(g_lo, v))
                )
                gd = fx.Float32(llvm.bitcast(_ty("f32"), _raw(gc))) - fx.Float32(_MAGIC)
                g_part[v] = _fma(gw_s, _fma(gz_o, sx_f, gd), fx.Float32(g_part[v]))
                uc = (
                    (u32(_at(u_hi, v)) << u32(4)) + u32(_MAGIC_BITS) + u32(_at(u_lo, v))
                )
                ud = fx.Float32(llvm.bitcast(_ty("f32"), _raw(uc))) - fx.Float32(_MAGIC)
                u_part[v] = _fma(uw_s, _fma(uz_o, sx_f, ud), fx.Float32(u_part[v]))

            if const_expr(len(ends) > 1):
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

        # Coalesced 16B `h_out` epilogue + 1-shuffle row-peak reduction via union LDS!
        if const_expr(not no_bar_mut):
            _lds_barrier()
        xs_v = fx.Float32(_load(_gep(xs_base, my_row * u32(4)), _ty("f32"), 4))
        g_res = g_total if len(ends) > 1 else g_part
        u_res = u_total if len(ends) > 1 else u_part
        wave_lds = wave * u32(512)
        row_lds = wave_lds + sub * u32(32)
        row_pk = fx.Float32(0.0)
        for v in range_constexpr(8):
            h_raw, h_val = _swiglu_bf16(g_res[v], u_res[v], xs_v, single_round)
            col_t = u32(2 * v) + half
            llvm.store(h_raw, _gep(lds_ptr, row_lds + col_t * u32(2)), alignment=2)
            row_pk = fx.Float32(
                llvm.intr_maxnum(_raw(row_pk), llvm.intr_fabs(_raw(h_val)))
            )
        peer_pk = _bpermute_xor16_f32(row_pk, lane)
        row_pk = fx.Float32(llvm.intr_maxnum(_raw(row_pk), _raw(peer_pk)))
        row_pk = fx.Float32(
            llvm.select(_raw(tile_ok), _raw(row_pk), _raw(fx.Float32(0.0)))
        )
        if half == u32(0):
            pk_slot = (wave_m * u32(waves_n) + wave_n) * u32(16) + sub
            llvm.store(
                _raw(row_pk),
                _gep(lds_ptr, u32(EP_PEAK_OFF) + pk_slot * u32(4)),
                alignment=4,
            )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        ep_r_in_tile = lane >> u32(1)
        ep_hc = lane & u32(1)
        ep_row = row0 + wave_m * u32(16) + ep_r_in_tile
        v4_bf = _load(
            _gep(lds_ptr, wave_lds + ep_r_in_tile * u32(32) + ep_hc * u32(16)),
            _vec(4, "i32"),
            16,
        )
        if (ep_row < m_u) & tile_ok:
            col_b = (safe_gt * u32(16) + ep_hc * u32(8)) * u32(2)
            _buf_store_v4(
                v4_bf, h_rsrc, ep_row * (half_n * u32(2)) + col_b, fx.Int32(0)
            )

        if (wave_n == u32(0)) & (half == u32(0)):
            wm_base = wave_m * u32(waves_n * 16)
            p_acc = fx.Float32(
                _load(
                    _gep(lds_ptr, u32(EP_PEAK_OFF) + (wm_base + sub) * u32(4)),
                    _ty("f32"),
                    4,
                )
            )
            for wn_j in range_constexpr(1, waves_n):
                p_o = fx.Float32(
                    _load(
                        _gep(
                            lds_ptr,
                            u32(EP_PEAK_OFF)
                            + (wm_base + u32(wn_j * 16) + sub) * u32(4),
                        ),
                        _ty("f32"),
                        4,
                    )
                )
                p_acc = fx.Float32(llvm.intr_maxnum(_raw(p_acc), _raw(p_o)))
            pk_row = row0 + wave_m * u32(16) + sub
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
        grid_x: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, blocks_m, blocks_n
        ).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Phase-2 Exact IEEE-754 Row-Peak Reducer & Scalar-Peak INT8 Quantizer
# ---------------------------------------------------------------------------


def _get_v4_reduce_peaks_launcher() -> Callable:
    key = ("v4_reduce_peaks",)
    if key in _builders:
        return _builders[key][0]

    @flyc.kernel(name="gfx11_v4_reduce_row_peaks", known_block_size=[32, 1, 1])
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
        for sh in range_constexpr(4):
            pk = fx.Float32(
                llvm.intr_maxnum(_raw(pk), _raw(fx.gpu.shuffle_xor(pk, 1 << sh, 32)))
            )
        pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(_bpermute_xor16_f32(pk, lane))))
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


def _get_v4_peak_quant_launcher(
    k: int,
    groups_per_wg: int,
    scalar_peak: bool,
    _mutant: str | None = None,
) -> Callable:
    """Zero-LDS, zero-barrier exact IEEE-754 `v / scale` + `rint` INT8 quantizer.

    When `scalar_peak=True` (`peak_tiles == 1`), reads row peak via a single
    `s_buffer_load_b32` (0 peak VMEM reads, 0 peak shuffles!).
    """
    key = ("v4_peak_quant", k, groups_per_wg, scalar_peak, _mutant)
    if key in _builders:
        return _builders[key][0]

    groups = k // GROUP
    rcp_mut = _mutant == "rcp_div"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"gfx11_v4_peak_quant_k{k}_gpw{groups_per_wg}_sp{int(scalar_peak)}{mut_tag}"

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

        if const_expr(scalar_peak):
            pk_ptr = _buf_ptr(peaks)
            peak_i32 = _sload1(pk_ptr, row)
            peak = fx.Float32(llvm.bitcast(_ty("f32"), _raw(peak_i32)))
        else:
            pk_base = _base(peaks)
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
            for sh in range_constexpr(4):
                peak = fx.Float32(
                    llvm.intr_maxnum(
                        _raw(peak), _raw(fx.gpu.shuffle_xor(peak, 1 << sh, 32))
                    )
                )
            peak = fx.Float32(
                llvm.intr_maxnum(_raw(peak), _raw(_bpermute_xor16_f32(peak, lane)))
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

            for sh in range_constexpr(4):
                lane_sum = lane_sum + fx.gpu.shuffle_xor(lane_sum, 1 << sh, 32)
            lane_sum = lane_sum + _bpermute_xor16_i32(lane_sum, lane)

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
# Curated Candidate Menus & `VLLM_ROCM_GLIMMER_GFX11_MLP_V4_SPEC` Routing
# ---------------------------------------------------------------------------

GFX11_MLP_V4_SWIGLU_M16_SWEEP: tuple[tuple[str, Gfx11MlpV4NPanelConfig], ...] = (
    ("sw_np_bn64_w40_h2_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 40, 2, 0)),
    ("sw_np_bn64_w40_h0_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 40, 0, 0)),
    ("sw_np_bn64_w80_h2_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 80, 2, 0)),
    ("sw_np_bn64_w80_h2_c48", Gfx11MlpV4NPanelConfig(1, 4, 1, 80, 2, 48)),
    ("sw_np_bn64_w80_h0_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 80, 0, 0)),
    ("sw_np_bn32_w40_h2_c0", Gfx11MlpV4NPanelConfig(1, 2, 1, 40, 2, 0)),
    ("sw_np_bn32_w80_h2_c0", Gfx11MlpV4NPanelConfig(1, 2, 1, 80, 2, 0)),
    ("sw_np_bn128_w40_h2_c0", Gfx11MlpV4NPanelConfig(1, 8, 1, 40, 2, 0)),
    ("sw_np_bn64_w0_h2_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 0, 2, 0)),
    ("sw_np_bn64_w192_h0_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 192, 0, 0)),
    ("sw_np_bn32_w192_h0_c0", Gfx11MlpV4NPanelConfig(1, 2, 1, 192, 0, 0)),
)

GFX11_MLP_V4_SWIGLU_M32_SWEEP: tuple[
    tuple[str, Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig], ...
] = (
    ("sw_np32_bn64_w40_h2_c0", Gfx11MlpV4NPanelConfig(2, 4, 1, 40, 2, 0)),
    ("sw_np32_bn64_w80_h2_c0", Gfx11MlpV4NPanelConfig(2, 4, 1, 80, 2, 0)),
    ("sw_np32_bn64_w80_h0_c0", Gfx11MlpV4NPanelConfig(2, 4, 1, 80, 0, 0)),
    ("sw_np32_bn128_w40_h2_c0", Gfx11MlpV4NPanelConfig(2, 8, 1, 40, 2, 0)),
    ("sw_np32_bn64_w192_h0_c0", Gfx11MlpV4NPanelConfig(2, 4, 1, 192, 0, 0)),
    ("sw_ab_32x64_2x4_k128_gn4_h0", Gfx11MlpV4AbConfig(32, 64, 2, 4, 128, 4, 0, 0)),
    ("sw_ab_32x64_2x4_k128_gn4_h2", Gfx11MlpV4AbConfig(32, 64, 2, 4, 128, 4, 2, 0)),
    ("sw_ab_32x64_2x4_k64_gn4_h0", Gfx11MlpV4AbConfig(32, 64, 2, 4, 64, 4, 0, 0)),
)

GFX11_MLP_V4_SWIGLU_LARGEM_SWEEP: tuple[tuple[str, Gfx11MlpV4AbConfig], ...] = (
    ("sw_ab_64x64_4x4_k128_gn4_h0", Gfx11MlpV4AbConfig(64, 64, 4, 4, 128, 4, 0, 0)),
    ("sw_ab_64x64_4x4_k128_gn8_h0", Gfx11MlpV4AbConfig(64, 64, 4, 4, 128, 8, 0, 0)),
    ("sw_ab_64x64_4x4_k128_gn4_h2", Gfx11MlpV4AbConfig(64, 64, 4, 4, 128, 4, 2, 0)),
    ("sw_ab_64x64_4x4_k64_gn4_h0", Gfx11MlpV4AbConfig(64, 64, 4, 4, 64, 4, 0, 0)),
    ("sw_ab_64x64_4x4_k64_gn4_h0_c32", Gfx11MlpV4AbConfig(64, 64, 4, 4, 64, 4, 0, 32)),
    ("sw_ab_64x32_4x2_k128_gn4_h0", Gfx11MlpV4AbConfig(64, 32, 4, 2, 128, 4, 0, 0)),
    ("sw_ab_64x32_4x2_k64_gn4_h0", Gfx11MlpV4AbConfig(64, 32, 4, 2, 64, 4, 0, 0)),
    ("sw_ab_32x64_2x4_k128_gn4_h0", Gfx11MlpV4AbConfig(32, 64, 2, 4, 128, 4, 0, 0)),
    ("sw_ab_32x64_2x4_k64_gn4_h0", Gfx11MlpV4AbConfig(32, 64, 2, 4, 64, 4, 0, 0)),
)

GFX11_MLP_V4_W4A8_M16_SWEEP: tuple[tuple[str, Gfx11MlpV4NPanelConfig], ...] = (
    ("dn_sk4_bn16_w40_h2_c0", Gfx11MlpV4NPanelConfig(1, 1, 4, 40, 2, 0)),
    ("dn_sk4_bn16_w40_h0_c0", Gfx11MlpV4NPanelConfig(1, 1, 4, 40, 0, 0)),
    ("dn_sk4_bn16_w80_h2_c0", Gfx11MlpV4NPanelConfig(1, 1, 4, 80, 2, 0)),
    ("dn_sk4_bn16_w80_h0_c0", Gfx11MlpV4NPanelConfig(1, 1, 4, 80, 0, 0)),
    ("dn_sk4_bn32_w40_h2_c0", Gfx11MlpV4NPanelConfig(1, 2, 4, 40, 2, 0)),
    ("dn_sk4_bn32_w80_h0_c0", Gfx11MlpV4NPanelConfig(1, 2, 4, 80, 0, 0)),
    ("dn_sk4_bn16_w192_h0_c0", Gfx11MlpV4NPanelConfig(1, 1, 4, 192, 0, 0)),
    ("dn_sk4_bn16_w0_h0_c0", Gfx11MlpV4NPanelConfig(1, 1, 4, 0, 0, 0)),
    ("dn_np_bn64_w40_h2_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 40, 2, 0)),
    ("dn_np_bn64_w80_h2_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 80, 2, 0)),
    ("dn_np_bn64_w80_h2_c48", Gfx11MlpV4NPanelConfig(1, 4, 1, 80, 2, 48)),
    ("dn_np_bn32_w40_h2_c0", Gfx11MlpV4NPanelConfig(1, 2, 1, 40, 2, 0)),
    ("dn_np_bn64_w192_h0_c0", Gfx11MlpV4NPanelConfig(1, 4, 1, 192, 0, 0)),
)

GFX11_MLP_V4_W4A8_M32_SWEEP: tuple[
    tuple[str, Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig], ...
] = (
    ("dn_sk4_m32_bn16_w40_h2_c0", Gfx11MlpV4NPanelConfig(2, 1, 4, 40, 2, 0)),
    ("dn_sk4_m32_bn16_w80_h0_c0", Gfx11MlpV4NPanelConfig(2, 1, 4, 80, 0, 0)),
    ("dn_sk4_m32_bn16_w192_h0_c0", Gfx11MlpV4NPanelConfig(2, 1, 4, 192, 0, 0)),
    ("dn_np32_bn64_w40_h2_c0", Gfx11MlpV4NPanelConfig(2, 4, 1, 40, 2, 0)),
    ("dn_np32_bn64_w80_h0_c0", Gfx11MlpV4NPanelConfig(2, 4, 1, 80, 0, 0)),
    ("dn_ab_32x128_2x4_k128_gn4_h0", Gfx11MlpV4AbConfig(32, 128, 2, 4, 128, 4, 0, 0)),
    ("dn_ab_32x128_2x4_k64_gn4_h0", Gfx11MlpV4AbConfig(32, 128, 2, 4, 64, 4, 0, 0)),
)

GFX11_MLP_V4_W4A8_LARGEM_SWEEP: tuple[tuple[str, Gfx11MlpV4AbConfig], ...] = (
    ("dn_ab_64x128_4x4_k128_gn4_h0", Gfx11MlpV4AbConfig(64, 128, 4, 4, 128, 4, 0, 0)),
    ("dn_ab_64x128_4x4_k128_gn8_h0", Gfx11MlpV4AbConfig(64, 128, 4, 4, 128, 8, 0, 0)),
    ("dn_ab_64x128_4x4_k128_gn4_h2", Gfx11MlpV4AbConfig(64, 128, 4, 4, 128, 4, 2, 0)),
    ("dn_ab_64x128_4x4_k64_gn4_h0", Gfx11MlpV4AbConfig(64, 128, 4, 4, 64, 4, 0, 0)),
    ("dn_ab_64x64_4x2_k128_gn4_h0", Gfx11MlpV4AbConfig(64, 64, 4, 2, 128, 4, 0, 0)),
    ("dn_ab_64x64_4x2_k128_gn4_h2", Gfx11MlpV4AbConfig(64, 64, 4, 2, 128, 4, 2, 0)),
    ("dn_ab_64x64_4x2_k64_gn4_h0", Gfx11MlpV4AbConfig(64, 64, 4, 2, 64, 4, 0, 0)),
    ("dn_ab_32x128_2x4_k128_gn4_h0", Gfx11MlpV4AbConfig(32, 128, 2, 4, 128, 4, 0, 0)),
    ("dn_ab_32x128_2x4_k64_gn4_h0", Gfx11MlpV4AbConfig(32, 128, 2, 4, 64, 4, 0, 0)),
)

CONFIG_REGISTRY: dict[str, Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig] = dict(
    (
        *GFX11_MLP_V4_SWIGLU_M16_SWEEP,
        *GFX11_MLP_V4_SWIGLU_M32_SWEEP,
        *GFX11_MLP_V4_SWIGLU_LARGEM_SWEEP,
        *GFX11_MLP_V4_W4A8_M16_SWEEP,
        *GFX11_MLP_V4_W4A8_M32_SWEEP,
        *GFX11_MLP_V4_W4A8_LARGEM_SWEEP,
    )
)


def parse_spec(
    spec_str: str,
) -> tuple[tuple[str, int, int | None, int | None, int | None, str], ...]:
    """Parse `VLLM_ROCM_GLIMMER_GFX11_MLP_V4_SPEC`.

    Format: comma-separated `op:m_range:N:K=cfg_name`, where:
      - `op` in `{"swiglu", "w4a8"}`
      - `m_range`: `"16"`, `"1-16"`, or `"64+"` (open-ended `m >= 64`)
      - `N`, `K`: integer or `"*"` wildcard
      - `cfg_name`: key in `CONFIG_REGISTRY` (or `"off"` to skip v4 for that rule)
    """
    global _spec_cache
    raw = (spec_str or "").strip()
    if _spec_cache is not None and _spec_cache[0] == raw:
        return _spec_cache[1]
    rules: list[tuple[str, int, int | None, int | None, int | None, str]] = []
    if raw:
        for item in raw.split(","):
            item = item.strip()
            if not item or "=" not in item:
                continue
            lhs, cfg_name = item.split("=", 1)
            parts = lhs.strip().split(":")
            if len(parts) != 4:
                continue
            op, m_tok, n_tok, k_tok = (p.strip() for p in parts)
            if m_tok.endswith("+"):
                m_lo, m_hi = int(m_tok[:-1]), None
            elif "-" in m_tok:
                lo_s, hi_s = m_tok.split("-", 1)
                m_lo, m_hi = int(lo_s), int(hi_s)
            else:
                m_lo = m_hi = int(m_tok)
            n_val = None if n_tok == "*" else int(n_tok)
            k_val = None if k_tok == "*" else int(k_tok)
            rules.append((op, m_lo, m_hi, n_val, k_val, cfg_name.strip()))
    parsed = tuple(rules)
    _spec_cache = (raw, parsed)
    return parsed


# Exact-M gfx1151 configurations qualified by the cold-ring silicon sweep.
_GFX1151_SILICON_SPEC = (
    "swiglu:48:39936:6656=sw_ab_64x32_4x2_k64_gn4_h0,"
    "swiglu:96:39936:6656=sw_ab_32x64_2x4_k64_gn4_h0,"
    "w4a8:48:6656:19968=dn_ab_64x64_4x2_k64_gn4_h0,"
    "w4a8:96:6656:19968=dn_ab_32x128_2x4_k64_gn4_h0,"
    "swiglu:1:39936:6656=off,"
    "swiglu:16:39936:6656=off,"
    "swiglu:32:39936:6656=off,"
    "swiglu:64:39936:6656=off,"
    "swiglu:128:39936:6656=off,"
    "w4a8:1:6656:19968=off,"
    "w4a8:16:6656:19968=off,"
    "w4a8:32:6656:19968=off,"
    "w4a8:64:6656:19968=off,"
    "w4a8:128:6656:19968=off"
)


def _routing_spec() -> str:
    from vllm.platforms.rocm import on_gfx1151

    explicit = envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4_SPEC
    return explicit or (_GFX1151_SILICON_SPEC if on_gfx1151() else "")


def lookup_spec_config(
    op: str, m: int, n: int, k: int
) -> tuple[bool, Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig | None]:
    """Return `(matched, config_or_None)`. `matched=True, None` means explicit `off`."""
    spec = _routing_spec()
    if not spec:
        return False, None
    for r_op, m_lo, m_hi, n_val, k_val, cfg_name in parse_spec(spec):
        if r_op != op:
            continue
        if m < m_lo or (m_hi is not None and m > m_hi):
            continue
        if n_val is not None and n_val != n:
            continue
        if k_val is not None and k_val != k:
            continue
        if cfg_name == "off":
            return True, None
        cfg = CONFIG_REGISTRY.get(cfg_name)
        if cfg is not None:
            return True, cfg
    return False, None


def pick_gfx11_mlp_v4_swiglu_config(
    m: int, n: int, k: int, *, is_strix: bool
) -> Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig:
    """Default v4 Fused `gate_up + SwiGLU` schedule for `gfx1151` & `gfx1100`."""
    if m <= 16:
        if is_strix:
            return CONFIG_REGISTRY["sw_np_bn64_w40_h2_c0"]
        return CONFIG_REGISTRY["sw_np_bn64_w192_h0_c0"]
    if m <= 32:
        if is_strix:
            return CONFIG_REGISTRY["sw_np32_bn64_w40_h2_c0"]
        return CONFIG_REGISTRY["sw_ab_32x64_2x4_k128_gn4_h0"]
    if m <= 48:
        return CONFIG_REGISTRY["sw_ab_32x64_2x4_k128_gn4_h0"]
    return CONFIG_REGISTRY["sw_ab_64x64_4x4_k128_gn4_h0"]


def pick_gfx11_mlp_v4_w4a8_config(
    m: int, n: int, k: int, *, is_strix: bool
) -> Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig:
    """Default v4 `down_proj` / W4A8 schedule for `gfx1151` & `gfx1100`."""
    sp = _seg_parts(n, k, m, is_strix=is_strix)
    if m <= 16:
        if sp == 4:
            return CONFIG_REGISTRY[
                "dn_sk4_bn16_w40_h2_c0" if is_strix else "dn_sk4_bn16_w192_h0_c0"
            ]
        return CONFIG_REGISTRY[
            "dn_np_bn64_w40_h2_c0" if is_strix else "dn_np_bn64_w192_h0_c0"
        ]
    if m <= 32:
        if is_strix:
            return CONFIG_REGISTRY[
                "dn_sk4_m32_bn16_w40_h2_c0" if sp == 4 else "dn_np32_bn64_w40_h2_c0"
            ]
        return CONFIG_REGISTRY["dn_ab_32x128_2x4_k128_gn4_h0"]
    if m <= 48:
        return CONFIG_REGISTRY["dn_ab_32x128_2x4_k128_gn4_h0"]
    return CONFIG_REGISTRY["dn_ab_64x128_4x4_k128_gn4_h0"]


def should_dispatch_v4_w4a8(m: int, n: int, k: int) -> bool:
    """Whether `w4a8` dispatches to v4 (default: `down_proj` M=1..128 or SPEC)."""
    if not envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4 or m < 1:
        return False
    if n % 32 != 0 or k % GROUP != 0:
        return False
    if _routing_spec():
        matched, cfg = lookup_spec_config("w4a8", m, n, k)
        return matched and cfg is not None
    # Default target: down_proj TP1 (6656, 19968) & TP2 (6656, 9984), M=1..128
    return m <= 128 and (n, k) in ((6656, 19968), (6656, 9984))


def should_dispatch_v4_swiglu(m: int, n: int, k: int) -> bool:
    """Whether `gate_up + SwiGLU` should dispatch to v4 (`M=1..128` or SPEC)."""
    if not envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4 or m < 1:
        return False
    if n % (2 * GROUP) != 0 or k % GROUP != 0:
        return False
    if _routing_spec():
        matched, cfg = lookup_spec_config("swiglu", m, n, k)
        return matched and cfg is not None
    return m <= 128


# ---------------------------------------------------------------------------
# Public Entrypoints & Startup Warmup (`retraces == 0`, `0` Late JIT!)
# ---------------------------------------------------------------------------


def gfx11_mlp_v4_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig | None = None,
    lds_cap_kb: int | None = None,
    seg_parts: int | None = None,
    _mutant: str | None = None,
) -> torch.Tensor:
    """Execute v4 Ultra-BW W4A8 (`down_proj` & general W4A8) on GFX11."""
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y

    is_strix = _is_strix_device(qx.device)
    arch = _arch_name(qx.device)
    if config is None:
        matched, spec_cfg = lookup_spec_config("w4a8", m, n, k)
        cfg = (
            spec_cfg
            if (matched and spec_cfg is not None)
            else pick_gfx11_mlp_v4_w4a8_config(m, n, k, is_strix=is_strix)
        )
    else:
        cfg = config

    sp = _seg_parts(n, k, m, is_strix=is_strix) if seg_parts is None else int(seg_parts)

    if isinstance(cfg, Gfx11MlpV4NPanelConfig):
        assert m <= cfg.bm, f"NPanel config bm={cfg.bm} cannot serve M={m}"
        n_panels = (n + cfg.bn - 1) // cfg.bn
        num_wgs = (
            min(n_panels, cfg.persistent_wgs) if cfg.persistent_wgs > 0 else n_panels
        )
        if cfg.split_k == 4 and sp == 4:
            launch, static_lds = _get_v4_npanel_splitk4_launcher(
                k, cfg.tiles_m, cfg.waves_n, cfg.w_hint, _mutant=_mutant
            )
            key = (
                "v4_sk4_w4a8",
                arch,
                k,
                cfg.tiles_m,
                cfg.waves_n,
                cfg.w_hint,
                _mutant,
            )
        else:
            launch, static_lds = _get_v4_npanel_w4a8_launcher(
                k, cfg.tiles_m, cfg.waves_n, sp, cfg.w_hint, _mutant=_mutant
            )
            key = (
                "v4_npanel_w4a8",
                arch,
                k,
                cfg.tiles_m,
                cfg.waves_n,
                sp,
                cfg.w_hint,
                _mutant,
            )
        cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
        extra_smem = _extra_smem_bytes(static_lds, cap)
        _run_v4(
            key,
            launch,
            (
                qx.reshape(-1).view(torch.int32),
                xs.reshape(-1),
                sx.reshape(-1),
                qw.reshape(-1).view(torch.int32),
                ws.reshape(-1).view(torch.int32),
                off.reshape(-1).view(torch.int32),
                y.reshape(-1).view(torch.int32),
            ),
            (int(m), int(n), int(n_panels), int(num_wgs), int(extra_smem), _stream(qx)),
        )
        return y

    launch, static_lds = _get_v4_ab_iu4_w4a8_launcher(
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        sp,
        cfg.group_n,
        cfg.w_hint,
        _mutant=_mutant,
    )
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
    extra_smem = _extra_smem_bytes(static_lds, cap)
    key = (
        "v4_ab_w4a8",
        arch,
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        sp,
        cfg.group_n,
        cfg.w_hint,
        _mutant,
    )
    _run_v4(
        key,
        launch,
        (
            qx.reshape(-1).view(torch.int32),
            xs.reshape(-1),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            y.reshape(-1).view(torch.int32),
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


def gfx11_mlp_v4_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, peak_tiles = tile_peaks.shape
    out = torch.empty((m, 1), dtype=torch.float32, device=tile_peaks.device)
    if m == 0:
        return out
    launch = _get_v4_reduce_peaks_launcher()
    key = ("v4_reduce_peaks", _arch_name(tile_peaks.device))
    _run_v4(
        key,
        launch,
        (tile_peaks.reshape(-1), out.reshape(-1)),
        (int(m), int(peak_tiles), _stream(tile_peaks)),
    )
    return out


def gfx11_mlp_v4_peak_act_quant(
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
    gpw = (
        groups_per_wg
        if groups_per_wg is not None
        else (3 if groups % 3 == 0 and groups >= 36 else (2 if groups >= 32 else 1))
    )
    scalar_peak = int(peaks.shape[1]) == 1
    launch = _get_v4_peak_quant_launcher(k, gpw, scalar_peak, _mutant=_mutant)
    grid_g = (groups + gpw - 1) // gpw
    key = ("v4_peak_quant", _arch_name(h_out.device), k, gpw, scalar_peak, _mutant)
    pk_arg = peaks.reshape(-1).view(torch.int32) if scalar_peak else peaks.reshape(-1)
    _run_v4(
        key,
        launch,
        (h_out.reshape(-1), pk_arg, qx.reshape(-1), xs.reshape(-1), sx.reshape(-1)),
        (int(peaks.shape[1]), int(grid_g), int(m), _stream(h_out)),
    )
    return qx, xs, sx


def gfx11_mlp_v4_swiglu_quant(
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
    config: Gfx11MlpV4NPanelConfig | Gfx11MlpV4AbConfig | None = None,
    lds_cap_kb: int | None = None,
    seg_parts: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute v4 Ultra-BW Fused `gate_up + SwiGLU -> (qx, xs, sx)` on GFX11."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )

    is_strix = _is_strix_device(qx.device)
    arch = _arch_name(qx.device)
    if config is None:
        matched, spec_cfg = lookup_spec_config("swiglu", m, n, k)
        cfg = (
            spec_cfg
            if (matched and spec_cfg is not None)
            else pick_gfx11_mlp_v4_swiglu_config(m, n, k, is_strix=is_strix)
        )
    else:
        cfg = config

    sp = _seg_parts(n, k, m, is_strix=is_strix) if seg_parts is None else int(seg_parts)
    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    quant_mut = _mutant if _mutant == "rcp_div" else None
    gemm_mut = _mutant if _mutant != "rcp_div" else None

    if isinstance(cfg, Gfx11MlpV4NPanelConfig):
        assert m <= cfg.bm, f"NPanel SwiGLU config bm={cfg.bm} cannot serve M={m}"
        launch, static_lds = _get_v4_npanel_swiglu_launcher(
            k,
            cfg.tiles_m,
            cfg.waves_n,
            sp,
            cfg.w_hint,
            single_round=single_round,
            _mutant=gemm_mut,
        )
        n_panels = (half_n + cfg.bn - 1) // cfg.bn
        num_wgs = (
            min(n_panels, cfg.persistent_wgs) if cfg.persistent_wgs > 0 else n_panels
        )
        tile_peaks = torch.empty((m, num_wgs), dtype=torch.float32, device=qx.device)
        cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
        extra_smem = _extra_smem_bytes(static_lds, cap)
        key = (
            "v4_npanel_swiglu",
            arch,
            k,
            cfg.tiles_m,
            cfg.waves_n,
            sp,
            cfg.w_hint,
            single_round,
            gemm_mut,
        )
        _run_v4(
            key,
            launch,
            (
                qx.reshape(-1).view(torch.int32),
                xs.reshape(-1),
                sx.reshape(-1),
                qw.reshape(-1).view(torch.int32),
                ws.reshape(-1).view(torch.int32),
                off.reshape(-1).view(torch.int32),
                h_out.reshape(-1).view(torch.int32),
                tile_peaks.reshape(-1),
            ),
            (int(m), int(n), int(n_panels), int(num_wgs), int(extra_smem), _stream(qx)),
        )
    else:
        launch, static_lds = _get_v4_swiglu_ab_iu4_launcher(
            k,
            cfg.bm,
            cfg.bn,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            sp,
            cfg.group_n,
            cfg.w_hint,
            single_round=single_round,
            _mutant=gemm_mut,
        )
        blocks_m = (m + cfg.bm - 1) // cfg.bm
        blocks_n = (half_n + cfg.bn - 1) // cfg.bn
        tile_peaks = torch.empty((m, blocks_n), dtype=torch.float32, device=qx.device)
        cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
        extra_smem = _extra_smem_bytes(static_lds, cap)
        key = (
            "v4_swiglu_ab",
            arch,
            k,
            cfg.bm,
            cfg.bn,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            sp,
            cfg.group_n,
            cfg.w_hint,
            single_round,
            gemm_mut,
        )
        _run_v4(
            key,
            launch,
            (
                qx.reshape(-1).view(torch.int32),
                xs.reshape(-1),
                sx.reshape(-1),
                qw.reshape(-1).view(torch.int32),
                ws.reshape(-1).view(torch.int32),
                off.reshape(-1).view(torch.int32),
                h_out.reshape(-1).view(torch.int32),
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
        local_peaks = gfx11_mlp_v4_reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        return gfx11_mlp_v4_peak_act_quant(h_out, global_peaks, _mutant=quant_mut)

    # Collapse wide tile_peaks (> 32 tiles) into [M, 1] so peak_act_quant uses
    # 1 scalar s_buffer_load_b32 instead of reading hundreds of floats per WG!
    if tile_peaks.shape[1] > 32:
        row_peaks = gfx11_mlp_v4_reduce_row_peaks(tile_peaks)
        return gfx11_mlp_v4_peak_act_quant(h_out, row_peaks, _mutant=quant_mut)
    return gfx11_mlp_v4_peak_act_quant(h_out, tile_peaks, _mutant=quant_mut)


def warm_up_gfx11_mlp_v4_w4a8(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile every reachable v4 W4A8 kernel for `(N, K)` (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    for m in (1, 16, 32, 48, 64, 96, 128):
        if not should_dispatch_v4_w4a8(m, n, k):
            continue
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        gfx11_mlp_v4_w4a8(qx, xs, sx, qw, ws, off)


def warm_up_gfx11_mlp_v4_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_round: bool = False,
) -> None:
    """Precompile every reachable v4 SwiGLU kernel for `(N, K)` (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    device = qw.device
    for m in (1, 16, 32, 48, 64, 96, 128):
        if not should_dispatch_v4_swiglu(m, n, k):
            continue
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        gfx11_mlp_v4_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=single_round,
            parallel=parallel,
            peak_gather=(lambda lp: torch.cat([lp, lp], dim=-1)) if parallel else None,
        )


def warm_up_gfx11_mlp_v4_model(model: torch.nn.Module) -> None:
    """Warm up all loaded Glimmer INT4 W4A8 MLP layers for `0` late JIT."""
    if not envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4:
        return
    seen_w4a8: set[tuple[int, int]] = set()
    seen_sw: set[tuple[int, int, bool]] = set()
    for mod in model.modules():
        if not getattr(mod, "glimmer_native_int4", False):
            continue
        ws = getattr(mod, "weight_scale", None)
        qw = getattr(mod, "weight_packed", None)
        off = getattr(mod, "weight_offset", None)
        if ws is None or qw is None or off is None or not ws.is_cuda:
            continue
        n, groups = int(ws.shape[0]), int(ws.shape[1])
        k = groups * GROUP
        if getattr(mod, "glimmer_gfx11_mlp_v4_swiglu", False):
            tp_par = getattr(mod, "tp_size", 1) == 2
            sig = (n, k, tp_par)
            if sig not in seen_sw:
                seen_sw.add(sig)
                warm_up_gfx11_mlp_v4_swiglu(qw, ws, off, parallel=False)
                if tp_par:
                    warm_up_gfx11_mlp_v4_swiglu(qw, ws, off, parallel=True)
                    warm_up_gfx11_mlp_v4_swiglu(
                        qw, ws, off, parallel=True, single_round=True
                    )
        if (n, k) not in seen_w4a8:
            seen_w4a8.add((n, k))
            warm_up_gfx11_mlp_v4_w4a8(qw, ws, off)
