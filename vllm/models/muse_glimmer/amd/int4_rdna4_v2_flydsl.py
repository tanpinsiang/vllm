# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Next-generation native FlyDSL W4A8 kernels for RDNA 4 (`gfx1201` / R9700).

Implements two opt-in kernel families preserving the exact `fractional_q4`
integer contract (`GROUP=256`, untouched `int4_rdna4.pack()` layout, exact
segmented FP32 reduction order -> `diff_elems == 0` vs `int4_rdna4.w4a8()` and
strict row invariance across all `M`):

1. `VLLM_ROCM_GLIMMER_RDNA4_K3_V2` (`M >= 48`):
   - Packed-UINT4 double-buffered LDS weight staging loaded via 100% coalesced
     512-byte `buffer_load_b128` + `v_permlanex16_b32` (zero unpacked weight
     bloat, 2x smaller LDS, 2x-4x fewer barriers per K=256 group, zero-bank-
     conflict `ds_store/ds_load` of packed UINT4, register-level nibble unpack
     directly into A/B-swapped `v_wmma_i32_16x16x16_iu8`).
   - Direct coalesced `buffer_load_b128` activation (`qx`) streaming (zero A
     LDS) and wave-uniform `s_buffer_load_b256` (`s_load_b256`) for `ws`/`off`
     (zero factor LDS, hardware `v_fma_mix_f32` dequant).
   - Specialized `M=48..128` TP1 & TP2 tile family (`BM=64, BN=32/64/128`,
     exact segment-slot `SPLIT_K in {1, 2, 3}` when `grid < 128` WGs) plus
     high-occupancy `M >= 256` prefill tiles (`BM=128, BN=128` / `64x128` /
     `128x64`, `<= 120-128` VGPRs, 0 spills, software-pipelined `vmcnt(N>0)`).

2. `VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_M16` (`1 <= M <= 32`):
   - 64-col sub-step rolling weight-only prefetch (`4*tiles` VGPRs) + branchless
     unconditional clamped prefetch after `x` loads (`s_wait_loadcnt >= tiles`,
     zero `vmcnt(0)` K-loop stalls) + direct `hi/lo` `v_wmma_i32_16x16x32_iu4`
     accumulation + post-loop `fs`/`ss` loads (`<= 120` VGPRs = 12-16 w/SIMD,
     0 spills, 0 artificial LDS padding) across all projections (`qkv`, `o`,
     `down`, `gate_up`, `lm_head`, TP1 & TP2), with both intra-WG `waves_k`
     and exact segment-slot inter-WG `SPLIT_K in {1, 2, 3, 4}`.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)
_PLX_SEL0 = 0x76543210
_PLX_SEL1 = 0xFEDCBA98 - (1 << 32)


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


def _i32(value):
    return fx.Int32(value).ir_value()


def _flag(value: bool):
    i1 = ir.IntegerType.get_signless(1)
    return llvm.mlir_constant(ir.IntegerAttr.get(i1, int(value)))


def _uniform(value):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(value)], [], [])
    )


def _lane_id():
    i32 = ir.IntegerType.get_signless(32)
    raw = llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
    res = llvm.inline_asm(i32, [raw], "", "=v,0", has_side_effects=True)
    return fx.Int32(res[0] if isinstance(res, (list, tuple)) else res)


def _permlanex16(val):
    i32 = ir.IntegerType.get_signless(32)
    v = _i32(val)
    return fx.Int32(
        fx.rocdl.permlanex16(i32, v, v, _i32(_PLX_SEL0), _i32(_PLX_SEL1), False, False)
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


def _sload8(ptr, offset):
    """Load 16 contiguous FP16 values using FlyDSL 0.5.5 scalar loads."""
    lo = fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)
    hi = fx.rocdl.s_buffer_load(ptr, _uniform(offset + 4), count=4)
    return tuple(lo[i] for i in range(4)) + tuple(hi[i] for i in range(4))


def _load_f16(ptr, offset, soffset=0):
    """One FP16 value as FP32."""
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    half = llvm.call_intrinsic(
        ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
    )
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, half))


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _unpack_f16_pair(word):
    """Unpack 2 packed FP16 values in an i32 into `(lo_f32, hi_f32)`."""
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _bf16_pair(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v0).to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v1).to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _wmma_iu8(a, b, acc, sign_a: bool, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v, b_v = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x16_iu8_(
        v8, a_v, b_v, acc.ir_value(), sign_a=sign_a, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _wmma_iu4(a, b, acc, signed: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v, b_v = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=signed, sign_b=False, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _dot4(a, b, acc):
    args = [_flag(True), _i32(a), _flag(False), _i32(b), _i32(acc), _flag(False)]
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.amdgcn.sudot4", args, [], []))


def _nibbles(words):
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _code_offset(tile, k: int, block, pos):
    return tile // 2 * (k * 16) + block * 512 + (tile % 2 * 16 + pos) * 16


def _factor_offset(tile, groups: int, pos):
    return tile // 2 * (groups * _FACTOR_BYTES) + (tile % 2 * 16 + pos) * 2


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


# ============================================================================
# Shared Exact Segment-Slot Split-K Reduction Kernel
# ============================================================================


@functools.cache
def _build_reduce_segs(segs: int):
    """Reduce `[SEGS, M, N]` FP32 segment partials in exact order `0..SEGS-1`.

    Preserves exact `bf16(xs[row] * (0.0 + part_0 + part_1 + ...))` rounding
    (`diff_elems == 0`) with coalesced `buffer_load_b128` + `global_store_b128`
    (8 contiguous outputs per thread, zero LDS, <= 24 VGPRs).
    """
    THREADS = 256

    @flyc.kernel(
        name=f"glimmer_w4a8_reduce_segs_s{segs}",
        known_block_size=[THREADS, 1, 1],
    )
    def glimmer_reduce_segs(
        parts: fx.Tensor,
        xs: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        pp = fx.get_iter(fx.rocdl.make_buffer_tensor(parts))
        op = fx.get_iter(out)
        idx = fx.block_idx.x * THREADS + fx.thread_idx.x
        chunks_per_row = n // 8
        total_chunks = m * chunks_per_row
        if idx < total_chunks:
            row = idx // chunks_per_row
            col_chunk = idx % chunks_per_row
            elem_base = row * n + col_chunk * 8
            seg_stride_bytes = m * n * 4
            byte_off = elem_base * 4

            acc = [fx.Float32(0.0)] * 8
            for s in range_constexpr(segs):
                s_off = s * seg_stride_bytes
                v0 = _load(pp, byte_off, width=4, soffset=s_off)
                v1 = _load(pp, byte_off + 16, width=4, soffset=s_off)
                for e in range_constexpr(4):
                    acc[e] = acc[e] + fx.Int32(v0[e]).bitcast(fx.Float32)
                    acc[4 + e] = acc[4 + e] + fx.Int32(v1[e]).bitcast(fx.Float32)

            scale = fx.Float32(xs[row])
            words = [
                _bf16_pair(acc[2 * e] * scale, acc[2 * e + 1] * scale)
                for e in range_constexpr(4)
            ]
            out_off = fx.Int64(row) * fx.Int64(n // 2) + fx.Int64(col_chunk * 4)
            fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), op + out_off)

    @flyc.jit
    def launch(
        parts: fx.Tensor,
        xs: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_reduce_segs(parts, xs, out, m, n).launch(
            grid=(grid_x,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Deliverable 1: `VLLM_ROCM_GLIMMER_RDNA4_K3_V2` (`M >= 48`)
# ============================================================================


@dataclass(frozen=True)
class K3V2Config:
    """Packed-UINT4 double-buffered LDS + A-direct `iu8` WMMA tile for gfx1201."""

    bm: int
    bn: int
    waves_m: int
    waves_n: int
    k_stage: int = 128
    split_k: int = 1
    group_n: int = 8
    hint: int = 0


K3V2_SWEEP_CONFIGS: tuple[tuple[str, K3V2Config], ...] = (
    # Mid-M (M=48..128) TP1 & TP2 high-CU-fill tiles (<=120 VGPRs, 12-16 w/SIMD)
    ("k3v2_64x64_w2x2_ks128_sk1", K3V2Config(64, 64, 2, 2, 128, 1, 4, 0)),
    ("k3v2_64x64_w2x2_ks256_sk1", K3V2Config(64, 64, 2, 2, 256, 1, 4, 0)),
    ("k3v2_64x64_w2x2_ks128_sk2", K3V2Config(64, 64, 2, 2, 128, 2, 4, 0)),
    ("k3v2_64x64_w2x2_ks256_sk2", K3V2Config(64, 64, 2, 2, 256, 2, 4, 0)),
    ("k3v2_64x32_w2x2_ks256_sk1", K3V2Config(64, 32, 2, 2, 256, 1, 4, 0)),
    ("k3v2_64x128_w2x4_ks128_sk1", K3V2Config(64, 128, 2, 4, 128, 1, 4, 0)),
    ("k3v2_64x128_w2x4_ks128_sk2", K3V2Config(64, 128, 2, 4, 128, 2, 4, 0)),
    ("k3v2_64x128_w4x2_ks128_sk1", K3V2Config(64, 128, 4, 2, 128, 1, 4, 0)),
    ("k3v2_128x64_w4x2_ks128_sk1", K3V2Config(128, 64, 4, 2, 128, 1, 4, 0)),
    ("k3v2_128x64_w4x2_ks256_sk1", K3V2Config(128, 64, 4, 2, 256, 1, 4, 0)),
    ("k3v2_128x64_w4x2_ks256_sk2", K3V2Config(128, 64, 4, 2, 256, 2, 4, 0)),
    # Large-M (M >= 256) high-throughput prefill tiles (<=128 VGPRs, 12 w/SIMD)
    ("k3v2_128x128_w4x4_ks128_gn8", K3V2Config(128, 128, 4, 4, 128, 1, 8, 0)),
    ("k3v2_128x128_w4x4_ks128_gn4", K3V2Config(128, 128, 4, 4, 128, 1, 4, 0)),
    ("k3v2_128x128_w4x4_ks256_gn8", K3V2Config(128, 128, 4, 4, 256, 1, 8, 0)),
    ("k3v2_128x128_w8x2_ks128_gn8", K3V2Config(128, 128, 8, 2, 128, 1, 8, 0)),
    ("k3v2_128x128_w8x2_ks256_gn8", K3V2Config(128, 128, 8, 2, 256, 1, 8, 0)),
)


def pick_k3v2_config(rows: int, n: int, k: int) -> K3V2Config:
    """Select an R9700 (64-CU gfx1201) K3 v2 tile for both TP1 and TP2 shapes."""
    g = k // GROUP
    segs = g // segment_groups(g)
    gn = 8 if k <= 8192 else 4

    # Mid-M regime (M=48..128: c16 / c32 on both 1x R9700 TP1 & 2x R9700 TP2).
    if rows <= 64:
        # Target >= 128 WGs across 64 CUs so every CU stays saturated.
        grid_n64 = -(-n // 64)
        if grid_n64 < 128:
            if segs >= 2:
                # TP2 qkv (68*2=136 WGs), o/down (104*2=208 WGs): SK=2 drops
                # `total` from VGPRs -> <=96 VGPRs (16 w/SIMD), 1 barrier/group!
                return K3V2Config(64, 64, 2, 2, 256, 2, 4, 0)
            # SEGS == 1 (TP2 o_proj 6656x2048): BN=32 gives 208 WGs, 0 workspace!
            return K3V2Config(64, 32, 2, 2, 256, 1, 4, 0)
        if n <= 9216:
            # TP1 qkv (8704 -> 136 WGs): 8 KiB LDS, <=120 VGPRs (12 w/SIMD), 0 ws!
            return K3V2Config(64, 64, 2, 2, 128, 1, 4, 0)
        # Wide-N (gate_up TP1/TP2, lm_head TP1/TP2): BN=128 gives 156..1579 WGs
        # with 2x activation reuse per weight stage (<=120 VGPRs, 12 w/SIMD).
        return K3V2Config(64, 128, 2, 4, 128, 1, gn, 0)

    if rows <= 128:
        grid_m64 = -(-rows // 64)
        grid_n64 = -(-n // 64)
        if n <= 9216:
            # At M=65..128, grid_m64=2 -> 136..272 WGs with SK=1 (0 workspace),
            # 8 KiB LDS, <=120 VGPRs (12 w/SIMD).
            if grid_m64 * grid_n64 >= 128:
                return K3V2Config(64, 64, 2, 2, 128, 1, 4, 0)
            if segs >= 2:
                return K3V2Config(64, 64, 2, 2, 256, 2, 4, 0)
            return K3V2Config(64, 32, 2, 2, 256, 1, 4, 0)
        # gate_up (19968 / 39936) & lm_head at M=65..128: 312..3158 WGs.
        return K3V2Config(64, 128, 2, 4, 128, 1, gn, 0)

    # Large-M prefill regime (M >= 129, esp. M=256..2048 for 8K..128K prefill).
    if rows <= 256 and n <= 9216:
        # Keeps >= 136..272 WGs at M=256 on narrow-N TP1/TP2 shapes.
        return K3V2Config(128, 64, 4, 2, 256, 1, gn, 0)
    # 128x128 (4x4 = 16w, TM=2, TN=2, packed UINT4 in 16 KiB LDS, 2 barriers/G,
    # <=120 VGPRs = 12 w/SIMD = 3 WGs/WGP, B_PER_WAVE=1, b128 + s_load_b256).
    return K3V2Config(128, 128, 4, 4, 128, 1, gn, 0)


@functools.cache
def _build_k3v2(K: int, cfg: K3V2Config, _strip_barrier: bool = False):
    """Build a native FlyDSL K3 v2 packed-UINT4 LDS + A-direct `iu8` kernel."""
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, split_k = cfg.k_stage, cfg.split_k
    group_n, hint = cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert split_k >= 1 and split_k <= SEGS
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bn % 32 == 0 and bm % (16 * waves_m) == 0
    BN_STRIPS = bn // 32
    BN_TILES = bn // 16
    assert BN_TILES % waves_n == 0
    TM = bm // (16 * waves_m)
    TN = BN_TILES // waves_n

    assert k_stage in (128, 256)
    STAGES_PER_G = GROUP // k_stage  # 2 for ks128, 1 for ks256
    K_BLK32 = k_stage // 32  # 4 for ks128, 8 for ks256
    B_UNITS = K_BLK32 * BN_STRIPS
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES

    # Packed UINT4 LDS layout: [K_BLK32, BN_TILES, 32 lanes, 2 dwords] -> 64 dw/panel.
    # Zero bank conflicts on ds_store_b64 and ds_load_2addr_b64 (combines 2 tiles
    # into 1x 128-bit LDS read with only 4 live bw VGPRs!).
    PANEL_DW = 64
    STAGE_DW = K_BLK32 * BN_TILES * PANEL_DW
    HOLD_DW = B_PER_WAVE * 4
    CELLS = TM * TN * 8
    HAS_TOTAL = (split_k == 1) and (SEGS > 1)
    # Segment distribution across split_k WGs (covers both even and uneven splits,
    # e.g. split_k=2 on SEGS=3 -> [0,1] and [2], or split_k=4 on SEGS=6).
    BASE_SEGS = SEGS // split_k
    REM_SEGS = SEGS % split_k

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, 2 * STAGE_DW, 16]

    kname = (
        f"glimmer_k3v2_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_sk{split_k}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_int4_w4a8_k3v2(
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
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        lds_base = fx.SharedAllocator().allocate(Smem).peek().buf.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16

        pid = _uniform(fx.block_idx.x)
        if const_expr(group_n > 1):
            strip_size = _uniform(grid_m * group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * group_n)
            rem_n_blk = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n_blk < group_n).select(rem_n_blk, fx.Int32(group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)
        else:
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)

        if const_expr(split_k > 1):
            sk = _uniform(fx.block_idx.y)
            seg_extra_before = _uniform((sk < REM_SEGS).select(sk, fx.Int32(REM_SEGS)))
            seg_start = _uniform(sk * BASE_SEGS + seg_extra_before)
            seg_count = _uniform(
                (sk < REM_SEGS).select(fx.Int32(BASE_SEGS + 1), fx.Int32(BASE_SEGS))
            )
            g_start = _uniform(seg_start * SEG)
            g_end = _uniform((seg_start + seg_count) * SEG)
        else:
            seg_start = fx.Int32(0)
            seg_count = fx.Int32(SEGS)
            g_start = fx.Int32(0)
            g_end = fx.Int32(G)

        row0 = _uniform(m_block * bm)
        strip0 = _uniform(n_block * BN_STRIPS)
        tile0 = _uniform(n_block * BN_TILES)
        n_strips = _uniform(n // 32)
        n_tiles = _uniform(n // 16)
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)
        wtile0 = _uniform(wn * TN)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_strip(s):
            return _uniform((s < n_strips).select(s, fx.Int32(0)))

        def clamp_tile(t):
            return _uniform((t < n_tiles).select(t, fx.Int32(0)))

        # Direct global activation (`qx`) offsets: ONLY TM VGPRs live in loop.
        x_voffs = [
            clamp_m(row0 + (band0 + b) * 16 + pos) * K + half * 16
            for b in range_constexpr(TM)
        ]

        # Weight staging: 100% coalesced 512B buffer_load_b128 per (N32, K32).
        # All strip/panel offsets are wave-uniform SGPRs; lane offsets are
        # rematerialized via mbcnt_lo inside wfetch/wstore to keep live VGPRs minimal.
        w_unit_soffs = []
        w_lds_panel_soffs = []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave * B_PER_WAVE + c) if const_expr(B_PER_WAVE > 1) else wave
            u_k32 = _uniform(u // BN_STRIPS)
            u_strip = _uniform(u % BN_STRIPS)
            st_safe = clamp_strip(strip0 + u_strip)
            w_unit_soffs.append(_uniform(st_safe * (K * 16) + u_k32 * 512))
            w_lds_panel_soffs.append(_uniform((u_k32 * BN_TILES + u_strip * 2) * 64))
        w_rd_voff = wtile0 * 64 + lane * 2

        hold = fx.make_rmem_tensor(HOLD_DW, fx.Int32)

        def wfetch(g_val, s_idx_val):
            w_voff = _lane_id() * 16
            stage_soff = _uniform(g_val * _CODE_BYTES + s_idx_val * (K_BLK32 * 512))
            for c in range_constexpr(B_PER_WAVE):
                v = _load(
                    wp,
                    w_voff,
                    width=4,
                    hint=hint,
                    soffset=_uniform(w_unit_soffs[c] + stage_soff),
                )
                for i in range_constexpr(4):
                    hold[c * 4 + i] = v[i]

        def _xchg_pair(w0, w1, w2, w3, is_h0):
            # Swap half=0's (w2, w3) with half=1's (w0, w1) in 2x v_permlanex16_b32.
            pa = _permlanex16(is_h0.select(w2, w0))
            pb = _permlanex16(is_h0.select(w3, w1))
            t0_0 = is_h0.select(w0, pa)
            t0_1 = is_h0.select(w1, pb)
            t1_0 = is_h0.select(pa, w2)
            t1_1 = is_h0.select(pb, w3)
            return t0_0, t0_1, t1_0, t1_1

        def wstore(buf_off):
            ws_lane = _lane_id()
            is_h0 = ws_lane < 16
            ws_l2 = ws_lane * 2
            for c in range_constexpr(B_PER_WAVE):
                a0, a1, b0, b1 = _xchg_pair(
                    fx.Int32(hold[c * 4 + 0]),
                    fx.Int32(hold[c * 4 + 1]),
                    fx.Int32(hold[c * 4 + 2]),
                    fx.Int32(hold[c * 4 + 3]),
                    is_h0,
                )
                base_p = buf_off + w_lds_panel_soffs[c] + ws_l2
                fx.ptr_store(
                    fx.Vector.from_elements([a0, a1], fx.Int32),
                    lds_base + base_p,
                )
                fx.ptr_store(
                    fx.Vector.from_elements([b0, b1], fx.Int32),
                    lds_base + (base_p + 64),
                )

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def _load_x_band(g_val, k32_byte_off: int, b: int):
            soff = _uniform(g_val * GROUP + k32_byte_off)
            return _load(xp, x_voffs[b], width=4, soffset=soff)

        def _wmma_band_j(w_d0, w_d1, xv, b: int, j: int, acc):
            c = b * TN + j
            w0_lo = w_d0 & _LOW
            w0_hi = (w_d0 >> 4) & _LOW
            acc[c] = _wmma_iu8(
                [w0_lo, w0_hi], [fx.Int32(xv[0]), fx.Int32(xv[1])], acc[c], False, True
            )
            w1_lo = w_d1 & _LOW
            w1_hi = (w_d1 >> 4) & _LOW
            acc[c] = _wmma_iu8(
                [w1_lo, w1_hi], [fx.Int32(xv[2]), fx.Int32(xv[3])], acc[c], False, True
            )
            return acc

        def _load_sx_raw(g_val):
            sx_pos = _lane_id() % 16
            sx_soff = _uniform(g_val * 4)
            return [
                _load(
                    sp,
                    clamp_m(row0 + (band0 + b) * 16 + sx_pos) * (G * 4),
                    width=1,
                    soffset=sx_soff,
                )
                for b in range_constexpr(TM)
            ]

        def _dequant_group(g_val, acc, sx_raw, part):
            dq_half = _lane_id() // 16
            is_h0 = dq_half == 0
            sx_f = [fx.Int32(sx_raw[b]).to(fx.Float32) for b in range_constexpr(TM)]
            # s_buffer_load takes i32 element offsets (1 strip-group = 64B = 16 i32;
            # 1 tile = 32B = 8 i32).
            g_f_dw = _uniform(g_val * 16)
            for j in range_constexpr(TN):
                tl = clamp_tile(tile0 + wtile0 + j)
                f_dw = _uniform((tl // 2) * (G * 16) + g_f_dw + (tl % 2) * 8)
                # Wave-uniform 32-byte s_load_b256 on independent scalar pipe!
                ws_s = _sload8(fp, f_dw)
                off_s = _sload8(zp, f_dw)
                ws_v = []
                off_v = []
                for e in range_constexpr(4):
                    ww = is_h0.select(fx.Int32(ws_s[e]), fx.Int32(ws_s[4 + e]))
                    ow = is_h0.select(fx.Int32(off_s[e]), fx.Int32(off_s[4 + e]))
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    ws_v.append(w0)
                    ws_v.append(w1)
                    off_v.append(o0)
                    off_v.append(o1)
                for b in range_constexpr(TM):
                    c = b * TN + j
                    s_b = sx_f[b]
                    for i in range_constexpr(8):
                        dot = fx.Int32(acc[c][i]).to(fx.Float32)
                        val = _fma(off_v[i], s_b, dot)
                        part[c * 8 + i] = _fma(ws_v[i], val, part[c * 8 + i])
                fx.rocdl.sched_barrier(0)

        def _issue_wfetch_tail(g_val, g_nxt, s_idx: int):
            if const_expr(STAGES_PER_G == 1):
                g_pf = _uniform((g_val + 2 < g_end).select(g_val + 2, g_start))
                wfetch(g_pf, fx.Int32(0))
            elif const_expr(s_idx == 0):
                wfetch(g_nxt, fx.Int32(0))
            else:
                wfetch(g_nxt, fx.Int32(1))

        def run_stage(g_val, g_nxt, s_idx: int, cur_off, nxt_off, acc, is_last: bool):
            # Issue first K=32 activation loads BEFORE wstore so wstore's wait
            # leaves rx in flight (`s_wait_loadcnt TM`, zero vmcnt(0) stall!).
            k_base_bytes = s_idx * k_stage
            rx = [_load_x_band(g_val, k_base_bytes, b) for b in range_constexpr(TM)]
            fx.rocdl.sched_barrier(0)
            wstore(nxt_off)
            fx.rocdl.sched_barrier(0)
            sx_raw = None

            if const_expr(TM == 2):
                # Loop `j` outside `b` and unpack one packed dword at a time
                # (only 2 live bw VGPRs + 2 live unpack VGPRs -> <=120 VGPRs =
                # 12 w/SIMD = 3 WGs/WGP!). Pre-issue next rx[0] (or tail sx +
                # wfetch) before j=0's b=1 runs so EVERY wait in the K-loop has
                # s_wait_loadcnt >= 1 (0 vmcnt(0) stalls!).
                for k32 in range_constexpr(K_BLK32):
                    p_off = cur_off + k32 * BN_TILES * 64
                    rx_nxt0 = None
                    for j in range_constexpr(TN):
                        bw_j = fx.ptr_load(
                            lds_base + (p_off + w_rd_voff + j * 64),
                            result_type=v2i32,
                        )
                        if const_expr(j == 0 and k32 + 1 < K_BLK32):
                            rx_nxt0 = _load_x_band(
                                g_val, k_base_bytes + (k32 + 1) * 32, 0
                            )
                        if const_expr(j == 0 and k32 == K_BLK32 - 1 and is_last):
                            sx_raw = _load_sx_raw(g_val)
                        if const_expr(
                            j == 0 and k32 == K_BLK32 - 1 and B_PER_WAVE == 1
                        ):
                            fx.rocdl.sched_barrier(0)
                            _issue_wfetch_tail(g_val, g_nxt, s_idx)
                        fx.rocdl.sched_barrier(0)
                        w_d0 = fx.Int32(bw_j[0])
                        w0_lo = w_d0 & _LOW
                        w0_hi = (w_d0 >> 4) & _LOW
                        for b in range_constexpr(2):
                            c = b * TN + j
                            xv = rx[b]
                            acc[c] = _wmma_iu8(
                                [w0_lo, w0_hi],
                                [fx.Int32(xv[0]), fx.Int32(xv[1])],
                                acc[c],
                                False,
                                True,
                            )
                        if const_expr(
                            j == TN - 1 and k32 == K_BLK32 - 1 and B_PER_WAVE >= 2
                        ):
                            # xv[0:1] of both bands are dead (-4 VGPRs!) before
                            # B_PER_WAVE>=2 wfetch allocates -> <=120 VGPRs!
                            fx.rocdl.sched_barrier(0)
                            _issue_wfetch_tail(g_val, g_nxt, s_idx)
                        fx.rocdl.sched_barrier(0)
                        w_d1 = fx.Int32(bw_j[1])
                        w1_lo = w_d1 & _LOW
                        w1_hi = (w_d1 >> 4) & _LOW
                        for b in range_constexpr(2):
                            c = b * TN + j
                            xv = rx[b]
                            acc[c] = _wmma_iu8(
                                [w1_lo, w1_hi],
                                [fx.Int32(xv[2]), fx.Int32(xv[3])],
                                acc[c],
                                False,
                                True,
                            )
                        fx.rocdl.sched_barrier(0)
                    if const_expr(k32 + 1 < K_BLK32):
                        rx[0] = rx_nxt0
                        rx[1] = _load_x_band(g_val, k_base_bytes + (k32 + 1) * 32, 1)
                        fx.rocdl.sched_barrier(0)
            else:
                # TM == 1 (e.g. 128x128 w8x2, TN=4): process 1 tile at a time
                # (2 bw + 2 unpack VGPRs -> <=120 VGPRs = 12 w/SIMD) and issue
                # next rx (or tail sx + wfetch) at j=0 so EVERY wait is >= 1!
                for k32 in range_constexpr(K_BLK32):
                    p_off = cur_off + k32 * BN_TILES * 64
                    rx_nxt = None
                    for j in range_constexpr(TN):
                        bw_j = fx.ptr_load(
                            lds_base + (p_off + w_rd_voff + j * 64),
                            result_type=v2i32,
                        )
                        if const_expr(j == 0):
                            if const_expr(k32 + 1 < K_BLK32):
                                rx_nxt = [
                                    _load_x_band(
                                        g_val, k_base_bytes + (k32 + 1) * 32, b
                                    )
                                    for b in range_constexpr(TM)
                                ]
                            else:
                                if const_expr(is_last):
                                    sx_raw = _load_sx_raw(g_val)
                                _issue_wfetch_tail(g_val, g_nxt, s_idx)
                        fx.rocdl.sched_barrier(0)
                        acc = _wmma_band_j(
                            fx.Int32(bw_j[0]), fx.Int32(bw_j[1]), rx[0], 0, j, acc
                        )
                        fx.rocdl.sched_barrier(0)
                    if const_expr(k32 + 1 < K_BLK32):
                        rx = rx_nxt

            return acc, sx_raw

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        # Prologue: load stage 0 into LDS buf 0, barrier, then prefetch stage 1.
        wfetch(g_start, fx.Int32(0))
        wstore(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        if const_expr(STAGES_PER_G == 2):
            wfetch(g_start, fx.Int32(1))
        else:
            g_s1 = _uniform((g_start + 1 < g_end).select(g_start + 1, g_start))
            wfetch(g_s1, fx.Int32(0))

        for seg_i in range(seg_count):
            seg_abs = _uniform(seg_start + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc = [zero_v8] * (TM * TN)

                if const_expr(STAGES_PER_G == 2):
                    acc, _ = run_stage(
                        g_val, g_nxt, 0, fx.Int32(0), fx.Int32(STAGE_DW), acc, False
                    )
                    if const_expr(not _strip_barrier):
                        _barrier()
                    acc, sx_raw = run_stage(
                        g_val, g_nxt, 1, fx.Int32(STAGE_DW), fx.Int32(0), acc, True
                    )
                    _dequant_group(g_val, acc, sx_raw, part)
                    if const_expr(not _strip_barrier):
                        _barrier()
                else:
                    # k_stage == 256: ONLY ONE BARRIER PER ENTIRE K=256 GROUP!
                    rel_g = _uniform(g_val - g_start)
                    parity = _uniform(rel_g & 1)
                    cur_off = _uniform(
                        (parity == 0).select(fx.Int32(0), fx.Int32(STAGE_DW))
                    )
                    nxt_off = _uniform(
                        (parity == 0).select(fx.Int32(STAGE_DW), fx.Int32(0))
                    )
                    acc, sx_raw = run_stage(
                        g_val, g_nxt, 0, cur_off, nxt_off, acc, True
                    )
                    _dequant_group(g_val, acc, sx_raw, part)
                    if const_expr(not _strip_barrier):
                        _barrier()

            if const_expr(split_k > 1):
                # Write exact FP32 segment sum into workspace[seg_abs, row, col].
                ep_lane = _lane_id()
                ep_pos, ep_half = ep_lane % 16, ep_lane // 16
                seg_base = fx.Int64(seg_abs) * fx.Int64(m) * fx.Int64(n)
                n_i64 = fx.Int64(n)
                for b in range_constexpr(TM):
                    row = row0 + (band0 + b) * 16 + ep_pos
                    if row < m:
                        row_off = seg_base + fx.Int64(row) * n_i64
                        for j in range_constexpr(TN):
                            col0 = (tile0 + wtile0 + j) * 16 + ep_half * 8
                            if col0 < n:
                                c = b * TN + j
                                v0 = fx.Vector.from_elements(
                                    [
                                        fx.Float32(part[c * 8 + e])
                                        for e in range_constexpr(4)
                                    ],
                                    fx.Float32,
                                )
                                v1 = fx.Vector.from_elements(
                                    [
                                        fx.Float32(part[c * 8 + 4 + e])
                                        for e in range_constexpr(4)
                                    ],
                                    fx.Float32,
                                )
                                fx.ptr_store(v0, op + (row_off + fx.Int64(col0)))
                                fx.ptr_store(v1, op + (row_off + fx.Int64(col0 + 4)))
            elif const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        if const_expr(split_k == 1):
            # Coalesced 16-byte (8 BF16) epilogue stores.
            ep_lane = _lane_id()
            ep_pos, ep_half = ep_lane % 16, ep_lane // 16
            n_half = fx.Int64(n // 2)
            src_arr = total if const_expr(HAS_TOTAL) else part
            for b in range_constexpr(TM):
                row = row0 + (band0 + b) * 16 + ep_pos
                if row < m:
                    scale = fx.Float32(xs[row])
                    row_off = fx.Int64(row) * n_half
                    for j in range_constexpr(TN):
                        col0 = (tile0 + wtile0 + j) * 16 + ep_half * 8
                        if col0 < n:
                            c = b * TN + j
                            words = [
                                _bf16_pair(
                                    fx.Float32(src_arr[c * 8 + 2 * e]) * scale,
                                    fx.Float32(src_arr[c * 8 + 2 * e + 1]) * scale,
                                )
                                for e in range_constexpr(4)
                            ]
                            fx.ptr_store(
                                fx.Vector.from_elements(words, fx.Int32),
                                op + (row_off + fx.Int64(col0 // 2)),
                            )

    @flyc.jit
    def launch(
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
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_w4a8_k3v2(
            qx, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n, split_k), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


def w4a8_k3v2(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: K3V2Config | None = None,
    *,
    _strip_barrier: bool = False,
) -> torch.Tensor:
    """Execute Deliverable 1 (K3 v2) W4A8 matmul on `gfx1201`."""
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    cfg = config or pick_k3v2_config(m, n, k)
    g = k // GROUP
    segs = g // segment_groups(g)
    if cfg.split_k > segs:
        cfg = K3V2Config(
            cfg.bm,
            cfg.bn,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            segs,
            cfg.group_n,
            cfg.hint,
        )
    stream = torch.cuda.current_stream()
    grid_m = -(-m // cfg.bm)
    grid_n = -(-n // cfg.bn)
    if cfg.split_k == 1:
        _build_k3v2(k, cfg, _strip_barrier=_strip_barrier)(
            qx.view(-1).view(torch.int32),
            xs,
            sx.view(-1),
            qw.view(-1).view(torch.int32),
            ws.view(-1).view(torch.int32),
            off.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return out

    parts = qx.new_empty((segs, m, n), dtype=torch.float32)
    _build_k3v2(k, cfg, _strip_barrier=_strip_barrier)(
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1).view(torch.int32),
        off.view(-1).view(torch.int32),
        parts.view(-1),
        m,
        n,
        grid_m,
        grid_n,
        stream,
    )
    chunks = m * (n // 8)
    _build_reduce_segs(segs)(
        parts.view(-1).view(torch.int32),
        xs,
        out.view(-1).view(torch.int32),
        m,
        n,
        -(-chunks // 256),
        stream,
    )
    return out


def warm_up_k3v2(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile every reachable K3 v2 schedule for this packed layer."""
    n, k = ws.shape[0], qw.shape[1] * 2
    cfgs = {
        pick_k3v2_config(rows, n, k)
        for rows in (48, 64, 65, 96, 128, 129, 256, 512, 1024, 2048)
    }
    x = torch.zeros((48, k), dtype=torch.bfloat16, device=qw.device)
    from . import int4_rdna4

    qx, xs, sx = int4_rdna4.act_quant(x)
    for cfg in sorted(
        cfgs,
        key=lambda c: (
            c.bm,
            c.bn,
            c.waves_m,
            c.waves_n,
            c.k_stage,
            c.split_k,
            c.group_n,
        ),
    ):
        w4a8_k3v2(qx, xs, sx, qw, ws, off, config=cfg)


# ============================================================================
# Deliverable 2: `VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_M16` (`1 <= M <= 32`)
# ============================================================================


@dataclass(frozen=True)
class PipelinedM16Config:
    """Low-VGPR 64-col sub-step rolling-prefetch W4A8 streaming config."""

    rows: int
    tiles: int
    waves_k: int = 1
    split_k: int = 1
    hint: int = 1


def pick_m16_config(rows: int, n: int, k: int) -> PipelinedM16Config:
    """Select an R9700 low-VGPR pipelined config for `1 <= rows <= 32` (TP1 & TP2)."""
    g = k // GROUP
    segs = g // segment_groups(g)
    band = rows if rows <= 2 else (16 if rows <= 16 else 32)

    if band == 32:
        # Single weight pass across all 32 rows (BANDS=2, tiles=1 -> <=116 VGPRs,
        # 12 w/SIMD, zero staging barriers).
        waves_k = segs if n <= 8704 else 1
        return PipelinedM16Config(rows=32, tiles=1, waves_k=waves_k, split_k=1, hint=1)

    # Narrow-N projections (qkv, o, down on TP1 & TP2): ensure >= 128 WGs and
    # strong wave fill across 128 SIMDs at <=96-116 VGPRs (12-16 w/SIMD).
    if n <= 6656:
        # TP2 qkv (4352 -> 272 WGs), TP1/TP2 o & down (6656 -> 416 WGs):
        # tiles=1 gives 2x more WGs (272..416 >= 128 WGs!), <=84 VGPRs = 16 w/SIMD!
        return PipelinedM16Config(rows=band, tiles=1, waves_k=segs, split_k=1, hint=1)
    if n <= 8704:
        # TP1 qkv (8704 -> 272 WGs with tiles=2, waves_k=2 -> 544 waves, <=116 VGPRs).
        return PipelinedM16Config(rows=band, tiles=2, waves_k=segs, split_k=1, hint=1)
    # Wide-N projections (gate_up TP1/TP2, lm_head TP1/TP2): 624..6314 WGs,
    # zero LDS, <=116 VGPRs (12 w/SIMD).
    return PipelinedM16Config(rows=band, tiles=2, waves_k=1, split_k=1, hint=1)


@functools.cache
def _build_pipelined_m16(K: int, cfg: PipelinedM16Config, _strip_barrier: bool = False):
    """Low-VGPR 64-col sub-step pipelined W4A8 streaming kernel for `gfx1201`.

    Applies the proven `6097416bc5` `stream_swiglu` microarchitecture to every
    general W4A8 projection (`qkv`, `o`, `down`, `gate_up`, `lm_head`):
    - Rolling 64-col weight-only prefetch (`4 * tiles` VGPRs, branchless
      unconditional clamped next-substep issued AFTER `x` loads -> guaranteed
      `s_wait_loadcnt >= tiles`, zero `vmcnt(0)` stalls in K-loop).
    - Direct `hi/lo` `v_wmma_i32_16x16x32_iu4` accumulation across the 4 sub-steps
      (`sum((hi<<4)+lo) == (sum(hi)<<4)+sum(lo)`), or `v_dot4_i32_iu8` for `M<=2`.
    - Post-loop `fs`/`ss` loads so factors/row-sums never overlap inner loop VGPRs.
    - Supports both intra-WG `waves_k` LDS segment reduction and inter-WG
      exact segment-slot `split_k in {1, 2, 3, 4}` (`diff_elems == 0`).
    """
    rows, tiles = cfg.rows, cfg.tiles
    waves_k, split_k, hint = cfg.waves_k, cfg.split_k, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert split_k >= 1 and waves_k >= 1
    assert split_k * waves_k <= SEGS
    if split_k == 1:
        assert SEGS % waves_k == 0
        WAVE_SEGS = SEGS // waves_k
        BASE_WORK_SEGS = SEGS
        REM_WORK_SEGS = 0
    else:
        assert waves_k == 1 or (SEGS % (split_k * waves_k) == 0)
        BASE_WORK_SEGS = SEGS // split_k
        REM_WORK_SEGS = SEGS % split_k
        WAVE_SEGS = BASE_WORK_SEGS // waves_k

    DOT = rows < 16
    BANDS = 1 if DOT else rows // 16
    ROWS_LANE = rows if DOT else 8
    THREADS = 32 * waves_k
    COLS = 16 * tiles
    CELLS = BANDS * tiles * ROWS_LANE
    HAS_TOTAL = (split_k == 1) and (waves_k == 1) and (SEGS > 1)
    LDS_PARTS = (
        SEGS * rows * COLS
        if (waves_k > 1 and split_k == 1)
        else (BASE_WORK_SEGS * rows * COLS if waves_k > 1 else 0)
    )

    kname = (
        f"glimmer_w4a8_m16_k{K}_r{rows}_t{tiles}_wk{waves_k}_sk{split_k}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_int4_w4a8_pipelined_m16(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        if const_expr(waves_k > 1):
            part_ptr, parts_lds = _lds(shared, LDS_PARTS, fx.Float32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16
        tile0 = _uniform(fx.block_idx.x * tiles)
        row0 = _uniform(fx.block_idx.y * rows)

        if const_expr(split_k > 1):
            sk = _uniform(fx.block_idx.z)
            extra_before = _uniform(
                (sk < REM_WORK_SEGS).select(sk, fx.Int32(REM_WORK_SEGS))
            )
            wg_seg0 = _uniform(sk * BASE_WORK_SEGS + extra_before)
            wg_segs = _uniform(
                (sk < REM_WORK_SEGS).select(
                    fx.Int32(BASE_WORK_SEGS + 1), fx.Int32(BASE_WORK_SEGS)
                )
            )
            wave_seg0 = _uniform(wg_seg0 + wave * WAVE_SEGS)
            wave_segs = wg_segs if const_expr(waves_k == 1) else fx.Int32(WAVE_SEGS)
        else:
            wg_seg0 = fx.Int32(0)
            wave_seg0 = _uniform(wave * WAVE_SEGS)
            wave_segs = fx.Int32(WAVE_SEGS)

        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform((wave_seg0 + wave_segs) * SEG)

        def clamp_m(row):
            return (row < m).select(row, fx.Int32(0))

        if const_expr(DOT):
            x_rows = [clamp_m(row0 + i) for i in range_constexpr(ROWS_LANE)]
        else:
            x_rows = [clamp_m(row0 + b * 16 + pos) for b in range_constexpr(BANDS)]
        x_base = [r * K + half * 32 for r in x_rows]
        w_base = [_code_offset(tile0 + j, K, half, pos) for j in range_constexpr(tiles)]

        # 64-col sub-step weight-only prefetch buffer: ONLY 4*tiles VGPRs!
        w_buf = fx.make_rmem_tensor(4 * tiles, fx.Int32)

        def fetch_w(g_val, sub_val):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            for j in range_constexpr(tiles):
                wv = _load(wp, w_base[j], width=4, hint=hint, soffset=w_soff)
                for e in range_constexpr(4):
                    w_buf[j * 4 + e] = wv[e]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        acc_hi = fx.make_rmem_tensor(CELLS, fx.Int32)
        if const_expr(not DOT):
            acc_lo = fx.make_rmem_tensor(CELLS, fx.Int32)

        # Prologue: prefetch first 64-col weight sub-step.
        fetch_w(g_start, fx.Int32(0))

        for seg_i in range(wave_segs):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc_hi.fill(0)
                if const_expr(not DOT):
                    acc_lo.fill(0)

                for sub_i in range(4):
                    w_cur = [fx.Int32(w_buf[i]) for i in range_constexpr(4 * tiles)]
                    x_soff = _uniform(g_val * GROUP + sub_i * 64)
                    is_last_sub = sub_i == 3
                    sub_next = _uniform(is_last_sub.select(fx.Int32(0), sub_i + 1))
                    g_pf = _uniform(is_last_sub.select(g_nxt, g_val))

                    if const_expr(DOT):
                        xs_vecs = [
                            _load(
                                xp,
                                x_base[r],
                                width=4,
                                soffset=_uniform(x_soff + t * 16),
                            )
                            for r in range_constexpr(ROWS_LANE)
                            for t in range_constexpr(2)
                        ]
                        fetch_w(g_pf, sub_next)
                        fx.rocdl.sched_barrier(0)
                        for r in range_constexpr(ROWS_LANE):
                            v0 = xs_vecs[2 * r]
                            v1 = xs_vecs[2 * r + 1]
                            for j in range_constexpr(tiles):
                                c = j * ROWS_LANE + r
                                a = fx.Int32(acc_hi[c])
                                for i in range_constexpr(2):
                                    x0 = fx.Int32(v0[2 * i])
                                    x1 = fx.Int32(v0[2 * i + 1])
                                    ww = w_cur[j * 4 + i]
                                    a = _dot4(x0, ww & _LOW, a)
                                    a = _dot4(x1, (ww >> 4) & _LOW, a)
                                for i in range_constexpr(2):
                                    x0 = fx.Int32(v1[2 * i])
                                    x1 = fx.Int32(v1[2 * i + 1])
                                    ww = w_cur[j * 4 + 2 + i]
                                    a = _dot4(x0, ww & _LOW, a)
                                    a = _dot4(x1, (ww >> 4) & _LOW, a)
                                acc_hi[c] = a
                    else:
                        # Issue all BANDS x loads BEFORE branchless fetch_w(next)
                        # so fetch_w(next) sits at the tail of loadcnt FIFO
                        # (`s_wait_loadcnt >= tiles`, ZERO vmcnt(0) stalls even
                        # for BANDS=2 M=32, while staying <= 96-112 VGPRs!).
                        xs_vecs = [
                            _load(
                                xp,
                                x_base[b],
                                width=4,
                                soffset=_uniform(x_soff + t * 16),
                            )
                            for b in range_constexpr(BANDS)
                            for t in range_constexpr(2)
                        ]
                        fx.rocdl.sched_barrier(0)
                        fetch_w(g_pf, sub_next)
                        fx.rocdl.sched_barrier(0)
                        for b in range_constexpr(BANDS):
                            v0 = xs_vecs[2 * b]
                            v1 = xs_vecs[2 * b + 1]
                            p0 = _nibbles([fx.Int32(v0[i]) for i in range_constexpr(4)])
                            p1 = _nibbles([fx.Int32(v1[i]) for i in range_constexpr(4)])
                            for j in range_constexpr(tiles):
                                base_c = (b * tiles + j) * 8
                                ah = fx.Vector.from_elements(
                                    [
                                        fx.Int32(acc_hi[base_c + i])
                                        for i in range_constexpr(8)
                                    ],
                                    fx.Int32,
                                )
                                ah = _wmma_iu4(
                                    p0[0], w_cur[j * 4 : j * 4 + 2], ah, True
                                )
                                ah = _wmma_iu4(
                                    p1[0], w_cur[j * 4 + 2 : j * 4 + 4], ah, True
                                )
                                for i in range_constexpr(8):
                                    acc_hi[base_c + i] = fx.Int32(ah[i])

                                al = fx.Vector.from_elements(
                                    [
                                        fx.Int32(acc_lo[base_c + i])
                                        for i in range_constexpr(8)
                                    ],
                                    fx.Int32,
                                )
                                al = _wmma_iu4(
                                    p0[1], w_cur[j * 4 : j * 4 + 2], al, False
                                )
                                al = _wmma_iu4(
                                    p1[1], w_cur[j * 4 + 2 : j * 4 + 4], al, False
                                )
                                for i in range_constexpr(8):
                                    acc_lo[base_c + i] = fx.Int32(al[i])
                            fx.rocdl.sched_barrier(0)

                # Post-loop fs / ss loads (rematerialize lane via mbcnt_lo and
                # process one band at a time so LLVM never hoists 16 s_voff VGPRs
                # across the K-loop -> <= 112 VGPRs even for BANDS=2 M=32!).
                dq_lane = _lane_id()
                dq_pos, dq_half = dq_lane % 16, dq_lane // 16
                f_soff = _uniform(g_val * _FACTOR_BYTES)
                fs = [
                    _load_f16(p, _factor_offset(tile0 + j, G, dq_pos), soffset=f_soff)
                    for j in range_constexpr(tiles)
                    for p in (fp, zp)
                ]
                s_soff = _uniform(g_val * 4)
                for b in range_constexpr(BANDS):
                    ss_b = []
                    for i in range_constexpr(ROWS_LANE):
                        lr = (
                            fx.Int32(i) if const_expr(DOT) else dq_half * 8 + b * 16 + i
                        )
                        s_voff = clamp_m(row0 + lr) * (G * 4)
                        ss_b.append(_load(sp, s_voff, 1, soffset=s_soff))
                    s_f32 = [fx.Int32(word).to(fx.Float32) for word in ss_b]
                    for j in range_constexpr(tiles):
                        scale, offset = fs[2 * j], fs[2 * j + 1]
                        for i in range_constexpr(ROWS_LANE):
                            c = (b * tiles + j) * ROWS_LANE + i
                            if const_expr(DOT):
                                raw_acc = fx.Int32(acc_hi[c])
                                dot_i = raw_acc + fx.Int32(raw_acc.shuffle_xor(16, 32))
                            else:
                                dot_i = (fx.Int32(acc_hi[c]) << 4) + fx.Int32(acc_lo[c])
                            dot = dot_i.to(fx.Float32)
                            value = _fma(offset, s_f32[i], dot)
                            part[c] = _fma(scale, value, part[c])
                    fx.rocdl.sched_barrier(0)

            if const_expr(waves_k > 1):
                owner = (half == 0) if const_expr(DOT) else (lane >= 0)
                if owner:
                    local_seg = _uniform(seg_abs - wg_seg0)
                    base_lds = local_seg * rows * COLS
                    for b in range_constexpr(BANDS):
                        for j in range_constexpr(tiles):
                            for i in range_constexpr(ROWS_LANE):
                                lr = (
                                    fx.Int32(i)
                                    if const_expr(DOT)
                                    else half * 8 + b * 16 + i
                                )
                                idx = base_lds + lr * COLS + j * 16 + pos
                                val = fx.Float32(part[(b * tiles + j) * ROWS_LANE + i])
                                fx.ptr_store(val, part_ptr + idx)
            elif const_expr(split_k > 1):
                owner = (half == 0) if const_expr(DOT) else (lane >= 0)
                if owner:
                    seg_base = fx.Int64(seg_abs) * fx.Int64(m) * fx.Int64(n)
                    n_i64 = fx.Int64(n)
                    for b in range_constexpr(BANDS):
                        for i in range_constexpr(ROWS_LANE):
                            lr = (
                                fx.Int32(i)
                                if const_expr(DOT)
                                else half * 8 + b * 16 + i
                            )
                            row = row0 + lr
                            if row < m:
                                r_off = seg_base + fx.Int64(row) * n_i64
                                for j in range_constexpr(tiles):
                                    col = (tile0 + j) * 16 + pos
                                    val = fx.Float32(
                                        part[(b * tiles + j) * ROWS_LANE + i]
                                    )
                                    fx.ptr_store(val, op + (r_off + fx.Int64(col)))
            elif const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        def emit_bf16(row, col, value):
            if row < m:
                scaled = value * fx.Float32(xs[row])
                fx.ptr_store(
                    scaled.to(fx.BFloat16),
                    op + (fx.Int64(row) * fx.Int64(n) + fx.Int64(col)),
                )

        if const_expr(waves_k > 1):
            if const_expr(not _strip_barrier):
                _barrier()
            cells = rows * COLS
            n_segs_red = SEGS if const_expr(split_k == 1) else BASE_WORK_SEGS
            for p_i in range_constexpr(-(-cells // THREADS)):
                cell = tid + p_i * THREADS
                if cell < cells:
                    r_out = row0 + cell // COLS
                    c_out = tile0 * 16 + cell % COLS
                    if const_expr(split_k == 1):
                        val_sum = fx.Float32(0.0)
                        for s_i in range_constexpr(n_segs_red):
                            val_sum = val_sum + fx.Float32(
                                parts_lds[s_i * cells + cell]
                            )
                        emit_bf16(r_out, c_out, val_sum)
                    else:
                        if r_out < m:
                            n_i64 = fx.Int64(n)
                            for s_i in range_constexpr(n_segs_red):
                                seg_slot = _uniform(wg_seg0 + s_i)
                                seg_off = (
                                    fx.Int64(seg_slot) * fx.Int64(m) * n_i64
                                    + fx.Int64(r_out) * n_i64
                                    + fx.Int64(c_out)
                                )
                                fx.ptr_store(
                                    fx.Float32(parts_lds[s_i * cells + cell]),
                                    op + seg_off,
                                )
        elif const_expr(split_k == 1):
            owner = (half == 0) if const_expr(DOT) else (lane >= 0)
            src_arr = total if const_expr(HAS_TOTAL) else part
            if owner:
                for b in range_constexpr(BANDS):
                    for j in range_constexpr(tiles):
                        for i in range_constexpr(ROWS_LANE):
                            lr = (
                                fx.Int32(i)
                                if const_expr(DOT)
                                else half * 8 + b * 16 + i
                            )
                            emit_bf16(
                                row0 + lr,
                                (tile0 + j) * 16 + pos,
                                fx.Float32(src_arr[(b * tiles + j) * ROWS_LANE + i]),
                            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_w4a8_pipelined_m16(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n, grid_m, split_k), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def w4a8_pipelined_m16(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: PipelinedM16Config | None = None,
    *,
    _strip_barrier: bool = False,
) -> torch.Tensor:
    """Execute Deliverable 2 (`PIPELINED_M16`) W4A8 streaming matmul on `gfx1201`."""
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    cfg = config or pick_m16_config(m, n, k)
    g = k // GROUP
    segs = g // segment_groups(g)
    if cfg.split_k * cfg.waves_k > segs:
        cfg = PipelinedM16Config(
            cfg.rows, cfg.tiles, 1, min(cfg.split_k, segs), cfg.hint
        )
    stream = torch.cuda.current_stream()
    grid_n = n // (16 * cfg.tiles)
    grid_m = -(-m // cfg.rows)

    if cfg.split_k == 1:
        _build_pipelined_m16(k, cfg, _strip_barrier=_strip_barrier)(
            qx.view(-1).view(torch.int32),
            xs,
            sx.view(-1),
            qw.view(-1).view(torch.int32),
            ws.view(-1),
            off.view(-1),
            out.view(-1),
            m,
            n,
            grid_n,
            grid_m,
            stream,
        )
        return out

    parts = qx.new_empty((segs, m, n), dtype=torch.float32)
    _build_pipelined_m16(k, cfg, _strip_barrier=_strip_barrier)(
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        parts.view(-1),
        m,
        n,
        grid_n,
        grid_m,
        stream,
    )
    chunks = m * (n // 8)
    _build_reduce_segs(segs)(
        parts.view(-1).view(torch.int32),
        xs,
        out.view(-1).view(torch.int32),
        m,
        n,
        -(-chunks // 256),
        stream,
    )
    return out


def warm_up_pipelined_m16(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile every reachable `PIPELINED_M16` schedule (`M=1..32`)."""
    n, k = ws.shape[0], qw.shape[1] * 2
    from . import int4_rdna4

    seen: set[PipelinedM16Config] = set()
    for rows in (1, 2, 16, 32):
        cfg = pick_m16_config(rows, n, k)
        if cfg in seen:
            continue
        seen.add(cfg)
        x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
        w4a8_pipelined_m16(*int4_rdna4.act_quant(x), qw, ws, off, config=cfg)
