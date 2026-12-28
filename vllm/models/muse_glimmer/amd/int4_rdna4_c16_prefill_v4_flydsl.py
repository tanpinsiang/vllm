# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-TOPS 100% native FlyDSL 0.5.5 `c16` (`M=48..64`) & Prefill (`M=33..8192`)
W4A8 + Paired-`iu4` Fused SwiGLU v4 suite for RDNA 4 (`gfx1201` / R9700).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4=1` (default OFF).
Strictly 100% native FlyDSL 0.5.5:
  - ZERO HIP C++, ZERO Triton, ZERO inline asm, ZERO weight repacking
    (reads unmodified `int4_rdna4.pack()` `weight_packed`, `weight_scale`,
    `weight_offset` directly).
  - Strictly `<= 128`-bit (`count in (1, 4)`) `s_buffer_load` (`sMax <= 128`,
    ZERO `s_load_b256`).
  - ZERO `v_permlanex16` in tile inner loops (`plx == 0`), ZERO K-loop
    `s_wait_loadcnt 0x0` (`kloop_vm0 == 0`), ZERO spills (`priv_seg == 0`).
  - Exact `fractional_q4` `GROUP=256`, `SEG = segment_groups(K // 256)` FP32
    reduction order, exact BF16 SwiGLU (`single_round=False|True`), exact
    IEEE-754 FP32 division + `v_rndne_f32` quantization, and exact TP1/TP2
    `fractional_q4_tp_activations` parity (`diff_bytes == 0` vs baseline
    `int4_rdna4.w4a8()` and unfused `w4a8() + fuse_mlp`).
  - Explicit `M = 33..8192+` range coverage (`fx.Int64` output indexing prevents
    2 GiB `i32` overflow even at `M=8192, N=202048` `lm_head`).

Three orthogonal `v_wmma_i32_16x16x32_iu4` families (each supporting BOTH
standalone W4A8 `qkv/o_proj/down/lm_head` AND paired-`iu4` fused SwiGLU):

1. **`c16_iu4` (`M = 33..80`, dedicated `M=48` `3x16` & `M=64` `4x16` `c16 K=3`!):**
   - ZERO weight LDS (`1x` GDDR6 weight streaming via contiguous `b128` directly
     into registers!), ZERO `planes` launch (consumes raw `qx` directly into
     shared `12-16 KiB` LDS-A), single-accumulator magic-float (`0x4B400000`),
     rolling in-place Plane-1 weight prefetch (`kloop_vm0 == 0`), `waves_k`
     intra-WG K-split eliminating `total` VGPRs, and sequential time-shared
     `(gate -> up)` accumulator+weight registers in fused SwiGLU (`<= 96-120`
     VGPRs = `12-16` w/SIMD vs `206-240` VGPRs in v3!).

2. **`bl_iu4_v4` (`M = 81..8192+`, Flagship High-TN Full-`K=256` Double-Buffered
`B`-LDS):**
   - Solves v3's `190-195 TOPS` L2 `qp`-bandwidth ceiling (`17.01 GB` in `w2x4`)
     via high-`TN` register-blocked tiles:
     * `bl_128x128_w8x1` (`TM=1, TN=8`: `8x` `A` reuse -> `4x` LESS L2 `qp`
       traffic, `W/V = 10.67`, `128` WMMAs/wave, `1` barrier/group, `1` `sx`!)
     * `bl_128x128_w4x2` (`TM=2, TN=4`: `4x` `A` reuse, `2x` `B` LDS reuse,
       `128` WMMAs/wave, `1` barrier/group!)
     * `bl_128x128_w8x2` (`TM=1, TN=4`: `32` waves/WGP = `8` w/SIMD, `<= 128`
       VGPRs, `4x` `A` reuse, `1` barrier/group!)
     * `bl_256x128_w8x2` (`TM=2, TN=4`: `256x` `B` weight reuse, `1` barrier/group!)
     * `bl_96x128_w6x1` & `bl_48x128_w3x1` (exact `M=96` `8x` `A` reuse!)

3. **`ab_qp_v4` (`M = 128..8192+`, True Double-Buffered `A+B` LDS with Pre-Interleaved
`qp`):**
   - `BM=64/128 x BN=128/256`, `TM=1, TN=4`, `k_stage=64`, 100% full 512-byte
     `buffer_load_b128` with 2-stage register ping-pong (`kloop_vm0 == 0`),
     zero-bank-conflict `ds_load_2addr_b64` (`1` A load feeds `8` WMMAs across
     `TN=4 x 2` planes!), `256x` `A` reuse (`2.12 GB` L2!) + `128x` `B` reuse
     (`2.19 GB` L2!) at `W/V = 16.0`!
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)
# Exact IEEE-754 int32-to-FP32 magic bias: 1.5 * 2^23 = 12582912.0 (0x4B400000).
# For every signed integer `dot` in [-487680, +487680] (max |dot| over K=256 of
# INT8[-127..127] * UINT4[0..15]), bitcast_f32(0x4B400000 + dot) - 12582912.0f
# is 100% bit-exact to `sitofp(dot)`.
_MAGIC_BITS = 0x4B400000
_MAGIC_F32 = 12582912.0


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


def _i32(value):
    return fx.Int32(value).ir_value()


def _uniform(value):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(value)], [], [])
    )


def _lane_id():
    """Pure native intrinsic lane ID (ZERO inline asm)."""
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


def _store(ptr, offset, words, width: int = 4, soffset=0):
    vec = fx.Vector.from_elements(words, fx.Int32)
    name = f"v{width}i32"
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(0),
    ]
    llvm.call_intrinsic(None, f"llvm.amdgcn.raw.ptr.buffer.store.{name}", args, [], [])


def _sload4(ptr, offset):
    """FlyDSL 0.5.5 native 128-bit scalar load (`count=4` ONLY -> `sMax <= 128`)."""
    vec = fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)
    return (fx.Int32(vec[0]), fx.Int32(vec[1]), fx.Int32(vec[2]), fx.Int32(vec[3]))


def _sload1(ptr, offset):
    """FlyDSL 0.5.5 native 32-bit scalar load (`count=1`)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=1))


def _load_tile_factors_b128(fp, zp, f_dw):
    """Load 16 FP16 `ws` and 16 FP16 `off` strictly via 128-bit `s_buffer_load`.

    Interleaves `fp`/`zp` with `sched_barrier` so LLVM never merges two adjacent
    `b128` scalar loads into `s_buffer_load_b256` (`sMax <= 128` guaranteed!).
    """
    fdw0 = _uniform(f_dw)
    ws_lo = _sload4(fp, fdw0)
    off_lo = _sload4(zp, fdw0)
    fx.rocdl.sched_barrier(0)
    fdw1 = _uniform(fdw0 + 4)
    ws_hi = _sload4(fp, fdw1)
    off_hi = _sload4(zp, fdw1)
    return ws_lo, ws_hi, off_lo, off_hi


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _bits_f32(word):
    return fx.Int32(word).bitcast(fx.Float32)


def _unpack_f16_pair(word):
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _bf16_f32(val):
    return fx.Float32(
        llvm.fpext(
            ir.F32Type.get(),
            llvm.fptrunc(ir.BF16Type.get(), fx.Float32(val).ir_value()),
        )
    )


def _bf16_pair(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v0).to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v1).to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _bf16_pair_raw(h0_raw, h1_raw):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, h0_raw))
    b1 = llvm.zext(i32, llvm.bitcast(i16, h1_raw))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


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


def _wmma_iu4_ab(w2, x2, acc, signed_x: bool):
    """A/B-swapped `v_wmma_i32_16x16x32_iu4`: A_hw=W (uint4), B_hw=X (int4/uint4)."""
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v = fx.Vector.from_elements(w2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(x2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=False, sign_b=signed_x, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _nibbles(words):
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _code_offset(tile, k: int, block, pos):
    return tile // 2 * (k * 16) + block * 512 + (tile % 2 * 16 + pos) * 16


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


def _if_then(cond, fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([])


def _swizzle_pid(pid, grid_m, grid_n, group_n: int):
    if const_expr(group_n > 1):
        strip_size = _uniform(grid_m * group_n)
        strip = _uniform(pid // strip_size)
        first_n = _uniform(strip * group_n)
        rem_n_blk = _uniform(grid_n - first_n)
        gsz_n = _uniform((rem_n_blk < group_n).select(rem_n_blk, fx.Int32(group_n)))
        in_strip = _uniform(pid % strip_size)
        m_block = _uniform(in_strip // gsz_n)
        n_block = _uniform(first_n + in_strip % gsz_n)
        return m_block, n_block
    return _uniform(pid % grid_m), _uniform(pid // grid_m)


def _select_unpack_tile_factors(ws_lo, ws_hi, off_lo, off_hi, is_h0):
    ws_v, off_v = [], []
    for e in range_constexpr(4):
        ww = is_h0.select(ws_lo[e], ws_hi[e])
        ow = is_h0.select(off_lo[e], off_hi[e])
        w0, w1 = _unpack_f16_pair(ww)
        o0, o1 = _unpack_f16_pair(ow)
        ws_v.append(w0)
        ws_v.append(w1)
        off_v.append(o0)
        off_v.append(o1)
    return ws_v, off_v


# ============================================================================
# Shared Helper Kernels: `split_planes`, `reduce_row_peaks`, `peak_act_quant`
# ============================================================================


@functools.cache
def _build_split_planes_v4(K: int):
    """Split INT8 `qx [M, K]` -> `qp [M_tiles16, G, 4 k64_pairs, 2 planes, 32, 4 dw]`.

    0 LDS, 0 barriers, <= 20 VGPRs (16 w/SIMD), 100% coalesced `b128` loads & stores.
    Explicitly safe up to `M = 8192+` (`512 * 78 * 4096 = 163.6 MiB << 2 GiB`).
    Layout `[m_tile, g, p, plane]` serves BOTH `bl_iu4_v4` (1x `b128` per plane)
    AND `ab_qp_v4` (contiguous 1024B `[hi, lo]` pair per `k_stage=64`!).
    """
    G = K // GROUP
    THREADS = 128

    @flyc.kernel(
        name=f"glimmer_v4_split_planes_k{K}",
        known_block_size=[THREADS, 1, 1],
    )
    def glimmer_v4_split_planes(qx: fx.Tensor, qp: fx.Tensor, m: fx.Int32):
        xp, qpp = _buffers(qx, qp)
        m_tile = _uniform(fx.block_idx.x)
        g = _uniform(fx.block_idx.y)
        tid = fx.thread_idx.x
        p = _uniform(tid >> 5)  # k64 pair 0..3
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4

        row = m_tile * 16 + pos
        row_safe = (row < m).select(row, fx.Int32(0))
        src_voff = row_safe * K + (half << 4)
        src_soff0 = _uniform(g * GROUP + p * 64)
        src_soff1 = _uniform(src_soff0 + 32)

        v0 = _load(xp, src_voff, width=4, soffset=src_soff0)
        v1 = _load(xp, src_voff, width=4, soffset=src_soff1)

        hi0, lo0 = _nibbles([fx.Int32(v0[i]) for i in range_constexpr(4)])
        hi1, lo1 = _nibbles([fx.Int32(v1[i]) for i in range_constexpr(4)])

        dst_voff = lane << 4
        base_soff = _uniform((m_tile * G + g) * 4096 + p * 1024)
        _store(qpp, dst_voff, hi0 + hi1, width=4, soffset=base_soff)
        _store(qpp, dst_voff, lo0 + lo1, width=4, soffset=_uniform(base_soff + 512))

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        qp: fx.Tensor,
        m: fx.Int32,
        m_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v4_split_planes(qx, qp, m).launch(
            grid=(m_tiles, G), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def split_planes_v4(qx: torch.Tensor) -> torch.Tensor:
    """Pre-split INT8 `qx [M, K]` into coalesced nibble planes `qp`."""
    m, k = qx.shape
    m_tiles = -(-m // 16)
    qp = qx.new_empty((m_tiles, k // GROUP, 4, 2, 32, 4), dtype=torch.int32)
    if m == 0:
        return qp
    _build_split_planes_v4(k)(
        qx.contiguous().view(-1).view(torch.int32),
        qp.view(-1),
        m,
        m_tiles,
        torch.cuda.current_stream(),
    )
    return qp


@functools.cache
def _build_reduce_row_peaks_v4(peak_tiles: int):
    """Single-wave32 per-row tile-peak reducer (`[M, T] -> [M, 1]` FP32)."""
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    P_ITERS = -(-N_V4 // 32) if VEC4 else -(-peak_tiles // 32)

    @flyc.kernel(
        name=f"glimmer_v4_reduce_peaks_t{peak_tiles}",
        known_block_size=[32, 1, 1],
    )
    def glimmer_v4_reduce_peaks(tile_peaks: fx.Tensor, row_peaks: fx.Tensor):
        (pp,) = _buffers(tile_peaks)
        rp = fx.get_iter(row_peaks)
        row = _uniform(fx.block_idx.x)
        lane = fx.thread_idx.x
        p_row_soff = _uniform(row * (peak_tiles * 4))

        p_loads = []
        if const_expr(VEC4):
            for it in range_constexpr(P_ITERS):
                idx = it * 32 + lane
                if const_expr((it + 1) * 32 <= N_V4):
                    p_loads.append((True, _load(pp, idx << 4, 4, soffset=p_row_soff)))
                else:
                    idx_safe = (idx < N_V4).select(idx, fx.Int32(N_V4 - 1))
                    p_loads.append(
                        (idx < N_V4, _load(pp, idx_safe << 4, 4, soffset=p_row_soff))
                    )
        else:
            for it in range_constexpr(P_ITERS):
                idx = it * 32 + lane
                if const_expr((it + 1) * 32 <= peak_tiles):
                    p_loads.append((True, _load(pp, idx << 2, 1, soffset=p_row_soff)))
                else:
                    idx_safe = (idx < peak_tiles).select(idx, fx.Int32(peak_tiles - 1))
                    p_loads.append(
                        (
                            idx < peak_tiles,
                            _load(pp, idx_safe << 2, 1, soffset=p_row_soff),
                        )
                    )

        peak = fx.Float32(0.0)
        if const_expr(VEC4):
            for cond, vec in p_loads:
                lp = fx.Float32(0.0)
                for e in range_constexpr(4):
                    val = _bits_f32(vec[e])
                    lp = fx.Float32(llvm.intr_maxnum(lp.ir_value(), val.ir_value()))
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
        else:
            for cond, word in p_loads:
                lp = _bits_f32(word)
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))

        for dist in (16, 8, 4, 2, 1):
            peer = fx.gpu.shuffle_xor(peak, dist, 32)
            peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

        if lane == 0:
            fx.ptr_store(peak, rp + fx.Int64(row))

    @flyc.jit
    def launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v4_reduce_peaks(tile_peaks, row_peaks).launch(
            grid=(rows,), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


@functools.cache
def _build_peak_act_quant_v4(
    K: int, peak_tiles: int, groups_per_wg: int = 3, _mutant: str = ""
):
    """Zero-LDS, zero-barrier exact IEEE-754 div + `v_rndne_f32` INT8 quantizer."""
    G = K // GROUP
    N_BLOCKS = -(-G // groups_per_wg)
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    P_ITERS = -(-N_V4 // 32) if VEC4 else -(-peak_tiles // 32)

    kname = f"glimmer_v4_peak_quant_k{K}_t{peak_tiles}_g{groups_per_wg}" + (
        f"_mut_{_mutant}" if _mutant else ""
    )

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def glimmer_v4_peak_quant(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
    ):
        f32_ty = ir.F32Type.get()
        f16_ty = ir.F16Type.get()
        i32_ty = ir.IntegerType.get_signless(32)
        hp, pp, qp = _buffers(h, peaks, qx)
        xsp = fx.get_iter(xs)
        sxp = fx.get_iter(sx)
        wg_g = _uniform(fx.block_idx.x)
        row = _uniform(fx.block_idx.y)
        lane = fx.thread_idx.x
        h_row_soff = _uniform(row * (K * 2))
        q_row_soff = _uniform(row * K)

        h_vecs = []
        for j in range_constexpr(groups_per_wg):
            g = _uniform(wg_g * groups_per_wg + j)
            g_safe = (
                g
                if const_expr(G % groups_per_wg == 0)
                else _uniform((g < G).select(g, fx.Int32(G - 1)))
            )
            h_vecs.append(
                _load(
                    hp,
                    lane << 4,
                    4,
                    soffset=_uniform(h_row_soff + g_safe * (GROUP * 2)),
                )
            )

        if const_expr(peak_tiles == 1):
            peak = _bits_f32(_sload1(pp, row))
        elif const_expr(peak_tiles == 2):
            p0 = _bits_f32(_sload1(pp, _uniform(row * 2)))
            fx.rocdl.sched_barrier(0)
            p1 = _bits_f32(_sload1(pp, _uniform(row * 2 + 1)))
            peak = fx.Float32(llvm.intr_maxnum(p0.ir_value(), p1.ir_value()))
        else:
            p_row_soff = _uniform(row * (peak_tiles * 4))
            p_loads = []
            if const_expr(VEC4):
                for it in range_constexpr(P_ITERS):
                    idx = it * 32 + lane
                    if const_expr((it + 1) * 32 <= N_V4):
                        p_loads.append(
                            (True, _load(pp, idx << 4, 4, soffset=p_row_soff))
                        )
                    else:
                        idx_safe = (idx < N_V4).select(idx, fx.Int32(N_V4 - 1))
                        p_loads.append(
                            (
                                idx < N_V4,
                                _load(pp, idx_safe << 4, 4, soffset=p_row_soff),
                            )
                        )
            else:
                for it in range_constexpr(P_ITERS):
                    idx = it * 32 + lane
                    if const_expr((it + 1) * 32 <= peak_tiles):
                        p_loads.append(
                            (True, _load(pp, idx << 2, 1, soffset=p_row_soff))
                        )
                    else:
                        idx_safe = (idx < peak_tiles).select(
                            idx, fx.Int32(peak_tiles - 1)
                        )
                        p_loads.append(
                            (
                                idx < peak_tiles,
                                _load(pp, idx_safe << 2, 1, soffset=p_row_soff),
                            )
                        )

            peak = fx.Float32(0.0)
            if const_expr(VEC4):
                for cond, vec in p_loads:
                    lp = fx.Float32(0.0)
                    for e in range_constexpr(4):
                        val = _bits_f32(vec[e])
                        lp = fx.Float32(llvm.intr_maxnum(lp.ir_value(), val.ir_value()))
                    if not isinstance(cond, bool):
                        lp = cond.select(lp, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
            else:
                for cond, word in p_loads:
                    lp = _bits_f32(word)
                    if not isinstance(cond, bool):
                        lp = cond.select(lp, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
            for dist in (16, 8, 4, 2, 1):
                peer = fx.gpu.shuffle_xor(peak, dist, 32)
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

        quot = peak / fx.Float32(127.0)
        scale = fx.Float32(
            llvm.intr_maxnum(quot.ir_value(), fx.Float32(2.0**-24).ir_value())
        )
        scale = fx.Float32(llvm.fpext(f32_ty, llvm.fptrunc(f16_ty, scale.ir_value())))
        if (wg_g == 0) & (lane == 0):
            fx.ptr_store(scale, xsp + fx.Int64(row))

        def quantize_val(v):
            if const_expr(_mutant == "rcp_div"):
                rcp = fx.Float32(
                    llvm.call_intrinsic(
                        f32_ty, "llvm.amdgcn.rcp.f32", [scale.ir_value()], [], []
                    )
                )
                q = llvm.intr_rint((v * rcp).ir_value())
            else:
                q = llvm.intr_rint((v / scale).ir_value())
            q = llvm.intr_minnum(q, fx.Float32(127.0).ir_value())
            q = llvm.intr_maxnum(q, fx.Float32(-127.0).ir_value())
            return fx.Int32(llvm.fptosi(i32_ty, q))

        for j in range_constexpr(groups_per_wg):
            g = _uniform(wg_g * groups_per_wg + j)

            def _emit_group(hv, grp):
                total = fx.Int32(0)
                words = []
                for pair_i in range_constexpr(2):
                    w0 = fx.Int32(hv[2 * pair_i])
                    w1 = fx.Int32(hv[2 * pair_i + 1])
                    codes = [
                        quantize_val(_bits_f32(bits))
                        for bits in (w0 << 16, w0 & -65536, w1 << 16, w1 & -65536)
                    ]
                    packed = fx.Int32(0)
                    for e in range_constexpr(4):
                        total = total + codes[e]
                        packed = packed | ((codes[e] & 255) << (8 * e))
                    words.append(packed)
                _store(
                    qp,
                    lane << 3,
                    words,
                    width=2,
                    soffset=_uniform(q_row_soff + grp * GROUP),
                )
                for dist in (16, 8, 4, 2, 1):
                    total = total + fx.Int32(total.shuffle_xor(dist, 32))
                if lane == 0:
                    fx.ptr_store(
                        total, sxp + (fx.Int64(row) * fx.Int64(G) + fx.Int64(grp))
                    )

            if const_expr(G % groups_per_wg == 0):
                _emit_group(h_vecs[j], g)
            else:
                if g < G:
                    _emit_group(h_vecs[j], g)

    @flyc.jit
    def launch(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v4_peak_quant(h, peaks, qx, xs, sx).launch(
            grid=(N_BLOCKS, rows), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def reduce_row_peaks_v4(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, peak_tiles = tile_peaks.shape
    row_peaks = tile_peaks.new_empty((m, 1), dtype=torch.float32)
    if m == 0:
        return row_peaks
    _build_reduce_row_peaks_v4(peak_tiles)(
        tile_peaks.view(-1), row_peaks.view(-1), m, torch.cuda.current_stream()
    )
    return row_peaks


def peak_act_quant_v4(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    *,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, half_n = h_out.shape
    peak_tiles = peaks.shape[1]
    groups = half_n // GROUP
    groups_per_wg = (
        3 if (groups >= 39 and groups % 3 == 0) else (2 if groups % 2 == 0 else 1)
    )
    qx_out = h_out.new_empty((m, half_n), dtype=torch.int8)
    xs_out = h_out.new_empty((m,), dtype=torch.float32)
    sx_out = h_out.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return qx_out, xs_out, sx_out
    _build_peak_act_quant_v4(half_n, peak_tiles, groups_per_wg, _mutant=_mutant)(
        h_out.view(-1),
        peaks.view(-1).view(torch.int32),
        qx_out.view(-1).view(torch.int32),
        xs_out,
        sx_out.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return qx_out, xs_out, sx_out


def _finish_swiglu_quant_v4(
    h_out: torch.Tensor,
    tile_peaks: torch.Tensor,
    *,
    parallel: bool,
    peak_gather=None,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = h_out.shape[0]
    if parallel:
        if peak_gather is None and not _mutant:
            from vllm import envs

            if envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
                from .rdna_tp2_fused_scale_flydsl import (
                    try_rdna_tp2_p2p_reduce_peak_quant,
                )

                fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
                if fused_res is not None:
                    return fused_res
        local_peaks = reduce_row_peaks_v4(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"Glimmer TP2 fused SwiGLU v4 requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return peak_act_quant_v4(h_out, global_peaks, _mutant=_mutant)
    if tile_peaks.shape[1] > 2:
        row_peaks = reduce_row_peaks_v4(tile_peaks)
        return peak_act_quant_v4(h_out, row_peaks, _mutant=_mutant)
    return peak_act_quant_v4(h_out, tile_peaks, _mutant=_mutant)


# ============================================================================
# Unified V4 Configuration & Dispatch Tables (Range-Bucketed `M = 33..8192+`)
# ============================================================================


@dataclass(frozen=True)
class C16PrefillV4Config:
    """Unified tile descriptor across `c16_iu4`, `bl_iu4_v4`, and `ab_qp_v4`.

    For paired SwiGLU (`is_swiglu=True`), `bn` is the TOTAL column tile width
    (`bn = 2 * bn_out`: `bn // 2` gate cols + `bn // 2` up cols) so `TM x TN`
    register blocking has identical arithmetic intensity across standalone and
    fused SwiGLU.
    """

    family: str  # "c16_iu4" | "bl_iu4_v4" | "ab_qp_v4"
    bm: int
    bn: int  # total N cols (for SwiGLU: 2 * bn_out)
    waves_m: int
    waves_n: int
    waves_k: int = 1
    group_n: int = 8
    hint: int = 0


def _m_bucket_v4(m: int) -> int:
    """Deterministic range-bucketed selector covering EVERY `M = 33..8192+`."""
    if m <= 48:
        return 48
    if m <= 80:
        return 64
    if m <= 112:
        return 96
    if m <= 192:
        return 128
    if m <= 384:
        return 256
    return 512  # covers 385..8192+ (512, 1024, 2048, 4096, 8192!)


def pick_w4a8_v4_config(m: int, n: int, k: int) -> C16PrefillV4Config | None:
    """Range-bucketed standalone W4A8 v4 schedule (`M >= 33`, TP1 & TP2)."""
    from vllm import envs

    if envs.VLLM_ROCM_GLIMMER_INT4_TP:
        from .int4_rdna4_tp2_v4_winners import pick

        return pick("w4a8", m, n, k)
    from .int4_rdna4_v4_tp1_pins import tile_for

    pinned = tile_for("linear", m, n, k)
    return C16PrefillV4Config(**pinned) if pinned is not None else None


def _default_pick_w4a8_v4_config(m: int, n: int, k: int) -> C16PrefillV4Config | None:
    """Default heuristic standalone W4A8 v4 schedule when bypassing pins."""
    if m < 33 or n <= 0 or n % 32 != 0 or k <= 0 or k % GROUP != 0:
        return None
    g = k // GROUP
    segs = g // segment_groups(g)
    bucket = _m_bucket_v4(m)
    gn = 8 if k <= 8192 else 4

    if bucket == 48:
        # Dedicated M=48 (3x16) zero-LDS-weight, zero-planes c16 kernel!
        bn = 64 if n >= 6656 else 32
        wk = 2 if (n <= 9216 and segs == 2) else 1
        return C16PrefillV4Config("c16_iu4", 48, bn, 1, bn // 16, wk, 4, 1)

    if bucket == 64:
        # Dedicated M=64 (4x16) zero-LDS-weight, zero-planes c16 kernel!
        bn = 64 if n >= 6656 else 32
        wk = 2 if (n <= 9216 and segs == 2) else 1
        return C16PrefillV4Config("c16_iu4", 64, bn, 1, bn // 16, wk, 4, 1)

    if bucket == 96:
        # M=81..112: exact BM=48 (w3x2, <=140 VGPR, 0 spills) or BM=96 (w6x1, 8x A
        # reuse)!
        if n <= 9216:
            return C16PrefillV4Config("bl_iu4_v4", 48, 128, 3, 2, 1, 4, 0)
        return C16PrefillV4Config("bl_iu4_v4", 96, 128, 6, 1, 1, 4, 0)

    if bucket == 128:
        # M=113..192: high-occupancy 32w/WGP `bl_128x128_w8x2` (TM=1, TN=4, 1 bar/G).
        return C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 2, 1, gn, 0)

    if bucket == 256:
        # M=193..384: `bl_128x128_w4x2` (TM=2, TN=4, 128 WMMAs/w, 1 bar/G, 4x A reuse).
        return C16PrefillV4Config("bl_iu4_v4", 128, 128, 4, 2, 1, gn, 0)

    # M=385..8192+ (512, 1024, 2048, 4096, 8192 prefill!):
    # `bl_128x128_w8x1` (TM=1, TN=8: 8x A reuse -> 4x LESS L2 qp traffic, W/V=10.67,
    # 128 WMMAs/w, 1 bar/G) for wide N; `bl_128x128_w4x2` (TM=2, TN=4) for narrow N.
    if n >= 19968:
        return C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 1, 1, gn, 0)
    return C16PrefillV4Config("bl_iu4_v4", 128, 128, 4, 2, 1, gn, 0)


def pick_swiglu_v4_config(m: int, n: int, k: int) -> C16PrefillV4Config | None:
    """Range-bucketed paired-`iu4` fused SwiGLU v4 schedule (`M >= 33`, TP1 & TP2)."""
    from vllm import envs

    if envs.VLLM_ROCM_GLIMMER_INT4_TP:
        from .int4_rdna4_tp2_v4_winners import pick

        return pick("gate_up", m, n, k)
    from .int4_rdna4_v4_tp1_pins import tile_for

    pinned = tile_for("swiglu", m, n, k)
    return C16PrefillV4Config(**pinned) if pinned is not None else None


def _default_pick_swiglu_v4_config(m: int, n: int, k: int) -> C16PrefillV4Config | None:
    """Default heuristic SwiGLU v4 schedule when bypassing pins."""
    if m < 33 or n <= 0 or n % (2 * GROUP) != 0 or k <= 0 or k % GROUP != 0:
        return None
    g = k // GROUP
    segs = g // segment_groups(g)
    bucket = _m_bucket_v4(m)
    is_tp2 = (n // 2) <= 9984
    gn = 4 if is_tp2 else 8

    if bucket == 48:
        # Dedicated M=48 (3x16) zero-LDS-weight, zero-planes paired SwiGLU!
        # waves_k=2 eliminates total_g/total_u & doubles CU fill on TP2.
        wk = 2 if segs == 2 else 1
        return C16PrefillV4Config("c16_iu4", 48, 128, 1, 4, wk, 4, 1)

    if bucket == 64:
        # Dedicated M=64 (4x16) zero-LDS-weight, zero-planes paired SwiGLU!
        wk = 2 if segs == 2 else 1
        return C16PrefillV4Config("c16_iu4", 64, 128, 1, 4, wk, 4, 1)

    if bucket == 96:
        # Exact M=96 (2x48): high-occupancy 0-spill `bl_48x128_w3x2` (4x A reuse, <=140
        # VGPR)!
        return C16PrefillV4Config("bl_iu4_v4", 48, 128, 3, 2, 1, 4, 0)

    if bucket == 128:
        # M=113..192: high-occupancy 32w/WGP `bl_128x128_w8x2` (TM=1, TN=4, 1 bar/G).
        return C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 2, 1, gn, 0)

    if bucket == 256:
        return C16PrefillV4Config("bl_iu4_v4", 128, 128, 4, 2, 1, gn, 0)

    # M=385..8192+ (512, 1024, 2048, 4096 prefill!):
    # Flagship `bl_128x128_w8x1` (TM=1, TN=8 = 4 gate+up pairs/wave: 4x LESS L2
    # qp traffic than v3, W/V=10.67, 128 WMMAs/wave, 1 barrier/group!).
    return C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 1, 1, gn, 0)


def get_w4a8_sweep_configs(
    m: int, n: int, k: int
) -> list[tuple[str, C16PrefillV4Config]]:
    """Return sweepable standalone W4A8 v4 tiles for silicon tuning."""
    if m < 33 or n % 32 != 0 or k % GROUP != 0:
        return []
    g = k // GROUP
    segs = g // segment_groups(g)
    gn = 8 if k <= 8192 else 4
    out: list[tuple[str, C16PrefillV4Config]] = []

    if m <= 80:
        bm = 48 if m <= 48 else 64
        for bn in (32, 64):
            for wk in (1, 2):
                if wk == 2 and segs != 2:
                    continue
                out.append(
                    (
                        f"c16_w4a8_{bm}x{bn}_wk{wk}",
                        C16PrefillV4Config("c16_iu4", bm, bn, 1, bn // 16, wk, 4, 1),
                    )
                )
        out.append(
            ("bl_48x128_w3x2", C16PrefillV4Config("bl_iu4_v4", 48, 128, 3, 2, 1, 4, 0))
        )
        out.append(
            ("bl_64x128_w4x2", C16PrefillV4Config("bl_iu4_v4", 64, 128, 4, 2, 1, 4, 0))
        )
        return out

    # M >= 81: sweep all high-TOPS `bl_iu4_v4` AND `ab_qp_v4` tiles!
    cands = [
        ("bl_128x128_w8x1", C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 1, 1, gn, 0)),
        ("bl_128x128_w4x2", C16PrefillV4Config("bl_iu4_v4", 128, 128, 4, 2, 1, gn, 0)),
        ("bl_128x128_w8x2", C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 2, 1, gn, 0)),
        ("bl_256x128_w8x2", C16PrefillV4Config("bl_iu4_v4", 256, 128, 8, 2, 1, gn, 0)),
        (
            "ab_qp_128x256_w8x4",
            C16PrefillV4Config("ab_qp_v4", 128, 256, 8, 4, 1, gn, 0),
        ),
        ("ab_qp_64x256_w4x4", C16PrefillV4Config("ab_qp_v4", 64, 256, 4, 4, 1, gn, 0)),
        (
            "ab_qp_128x128_w8x2",
            C16PrefillV4Config("ab_qp_v4", 128, 128, 8, 2, 1, gn, 0),
        ),
    ]
    if m <= 128:
        cands.insert(
            0,
            ("bl_48x128_w3x2", C16PrefillV4Config("bl_iu4_v4", 48, 128, 3, 2, 1, 4, 0)),
        )
        cands.insert(
            1,
            ("bl_96x128_w6x1", C16PrefillV4Config("bl_iu4_v4", 96, 128, 6, 1, 1, 4, 0)),
        )
        cands.insert(
            2,
            ("bl_64x128_w4x2", C16PrefillV4Config("bl_iu4_v4", 64, 128, 4, 2, 1, 4, 0)),
        )
    for name, cfg in cands:
        if cfg.bm > max(128, 2 * m):
            continue
        out.append((name, cfg))
    return out


def get_swiglu_sweep_configs(
    m: int, n: int, k: int
) -> list[tuple[str, C16PrefillV4Config]]:
    """Return sweepable paired-`iu4` SwiGLU v4 tiles for silicon tuning."""
    if m < 33 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return []
    g = k // GROUP
    segs = g // segment_groups(g)
    gn = 4 if (n // 2) <= 9984 else 8
    out: list[tuple[str, C16PrefillV4Config]] = []

    if m <= 80:
        bm = 48 if m <= 48 else 64
        for bn_out in (32, 64):
            for wk in (1, 2):
                if wk == 2 and segs != 2:
                    continue
                out.append(
                    (
                        f"c16_sw_{bm}x{bn_out}_wk{wk}",
                        C16PrefillV4Config(
                            "c16_iu4", bm, 2 * bn_out, 1, bn_out // 16, wk, 4, 1
                        ),
                    )
                )
        out.append(
            (
                "bl_sw_48x64_w3x2",
                C16PrefillV4Config("bl_iu4_v4", 48, 128, 3, 2, 1, 4, 0),
            )
        )
        out.append(
            (
                "bl_sw_64x64_w4x2",
                C16PrefillV4Config("bl_iu4_v4", 64, 128, 4, 2, 1, 4, 0),
            )
        )
        return out

    cands = [
        (
            "bl_sw_128x64_w8x1",
            C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 1, 1, gn, 0),
        ),
        (
            "bl_sw_128x64_w4x2",
            C16PrefillV4Config("bl_iu4_v4", 128, 128, 4, 2, 1, gn, 0),
        ),
        (
            "bl_sw_128x64_w8x2",
            C16PrefillV4Config("bl_iu4_v4", 128, 128, 8, 2, 1, gn, 0),
        ),
        (
            "bl_sw_256x64_w8x2",
            C16PrefillV4Config("bl_iu4_v4", 256, 128, 8, 2, 1, gn, 0),
        ),
        (
            "ab_qp_sw_128x128_w8x4",
            C16PrefillV4Config("ab_qp_v4", 128, 256, 8, 4, 1, gn, 0),
        ),
        (
            "ab_qp_sw_64x128_w4x4",
            C16PrefillV4Config("ab_qp_v4", 64, 256, 4, 4, 1, gn, 0),
        ),
        (
            "ab_qp_sw_128x64_w8x2",
            C16PrefillV4Config("ab_qp_v4", 128, 128, 8, 2, 1, gn, 0),
        ),
    ]
    if m <= 128:
        cands.insert(
            0,
            (
                "bl_sw_48x64_w3x2",
                C16PrefillV4Config("bl_iu4_v4", 48, 128, 3, 2, 1, 4, 0),
            ),
        )
        cands.insert(
            1,
            (
                "bl_sw_96x64_w6x1",
                C16PrefillV4Config("bl_iu4_v4", 96, 128, 6, 1, 1, 4, 0),
            ),
        )
        cands.insert(
            2,
            (
                "bl_sw_64x64_w4x2",
                C16PrefillV4Config("bl_iu4_v4", 64, 128, 4, 2, 1, 4, 0),
            ),
        )
    for name, cfg in cands:
        if cfg.bm > max(128, 2 * m):
            continue
        out.append((name, cfg))
    return out


# ============================================================================
# Shared Epilogues (64-bit pointer indexing -> M=8192 safe; 0 h_out LDS!)
# ============================================================================


def _epilogue_w4a8_direct(
    op,
    xs,
    res,
    row0,
    band0,
    tile0,
    wtile0,
    m,
    n,
    TM: int,
    TN: int,
    HAS_TOTAL: bool,
):
    """Direct register->global coalesced `global_store_b128` BF16 epilogue."""
    ep_lane = _lane_id()
    ep_pos = ep_lane & 15
    ep_half = ep_lane >> 4
    n_dw = fx.Int64(n // 2)
    n_tiles = _uniform(n // 16)

    for b in range_constexpr(TM):
        row = row0 + (band0 + b) * 16 + ep_pos
        row_ok = row < m

        def _emit_row(b_idx=b, r_val=row):
            scale = fx.Float32(xs[r_val])
            row_dw = fx.Int64(r_val) * n_dw
            for j in range_constexpr(TN):
                t_idx = _uniform(tile0 + wtile0 + j)

                def _emit_tile(j_idx=j, ti=t_idx):
                    col0 = ti * 16 + (ep_half << 3)
                    c = b_idx * TN + j_idx
                    words = []
                    for e in range_constexpr(4):
                        v0_f = fx.Float32(res[c * 8 + 2 * e])
                        v1_f = fx.Float32(res[c * 8 + 2 * e + 1])
                        if const_expr(not HAS_TOTAL):
                            v0_f = fx.Float32(0.0) + v0_f
                            v1_f = fx.Float32(0.0) + v1_f
                        words.append(_bf16_pair(v0_f * scale, v1_f * scale))
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (row_dw + fx.Int64(col0 // 2)),
                    )

                _if_then(t_idx < n_tiles, _emit_tile)

        _if_then(row_ok, _emit_row)


def _epilogue_swiglu_direct(
    hp,
    peak_p,
    xs,
    peak_lds_i32,
    res_g,
    res_u,
    row0,
    wm,
    wn,
    out_tile0,
    n_block,
    m,
    half_n,
    grid_n,
    TM: int,
    N_PAIRS: int,
    waves_m: int,
    waves_n: int,
    HAS_TOTAL: bool,
    single_round: bool,
    _strip_barrier: bool = False,
):
    """Direct register->global coalesced `global_store_b128` BF16 SwiGLU epilogue.

    Supports arbitrary `N_PAIRS` (`1`, `2`, or `4` gate+up pairs per wave) with
    ZERO epilogue `h_out` LDS! Computes per-row wave peak across ALL `N_PAIRS`
    in registers + 1 `shuffle_xor(16, 32)` (0 extra LDS when `waves_n == 1`!).
    """
    ep_lane = _lane_id()
    ep_pos = ep_lane & 15
    ep_half = ep_lane >> 4
    BM_WAVE = 16 * TM
    half_tiles16 = _uniform(half_n // 16)
    n_half_dw = fx.Int64(half_n // 2)
    grid_n_i64 = fx.Int64(grid_n)
    wm_peak_off = _uniform(wm * (BM_WAVE * waves_n))

    for r in range_constexpr(TM):
        r_loc = r * 16 + ep_pos
        row = row0 + wm * BM_WAVE + r_loc
        row_ok = row < m
        r_safe = row_ok.select(row, fx.Int32(0))
        scale = fx.Float32(xs[r_safe])
        p_max = fx.Float32(0.0)

        for p_idx in range_constexpr(N_PAIRS):
            out_t = _uniform(out_tile0 + wn * N_PAIRS + p_idx)
            t_ok = out_t < half_tiles16
            c = r * N_PAIRS + p_idx
            pair_words = []
            for e in range_constexpr(4):
                i0, i1 = 2 * e, 2 * e + 1
                gv0 = fx.Float32(res_g[c * 8 + i0])
                uv0 = fx.Float32(res_u[c * 8 + i0])
                gv1 = fx.Float32(res_g[c * 8 + i1])
                uv1 = fx.Float32(res_u[c * 8 + i1])
                if const_expr(not HAS_TOTAL):
                    gv0 = fx.Float32(0.0) + gv0
                    uv0 = fx.Float32(0.0) + uv0
                    gv1 = fx.Float32(0.0) + gv1
                    uv1 = fx.Float32(0.0) + uv1
                h0_raw, h0_f = _swiglu_bf16(gv0, uv0, scale, single_round)
                h1_raw, h1_f = _swiglu_bf16(gv1, uv1, scale, single_round)
                pair_words.append(_bf16_pair_raw(h0_raw, h1_raw))
                a0 = fx.Float32(llvm.intr_fabs(h0_f.ir_value()))
                a1 = fx.Float32(llvm.intr_fabs(h1_f.ir_value()))
                pm = fx.Float32(llvm.intr_maxnum(a0.ir_value(), a1.ir_value()))
                pm = t_ok.select(pm, fx.Float32(0.0))
                p_max = fx.Float32(llvm.intr_maxnum(p_max.ir_value(), pm.ir_value()))

            def _store_h(ot=out_t, pw=pair_words, rv=row):
                col0 = ot * 16 + (ep_half << 3)
                fx.ptr_store(
                    fx.Vector.from_elements(pw, fx.Int32),
                    hp + (fx.Int64(rv) * n_half_dw + fx.Int64(col0 // 2)),
                )

            _if_then(row_ok & t_ok, _store_h)

        # Combine half=0 and half=1 peaks for this row in 1 register shuffle!
        # (Note: outside K-loop -> 0 K-loop `v_permlanex16`!)
        peer = fx.gpu.shuffle_xor(p_max, 16, 32)
        p_max = fx.Float32(llvm.intr_maxnum(p_max.ir_value(), peer.ir_value()))

        if const_expr(waves_n == 1):

            def _store_peak_direct(rv=row, pv=p_max):
                fx.ptr_store(
                    pv, peak_p + (fx.Int64(rv) * grid_n_i64 + fx.Int64(n_block))
                )

            _if_then((ep_half == 0) & row_ok, _store_peak_direct)
        else:

            def _store_peak_lds(rl=r_loc, pv=p_max):
                fx.ptr_store(
                    pv.bitcast(fx.Int32),
                    peak_lds_i32 + (wm_peak_off + rl * waves_n + wn),
                )

            _if_then(ep_half == 0, _store_peak_lds)

    if const_expr(waves_n > 1):
        if const_expr(not _strip_barrier):
            _barrier()

        def _reduce_peaks():
            rl_lane = _lane_id()
            for r_pass in range_constexpr(-(-BM_WAVE // 32)):
                rl = rl_lane + r_pass * 32

                def _emit_r(rl_v=rl):
                    row = row0 + wm * BM_WAVE + rl_v

                    def _do_row(rv=row, rl_inner=rl_v):
                        p_acc = fx.Float32(0.0)
                        base_p = wm_peak_off + rl_inner * waves_n
                        for w_i in range_constexpr(waves_n):
                            val = fx.ptr_load(
                                peak_lds_i32 + (base_p + w_i), result_type=fx.Int32
                            ).bitcast(fx.Float32)
                            p_acc = fx.Float32(
                                llvm.intr_maxnum(p_acc.ir_value(), val.ir_value())
                            )
                        fx.ptr_store(
                            p_acc,
                            peak_p + (fx.Int64(rv) * grid_n_i64 + fx.Int64(n_block)),
                        )

                    _if_then(row < m, _do_row)

                if const_expr((r_pass + 1) * 32 <= BM_WAVE):
                    _emit_r()
                else:
                    _if_then(rl < fx.Int32(BM_WAVE), _emit_r)

        _if_then(wn == 0, _reduce_peaks)


# ============================================================================
# Family 2A: `c16_iu4` — Dedicated `M=48` (`3x16`) & `M=64` (`4x16`) Zero-LDS-Weight
#                        Zero-Preprocess `iu4` (Standalone W4A8 + Paired SwiGLU!)
# ============================================================================


@functools.cache
def _build_c16_w4a8(
    K: int,
    cfg: C16PrefillV4Config,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Dedicated `M=48` / `M=64` standalone W4A8 kernel (`0` weight LDS, `0` planes!).

    - `waves_m = 1` (`TM = BM // 16 in {3, 4}`): each weight is read `1x` directly
      from GDDR6 via contiguous `buffer_load_b128(hint)` into `w_buf[16]` (ZERO
      weight LDS, ZERO weight unpack, ZERO `v_permlanex16`).
    - Cooperatively loads raw `qx` into shared `BM x 256 B` (`12-16 KiB` per `wk`)
      LDS-A (`[band, sub_i, k32_p, lane, 4 dw]`) shared across all `waves_n` waves!
    - In-place Plane-1 `w_buf` prefetch (`kloop_vm0 == 0`) + single-acc `_MAGIC_BITS`
      + `waves_k` intra-WG K-split (or private per-wave `total` LDS when `wk==1,
      SEGS>1`)
      keeps VGPRs at `<= 88-112` (`12-16` w/SIMD!) with `0/0` spills!
    """
    bm, bn = cfg.bm, cfg.bn
    waves_n, waves_k = cfg.waves_n, cfg.waves_k
    group_n, hint = cfg.group_n, cfg.hint
    assert cfg.waves_m == 1 and bm in (48, 64) and bn in (32, 64)
    assert waves_n == bn // 16

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG
    TM = bm // 16  # 3 or 4
    WAVES = waves_n * waves_k
    THREADS = 32 * WAVES
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)
    # Single-buffered K=256 LDS-A per `wk`: TM * 1024 dwords = 12 KiB (BM=48) or 16 KiB
    # (BM=64).
    A_SLICE_DW = TM * 1024
    A_TOTAL_DW = waves_k * A_SLICE_DW
    A_CHUNKS_TOTAL = TM * 8  # 24 (BM=48) or 32 (BM=64)
    assert A_CHUNKS_TOTAL % waves_n == 0
    A_CHUNKS_WAVE = A_CHUNKS_TOTAL // waves_n  # noqa: F841
    # Private per-wave `total` LDS when `wk==1 and SEGS>1` (cold segment boundary only!)
    # OR epilogue K-segment reduction LDS when `waves_k > 1` (reuses LDS-A when
    # WAVE_SEGS==1!).
    PRIV_TOT_DW = (waves_n * TM * 8 * 32) if HAS_TOTAL else 0
    REUSE_RED = (waves_k > 1) and (WAVE_SEGS == 1)
    RED_DW = (SEGS * bm * bn) if (waves_k > 1) else 0
    LDS_A_DW = max(A_TOTAL_DW, RED_DW) if REUSE_RED else A_TOTAL_DW
    EXTRA_DW = (
        PRIV_TOT_DW if HAS_TOTAL else (RED_DW if (waves_k > 1 and not REUSE_RED) else 0)
    )

    kname = (
        f"glimmer_v4_c16w4a8_k{K}_{bm}x{bn}_wn{waves_n}_wk{waves_k}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_c16_w4a8(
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
        shared = fx.SharedAllocator()
        lds_a, _ = _lds(shared, LDS_A_DW, fx.Int32)
        if const_expr(EXTRA_DW > 0):
            lds_ex, _ = _lds(shared, EXTRA_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % waves_n)
        wk = _uniform(wave // waves_n) if const_expr(waves_k > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        row0 = _uniform(m_block * bm)
        tile0 = _uniform(n_block * waves_n)
        n_tiles = _uniform(n // 16)
        tile_idx = _uniform(tile0 + wn)
        tile_ok = tile_idx < n_tiles
        tile_safe = _uniform(tile_ok.select(tile_idx, fx.Int32(0)))

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)
        A_SLICE_Q = TM * 256
        wk_lds_q = _uniform(wk * A_SLICE_Q)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        x_voffs = [
            clamp_m(row0 + b * 16 + pos) * K + (half << 5) for b in range_constexpr(TM)
        ]
        sx_voffs = [clamp_m(row0 + b * 16 + pos) * (G * 4) for b in range_constexpr(TM)]
        w_voff = _code_offset(tile_safe, K, half, pos)
        f_dw_base = _uniform((tile_safe // 2) * (G * 16) + (tile_safe % 2) * 8)

        CHUNKS_PER_BAND_WAVE = 8 // waves_n  # 4 (bn=32) or 2 (bn=64)
        cb_soffs = []
        cb_lds_q = []
        for ci in range_constexpr(CHUNKS_PER_BAND_WAVE):
            c8 = _uniform(wn * CHUNKS_PER_BAND_WAVE + ci)
            cb_soffs.append(_uniform((c8 >> 1) * 64 + (c8 & 1) * 16))
            cb_lds_q.append(_uniform(c8 * 32))

        # 4 x b128 weight buffer (`16` VGPRs), rolling in-place during Plane 1!
        w_buf = fx.make_rmem_tensor(16, fx.Int32)

        def fetch_w_sub(g_val, sub_val: int):
            v = _load(
                wp,
                w_voff,
                width=4,
                hint=hint,
                soffset=_uniform(g_val * _CODE_BYTES + sub_val * 1024),
            )
            for e in range_constexpr(4):
                w_buf[sub_val * 4 + e] = v[e]

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part = fx.make_rmem_tensor(TM * 8, fx.Float32)

        if const_expr(HAS_TOTAL):
            # Zero private per-wave `total` LDS slot (`TM * 256` dwords per wave).
            z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
            t_base = _uniform(wn * (TM * 256)) + (lane << 3)
            for b in range_constexpr(TM):
                fx.ptr_store(z4, lds_ex + (t_base + b * 256))
                fx.ptr_store(z4, lds_ex + (t_base + b * 256 + 4))

        # Prologue: ALWAYS prefetch `sub 0` of `g_start` for BOTH TM=3 and TM=4 so
        # Plane 1 `sub_i=3`'s `fetch_w_sub(g_nxt, 0)` is ALWAYS live across the loop
        # backedge (never DCE'd!) -> `kloop_vm0 == 0` guaranteed for both TM=3 and TM=4!
        fetch_w_sub(g_start, 0)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))

                # Stream raw A(g_val) band-by-band interleaved with `fetch_w_sub(1..3)`.
                # Strict `sched_barrier(0)` between `b_vecs` and `fetch_w_sub` prevents
                # LLVM from hoisting `fetch_w_sub` ahead of any `b_vecs` load (`lc0 ==
                # 0`!).
                def _store_band_vecs(b_idx: int, vecs):
                    l_id = _lane_id()
                    b_q = _uniform(wk_lds_q + b_idx * 256)
                    for ci in range_constexpr(CHUNKS_PER_BAND_WAVE):
                        v = vecs[ci]
                        hi2, lo2 = _nibbles(
                            [fx.Int32(v[e]) for e in range_constexpr(4)]
                        )
                        fx.ptr_store(
                            fx.Vector.from_elements(hi2 + lo2, fx.Int32),
                            lds_a + ((_uniform(b_q + cb_lds_q[ci]) + l_id) << 2),
                        )

                if const_expr(TM == 3):
                    for b in range_constexpr(3):
                        b_vecs = [
                            _load(
                                xp,
                                x_voffs[b],
                                width=4,
                                soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                            )
                            for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                        ]
                        fx.rocdl.sched_barrier(0)
                        fetch_w_sub(g_val, b + 1)
                        fx.rocdl.sched_barrier(0)
                        _store_band_vecs(b, b_vecs)
                        fx.rocdl.sched_barrier(0)
                else:
                    # TM == 4: b=0 -> sub 1, b=1 -> sub 2, b=2 waits behind b=3, b=3
                    # waits behind sub 3!
                    for b in range_constexpr(2):
                        b_vecs = [
                            _load(
                                xp,
                                x_voffs[b],
                                width=4,
                                soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                            )
                            for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                        ]
                        fx.rocdl.sched_barrier(0)
                        fetch_w_sub(g_val, b + 1)
                        fx.rocdl.sched_barrier(0)
                        _store_band_vecs(b, b_vecs)
                        fx.rocdl.sched_barrier(0)
                    b2_vecs = [
                        _load(
                            xp,
                            x_voffs[2],
                            width=4,
                            soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                        )
                        for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                    ]
                    fx.rocdl.sched_barrier(0)
                    b3_vecs = [
                        _load(
                            xp,
                            x_voffs[3],
                            width=4,
                            soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                        )
                        for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                    ]
                    fx.rocdl.sched_barrier(0)
                    _store_band_vecs(2, b2_vecs)
                    fx.rocdl.sched_barrier(0)
                    fetch_w_sub(g_val, 3)
                    fx.rocdl.sched_barrier(0)
                    _store_band_vecs(3, b3_vecs)
                    fx.rocdl.sched_barrier(0)
                if const_expr(not _strip_barrier):
                    _barrier()

                acc = [zero_v8] * TM

                # ---- Plane 0 (signed high nibbles, K=0..255) ----
                sx_raw = None
                for sub_i in range_constexpr(4):
                    w0 = fx.Int32(w_buf[sub_i * 4 + 0])
                    w1 = fx.Int32(w_buf[sub_i * 4 + 1])
                    w2 = fx.Int32(w_buf[sub_i * 4 + 2])
                    w3 = fx.Int32(w_buf[sub_i * 4 + 3])
                    if const_expr(sub_i == 3):
                        # Issue `sx_raw` BEFORE consuming `w_buf[3]` so `w_buf[3]` waits
                        # on `s_wait_loadcnt >= TM`, NEVER `0` (`kloop_vm0 == 0`!).
                        sx_soff = _uniform(g_val * 4)
                        sx_raw = [
                            _load(sp, sx_voffs[b], width=1, soffset=sx_soff)
                            for b in range_constexpr(TM)
                        ]
                        fx.rocdl.sched_barrier(0)
                    for b in range_constexpr(TM):
                        b_q = _uniform(wk_lds_q + b * 256)
                        a0 = fx.ptr_load(
                            lds_a + ((_uniform(b_q + (sub_i * 2) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        a1 = fx.ptr_load(
                            lds_a
                            + ((_uniform(b_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        if const_expr(_mutant == "nibble_swap"):
                            acc[b] = _wmma_iu4_ab(
                                [w0, w1],
                                [fx.Int32(a0[2]), fx.Int32(a0[3])],
                                acc[b],
                                True,
                            )
                            acc[b] = _wmma_iu4_ab(
                                [w2, w3],
                                [fx.Int32(a1[2]), fx.Int32(a1[3])],
                                acc[b],
                                True,
                            )
                        else:
                            acc[b] = _wmma_iu4_ab(
                                [w0, w1],
                                [fx.Int32(a0[0]), fx.Int32(a0[1])],
                                acc[b],
                                True,
                            )
                            acc[b] = _wmma_iu4_ab(
                                [w2, w3],
                                [fx.Int32(a1[0]), fx.Int32(a1[1])],
                                acc[b],
                                True,
                            )
                    fx.rocdl.sched_barrier(0)

                # Plane switch: `(acc << 4) + _MAGIC_BITS` + SMEM factor loads!
                f_tup = _load_tile_factors_b128(
                    fp, zp, _uniform(f_dw_base + g_val * 16)
                )
                for b in range_constexpr(TM):
                    acc[b] = fx.Vector.from_elements(
                        [
                            (fx.Int32(acc[b][e]) << 4) + fx.Int32(_MAGIC_BITS)
                            for e in range_constexpr(8)
                        ],
                        fx.Int32,
                    )

                # ---- Plane 1 (unsigned low nibbles, K=0..255) ----
                for sub_i in range_constexpr(4):
                    w0 = fx.Int32(w_buf[sub_i * 4 + 0])
                    w1 = fx.Int32(w_buf[sub_i * 4 + 1])
                    w2 = fx.Int32(w_buf[sub_i * 4 + 2])
                    w3 = fx.Int32(w_buf[sub_i * 4 + 3])
                    if const_expr(sub_i == 3):
                        # Prefetch sub 0 of g_nxt at tail of Plane 1 -> `sx_raw` waits
                        # on `s_wait_loadcnt >= 1`, NEVER `0` (`kloop_vm0 == 0`!).
                        fetch_w_sub(g_nxt, 0)
                    fx.rocdl.sched_barrier(0)

                    for b in range_constexpr(TM):
                        b_q = _uniform(wk_lds_q + b * 256)
                        a0 = fx.ptr_load(
                            lds_a + ((_uniform(b_q + (sub_i * 2) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        a1 = fx.ptr_load(
                            lds_a
                            + ((_uniform(b_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w0, w1], [fx.Int32(a0[2]), fx.Int32(a0[3])], acc[b], False
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w2, w3], [fx.Int32(a1[2]), fx.Int32(a1[3])], acc[b], False
                        )
                    fx.rocdl.sched_barrier(0)

                # Dequant: `sx_raw` waits behind `w_buf[2]` (`s_wait_loadcnt >= 1`, 0
                # `lc0`!).
                is_h0 = (_lane_id() >> 4) == 0
                ws_v, off_v = _select_unpack_tile_factors(*f_tup, is_h0)
                for b in range_constexpr(TM):
                    s_b = fx.Int32(sx_raw[b]).to(fx.Float32)
                    for e in range_constexpr(8):
                        dot_f = fx.Int32(acc[b][e]).bitcast(fx.Float32) - fx.Float32(
                            _MAGIC_F32
                        )
                        if const_expr(_mutant == "drop_offset"):
                            val_f = dot_f
                        else:
                            val_f = _fma(off_v[e], s_b, dot_f)
                        part[b * 8 + e] = _fma(ws_v[e], val_f, part[b * 8 + e])

                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(HAS_TOTAL):
                t_base = _uniform(wn * (TM * 256)) + (_lane_id() << 3)
                for b in range_constexpr(TM):
                    tv0 = fx.ptr_load(lds_ex + (t_base + b * 256), result_type=v4i32)
                    tv1 = fx.ptr_load(
                        lds_ex + (t_base + b * 256 + 4), result_type=v4i32
                    )
                    nv0 = [
                        (
                            fx.Int32(tv0[e]).bitcast(fx.Float32)
                            + fx.Float32(part[b * 8 + e])
                        ).bitcast(fx.Int32)
                        for e in range_constexpr(4)
                    ]
                    nv1 = [
                        (
                            fx.Int32(tv1[e]).bitcast(fx.Float32)
                            + fx.Float32(part[b * 8 + 4 + e])
                        ).bitcast(fx.Int32)
                        for e in range_constexpr(4)
                    ]
                    fx.ptr_store(
                        fx.Vector.from_elements(nv0, fx.Int32),
                        lds_ex + (t_base + b * 256),
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(nv1, fx.Int32),
                        lds_ex + (t_base + b * 256 + 4),
                    )
            elif const_expr(waves_k > 1 and not REUSE_RED):
                ep_l = _lane_id()
                ep_p, ep_h = ep_l & 15, ep_l >> 4
                for b in range_constexpr(TM):
                    base_r = (
                        seg_abs * (bm * bn)
                        + (b * 16 + ep_p) * bn
                        + wn * 16
                        + (ep_h << 3)
                    )
                    v0 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[b * 8 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    v1 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[b * 8 + 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    fx.ptr_store(v0, lds_ex + base_r)
                    fx.ptr_store(v1, lds_ex + (base_r + 4))

        # Epilogue
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n // 2)

        if const_expr(waves_k > 1):
            red_ptr = lds_a if const_expr(REUSE_RED) else lds_ex
            if const_expr(REUSE_RED):
                for b in range_constexpr(TM):
                    base_r = (
                        wave_seg0 * (bm * bn)
                        + (b * 16 + ep_pos) * bn
                        + wn * 16
                        + (ep_half << 3)
                    )
                    v0 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[b * 8 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    v1 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[b * 8 + 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    fx.ptr_store(v0, red_ptr + base_r)
                    fx.ptr_store(v1, red_ptr + (base_r + 4))
            if const_expr(not _strip_barrier):
                _barrier()
            if wk == 0:
                col0 = tile_idx * 16 + (ep_half << 3)
                for b in range_constexpr(TM):
                    row = row0 + b * 16 + ep_pos
                    if (row < m) & tile_ok:
                        scale = fx.Float32(xs[row])
                        base_c = (b * 16 + ep_pos) * bn + wn * 16 + (ep_half << 3)
                        acc_f = [fx.Float32(0.0)] * 8
                        for s_i in range_constexpr(SEGS):
                            s_off = s_i * (bm * bn) + base_c
                            rv0 = fx.ptr_load(red_ptr + s_off, result_type=v4i32)
                            rv1 = fx.ptr_load(red_ptr + (s_off + 4), result_type=v4i32)
                            for e in range_constexpr(4):
                                acc_f[e] = acc_f[e] + fx.Int32(rv0[e]).bitcast(
                                    fx.Float32
                                )
                                acc_f[4 + e] = acc_f[4 + e] + fx.Int32(rv1[e]).bitcast(
                                    fx.Float32
                                )
                        words = [
                            _bf16_pair(acc_f[2 * e] * scale, acc_f[2 * e + 1] * scale)
                            for e in range_constexpr(4)
                        ]
                        fx.ptr_store(
                            fx.Vector.from_elements(words, fx.Int32),
                            op + (fx.Int64(row) * n_dw + fx.Int64(col0 // 2)),
                        )
        elif const_expr(HAS_TOTAL):
            t_base = _uniform(wn * (TM * 256)) + (ep_lane << 3)
            col0 = tile_idx * 16 + (ep_half << 3)
            for b in range_constexpr(TM):
                row = row0 + b * 16 + ep_pos
                if (row < m) & tile_ok:
                    scale = fx.Float32(xs[row])
                    tv0 = fx.ptr_load(lds_ex + (t_base + b * 256), result_type=v4i32)
                    tv1 = fx.ptr_load(
                        lds_ex + (t_base + b * 256 + 4), result_type=v4i32
                    )
                    vals = [
                        fx.Int32(tv0[e]).bitcast(fx.Float32) for e in range_constexpr(4)
                    ] + [
                        fx.Int32(tv1[e]).bitcast(fx.Float32) for e in range_constexpr(4)
                    ]
                    words = [
                        _bf16_pair(vals[2 * e] * scale, vals[2 * e + 1] * scale)
                        for e in range_constexpr(4)
                    ]
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (fx.Int64(row) * n_dw + fx.Int64(col0 // 2)),
                    )
        else:
            col0 = tile_idx * 16 + (ep_half << 3)
            for b in range_constexpr(TM):
                row = row0 + b * 16 + ep_pos
                if (row < m) & tile_ok:
                    scale = fx.Float32(xs[row])
                    words = [
                        _bf16_pair(
                            (fx.Float32(0.0) + fx.Float32(part[b * 8 + 2 * e])) * scale,
                            (fx.Float32(0.0) + fx.Float32(part[b * 8 + 2 * e + 1]))
                            * scale,
                        )
                        for e in range_constexpr(4)
                    ]
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (fx.Int64(row) * n_dw + fx.Int64(col0 // 2)),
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
        glimmer_v4_c16_w4a8(qx, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


@functools.cache
def _build_c16_swiglu(
    K: int,
    cfg: C16PrefillV4Config,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Dedicated `M=48` / `M=64` paired-`iu4` fused SwiGLU (`0` weight LDS, `0`
    planes!).

    Time-shares `acc[TM]` and `w_buf[16]` across sequential `gate -> up` passes
    while prefetching `w_up` during `gate` Plane 1 and `w_gate(g_nxt)` during `up`
    Plane 1 (`kloop_vm0 == 0`!). With `waves_k=2` on `K=6656` (`SEGS=2`), `total_g`
    and `total_u` cost 0 VGPRs and epilogue segment sum reuses LDS-A (`0` extra LDS!),
    delivering `~96-120` VGPRs (`12-16` w/SIMD!) vs `206-240` VGPRs in v3!
    """
    bm, bn_total = cfg.bm, cfg.bn
    bn_out = bn_total // 2
    waves_n, waves_k = cfg.waves_n, cfg.waves_k
    group_n, hint = cfg.group_n, cfg.hint
    assert cfg.waves_m == 1 and bm in (48, 64) and bn_out in (32, 64)
    assert waves_n == bn_out // 16

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG
    TM = bm // 16  # 3 or 4
    WAVES = waves_n * waves_k
    THREADS = 32 * WAVES
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)
    CHUNKS_PER_BAND_WAVE = 8 // waves_n

    # Single-buffered K=256 LDS-A per `wk`: TM * 1024 dw = 12 KiB (BM=48) / 16 KiB
    # (BM=64).
    A_SLICE_DW = TM * 1024
    A_TOTAL_DW = waves_k * A_SLICE_DW
    # Epilogue wk==1 -> wk==0 reduction for `waves_k == 2, SEGS == 2`:
    # Only wk==1 stores `part_g` and `part_u`: waves_n * 2 * bm * 16 = 2 * bm * bn_out
    # dw
    # == 6144 dw (24 KiB) for 48x64 == A_TOTAL_DW (24 KiB)!
    # == 8192 dw (32 KiB) for 64x64 == A_TOTAL_DW (32 KiB)!
    REUSE_WK2 = (waves_k == 2) and (SEGS == 2)
    WK2_RED_DW = 2 * bm * bn_out if REUSE_WK2 else 0
    PEAK_LDS_DW = bm * waves_n if waves_n > 1 else 0
    LDS_MAIN_DW = max(A_TOTAL_DW, WK2_RED_DW, PEAK_LDS_DW)
    PRIV_TOT_DW = (2 * waves_n * TM * 8 * 32) if HAS_TOTAL else 0
    assert (waves_k == 1) or REUSE_WK2

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"glimmer_v4_c16sw_k{K}_{bm}x{bn_out}_wn{waves_n}_wk{waves_k}_h{hint}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_c16_swiglu(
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
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_a, _ = _lds(shared, LDS_MAIN_DW, fx.Int32)
        if const_expr(PRIV_TOT_DW > 0):
            lds_tot, _ = _lds(shared, PRIV_TOT_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % waves_n)
        wk = _uniform(wave // waves_n) if const_expr(waves_k > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        row0 = _uniform(m_block * bm)
        half_n = _uniform(n // 2)
        half_tiles16 = _uniform(n // 32)
        out_tile0 = _uniform(n_block * waves_n)
        out_tile = _uniform(out_tile0 + wn)
        tile_ok = out_tile < half_tiles16
        out_safe = _uniform(tile_ok.select(out_tile, fx.Int32(0)))

        t_gate = (
            out_safe
            if const_expr(_mutant != "swap_gate_up")
            else _uniform(out_safe + half_tiles16)
        )
        t_up = (
            _uniform(out_safe + half_tiles16)
            if const_expr(_mutant != "swap_gate_up")
            else out_safe
        )

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)
        A_SLICE_Q = TM * 256
        wk_lds_q = _uniform(wk * A_SLICE_Q)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        x_voffs = [
            clamp_m(row0 + b * 16 + pos) * K + (half << 5) for b in range_constexpr(TM)
        ]
        sx_voffs = [clamp_m(row0 + b * 16 + pos) * (G * 4) for b in range_constexpr(TM)]
        wg_voff = _code_offset(t_gate, K, half, pos)
        wu_voff = _code_offset(t_up, K, half, pos)
        fg_dw_base = _uniform((t_gate // 2) * (G * 16) + (t_gate % 2) * 8)
        fu_dw_base = _uniform((t_up // 2) * (G * 16) + (t_up % 2) * 8)

        cb_soffs = []
        cb_lds_q = []
        for ci in range_constexpr(CHUNKS_PER_BAND_WAVE):
            c8 = _uniform(wn * CHUNKS_PER_BAND_WAVE + ci)
            cb_soffs.append(_uniform((c8 >> 1) * 64 + (c8 & 1) * 16))
            cb_lds_q.append(_uniform(c8 * 32))

        w_buf = fx.make_rmem_tensor(16, fx.Int32)

        def fetch_wg_sub(g_val, sub_val: int):
            v = _load(
                wp,
                wg_voff,
                width=4,
                hint=hint,
                soffset=_uniform(g_val * _CODE_BYTES + sub_val * 1024),
            )
            for e in range_constexpr(4):
                w_buf[sub_val * 4 + e] = v[e]

        def fetch_wu_sub(g_val, sub_val: int):
            v = _load(
                wp,
                wu_voff,
                width=4,
                hint=hint,
                soffset=_uniform(g_val * _CODE_BYTES + sub_val * 1024),
            )
            for e in range_constexpr(4):
                w_buf[sub_val * 4 + e] = v[e]

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part_g = fx.make_rmem_tensor(TM * 8, fx.Float32)
        part_u = fx.make_rmem_tensor(TM * 8, fx.Float32)

        if const_expr(HAS_TOTAL):
            z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
            t_base = _uniform(wn * (2 * TM * 256)) + (lane << 3)
            for b in range_constexpr(2 * TM):
                fx.ptr_store(z4, lds_tot + (t_base + b * 256))
                fx.ptr_store(z4, lds_tot + (t_base + b * 256 + 4))

        # Prologue: ALWAYS prefetch gate `sub 0` of `g_start` for BOTH TM=3 and TM=4 so
        # Pass 2's `w_nxt0` (stored into `w_buf[0..3]`) is ALWAYS live across the
        # backedge!
        fetch_wg_sub(g_start, 0)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part_g.fill(0)
            part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))

                # Stream raw A(g_val) band-by-band interleaved with
                # `fetch_wg_sub(1..3)`.
                # Strict `sched_barrier(0)` between `b_vecs` and `fetch_wg_sub` ensures
                # LLVM never reorders any `b_vecs` load after `fetch_wg_sub` (`lc0 ==
                # 0`!).
                def _store_band_vecs(b_idx: int, vecs):
                    l_id = _lane_id()
                    b_q = _uniform(wk_lds_q + b_idx * 256)
                    for ci in range_constexpr(CHUNKS_PER_BAND_WAVE):
                        v = vecs[ci]
                        hi2, lo2 = _nibbles(
                            [fx.Int32(v[e]) for e in range_constexpr(4)]
                        )
                        fx.ptr_store(
                            fx.Vector.from_elements(hi2 + lo2, fx.Int32),
                            lds_a + ((_uniform(b_q + cb_lds_q[ci]) + l_id) << 2),
                        )

                if const_expr(TM == 3):
                    for b in range_constexpr(3):
                        b_vecs = [
                            _load(
                                xp,
                                x_voffs[b],
                                width=4,
                                soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                            )
                            for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                        ]
                        fx.rocdl.sched_barrier(0)
                        fetch_wg_sub(g_val, b + 1)
                        fx.rocdl.sched_barrier(0)
                        _store_band_vecs(b, b_vecs)
                        fx.rocdl.sched_barrier(0)
                else:
                    for b in range_constexpr(2):
                        b_vecs = [
                            _load(
                                xp,
                                x_voffs[b],
                                width=4,
                                soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                            )
                            for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                        ]
                        fx.rocdl.sched_barrier(0)
                        fetch_wg_sub(g_val, b + 1)
                        fx.rocdl.sched_barrier(0)
                        _store_band_vecs(b, b_vecs)
                        fx.rocdl.sched_barrier(0)
                    b2_vecs = [
                        _load(
                            xp,
                            x_voffs[2],
                            width=4,
                            soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                        )
                        for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                    ]
                    fx.rocdl.sched_barrier(0)
                    b3_vecs = [
                        _load(
                            xp,
                            x_voffs[3],
                            width=4,
                            soffset=_uniform(g_val * GROUP + cb_soffs[ci]),
                        )
                        for ci in range_constexpr(CHUNKS_PER_BAND_WAVE)
                    ]
                    fx.rocdl.sched_barrier(0)
                    _store_band_vecs(2, b2_vecs)
                    fx.rocdl.sched_barrier(0)
                    fetch_wg_sub(g_val, 3)
                    fx.rocdl.sched_barrier(0)
                    _store_band_vecs(3, b3_vecs)
                    fx.rocdl.sched_barrier(0)
                if const_expr(not _strip_barrier):
                    _barrier()

                # ============ PASS 1: GATE (time-shares `acc` & `w_buf`) ============
                acc = [zero_v8] * TM
                sx_raw = None
                for sub_i in range_constexpr(4):
                    w0 = fx.Int32(w_buf[sub_i * 4 + 0])
                    w1 = fx.Int32(w_buf[sub_i * 4 + 1])
                    w2 = fx.Int32(w_buf[sub_i * 4 + 2])
                    w3 = fx.Int32(w_buf[sub_i * 4 + 3])
                    if const_expr(sub_i == 3):
                        # Issue `sx_raw` BEFORE consuming `w_buf[3]` so `w_buf[3]` waits
                        # on `s_wait_loadcnt >= TM`, NEVER `0` (`kloop_vm0 == 0`!).
                        sx_soff = _uniform(g_val * 4)
                        sx_raw = [
                            _load(sp, sx_voffs[b], width=1, soffset=sx_soff)
                            for b in range_constexpr(TM)
                        ]
                        fx.rocdl.sched_barrier(0)
                    for b in range_constexpr(TM):
                        b_q = _uniform(wk_lds_q + b * 256)
                        a0 = fx.ptr_load(
                            lds_a + ((_uniform(b_q + (sub_i * 2) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        a1 = fx.ptr_load(
                            lds_a
                            + ((_uniform(b_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w0, w1], [fx.Int32(a0[0]), fx.Int32(a0[1])], acc[b], True
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w2, w3], [fx.Int32(a1[0]), fx.Int32(a1[1])], acc[b], True
                        )
                    fx.rocdl.sched_barrier(0)

                fg_tup = _load_tile_factors_b128(
                    fp, zp, _uniform(fg_dw_base + g_val * 16)
                )
                for b in range_constexpr(TM):
                    acc[b] = fx.Vector.from_elements(
                        [
                            (fx.Int32(acc[b][e]) << 4) + fx.Int32(_MAGIC_BITS)
                            for e in range_constexpr(8)
                        ],
                        fx.Int32,
                    )

                for sub_i in range_constexpr(4):
                    w0 = fx.Int32(w_buf[sub_i * 4 + 0])
                    w1 = fx.Int32(w_buf[sub_i * 4 + 1])
                    w2 = fx.Int32(w_buf[sub_i * 4 + 2])
                    w3 = fx.Int32(w_buf[sub_i * 4 + 3])
                    # Rolling in-place prefetch of UP weights (`w_up(g_val)`)!
                    fetch_wu_sub(g_val, sub_i)
                    fx.rocdl.sched_barrier(0)

                    for b in range_constexpr(TM):
                        b_q = _uniform(wk_lds_q + b * 256)
                        a0 = fx.ptr_load(
                            lds_a + ((_uniform(b_q + (sub_i * 2) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        a1 = fx.ptr_load(
                            lds_a
                            + ((_uniform(b_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w0, w1], [fx.Int32(a0[2]), fx.Int32(a0[3])], acc[b], False
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w2, w3], [fx.Int32(a1[2]), fx.Int32(a1[3])], acc[b], False
                        )
                    fx.rocdl.sched_barrier(0)

                is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[b]).to(fx.Float32) for b in range_constexpr(TM)]
                ws_g, off_g = _select_unpack_tile_factors(*fg_tup, is_h0)
                for b in range_constexpr(TM):
                    s_b = sx_f[b]
                    for e in range_constexpr(8):
                        dg = fx.Int32(acc[b][e]).bitcast(fx.Float32) - fx.Float32(
                            _MAGIC_F32
                        )
                        val_g = (
                            dg
                            if const_expr(_mutant == "drop_offset")
                            else _fma(off_g[e], s_b, dg)
                        )
                        part_g[b * 8 + e] = _fma(ws_g[e], val_g, part_g[b * 8 + e])
                fx.rocdl.sched_barrier(0)

                # ============ PASS 2: UP (reuses `acc`, `w_buf`, `sx_f`, LDS-A!)
                # ============
                acc = [zero_v8] * TM
                for sub_i in range_constexpr(4):
                    w0 = fx.Int32(w_buf[sub_i * 4 + 0])
                    w1 = fx.Int32(w_buf[sub_i * 4 + 1])
                    w2 = fx.Int32(w_buf[sub_i * 4 + 2])
                    w3 = fx.Int32(w_buf[sub_i * 4 + 3])
                    if const_expr(sub_i == 3):
                        # Prefetch `g_nxt`'s gate sub 0 into temp `w_nxt0` (4 VGPRs)
                        # BEFORE waiting on `w_up[3]` so `w_up[3]` waits on
                        # `s_wait_loadcnt 0x1`, NEVER `0x0` (`kloop_vm0 == 0`!).
                        w_nxt0 = _load(
                            wp,
                            wg_voff,
                            width=4,
                            hint=hint,
                            soffset=_uniform(g_nxt * _CODE_BYTES),
                        )
                        fx.rocdl.sched_barrier(0)
                    for b in range_constexpr(TM):
                        b_q = _uniform(wk_lds_q + b * 256)
                        a0 = fx.ptr_load(
                            lds_a + ((_uniform(b_q + (sub_i * 2) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        a1 = fx.ptr_load(
                            lds_a
                            + ((_uniform(b_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w0, w1], [fx.Int32(a0[0]), fx.Int32(a0[1])], acc[b], True
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w2, w3], [fx.Int32(a1[0]), fx.Int32(a1[1])], acc[b], True
                        )
                    fx.rocdl.sched_barrier(0)

                fu_tup = _load_tile_factors_b128(
                    fp, zp, _uniform(fu_dw_base + g_val * 16)
                )
                for b in range_constexpr(TM):
                    acc[b] = fx.Vector.from_elements(
                        [
                            (fx.Int32(acc[b][e]) << 4) + fx.Int32(_MAGIC_BITS)
                            for e in range_constexpr(8)
                        ],
                        fx.Int32,
                    )

                for sub_i in range_constexpr(4):
                    w0 = fx.Int32(w_buf[sub_i * 4 + 0])
                    w1 = fx.Int32(w_buf[sub_i * 4 + 1])
                    w2 = fx.Int32(w_buf[sub_i * 4 + 2])
                    w3 = fx.Int32(w_buf[sub_i * 4 + 3])
                    if const_expr(sub_i == 0):
                        for e in range_constexpr(4):
                            w_buf[e] = w_nxt0[e]
                    fx.rocdl.sched_barrier(0)

                    for b in range_constexpr(TM):
                        b_q = _uniform(wk_lds_q + b * 256)
                        a0 = fx.ptr_load(
                            lds_a + ((_uniform(b_q + (sub_i * 2) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        a1 = fx.ptr_load(
                            lds_a
                            + ((_uniform(b_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w0, w1], [fx.Int32(a0[2]), fx.Int32(a0[3])], acc[b], False
                        )
                        acc[b] = _wmma_iu4_ab(
                            [w2, w3], [fx.Int32(a1[2]), fx.Int32(a1[3])], acc[b], False
                        )
                    fx.rocdl.sched_barrier(0)

                ws_u, off_u = _select_unpack_tile_factors(*fu_tup, is_h0)
                for b in range_constexpr(TM):
                    s_b = sx_f[b]
                    for e in range_constexpr(8):
                        du = fx.Int32(acc[b][e]).bitcast(fx.Float32) - fx.Float32(
                            _MAGIC_F32
                        )
                        val_u = (
                            du
                            if const_expr(_mutant == "drop_offset")
                            else _fma(off_u[e], s_b, du)
                        )
                        part_u[b * 8 + e] = _fma(ws_u[e], val_u, part_u[b * 8 + e])

                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(HAS_TOTAL):
                t_base = _uniform(wn * (2 * TM * 256)) + (_lane_id() << 3)
                for b in range_constexpr(TM):
                    for is_u, p_arr, b_off in ((0, part_g, b), (1, part_u, TM + b)):  # noqa: B007
                        tv0 = fx.ptr_load(
                            lds_tot + (t_base + b_off * 256), result_type=v4i32
                        )
                        tv1 = fx.ptr_load(
                            lds_tot + (t_base + b_off * 256 + 4), result_type=v4i32
                        )
                        nv0 = [
                            (
                                fx.Int32(tv0[e]).bitcast(fx.Float32)
                                + fx.Float32(p_arr[b * 8 + e])
                            ).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ]
                        nv1 = [
                            (
                                fx.Int32(tv1[e]).bitcast(fx.Float32)
                                + fx.Float32(p_arr[b * 8 + 4 + e])
                            ).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ]
                        fx.ptr_store(
                            fx.Vector.from_elements(nv0, fx.Int32),
                            lds_tot + (t_base + b_off * 256),
                        )
                        fx.ptr_store(
                            fx.Vector.from_elements(nv1, fx.Int32),
                            lds_tot + (t_base + b_off * 256 + 4),
                        )

        # Epilogue: combine `wk=0` + `wk=1` in exact order `0.0 + part_0 + part_1`
        # (reusing lds_a!)
        if const_expr(REUSE_WK2):
            ep_l = _lane_id()
            ep_p, ep_h = ep_l & 15, ep_l >> 4
            if wk == 1:
                for b in range_constexpr(TM):
                    bg = (b * 16 + ep_p) * bn_out + wn * 16 + (ep_h << 3)
                    bu = bm * bn_out + bg
                    vg0 = fx.Vector.from_elements(
                        [
                            fx.Float32(part_g[b * 8 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    vg1 = fx.Vector.from_elements(
                        [
                            fx.Float32(part_g[b * 8 + 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    vu0 = fx.Vector.from_elements(
                        [
                            fx.Float32(part_u[b * 8 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    vu1 = fx.Vector.from_elements(
                        [
                            fx.Float32(part_u[b * 8 + 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    fx.ptr_store(vg0, lds_a + bg)
                    fx.ptr_store(vg1, lds_a + (bg + 4))
                    fx.ptr_store(vu0, lds_a + bu)
                    fx.ptr_store(vu1, lds_a + (bu + 4))
            if const_expr(not _strip_barrier):
                _barrier()
            if wk == 0:
                for b in range_constexpr(TM):
                    bg = (b * 16 + ep_p) * bn_out + wn * 16 + (ep_h << 3)
                    bu = bm * bn_out + bg
                    rg0 = fx.ptr_load(lds_a + bg, result_type=v4i32)
                    rg1 = fx.ptr_load(lds_a + (bg + 4), result_type=v4i32)
                    ru0 = fx.ptr_load(lds_a + bu, result_type=v4i32)
                    ru1 = fx.ptr_load(lds_a + (bu + 4), result_type=v4i32)
                    for e in range_constexpr(4):
                        part_g[b * 8 + e] = (
                            fx.Float32(0.0) + fx.Float32(part_g[b * 8 + e])
                        ) + fx.Int32(rg0[e]).bitcast(fx.Float32)
                        part_g[b * 8 + 4 + e] = (
                            fx.Float32(0.0) + fx.Float32(part_g[b * 8 + 4 + e])
                        ) + fx.Int32(rg1[e]).bitcast(fx.Float32)
                        part_u[b * 8 + e] = (
                            fx.Float32(0.0) + fx.Float32(part_u[b * 8 + e])
                        ) + fx.Int32(ru0[e]).bitcast(fx.Float32)
                        part_u[b * 8 + 4 + e] = (
                            fx.Float32(0.0) + fx.Float32(part_u[b * 8 + 4 + e])
                        ) + fx.Int32(ru1[e]).bitcast(fx.Float32)
            # Barrier before wk==0 reuses `lds_a` for cross-wave peak reduction!
            if const_expr(not _strip_barrier):
                _barrier()
            if wk == 0:
                _epilogue_swiglu_direct(
                    hp,
                    peak_p,
                    xs,
                    lds_a,
                    part_g,
                    part_u,
                    row0,
                    fx.Int32(0),
                    wn,
                    out_tile0,
                    n_block,
                    m,
                    half_n,
                    grid_n,
                    TM,
                    1,
                    1,
                    waves_n,
                    True,  # already did 0.0 + part_0 + part_1!
                    single_round,
                    _strip_barrier=_strip_barrier,
                )
            else:
                # Non-participating wk==1 waves still hit the peak-reduction barrier!
                if const_expr(waves_n > 1 and not _strip_barrier):
                    _barrier()
        elif const_expr(HAS_TOTAL):
            t_base = _uniform(wn * (2 * TM * 256)) + (_lane_id() << 3)
            for b in range_constexpr(TM):
                tg0 = fx.ptr_load(lds_tot + (t_base + b * 256), result_type=v4i32)
                tg1 = fx.ptr_load(lds_tot + (t_base + b * 256 + 4), result_type=v4i32)
                tu0 = fx.ptr_load(
                    lds_tot + (t_base + (TM + b) * 256), result_type=v4i32
                )
                tu1 = fx.ptr_load(
                    lds_tot + (t_base + (TM + b) * 256 + 4), result_type=v4i32
                )
                for e in range_constexpr(4):
                    part_g[b * 8 + e] = fx.Int32(tg0[e]).bitcast(fx.Float32)
                    part_g[b * 8 + 4 + e] = fx.Int32(tg1[e]).bitcast(fx.Float32)
                    part_u[b * 8 + e] = fx.Int32(tu0[e]).bitcast(fx.Float32)
                    part_u[b * 8 + 4 + e] = fx.Int32(tu1[e]).bitcast(fx.Float32)
            _epilogue_swiglu_direct(
                hp,
                peak_p,
                xs,
                lds_a,
                part_g,
                part_u,
                row0,
                fx.Int32(0),
                wn,
                out_tile0,
                n_block,
                m,
                half_n,
                grid_n,
                TM,
                1,
                1,
                waves_n,
                True,
                single_round,
                _strip_barrier=_strip_barrier,
            )
        else:
            _epilogue_swiglu_direct(
                hp,
                peak_p,
                xs,
                lds_a,
                part_g,
                part_u,
                row0,
                fx.Int32(0),
                wn,
                out_tile0,
                n_block,
                m,
                half_n,
                grid_n,
                TM,
                1,
                1,
                waves_n,
                False,
                single_round,
                _strip_barrier=_strip_barrier,
            )

    @flyc.jit
    def launch(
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
        glimmer_v4_c16_swiglu(
            qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 2B: `bl_iu4_v4` — High-`TN` Full-`K=256` Double-Buffered `B`-LDS
#                          (`1` BARRIER/GROUP!, `TMxTN in {1x8, 2x4, 1x4}`)
# ============================================================================


@functools.cache
def _build_bl_iu4_v4(
    K: int,
    cfg: C16PrefillV4Config,
    is_swiglu: bool = False,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Unified High-TN Full-`K=256` Double-Buffered `B`-LDS `iu4` kernel.

    Serves BOTH standalone W4A8 (`is_swiglu=False`) AND paired-`iu4` fused SwiGLU
    (`is_swiglu=True`, where `BN = 128` = `64` gate + `64` up cols stored adjacent
    in `B`-LDS so `1x ds_load_2addr_b64` fetches a `(gate, up)` pair simultaneously!).

    Key architectural wins over v3 (`190-195 TOPS`):
    - **`w8x1` (`TM=1, TN=8`):** `waves_n == 1` -> ZERO duplicate `qp` loads in WG
      (`4x` LESS L2 `qp` traffic than v3's `w2x4`: `4.25 GB` vs `17.01 GB`!),
      `W/V = 10.67`, `1` `sx` load/wave/group, `128` WMMAs/wave, `1` barrier/group!
    - **`w4x2` (`TM=2, TN=4`):** `4x` `A` reuse, `2x` `B` LDS reuse (`4` WMMAs per
      `ds_load_2addr_b64`!), `128` WMMAs/wave, `1` barrier/group!
    - **`w8x2` (`TM=1, TN=4`):** `32` waves/WGP (`<= 128` VGPRs), `4x` `A` reuse,
      `1` barrier/group!
    - **`256x128 w8x2` (`TM=2, TN=4`):** `256x` `B` weight reuse (`2x` less weight L2)!
    - Rolling 1-tile-ahead 128-bit SMEM factors (`<= 80` SGPRs, `sMax <= 128`, `0`
    `b256`).
    - Zero `v_permlanex16` in K-loop, zero `kloop_vm0`, zero spills!
    """
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    group_n, hint = cfg.group_n, cfg.hint
    assert bn == 128 and bm % (16 * waves_m) == 0
    BN_TILES = bn // 16  # 8
    assert BN_TILES % waves_n == 0
    TM = bm // (16 * waves_m)
    TN = BN_TILES // waves_n  # 4 or 8
    assert TN % 2 == 0
    TN_PAIRS = TN // 2  # 2 or 4 (for SwiGLU: 2 or 4 gate+up pairs per wave!)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    # Full-K=256 `B` LDS: 8 k32 blocks x 8 tiles x 64 dwords = 4,096 dw (16 KiB) / buf.
    # Double-buffered = 32 KiB (`2` WGs/WGP!).
    # Layout: [buf (0..1), k32 (0..7), tile_slot (0..7), lane (0..31), 2 dwords].
    # For standalone: tile_slot = strip*2 + {0,1} (consecutive cols).
    # For SwiGLU: tile_slot = pair_idx*2 + {0=gate, 1=up} (paired adjacent in LDS!).
    STAGE_DW = 8 * BN_TILES * 64  # 4,096 dw = 16 KiB
    # Total 512B weight units per K=256 group: 8 k32 x 4 strips = 32 units.
    B_UNITS = 32
    # Support WAVES in {3, 4, 6, 8, 16} cleanly: if 32 % WAVES == 0 -> exact;
    # for WAVES in {3, 6} (48x128 w3x1, 96x128 w6x1), use ceil(32/WAVES) with uniform
    # check.
    B_PER_WAVE = -(-B_UNITS // WAVES)
    B_EXACT = (B_UNITS % WAVES) == 0

    CELLS = TM * TN * 8
    PEAK_LDS_DW = (bm * waves_n) if (is_swiglu and waves_n > 1) else 0
    LDS_DW = max(2 * STAGE_DW, PEAK_LDS_DW)

    tag = ("sw_" + ("sr1" if single_round else "sr0")) if is_swiglu else "w4a8"
    kname = (
        f"glimmer_v4_bl_{tag}_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_bl_iu4(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, wp, fp, zp = _buffers(qp, sx, qw, ws, off)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15  # noqa: F841
        half = lane >> 4  # noqa: F841
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n) if const_expr(waves_n > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        row0 = _uniform(m_block * bm)
        m_tile0 = _uniform(m_block * (bm // 16) + wm * TM)

        if const_expr(is_swiglu):
            half_n = _uniform(n // 2)
            half_strips = _uniform(n // 64)
            half_tiles16 = _uniform(n // 32)
            out_strip0 = _uniform(n_block * 2)  # 64 out cols = 2 strips (4 tiles16)
            out_tile0 = _uniform(n_block * 4)
        else:
            n_strips = _uniform(n // 32)
            n_tiles = _uniform(n // 16)
            strip0 = _uniform(n_block * 4)  # 128 cols = 4 strips (8 tiles16)
            tile0 = _uniform(n_block * 8)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        # Precompute `qp` per-band byte offsets (clamped strictly to `< m_tiles` so
        # partial-BM tails like M=128 on BM=96/256 NEVER read OOB!).
        m_tiles = _uniform((m + 15) // 16)
        qp_band_soffs = [
            _uniform(
                _uniform(((m_tile0 + r) < m_tiles).select(m_tile0 + r, fx.Int32(0)))
                * (G * 4096)
            )
            for r in range_constexpr(TM)
        ]

        # Precompute B-loader unit assignments (32 x 512B contiguous `b128` units!).
        # Unit u in 0..31: `u_k32 = u // 4` (0..7), `u_s = u % 4` (0..3).
        # For standalone: `u_s` maps to strip `strip0 + u_s`, LDS tiles `(2*u_s,
        # 2*u_s+1)`.
        # For SwiGLU: `u_s in {0, 1}` = gate strips `(out_strip0 + 0, +1)` -> LDS slots
        # `(0, 2)` and `(4, 6)`; `u_s in {2, 3}` = up strips `(out_strip0 + half_strips
        # + 0, +1)`
        # -> LDS slots `(1, 3)` and `(5, 7)` so `(gate_p, up_p)` are ADJACENT (+64 dw)!
        b_unit_ok = []
        b_unit_soffs = []
        b_lds_t0 = []
        b_lds_t1 = []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave + c * WAVES)
            u_ok = True if const_expr(B_EXACT) else (u < B_UNITS)
            u_safe = u if const_expr(B_EXACT) else _uniform(u_ok.select(u, fx.Int32(0)))
            u_k32 = _uniform(u_safe >> 2)
            u_s = _uniform(u_safe & 3)
            if const_expr(is_swiglu):
                is_up_u = (
                    (u_s >= 2) if const_expr(_mutant != "swap_gate_up") else (u_s < 2)
                )
                s_loc = _uniform(u_s & 1)
                s_g = _uniform(out_strip0 + s_loc)
                s_g_safe = _uniform((s_g < half_strips).select(s_g, fx.Int32(0)))
                st_abs = _uniform(
                    is_up_u.select(_uniform(s_g_safe + half_strips), s_g_safe)
                )
                b_unit_soffs.append(_uniform(st_abs * (K * 16) + u_k32 * 512))
                # LDS slot: pair0 = s_loc*2 (0 or 2), pair1 = s_loc*2 + 1 (1 or 3);
                # gate -> even slot (2*pair), up -> odd slot (2*pair + 1)!
                up_off = _uniform((u_s >= 2).select(fx.Int32(1), fx.Int32(0)))
                slot0 = _uniform(s_loc * 4 + up_off)
                slot1 = _uniform(s_loc * 4 + 2 + up_off)
                b_lds_t0.append(_uniform((u_k32 * 8 + slot0) * 64))
                b_lds_t1.append(_uniform((u_k32 * 8 + slot1) * 64))
            else:
                st_abs = _uniform(strip0 + u_s)
                st_safe = _uniform((st_abs < n_strips).select(st_abs, fx.Int32(0)))
                b_unit_soffs.append(_uniform(st_safe * (K * 16) + u_k32 * 512))
                b_lds_t0.append(_uniform((u_k32 * 8 + u_s * 2) * 64))
                b_lds_t1.append(_uniform((u_k32 * 8 + u_s * 2 + 1) * 64))
            b_unit_ok.append(u_ok)

        # Precompute per-tile factor dword bases (uniform SGPRs!).
        f_dw_bases = []
        for j in range_constexpr(TN):
            if const_expr(is_swiglu):
                p_idx = j // 2
                is_u = (j % 2) == 1
                ot = _uniform(out_tile0 + wn * TN_PAIRS + p_idx)
                ot_safe = _uniform((ot < half_tiles16).select(ot, fx.Int32(0)))
                use_up = is_u if const_expr(_mutant != "swap_gate_up") else (not is_u)
                tl = _uniform(ot_safe + half_tiles16) if use_up else ot_safe
            else:
                t_abs = _uniform(tile0 + wn * TN + j)
                tl = _uniform((t_abs < n_tiles).select(t_abs, fx.Int32(0)))
            f_dw_bases.append(_uniform((tl // 2) * (G * 16) + (tl % 2) * 8))

        hold = fx.make_rmem_tensor(B_PER_WAVE * 4, fx.Int32)

        def fetch_b(g_val):
            w_voff = _lane_id() << 4
            g_soff = _uniform(g_val * _CODE_BYTES)
            for c in range_constexpr(B_PER_WAVE):
                v = _load(
                    wp,
                    w_voff,
                    width=4,
                    hint=hint,
                    soffset=_uniform(b_unit_soffs[c] + g_soff),
                )
                for e in range_constexpr(4):
                    hold[c * 4 + e] = v[e]

        def store_b(buf_off):
            bl = _lane_id()
            is_h0 = bl < 16
            p2 = (bl & 15) << 1
            for c in range_constexpr(B_PER_WAVE):

                def _do_store(ci=c):
                    base_p = buf_off + is_h0.select(b_lds_t0[ci], b_lds_t1[ci]) + p2
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold[ci * 4 + 0]), fx.Int32(hold[ci * 4 + 1])],
                            fx.Int32,
                        ),
                        lds_i32 + base_p,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold[ci * 4 + 2]), fx.Int32(hold[ci * 4 + 3])],
                            fx.Int32,
                        ),
                        lds_i32 + (base_p + 32),
                    )

                if const_expr(B_EXACT):
                    _do_store()
                else:
                    _if_then(b_unit_ok[c], _do_store)

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        b_rd_voff = _uniform(wn * TN * 64) + (lane << 1)

        def fetch_a_pair(g_val, p_idx: int, plane: int):
            q_voff = _lane_id() << 4
            gp_soff = _uniform(g_val * 4096 + p_idx * 1024 + plane * 512)
            return [
                _load(
                    qpp, q_voff, width=4, soffset=_uniform(qp_band_soffs[r] + gp_soff)
                )
                for r in range_constexpr(TM)
            ]

        def load_b_pair(buf_off, k32_idx: int, jp: int):
            base_o = buf_off + k32_idx * (8 * 64) + b_rd_voff + jp * 128
            b0 = fx.ptr_load(lds_i32 + base_o, result_type=v2i32)
            b1 = fx.ptr_load(lds_i32 + (base_o + 64), result_type=v2i32)
            return b0, b1

        def mma_k32_all(
            a_vecs, k_half: int, buf_off, k32_idx: int, signed_x: bool, acc
        ):
            # Stream B pairs 1 pair at a time (`4` live B VGPRs!) across all TM bands!
            # For TM=2, TN=4: 2 B pairs x 2 bands = 8 WMMAs per K=32 step (2x B reuse!).
            # For TM=1, TN=8: 4 B pairs x 1 band  = 8 WMMAs per K=32 step (8x A reuse!).
            d0_i, d1_i = 2 * k_half, 2 * k_half + 1
            b_cur = load_b_pair(buf_off, k32_idx, 0)
            for jp in range_constexpr(TN_PAIRS):
                if const_expr(jp + 1 < TN_PAIRS):
                    b_nxt = load_b_pair(buf_off, k32_idx, jp + 1)
                fx.rocdl.sched_barrier(0)
                b0, b1 = b_cur
                w0 = [fx.Int32(b0[0]), fx.Int32(b0[1])]
                w1 = [fx.Int32(b1[0]), fx.Int32(b1[1])]
                for r in range_constexpr(TM):
                    xv = [fx.Int32(a_vecs[r][d0_i]), fx.Int32(a_vecs[r][d1_i])]
                    c0 = r * TN + 2 * jp
                    c1 = c0 + 1
                    acc[c0] = _wmma_iu4_ab(w0, xv, acc[c0], signed_x)
                    acc[c1] = _wmma_iu4_ab(w1, xv, acc[c1], signed_x)
                if const_expr(jp + 1 < TN_PAIRS):
                    b_cur = b_nxt
            return acc

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        # Prologue: load B(0) -> store buf 0 -> barrier -> prefetch B(1) + A(0, p=0,
        # pl=0).
        fetch_b(fx.Int32(0))
        store_b(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        g_s1 = _uniform((fx.Int32(1) < fx.Int32(G)).select(fx.Int32(1), fx.Int32(0)))
        fetch_b(g_s1)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_pf = _uniform(
                    (g_val + 2 < fx.Int32(G)).select(g_val + 2, fx.Int32(0))
                )
                parity = _uniform(g_val & 1)
                cur_off = _uniform(
                    (parity == 0).select(fx.Int32(0), fx.Int32(STAGE_DW))
                )
                nxt_off = _uniform(
                    (parity == 0).select(fx.Int32(STAGE_DW), fx.Int32(0))
                )

                # Issue A(g_val, p=0, pl=0) BEFORE store_b(nxt_off) so store_b's wait
                # leaves A(0) in flight (`s_wait_loadcnt >= TM`, ZERO `lc0`!!).
                a_cur = fetch_a_pair(g_val, 0, 0)
                fx.rocdl.sched_barrier(0)
                store_b(nxt_off)
                fx.rocdl.sched_barrier(0)

                acc = [zero_v8] * (TM * TN)

                # ---- Plane 0 (signed high nibbles, K=0..255) ----
                for p_i in range_constexpr(4):
                    if const_expr(p_i + 1 < 4):
                        a_nxt = fetch_a_pair(g_val, p_i + 1, 0)
                    else:
                        a_nxt = fetch_a_pair(g_val, 0, 1)
                    fx.rocdl.sched_barrier(0)
                    acc = mma_k32_all(a_cur, 0, cur_off, 2 * p_i, True, acc)
                    acc = mma_k32_all(a_cur, 1, cur_off, 2 * p_i + 1, True, acc)
                    fx.rocdl.sched_barrier(0)
                    a_cur = a_nxt

                # Plane switch: `(acc << 4) + _MAGIC_BITS` (0 extra VGPRs!).
                for c in range_constexpr(TM * TN):
                    acc[c] = fx.Vector.from_elements(
                        [
                            (fx.Int32(acc[c][e]) << 4) + fx.Int32(_MAGIC_BITS)
                            for e in range_constexpr(8)
                        ],
                        fx.Int32,
                    )

                # ---- Plane 1 (unsigned low nibbles, K=0..255) ----
                sx_raw = None
                f_cur = None
                for p_i in range_constexpr(4):
                    if const_expr(p_i + 1 < 4):
                        a_nxt = fetch_a_pair(g_val, p_i + 1, 1)
                    if const_expr(p_i == 2):
                        sx_pos = _lane_id() & 15
                        sx_soff = _uniform(g_val * 4)
                        sx_raw = [
                            _load(
                                sp,
                                clamp_m(row0 + (wm * TM + r) * 16 + sx_pos) * (G * 4),
                                width=1,
                                soffset=sx_soff,
                            )
                            for r in range_constexpr(TM)
                        ]
                        # Pre-issue tile 0's SMEM factors behind Plane 1's final WMMAs!
                        f_cur = _load_tile_factors_b128(
                            fp, zp, _uniform(f_dw_bases[0] + g_val * 16)
                        )
                    if const_expr(p_i == 3):
                        # Prefetch B(g_val + 2) at tail of Plane 1 -> `sx_raw` waits
                        # on `loadcnt >= B_PER_WAVE`, NEVER 0!
                        fetch_b(g_pf)
                    fx.rocdl.sched_barrier(0)
                    acc = mma_k32_all(a_cur, 0, cur_off, 2 * p_i, False, acc)
                    acc = mma_k32_all(a_cur, 1, cur_off, 2 * p_i + 1, False, acc)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(p_i + 1 < 4):
                        a_cur = a_nxt

                # Rolling 1-tile-ahead SMEM dequant (`<= 80` SGPRs, `0` `b256`, `0`
                # `lc0`!).
                is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[r]).to(fx.Float32) for r in range_constexpr(TM)]
                g_fdw = _uniform(g_val * 16)
                for j in range_constexpr(TN):
                    if const_expr(j + 1 < TN):
                        f_nxt = _load_tile_factors_b128(
                            fp, zp, _uniform(f_dw_bases[j + 1] + g_fdw)
                        )
                    ws_v, off_v = _select_unpack_tile_factors(*f_cur, is_h0)
                    for r in range_constexpr(TM):
                        c = r * TN + j
                        s_r = sx_f[r]
                        for e in range_constexpr(8):
                            dot_f = fx.Int32(acc[c][e]).bitcast(
                                fx.Float32
                            ) - fx.Float32(_MAGIC_F32)
                            val_f = (
                                dot_f
                                if const_expr(_mutant == "drop_offset")
                                else _fma(off_v[e], s_r, dot_f)
                            )
                            part[c * 8 + e] = _fma(ws_v[e], val_f, part[c * 8 + e])
                    if const_expr(j + 1 < TN):
                        f_cur = f_nxt
                    fx.rocdl.sched_barrier(0)

                # ONLY 1 BARRIER PER ENTIRE K=256 GROUP!
                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(HAS_TOTAL):
                for idx in range_constexpr(CELLS):
                    total[idx] = fx.Float32(total[idx]) + fx.Float32(part[idx])

        res = total if const_expr(HAS_TOTAL) else part
        if const_expr(is_swiglu):
            # Split interleaved `[r, pair, {gate, up}]` into `res_g` and `res_u` views.
            res_g = fx.make_rmem_tensor(TM * TN_PAIRS * 8, fx.Float32)
            res_u = fx.make_rmem_tensor(TM * TN_PAIRS * 8, fx.Float32)
            for r in range_constexpr(TM):
                for p_idx in range_constexpr(TN_PAIRS):
                    cg = r * TN + 2 * p_idx
                    cu = cg + 1
                    cd = r * TN_PAIRS + p_idx
                    for e in range_constexpr(8):
                        res_g[cd * 8 + e] = res[cg * 8 + e]
                        res_u[cd * 8 + e] = res[cu * 8 + e]
            _epilogue_swiglu_direct(
                op,
                peak_p,
                xs,
                lds_i32,
                res_g,
                res_u,
                row0,
                wm,
                wn,
                out_tile0,
                n_block,
                m,
                half_n,
                grid_n,
                TM,
                TN_PAIRS,
                waves_m,
                waves_n,
                HAS_TOTAL,
                single_round,
                _strip_barrier=_strip_barrier,
            )
        else:
            _epilogue_w4a8_direct(
                op,
                xs,
                res,
                row0,
                _uniform(wm * TM),
                tile0,
                _uniform(wn * TN),
                m,
                n,
                TM,
                TN,
                HAS_TOTAL,
            )

    @flyc.jit
    def launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v4_bl_iu4(
            qp, xs, sx, qw, ws, off, out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 2C: `ab_qp_v4` — True Double-Buffered `A+B` LDS (`k_stage=64`, `qp`)
#                         (`BM=64/128 x BN=128/256`, `TM=1, TN=4`, `W/V=16.0`!)
# ============================================================================


@functools.cache
def _build_ab_qp_v4(
    K: int,
    cfg: C16PrefillV4Config,
    is_swiglu: bool = False,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """True double-buffered `A+B` LDS `iu4` kernel consuming pre-interleaved `qp`.

    - `BM x BN in {128x256 (w8x4, 32w, 32 KiB db), 64x256 (w4x4, 16w, 24 KiB db),
      128x128 (w8x2, 16w, 24 KiB db)}`, `TM=1, TN=4` (`64` `iu4` WMMAs/wave).
    - 100% full 512-byte coalesced `buffer_load_b128` for BOTH `A` (`qp`) and `B`
      (`qw`), ZERO lane divergence, 2-slot register ping-pong (`kloop_vm0 == 0`!),
      0-bank-conflict `ds_load_2addr_b64` (`1` A load feeds `8` WMMAs across
      `TN=4 x 2` planes!), `256x` `A` reuse (`2.12 GB` L2!) + `128x` `B` reuse
      (`2.19 GB` L2!), `~148-168` VGPRs (`9` w/SIMD), `0` spills, `0` `plx`!
    """
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    group_n, hint = cfg.group_n, cfg.hint
    assert bm == 16 * waves_m and bn == 64 * waves_n
    TM = 1  # noqa: F841
    TN = 4
    TN_PAIRS = 2
    WAVES = waves_m * waves_n  # 16 or 32
    THREADS = 32 * WAVES
    BM_TILES = bm // 16  # 4 or 8
    BN_TILES = bn // 16  # 8 or 16
    BN_STRIPS = bn // 32  # 4 or 8

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    # k_stage = 64 (4 stages per K=256 group; 2 k32 blocks per stage):
    # A per stage: BM_TILES * 2 planes * 2 k32 * 64 dw = BM_TILES * 256 dw (4 or 8 KiB).
    #   Layout A: [m_tile (0..BM_TILES-1), k32_s (0..1), plane (0..1), lane (0..31), 2
    # dw]
    #   -> 1x `ds_load_2addr_b64` (+64 dw) reads BOTH hi and lo for (m_tile, k32_s)!
    # B per stage: 2 k32 * BN_TILES * 64 dw = BN_TILES * 128 dw (4 or 8 KiB).
    #   Layout B: [k32_s (0..1), tile_slot (0..BN_TILES-1), lane (0..31), 2 dw]
    #   -> 2x `ds_load_2addr_b64` (+64 dw) reads all TN=4 tiles for k32_s!
    A_STAGE_DW = BM_TILES * 256
    B_STAGE_DW = BN_TILES * 128
    STAGE_DW = A_STAGE_DW + B_STAGE_DW  # 3072 dw (12 KiB) or 4096 dw (16 KiB)
    # Double-buffered = 24 KiB (2 WGs/WGP!) or 32 KiB (1 WG/WGP, 32w!).
    PEAK_LDS_DW = (bm * waves_n) if (is_swiglu and waves_n > 1) else 0
    LDS_DW = max(2 * STAGE_DW, PEAK_LDS_DW)

    # Full 512B `b128` unit counts per stage:
    # A_UNITS = BM_TILES * 2 (8 for BM=64, 16 for BM=128).
    # B_UNITS = BN_STRIPS * 2 (8 for BN=128, 16 for BN=256).
    # Total = 24 (for 16w: every wave loads 1 primary + waves 0..7 load 1 secondary)
    #      or 32 (for 32w: waves 0..15 load 1 B, waves 16..31 load 1 A -> 1 load/wave!).
    A_UNITS = BM_TILES * 2
    B_UNITS = BN_STRIPS * 2
    TOT_UNITS = A_UNITS + B_UNITS
    # For 32w (128x256): TOT_UNITS == 32 == WAVES -> 1 unit/wave, 2-slot ping-pong hold!
    # For 16w (64x256 or 128x128): TOT_UNITS == 24 -> wave loads 1 primary (all 16w)
    # + 1 secondary (waves 0..7) -> STILL use 2-slot ping-pong for uniform `kloop_vm0 ==
    # 0`!
    SPLIT_32W = (WAVES == 32) and (TOT_UNITS == 32)
    # Max b128 loads per wave per stage: 1 (32w) or 2 (16w).
    LOADS_W = 1 if SPLIT_32W else 2

    tag = ("sw_" + ("sr1" if single_round else "sr0")) if is_swiglu else "w4a8"
    kname = (
        f"glimmer_v4_abqp_{tag}_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_ab_qp(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, wp, fp, zp = _buffers(qp, sx, qw, ws, off)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        row0 = _uniform(m_block * bm)
        m_tile0 = _uniform(m_block * BM_TILES)

        if const_expr(is_swiglu):
            half_n = _uniform(n // 2)
            half_strips = _uniform(n // 64)
            half_tiles16 = _uniform(n // 32)
            out_strip0 = _uniform(n_block * (BN_STRIPS // 2))
            out_tile0 = _uniform(n_block * (BN_TILES // 2))
        else:
            n_strips = _uniform(n // 32)
            n_tiles = _uniform(n // 16)
            strip0 = _uniform(n_block * BN_STRIPS)
            tile0 = _uniform(n_block * BN_TILES)

        row_m = row0 + wm * 16 + pos
        sx_voff = ((row_m < m).select(row_m, fx.Int32(0))) * (G * 4)

        # Precompute per-tile factor dword bases (4 tiles = 2 pairs per wave).
        f_dw_bases = []
        for j in range_constexpr(TN):
            if const_expr(is_swiglu):
                p_idx = j // 2
                is_u = (j % 2) == 1
                ot = _uniform(out_tile0 + wn * TN_PAIRS + p_idx)
                ot_safe = _uniform((ot < half_tiles16).select(ot, fx.Int32(0)))
                use_up = is_u if const_expr(_mutant != "swap_gate_up") else (not is_u)
                tl = _uniform(ot_safe + half_tiles16) if use_up else ot_safe
            else:
                t_abs = _uniform(tile0 + wn * TN + j)
                tl = _uniform((t_abs < n_tiles).select(t_abs, fx.Int32(0)))
            f_dw_bases.append(_uniform((tl // 2) * (G * 16) + (tl % 2) * 8))

        # Helper to decode a B-unit `bu in 0..B_UNITS-1` into `(strip_soff, lds_t0,
        # lds_t1)`:
        def _decode_b_unit(bu):
            u_k32 = _uniform(bu // BN_STRIPS)  # 0 or 1
            u_s = _uniform(bu % BN_STRIPS)  # 0..BN_STRIPS-1
            if const_expr(is_swiglu):
                half_st = BN_STRIPS // 2  # 2 (BN=128) or 4 (BN=256)
                is_up_u = (
                    (u_s >= half_st)
                    if const_expr(_mutant != "swap_gate_up")
                    else (u_s < half_st)
                )
                s_loc = _uniform(u_s % half_st)
                s_g = _uniform(out_strip0 + s_loc)
                s_g_safe = _uniform((s_g < half_strips).select(s_g, fx.Int32(0)))
                st_abs = _uniform(
                    is_up_u.select(_uniform(s_g_safe + half_strips), s_g_safe)
                )
                soff = _uniform(st_abs * (K * 16) + u_k32 * 512)
                up_off = _uniform((u_s >= half_st).select(fx.Int32(1), fx.Int32(0)))
                slot0 = _uniform(s_loc * 4 + up_off)
                slot1 = _uniform(s_loc * 4 + 2 + up_off)
                lt0 = _uniform(A_STAGE_DW + (u_k32 * BN_TILES + slot0) * 64)
                lt1 = _uniform(A_STAGE_DW + (u_k32 * BN_TILES + slot1) * 64)
                return soff, lt0, lt1
            st_abs = _uniform(strip0 + u_s)
            st_safe = _uniform((st_abs < n_strips).select(st_abs, fx.Int32(0)))
            soff = _uniform(st_safe * (K * 16) + u_k32 * 512)
            lt0 = _uniform(A_STAGE_DW + (u_k32 * BN_TILES + u_s * 2) * 64)
            lt1 = _uniform(A_STAGE_DW + (u_k32 * BN_TILES + u_s * 2 + 1) * 64)
            return soff, lt0, lt1

        m_tiles = _uniform((m + 15) // 16)

        def _decode_a_unit(au):
            # au in 0..A_UNITS-1: m_loc = au >> 1, plane = au & 1.
            m_loc = _uniform(au >> 1)
            pl = _uniform(au & 1)
            mt_abs = _uniform(m_tile0 + m_loc)
            mt_safe = _uniform((mt_abs < m_tiles).select(mt_abs, fx.Int32(0)))
            soff = _uniform(mt_safe * (G * 4096) + pl * 512)
            # LDS A layout: [m_loc, k32_s (0..1), pl (0..1), lane (0..31), 2 dw]
            # k32_s=0 -> offset `m_loc*256 + pl*64`, k32_s=1 -> `+128`!
            lt0 = _uniform(m_loc * 256 + pl * 64)
            lt1 = _uniform(lt0 + 128)
            return soff, lt0, lt1

        # Assign wave-uniform loader roles (`0` lane divergence!):
        if const_expr(SPLIT_32W):
            # 32w (128x256): waves 0..15 load B, waves 16..31 load A (1 load/wave!).
            is_b_w = wave < 16
            b_soff, b_lt0, b_lt1 = _decode_b_unit(_uniform(wave & 15))
            a_soff, a_lt0, a_lt1 = _decode_a_unit(_uniform(wave & 15))
        elif const_expr(B_UNITS == 16):
            # 16w (64x256): all 16 waves load B (16 units); waves 0..7 also load A (8
            # units).
            b_soff, b_lt0, b_lt1 = _decode_b_unit(wave)
            has_a_w = wave < 8
            a_soff, a_lt0, a_lt1 = _decode_a_unit(_uniform(wave & 7))
        else:
            # 16w (128x128): all 16 waves load A (16 units); waves 0..7 also load B (8
            # units).
            a_soff, a_lt0, a_lt1 = _decode_a_unit(wave)
            has_b_w = wave < 8
            b_soff, b_lt0, b_lt1 = _decode_b_unit(_uniform(wave & 7))

        # 2-slot ping-pong register buffer (`2 * LOADS_W * 4` = 8 or 16 VGPRs)
        # guarantees `s_wait_loadcnt >= 1` (`kloop_vm0 == 0`!) on EVERY store!
        hold = fx.make_rmem_tensor(2 * LOADS_W * 4, fx.Int32)

        def fetch_stage(slot: int, g_val, s_idx: int):
            voff = _lane_id() << 4
            a_st_soff = _uniform(g_val * 4096 + s_idx * 1024)
            b_st_soff = _uniform(g_val * _CODE_BYTES + s_idx * 1024)
            base_h = slot * LOADS_W * 4
            if const_expr(SPLIT_32W):

                def _fb():
                    v = _load(
                        wp,
                        voff,
                        width=4,
                        hint=hint,
                        soffset=_uniform(b_soff + b_st_soff),
                    )
                    for e in range_constexpr(4):
                        hold[base_h + e] = v[e]

                def _fa():
                    v = _load(qpp, voff, width=4, soffset=_uniform(a_soff + a_st_soff))
                    for e in range_constexpr(4):
                        hold[base_h + e] = v[e]

                if_op = scf.IfOp(is_b_w.ir_value(), [], has_else=True)
                with ir.InsertionPoint(if_op.regions[0].blocks[0]):
                    _fb()
                    scf.YieldOp([])
                with ir.InsertionPoint(if_op.regions[1].blocks[0]):
                    _fa()
                    scf.YieldOp([])
            elif const_expr(B_UNITS == 16):
                vb = _load(
                    wp, voff, width=4, hint=hint, soffset=_uniform(b_soff + b_st_soff)
                )
                for e in range_constexpr(4):
                    hold[base_h + e] = vb[e]

                def _fa():
                    va = _load(qpp, voff, width=4, soffset=_uniform(a_soff + a_st_soff))
                    for e in range_constexpr(4):
                        hold[base_h + 4 + e] = va[e]

                _if_then(has_a_w, _fa)
            else:
                va = _load(qpp, voff, width=4, soffset=_uniform(a_soff + a_st_soff))
                for e in range_constexpr(4):
                    hold[base_h + e] = va[e]

                def _fb():
                    vb = _load(
                        wp,
                        voff,
                        width=4,
                        hint=hint,
                        soffset=_uniform(b_soff + b_st_soff),
                    )
                    for e in range_constexpr(4):
                        hold[base_h + 4 + e] = vb[e]

                _if_then(has_b_w, _fb)

        def store_stage(slot: int, buf_off):
            bl = _lane_id()
            is_h0 = bl < 16
            p2 = (bl & 15) << 1
            l2 = bl << 1
            base_h = slot * LOADS_W * 4

            def _st_b(h_off: int):
                bp = buf_off + is_h0.select(b_lt0, b_lt1) + p2
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold[h_off + 0]), fx.Int32(hold[h_off + 1])], fx.Int32
                    ),
                    lds_i32 + bp,
                )
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold[h_off + 2]), fx.Int32(hold[h_off + 3])], fx.Int32
                    ),
                    lds_i32 + (bp + 32),
                )

            def _st_a(h_off: int):
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold[h_off + 0]), fx.Int32(hold[h_off + 1])], fx.Int32
                    ),
                    lds_i32 + (buf_off + a_lt0 + l2),
                )
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold[h_off + 2]), fx.Int32(hold[h_off + 3])], fx.Int32
                    ),
                    lds_i32 + (buf_off + a_lt1 + l2),
                )

            if const_expr(SPLIT_32W):
                if_op = scf.IfOp(is_b_w.ir_value(), [], has_else=True)
                with ir.InsertionPoint(if_op.regions[0].blocks[0]):
                    _st_b(base_h)
                    scf.YieldOp([])
                with ir.InsertionPoint(if_op.regions[1].blocks[0]):
                    _st_a(base_h)
                    scf.YieldOp([])
            elif const_expr(B_UNITS == 16):
                _st_b(base_h)
                _if_then(has_a_w, lambda: _st_a(base_h + 4))
            else:
                _st_a(base_h)
                _if_then(has_b_w, lambda: _st_b(base_h + 4))

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        a_rd_voff = _uniform(wm * 256) + (lane << 1)
        b_rd_voff = _uniform(A_STAGE_DW + wn * TN * 64) + (lane << 1)

        part = fx.make_rmem_tensor(TN * 8, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(TN * 8, fx.Float32)
            total.fill(0)

        # Prologue: load stage(0, 0) -> store buf 0 -> barrier -> prefetch stage(0, 1)
        # into slot 0
        # AND stage(0, 2) into slot 1 so EVERY store_stage sees >=1 in-flight load
        # (`kloop_vm0==0`!).
        fetch_stage(0, fx.Int32(0), 0)
        store_stage(0, fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        fetch_stage(0, fx.Int32(0), 1)
        fetch_stage(1, fx.Int32(0), 2)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform(
                    (g_val + 1 < fx.Int32(G)).select(g_val + 1, fx.Int32(0))
                )
                acc_hi = [zero_v8] * TN
                acc_lo = [zero_v8] * TN
                sx_raw = None
                f_cur = None

                for s_i in range_constexpr(4):
                    cur_off = fx.Int32(0 if (s_i % 2 == 0) else STAGE_DW)
                    nxt_off = fx.Int32(STAGE_DW if (s_i % 2 == 0) else 0)
                    cur_slot = s_i % 2

                    # Store pre-fetched stage `s_i + 1` into `nxt_off` while `s_i + 2`
                    # sits in the OTHER slot (`s_wait_loadcnt >= 1`, ZERO `lc0`!!).
                    store_stage(cur_slot, nxt_off)
                    if const_expr(s_i == 2):
                        # Issue sx BEFORE prefetching stage `(g_nxt, 1)` -> `0` `lc0`!
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        f_cur = _load_tile_factors_b128(
                            fp, zp, _uniform(f_dw_bases[0] + g_val * 16)
                        )
                    # Prefetch stage `s_i + 3` into freed `cur_slot`!
                    pf_s = s_i + 3
                    if const_expr(pf_s < 4):
                        fetch_stage(cur_slot, g_val, pf_s)
                    else:
                        fetch_stage(cur_slot, g_nxt, pf_s - 4)
                    fx.rocdl.sched_barrier(0)

                    # Compute 2 k32 steps x TN=4 x 2 planes = 16 `iu4` WMMAs!
                    # 1x `ds_load_2addr_b64` of A feeds 8 WMMAs; 2x `ds_load_2addr_b64`
                    # of B!
                    for k32_s in range_constexpr(2):
                        ao = cur_off + a_rd_voff + k32_s * 128
                        a_hi = fx.ptr_load(lds_i32 + ao, result_type=v2i32)
                        a_lo = fx.ptr_load(lds_i32 + (ao + 64), result_type=v2i32)
                        bo = cur_off + b_rd_voff + k32_s * (BN_TILES * 64)
                        b0 = fx.ptr_load(lds_i32 + bo, result_type=v2i32)
                        b1 = fx.ptr_load(lds_i32 + (bo + 64), result_type=v2i32)
                        b2 = fx.ptr_load(lds_i32 + (bo + 128), result_type=v2i32)
                        b3 = fx.ptr_load(lds_i32 + (bo + 192), result_type=v2i32)
                        fx.rocdl.sched_barrier(0)

                        xhi = [fx.Int32(a_hi[0]), fx.Int32(a_hi[1])]
                        xlo = [fx.Int32(a_lo[0]), fx.Int32(a_lo[1])]
                        for j, bj in enumerate((b0, b1, b2, b3)):
                            wj = [fx.Int32(bj[0]), fx.Int32(bj[1])]
                            acc_hi[j] = _wmma_iu4_ab(wj, xhi, acc_hi[j], True)
                            acc_lo[j] = _wmma_iu4_ab(wj, xlo, acc_lo[j], False)
                        fx.rocdl.sched_barrier(0)

                    if const_expr(not _strip_barrier):
                        _barrier()

                # Rolling 1-tile-ahead SMEM dequant (`0` `b256`, `0` `lc0`).
                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                g_fdw = _uniform(g_val * 16)
                for j in range_constexpr(TN):
                    if const_expr(j + 1 < TN):
                        f_nxt = _load_tile_factors_b128(
                            fp, zp, _uniform(f_dw_bases[j + 1] + g_fdw)
                        )
                    ws_v, off_v = _select_unpack_tile_factors(*f_cur, is_h0)
                    for e in range_constexpr(8):
                        dot_f = (
                            (fx.Int32(acc_hi[j][e]) << 4) + fx.Int32(acc_lo[j][e])
                        ).to(fx.Float32)
                        val_f = (
                            dot_f
                            if const_expr(_mutant == "drop_offset")
                            else _fma(off_v[e], sx_f, dot_f)
                        )
                        part[j * 8 + e] = _fma(ws_v[e], val_f, part[j * 8 + e])
                    if const_expr(j + 1 < TN):
                        f_cur = f_nxt
                    fx.rocdl.sched_barrier(0)

            if const_expr(HAS_TOTAL):
                for idx in range_constexpr(TN * 8):
                    total[idx] = fx.Float32(total[idx]) + fx.Float32(part[idx])

        res = total if const_expr(HAS_TOTAL) else part
        if const_expr(is_swiglu):
            res_g = fx.make_rmem_tensor(TN_PAIRS * 8, fx.Float32)
            res_u = fx.make_rmem_tensor(TN_PAIRS * 8, fx.Float32)
            for p_idx in range_constexpr(TN_PAIRS):
                for e in range_constexpr(8):
                    res_g[p_idx * 8 + e] = res[(2 * p_idx) * 8 + e]
                    res_u[p_idx * 8 + e] = res[(2 * p_idx + 1) * 8 + e]
            _epilogue_swiglu_direct(
                op,
                peak_p,
                xs,
                lds_i32,
                res_g,
                res_u,
                row0,
                wm,
                wn,
                out_tile0,
                n_block,
                m,
                half_n,
                grid_n,
                1,
                TN_PAIRS,
                waves_m,
                waves_n,
                HAS_TOTAL,
                single_round,
                _strip_barrier=_strip_barrier,
            )
        else:
            _epilogue_w4a8_direct(
                op,
                xs,
                res,
                row0,
                wm,
                tile0,
                _uniform(wn * TN),
                m,
                n,
                1,
                TN,
                HAS_TOTAL,
            )

    @flyc.jit
    def launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v4_ab_qp(
            qp, xs, sx, qw, ws, off, out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Public Entrypoints & Startup Warmup (`0` Late JIT)
# ============================================================================


def w4a8_v4(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: C16PrefillV4Config | None = None,
    *,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Standalone W4A8 v4 (`M = 33..8192+`) for `qkv/o_proj/down/lm_head`."""
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    cfg = config or pick_w4a8_v4_config(m, n, k)
    if cfg is None:
        from . import int4_rdna4

        return int4_rdna4.w4a8(qx, xs, sx, qw, ws, off)

    stream = torch.cuda.current_stream()
    qx_c = qx.contiguous()
    xs_c = xs.contiguous()
    sx_c = sx.contiguous().view(-1)
    qw_i32 = qw.view(-1).view(torch.int32)
    ws_flat = ws.view(-1)
    off_flat = off.view(-1)
    out_i32 = out.view(-1).view(torch.int32)
    grid_m = -(-m // cfg.bm)
    grid_n = -(-n // cfg.bn)

    if cfg.family == "c16_iu4":
        _build_c16_w4a8(k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant)(
            qx_c.view(-1).view(torch.int32),
            xs_c,
            sx_c,
            qw_i32,
            ws_flat,
            off_flat,
            out_i32,
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return out

    qp = split_planes_v4(qx_c)
    dummy_peaks = xs_c  # unused in standalone path
    if cfg.family == "bl_iu4_v4":
        _build_bl_iu4_v4(
            k, cfg, is_swiglu=False, _strip_barrier=_strip_barrier, _mutant=_mutant
        )(
            qp.view(-1),
            xs_c,
            sx_c,
            qw_i32,
            ws_flat,
            off_flat,
            out_i32,
            dummy_peaks,
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return out

    if cfg.family == "ab_qp_v4":
        _build_ab_qp_v4(
            k, cfg, is_swiglu=False, _strip_barrier=_strip_barrier, _mutant=_mutant
        )(
            qp.view(-1),
            xs_c,
            sx_c,
            qw_i32,
            ws_flat,
            off_flat,
            out_i32,
            dummy_peaks,
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return out

    raise ValueError(f"Unknown C16PrefillV4Config family: {cfg.family!r}")


def w4a8_swiglu_peaks_v4(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: C16PrefillV4Config | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of paired-`iu4` SwiGLU v4 -> `(h_out [M, N/2]
    BF16, tile_peaks [M, T])`.
    """
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    cfg = config or pick_swiglu_v4_config(m, n, k)
    if cfg is None:
        raise ValueError(f"Unsupported SwiGLU v4 shape (m={m}, n={n}, k={k})")

    bn_out = cfg.bn // 2
    grid_m = -(-m // cfg.bm)
    grid_n = -(-half_n // bn_out)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, peaks

    stream = torch.cuda.current_stream()
    qx_c = qx.contiguous()
    xs_c = xs.contiguous()
    sx_c = sx.contiguous().view(-1)
    qw_i32 = qw.view(-1).view(torch.int32)
    ws_flat = ws.view(-1)
    off_flat = off.view(-1)
    h_i32 = h_out.view(-1).view(torch.int32)
    peaks_flat = peaks.view(-1)

    if cfg.family == "c16_iu4":
        _build_c16_swiglu(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qx_c.view(-1).view(torch.int32),
            xs_c,
            sx_c,
            qw_i32,
            ws_flat,
            off_flat,
            h_i32,
            peaks_flat,
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return h_out, peaks

    qp = split_planes_v4(qx_c)
    if cfg.family == "bl_iu4_v4":
        _build_bl_iu4_v4(
            k,
            cfg,
            is_swiglu=True,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qp.view(-1),
            xs_c,
            sx_c,
            qw_i32,
            ws_flat,
            off_flat,
            h_i32,
            peaks_flat,
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return h_out, peaks

    if cfg.family == "ab_qp_v4":
        _build_ab_qp_v4(
            k,
            cfg,
            is_swiglu=True,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qp.view(-1),
            xs_c,
            sx_c,
            qw_i32,
            ws_flat,
            off_flat,
            h_i32,
            peaks_flat,
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return h_out, peaks

    raise ValueError(f"Unknown C16PrefillV4Config family: {cfg.family!r}")


def w4a8_swiglu_quant_v4(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    peak_gather=None,
    config: C16PrefillV4Config | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused paired-`iu4` gate+up+SwiGLU+INT8 act_quant v4 (`M = 33..8192+`)."""
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    q_mut = "rcp_div" if _mutant == "rcp_div" else ""
    k_mut = "" if _mutant == "rcp_div" else _mutant
    h_out, tile_peaks = w4a8_swiglu_peaks_v4(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
        _mutant=k_mut,
    )
    return _finish_swiglu_quant_v4(
        h_out,
        tile_peaks,
        parallel=parallel,
        peak_gather=peak_gather,
        _mutant=q_mut,
    )


def warm_up_w4a8_v4(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile every reachable standalone W4A8 v4 bucket (`0` late JIT)."""
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    from vllm import envs

    from .int4_rdna4_tp2_v4_winners import warmup_rows

    seen: set[C16PrefillV4Config] = set()
    rows_to_warm = (
        warmup_rows("w4a8", n, k)
        if envs.VLLM_ROCM_GLIMMER_INT4_TP
        else (48, 64, 96, 128, 256, 512, 1024, 2048, 4096)
    )
    for rows in rows_to_warm:
        cfg = pick_w4a8_v4_config(rows, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
        qx, xs, sx = int4_rdna4.act_quant(x)
        w4a8_v4(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_swiglu_v4(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_round: bool | None = None,
) -> None:
    """Precompile every reachable paired-`iu4` SwiGLU v4 bucket (`0` late JIT)."""
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    sr_modes = (False, True) if single_round is None else (bool(single_round),)
    par_modes = (False, True) if parallel else (False,)
    from vllm import envs

    from .int4_rdna4_tp2_v4_winners import warmup_rows

    seen: set[tuple[C16PrefillV4Config, bool, bool]] = set()
    rows_to_warm = (
        warmup_rows("gate_up", n, k)
        if envs.VLLM_ROCM_GLIMMER_INT4_TP
        else (48, 64, 96, 128, 256, 512, 1024, 2048, 4096)
    )
    for rows in rows_to_warm:
        cfg = pick_swiglu_v4_config(rows, n, k)
        if cfg is None:
            continue
        for sr in sr_modes:
            for par in par_modes:
                key = (cfg, sr, par)
                if key in seen:
                    continue
                seen.add(key)
                x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
                qx, xs, sx = int4_rdna4.act_quant(x)
                w4a8_swiglu_quant_v4(
                    qx,
                    xs,
                    sx,
                    qw,
                    ws,
                    off,
                    single_round=sr,
                    parallel=par,
                    peak_gather=lambda p: torch.cat((p, p), dim=1),
                    config=cfg,
                )
