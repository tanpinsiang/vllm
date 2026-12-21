# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skip columns of exact BF16 positive zeros in gfx1151 MXFP8 down projections.

Pack original weights and scales in staggered column order. Keep the dense
fallback for nonfinite weights and preserve the incumbent reduction order.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_SUPPORTED_SHAPES: tuple[tuple[int, int], ...] = (
    (3072, 4096),
    (3072, 12288),
)
_MAX_M = 4
_SPLIT_K = 8
_WAVES = 4
_BATCH_K = 8
_W_AUX = 6  # gfx11 slc | dlc (non-temporal streaming weight loads)
_S_AUX = 0  # L1/L2 cached scale loads
_MAX_GRID_X = 64

# Reuse split-K partials and completion counters across layers.
_SCRATCH: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def can_use_sparse_down(
    m: int,
    n: int,
    k: int,
    bias: torch.Tensor | None,
) -> bool:
    """Return True iff `(m, n, k, bias)` is handled by the sparse down kernel."""
    return 0 < m <= _MAX_M and (n, k) in _SUPPORTED_SHAPES and bias is None


def is_supported_shape(n: int, k: int) -> bool:
    """Return True iff `(n, k)` is a supported Strix sparse down shape."""
    return (n, k) in _SUPPORTED_SHAPES


@torch.no_grad()
def repack_mxfp8_col_major(
    weight: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
    """Repack row-major MXFP8 `(N, K)` weights and `(N, K//32)` E8M0 scales.

    Groups rows by `st0 = rn % STEPS` (`STEPS = K // 2048`) and transposes to
    column-major `(K, N)` and `(K // 32, N)` with original untouched bytes.

    Returns:
        `(col_weight, col_scale, has_nonfinite, fast_scale)` where:
        - `has_nonfinite` is True if any weight byte is E4M3 NaN (`0x7F`/`0xFF`)
          or any E8M0 scale exceeds `246` (caller must keep dense fallback).
        - `fast_scale` is True iff `not has_nonfinite` and every scale byte is
          in `[10, 246]`, allowing the single-mul fast decode specialization.

    """
    n, k = weight.shape
    if (n, k) not in _SUPPORTED_SHAPES:
        raise ValueError(f"Unsupported sparse down shape {(n, k)}")
    steps = k // 2048
    assert n % steps == 0

    w_u8 = weight.detach().contiguous().view(torch.uint8)
    s_u8 = scales.detach().contiguous()[:n, : k // 32].contiguous().view(torch.uint8)

    has_nan_byte = bool(((w_u8 & 0x7F) == 0x7F).any().item())
    has_high_scale = bool((s_u8 > 246).any().item())
    has_nonfinite = has_nan_byte or has_high_scale
    has_low_scale = bool((s_u8 < 10).any().item())
    fast_scale = (not has_nonfinite) and (not has_low_scale)

    # Row permutation: p = st0 * (N // STEPS) + r_idx  <=>  rn = r_idx * STEPS + st0.
    n_per_class = n // steps
    w_perm = (
        w_u8.reshape(n_per_class, steps, k).permute(2, 1, 0).reshape(k, n).contiguous()
    )
    s_perm = (
        s_u8.reshape(n_per_class, steps, k // 32)
        .permute(2, 1, 0)
        .reshape(k // 32, n)
        .contiguous()
    )
    return w_perm, s_perm, has_nonfinite, fast_scale


# ---------------------------------------------------------------------------
# Low-level AMDGPU / FlyDSL intrinsics (gfx1151 / wave32)
# ---------------------------------------------------------------------------


def _raw_load_u16_as_i32(ptr, voff_bytes, imm_bytes: int = 0, aux: int = 0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    u16_v = llvm.call_intrinsic(
        i16,
        "llvm.amdgcn.raw.ptr.buffer.load.i16",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(llvm.zext(i32, u16_v))


def _raw_load_i32(ptr, voff_bytes, imm_bytes: int = 0, aux: int = 0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    return fx.Int32(
        llvm.call_intrinsic(
            i32,
            "llvm.amdgcn.raw.ptr.buffer.load.i32",
            [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
            [],
            [],
        )
    )


def _raw_load_v2i32(ptr, voff_bytes, imm_bytes: int = 0, aux: int = 0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v2 = ir.VectorType.get([2], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        v2,
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=2, dtype=fx.Int32)


def _raw_load_v4f32(ptr, voff_bytes, aux: int = 0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    f32 = ir.F32Type.get()
    v4 = ir.VectorType.get([4], f32)
    res = llvm.call_intrinsic(
        v4,
        "llvm.amdgcn.raw.ptr.buffer.load.v4f32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Float32)


def _raw_store_v4f32(ptr, voff_bytes, f0, f1, f2, f3, aux: int = 0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vec = fx.Vector.from_elements([f0, f1, f2, f3], fx.Float32).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4f32",
        [
            vec,
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _raw_store_bf16(ptr, voff_bytes, val_bf16, aux: int = 0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.bf16",
        [
            val_bf16.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _ballot32(pred):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.ballot.i32", [pred.ir_value()], [], [])
    )


def _ctz32(x):
    i32 = ir.IntegerType.get_signless(32)
    i1 = ir.IntegerType.get_signless(1)
    zero_poison = ir.IntegerAttr.get(i1, 0)
    z_const = llvm.mlir_constant(zero_poison)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.cttz.i32", [x.ir_value(), z_const], [], [])
    )


def _popcnt32(x):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.ctpop.i32", [x.ir_value()], [], []))


def _readlane_i32(val_i32, lane_i32):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32,
            "llvm.amdgcn.readlane",
            [val_i32.ir_value(), lane_i32.ir_value()],
            [],
            [],
        )
    )


def _global_fence_release():
    llvm.FenceOp(llvm.AtomicOrdering.release, syncscope="agent")


def _global_fence_acquire():
    llvm.FenceOp(llvm.AtomicOrdering.acquire, syncscope="agent")


def _to_global_llvm_ptr(ptr_iter, elem_idx):
    p = ptr_iter + elem_idx
    if hasattr(p, "ir_value"):
        p = p.ir_value()
    return fly.to_llvm_ptr(p, 1)


def _global_atomic_add_i32(ptr_iter, elem_idx, val):
    lp = _to_global_llvm_ptr(ptr_iter, elem_idx)
    res = llvm.atomicrmw(
        llvm.AtomicBinOp.add,
        lp,
        fx.Int32(val).ir_value(),
        llvm.AtomicOrdering.acq_rel,
        syncscope="agent",
    )
    return fx.Int32(res)


def _global_store_i32_release(ptr_iter, elem_idx, val):
    lp = _to_global_llvm_ptr(ptr_iter, elem_idx)
    llvm.store(
        fx.Int32(val).ir_value(),
        lp,
        alignment=4,
        ordering=llvm.AtomicOrdering.release,
        syncscope="agent",
    )


# ---------------------------------------------------------------------------
# Bit-exact E4M3 * E8M0 decode (identical to rdna_flydsl.py)
# ---------------------------------------------------------------------------


def _decode_byte_fast(b, scale256):
    # Matches rdna_flydsl.py:_decode_byte_fast bit-for-bit for 10 <= sb <= 246.
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    half = (bits.to(fx.Int16)).bitcast(fx.Float16)
    return half.to(fx.Float32) * scale256


def _decode_byte_slow(b, scale):
    # Matches rdna_flydsl.py:_decode_byte_slow bit-for-bit for 0 <= sb <= 246.
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    half = (bits.to(fx.Int16)).bitcast(fx.Float16)
    f = half.to(fx.Float32) * fx.Float32(256.0)
    val = ((b & 127) == 127).select(fx.Int32(0x7FC00000).bitcast(fx.Float32), f)
    return (val * scale).to(fx.BFloat16).to(fx.Float32)


# ---------------------------------------------------------------------------
# Single-kernel atomic-finish bit-exact sparse MXFP8 GEMV
# ---------------------------------------------------------------------------


def _select_ch(m: int) -> int:
    # CH=8 (v2i32, 256B coalesced loads) is fastest at M=1 (MTP steps);
    # CH=4 (i32, 128B coalesced loads, VGPR=63 <= 64) is fastest at M=2..4.
    return 8 if m == 1 else 4


@functools.cache
def _build_sparse_down_kernel(M: int, N: int, K: int, CH: int, FAST_ONLY: bool):
    """Build single-kernel atomic-finish bit-exact sparse MXFP8 GEMV for gfx1151."""
    assert 1 <= M <= _MAX_M
    assert (N, K) in _SUPPORTED_SHAPES
    assert CH in (4, 8)

    SPLIT_K = _SPLIT_K
    WAVES = _WAVES
    BATCH_K = _BATCH_K
    STEPS = K // 2048  # 2 for 4096, 6 for 12288
    N_PER_CLASS = N // STEPS  # 1536 for 4096, 512 for 12288
    BN_WG = 32 * CH  # 128 (CH=4) or 256 (CH=8)
    assert N_PER_CLASS % BN_WG == 0
    BLOCKS_PER_CLASS = N_PER_CLASS // BN_WG
    GRID_X = N // BN_WG  # 24 (CH=4) or 12 (CH=8)
    assert GRID_X <= _MAX_GRID_X

    PAIRS_PER_WG = 64 // SPLIT_K  # 8
    PAIRS_PER_WAVE = PAIRS_PER_WG // WAVES  # 2

    SLOT_FLOATS = WAVES * 32 * M * CH
    TOTAL_LDS_FLOATS = SLOT_FLOATS + 32

    @flyc.kernel
    def rdna_mxfp8_sparse_down_kernel(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        p_t: fx.Tensor,
        o_t: fx.Tensor,
        c_t: fx.Tensor,
    ):
        xp, wp, sp, pp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a_t, w_t, s_t, p_t, o_t)
        ]
        cp = fx.get_iter(c_t)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem = (
            shared.allocate(fx.Array[fx.Float32, TOTAL_LDS_FLOATS, 16])
            .peek()
            .view(fx.make_layout((TOTAL_LDS_FLOATS,), (1,)))
        )

        bx = fx.block_idx.x
        by = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32

        st0 = bx // BLOCKS_PER_CLASS
        p_lane_base = bx * BN_WG + lane * CH
        tk_wave_base = by * (PAIRS_PER_WG * 2) + wave * (PAIRS_PER_WAVE * 2)
        my_slot0 = (wave * 32 + lane) * (M * CH)

        acc_ev = fx.make_rmem_tensor(M * CH, fx.Float32)
        acc_od = fx.make_rmem_tensor(M * CH, fx.Float32)

        def load_col_w(k_col):
            if const_expr(CH == 4):
                return _raw_load_i32(wp, k_col * N + p_lane_base, 0, _W_AUX)
            return _raw_load_v2i32(wp, k_col * N + p_lane_base, 0, _W_AUX)

        def load_col_s(g_idx):
            if const_expr(CH == 4):
                return _raw_load_i32(sp, g_idx * N + p_lane_base, 0, _S_AUX)
            return _raw_load_v2i32(sp, g_idx * N + p_lane_base, 0, _S_AUX)

        for pi in range(PAIRS_PER_WAVE):
            tk_even = tk_wave_base + pi * 2
            g_local = tk_even >> 1
            acc_ev.fill(0)
            acc_od.fill(0)

            for st in range(STEPS):
                if const_expr(STEPS == 2):
                    si = (st0 + st) & 1
                else:
                    s_sum = st0 + st
                    si = (s_sum >= STEPS).select(s_sum - STEPS, s_sum)

                off32 = si * 2048 + tk_even * 16
                s_raw = load_col_s(si * 64 + g_local)

                # Load 32 BF16 activations (1 lane per K column) across all M rows.
                # Only skip when every row has BF16 bits 0x0000.
                # -0.0 (0x8000), subnormals, NaN, and +-Inf are NEVER skipped.
                x_bits_m = []
                any_nz = fx.Int32(0)
                for m in range_constexpr(M):
                    xu = _raw_load_u16_as_i32(xp, (m * K + off32 + lane) * 2, 0, 0)
                    x_bits_m.append(xu << 16)
                    any_nz = any_nz | xu
                nz32 = _ballot32(any_nz != fx.Int32(0))

                if nz32 != fx.Int32(0):

                    def unpack_sb(s_raw=s_raw):
                        if const_expr(CH == 4):
                            return [
                                (s_raw >> (8 * r)) & 255 for r in range_constexpr(4)
                            ]
                        s0, s1 = s_raw[0], s_raw[1]
                        return [(s0 >> (8 * r)) & 255 for r in range_constexpr(4)] + [
                            (s1 >> (8 * r)) & 255 for r in range_constexpr(4)
                        ]

                    def run_half(
                        mask16,
                        col_base,
                        lane_off,
                        acc_t,
                        sc_opt,
                        is_slow: bool,
                        x_bits_m=x_bits_m,
                    ):
                        if mask16 != fx.Int32(0):

                            def accum_one(bi, wi, sc_vals):
                                xv_m = [
                                    _readlane_i32(x_bits_m[m], bi + lane_off).bitcast(
                                        fx.Float32
                                    )
                                    for m in range_constexpr(M)
                                ]
                                for r in range_constexpr(CH):
                                    if const_expr(CH == 4):
                                        b_r = (wi >> (8 * r)) & 255
                                    else:
                                        b_r = (
                                            (wi[0] if r < 4 else wi[1]) >> (8 * (r & 3))
                                        ) & 255
                                    wv = (
                                        _decode_byte_slow(b_r, sc_vals[r])
                                        if const_expr(is_slow)
                                        else _decode_byte_fast(b_r, sc_vals[r])
                                    )
                                    for m in range_constexpr(M):
                                        acc_t[m * CH + r] = fx.Float32(
                                            fmath.fma(
                                                wv.ir_value(),
                                                xv_m[m].ir_value(),
                                                acc_t[m * CH + r].ir_value(),
                                            )
                                        )

                            def get_sc():
                                if sc_opt is not None:
                                    return sc_opt
                                sbl = unpack_sb()
                                return [
                                    ((sbl[r] + 8) << 23).bitcast(fx.Float32)
                                    for r in range_constexpr(CH)
                                ]

                            rem_r = fx.make_rmem_tensor(1, fx.Int32)
                            rem_r[0] = mask16
                            n_iters = _popcnt32(mask16) >> 3
                            for _it in range(n_iters):
                                mc = rem_r[0]
                                bs = []
                                for _j in range_constexpr(BATCH_K):
                                    bj = _ctz32(mc)
                                    bs.append(bj)
                                    mc = mc & (mc - fx.Int32(1))
                                rem_r[0] = mc
                                ws = [
                                    load_col_w(col_base + bs[j])
                                    for j in range_constexpr(BATCH_K)
                                ]
                                fx.rocdl.sched_barrier(0)
                                sc_use = get_sc()
                                for j in range_constexpr(BATCH_K):
                                    accum_one(bs[j], ws[j], sc_use)

                            mt8 = rem_r[0]
                            if mt8 != fx.Int32(0):
                                remaining = _popcnt32(mt8)
                                if remaining >= fx.Int32(4):
                                    mc4 = mt8
                                    qbs = []
                                    for _j in range_constexpr(4):
                                        bj = _ctz32(mc4)
                                        qbs.append(bj)
                                        mc4 = mc4 & (mc4 - fx.Int32(1))
                                    rem_r[0] = mc4
                                    qws = [
                                        load_col_w(col_base + qbs[j])
                                        for j in range_constexpr(4)
                                    ]
                                    fx.rocdl.sched_barrier(0)
                                    sc_use = get_sc()
                                    for j in range_constexpr(4):
                                        accum_one(qbs[j], qws[j], sc_use)

                            mt = rem_r[0]
                            if mt != fx.Int32(0):
                                u0 = _ctz32(mt)
                                um1 = mt & (mt - fx.Int32(1))
                                uh1 = um1 != fx.Int32(0)
                                u1 = _ctz32(um1)
                                um2 = um1 & (um1 - fx.Int32(1))
                                uh2 = uh1 & (um2 != fx.Int32(0))
                                u2 = _ctz32(um2)
                                uw0 = load_col_w(col_base + u0)
                                uw1_r = fx.make_rmem_tensor(
                                    2 if CH == 8 else 1, fx.Int32
                                )
                                uw2_r = fx.make_rmem_tensor(
                                    2 if CH == 8 else 1, fx.Int32
                                )
                                if uh1:
                                    ww1 = load_col_w(col_base + u1)
                                    if const_expr(CH == 4):
                                        uw1_r[0] = ww1
                                    else:
                                        uw1_r[0] = ww1[0]
                                        uw1_r[1] = ww1[1]
                                if uh2:
                                    ww2 = load_col_w(col_base + u2)
                                    if const_expr(CH == 4):
                                        uw2_r[0] = ww2
                                    else:
                                        uw2_r[0] = ww2[0]
                                        uw2_r[1] = ww2[1]
                                fx.rocdl.sched_barrier(0)
                                sc_use = get_sc()
                                accum_one(u0, uw0, sc_use)
                                if uh1:
                                    accum_one(
                                        u1,
                                        uw1_r[0]
                                        if const_expr(CH == 4)
                                        else [uw1_r[0], uw1_r[1]],
                                        sc_use,
                                    )
                                if uh2:
                                    accum_one(
                                        u2,
                                        uw2_r[0]
                                        if const_expr(CH == 4)
                                        else [uw2_r[0], uw2_r[1]],
                                        sc_use,
                                    )

                    mask_lo = nz32 & fx.Int32(0xFFFF)
                    mask_hi = (nz32 >> 16) & fx.Int32(0xFFFF)
                    if const_expr(FAST_ONLY):
                        # Defer scale unpack until the first weight batch so
                        # scale and weight loads overlap in flight.
                        run_half(mask_lo, off32, 0, acc_ev, None, False)
                        run_half(mask_hi, off32 + 16, 16, acc_od, None, False)
                    else:
                        sb_list = unpack_sb()
                        slow_lane = (sb_list[0] < 10) | (sb_list[0] > 246)
                        for r in range_constexpr(1, CH):
                            slow_lane = (
                                slow_lane | (sb_list[r] < 10) | (sb_list[r] > 246)
                            )
                        if _ballot32(slow_lane) != fx.Int32(0):
                            sc_slow = [
                                (sb_list[r] == 0)
                                .select(fx.Int32(0x400000), sb_list[r] << 23)
                                .bitcast(fx.Float32)
                                for r in range_constexpr(CH)
                            ]
                            run_half(mask_lo, off32, 0, acc_ev, sc_slow, True)
                            run_half(mask_hi, off32 + 16, 16, acc_od, sc_slow, True)
                        else:
                            sc_fast = [
                                ((sb_list[r] + 8) << 23).bitcast(fx.Float32)
                                for r in range_constexpr(CH)
                            ]
                            run_half(mask_lo, off32, 0, acc_ev, sc_fast, False)
                            run_half(mask_hi, off32 + 16, 16, acc_od, sc_fast, False)

            # Exact pairwise reduction order: pair0 + pair1 within each wave.
            if pi == fx.Int32(0):
                for idx in range_constexpr(M * CH):
                    smem[my_slot0 + idx] = acc_ev[idx] + acc_od[idx]
            else:
                for idx in range_constexpr(M * CH):
                    smem[my_slot0 + idx] = smem[my_slot0 + idx] + (
                        acc_ev[idx] + acc_od[idx]
                    )

        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # Reduce across the 4 waves in exact butterfly tree order (w0+w1)+(w2+w3),
        # write L2-coherent (glc=1) partial, and flush per-wave store queue to L2.
        if wave < M:
            m_i = wave
            dst_base = (by * M + m_i) * N + p_lane_base
            vals_r = []
            for r in range_constexpr(CH):
                el_off = m_i * CH + r
                q0 = smem[(0 * 32 + lane) * (M * CH) + el_off]
                q1 = smem[(1 * 32 + lane) * (M * CH) + el_off]
                q2 = smem[(2 * 32 + lane) * (M * CH) + el_off]
                q3 = smem[(3 * 32 + lane) * (M * CH) + el_off]
                vals_r.append((q0 + q1) + (q2 + q3))
            _raw_store_v4f32(
                pp, dst_base * 4, vals_r[0], vals_r[1], vals_r[2], vals_r[3], 1
            )
            if const_expr(CH == 8):
                _raw_store_v4f32(
                    pp,
                    (dst_base + 4) * 4,
                    vals_r[4],
                    vals_r[5],
                    vals_r[6],
                    vals_r[7],
                    1,
                )
            _global_fence_release()

        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        if tid == fx.Int32(0):
            old_c = _global_atomic_add_i32(cp, bx, fx.Int32(1))
            smem[SLOT_FLOATS] = (old_c == fx.Int32(SPLIT_K - 1)).select(
                fx.Float32(1.0), fx.Float32(0.0)
            )
            if old_c == fx.Int32(SPLIT_K - 1):
                _global_store_i32_release(cp, bx, fx.Int32(0))
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # Last-arriving WG reduces the 8 half-wk partials in exact incumbent order:
        #   (((p0+p1) + (p2+p3)) + (p4+p5)) + (p6+p7)
        if smem[SLOT_FLOATS] != fx.Float32(0.0):
            m_i = wave
            if m_i < M:
                _global_fence_acquire()
                r_idx_base = (bx % BLOCKS_PER_CLASS) * BN_WG + lane * CH
                for half_r in range_constexpr(CH // 4):
                    r_off = half_r * 4
                    a0 = _raw_load_v4f32(
                        pp, ((0 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    a1 = _raw_load_v4f32(
                        pp, ((1 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    t0 = [a0[r4] + a1[r4] for r4 in range_constexpr(4)]
                    a2 = _raw_load_v4f32(
                        pp, ((2 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    a3 = _raw_load_v4f32(
                        pp, ((3 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    t1 = [t0[r4] + (a2[r4] + a3[r4]) for r4 in range_constexpr(4)]
                    a4 = _raw_load_v4f32(
                        pp, ((4 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    a5 = _raw_load_v4f32(
                        pp, ((5 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    t2 = [t1[r4] + (a4[r4] + a5[r4]) for r4 in range_constexpr(4)]
                    a6 = _raw_load_v4f32(
                        pp, ((6 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    a7 = _raw_load_v4f32(
                        pp, ((7 * M + m_i) * N + p_lane_base + r_off) * 4, 1
                    )
                    for r4 in range_constexpr(4):
                        tot = t2[r4] + (a6[r4] + a7[r4])
                        orig_rn = (r_idx_base + r_off + r4) * STEPS + st0
                        _raw_store_bf16(
                            yp, (m_i * N + orig_rn) * 2, tot.to(fx.BFloat16), 0
                        )

    @flyc.jit
    def run(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        p_t: fx.Tensor,
        o_t: fx.Tensor,
        c_t: fx.Tensor,
        stream: fx.Stream,
    ):
        rdna_mxfp8_sparse_down_kernel(a_t, w_t, s_t, p_t, o_t, c_t).launch(
            grid=(GRID_X, SPLIT_K), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


def _get_scratch(device: torch.device, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    need_part = _SPLIT_K * _MAX_M * n
    entry = _SCRATCH.get(device)
    if entry is not None and entry[0].numel() >= need_part:
        return entry
    # Never stash a graph-pool allocation into global cache if called during capture.
    if torch.cuda.is_current_stream_capturing():
        part = torch.empty((need_part,), dtype=torch.float32, device=device)
        cnt = torch.zeros((_MAX_GRID_X,), dtype=torch.int32, device=device)
        return part, cnt
    max_n = max(shape[0] for shape in _SUPPORTED_SHAPES)
    part = torch.empty(
        (_SPLIT_K * _MAX_M * max(n, max_n),), dtype=torch.float32, device=device
    )
    cnt = torch.zeros((_MAX_GRID_X,), dtype=torch.int32, device=device)
    _SCRATCH[device] = (part, cnt)
    return part, cnt


def flydsl_mxfp8_sparse_down(
    x: torch.Tensor,
    col_weight: torch.Tensor,
    col_scale: torch.Tensor,
    *,
    fast_scale: bool = True,
) -> torch.Tensor:
    """Launch the bit-exact sparse MXFP8 down projection (`1 <= M <= 4`)."""
    k, n = col_weight.shape
    x2 = x.contiguous().view(-1, k)
    m = x2.shape[0]
    if not (0 < m <= _MAX_M and (n, k) in _SUPPORTED_SHAPES):
        raise ValueError(f"Unsupported sparse down inputs: M={m}, N={n}, K={k}")
    out = x2.new_empty((m, n))
    part, cnt = _get_scratch(x2.device, n)
    ch = _select_ch(m)
    _build_sparse_down_kernel(m, n, k, ch, bool(fast_scale))(
        x2.view(-1).view(torch.int32),
        col_weight.view(-1).view(torch.int32),
        col_scale.view(-1).view(torch.int32),
        part,
        out.view(-1).view(torch.int32),
        cnt,
        torch.cuda.current_stream(),
    )
    return out.view(*x.shape[:-1], n)


_PREWARMED: set[tuple[torch.device, int, int, bool]] = set()


@torch.no_grad()
def prewarm_sparse_down(
    device: torch.device,
    n: int,
    k: int,
    *,
    fast_scale: bool = True,
) -> None:
    """Compile all `M in {1..4}` specializations eagerly before HIP graph capture."""
    key = (device, n, k, bool(fast_scale))
    if key in _PREWARMED or (n, k) not in _SUPPORTED_SHAPES:
        return
    _PREWARMED.add(key)
    part, cnt = _get_scratch(device, n)
    cw = torch.zeros((k, n), dtype=torch.uint8, device=device)
    cs = torch.full((k // 32, n), 120, dtype=torch.uint8, device=device)
    for m in range(1, _MAX_M + 1):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        _build_sparse_down_kernel(m, n, k, _select_ch(m), bool(fast_scale))(
            x.view(-1).view(torch.int32),
            cw.view(-1).view(torch.int32),
            cs.view(-1).view(torch.int32),
            part,
            out.view(-1).view(torch.int32),
            cnt,
            torch.cuda.current_stream(),
        )
    torch.cuda.current_stream(device).synchronize()
