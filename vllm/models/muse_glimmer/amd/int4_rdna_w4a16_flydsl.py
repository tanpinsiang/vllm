# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL Wave32 1-pass lossless W4A16 drafter GEMM & fused SwiGLU
kernels for RDNA 3 (`gfx1100`), RDNA 3.5 (`gfx1151`), and RDNA 4 (`gfx1201`).

Both kernel families keep activations in exact BF16 (`W4A16`, 0% acceptance
loss), reuse the exact existing packed weight layouts of `int4_rdna3.pack`
(centered sign-magnitude `q - 7.5`) and `int4_rdna4.pack` (raw unsigned
`q in 0..15`), eliminate the separate `group_sums(x)` and split-K `_reduce`
launches, and preserve strict bit-exact row invariance across `M in [1, 32]`:

    dot[m, n, g] = wmma_bf16(x[m, g], q[n, g] - 7.5)
    part[m, n] = sum_{g in chunk} fma(ws[n, g], fma(off[n, g] + 7.5, sx[m, g], dot), p)
    y[m, n]      = bf16(sum_{kw = 0..KW-1} part_kw[m, n])

Where `sx[m, g] = sum_{k in g} float(x[m, k])` is accumulated in-register from
the exact BF16 activations already loaded for WMMA, `KW` depends only on
`(N, K)` (never on `M`), and `WAVES_M = 1` (`M <= 16`) / `WAVES_M = 2`
(`17 <= M <= 32`) keeps per-wave accumulators at 16 rows so VGPR pressure
stays `<= 128` (`0` spills) while sharing weight loads on the same CU.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from vllm import envs

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

_compiled: dict[tuple, Callable[..., None]] = {}
_builders: dict[tuple, tuple[Callable, int]] = {}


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


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, offset):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(offset, int):
        return llvm.getelementptr(ptr.type, ptr, [], [offset], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(offset))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _at(vector, index: int):
    return llvm.extractelement(vector, _raw(fx.Int32(index)))


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min_u32(a, b):
    return fx.Uint32(fx.arith.minui(_raw(a), _raw(b)))


def _uniform(value):
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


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


def _load_x_v4(x_ptr, byte_offset):
    """128-bit global load of 8 BF16 activations (alignment=2 safe for odd ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep(x_ptr, byte_offset), alignment=2)


def _buf_load_f16(rsrc, voffset, soffset, hint: int = 0):
    half = llvm.call_intrinsic(
        _ty("f16"),
        "llvm.amdgcn.raw.ptr.buffer.load.f16",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )
    return fx.Float32(llvm.fpext(_ty("f32"), half))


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


def _permlanex16_f32(val: fx.Float32) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(val))
    swapped = _permlanex16_i32(bits)
    return fx.Float32(llvm.bitcast(_ty("f32"), swapped))


def _readlane_f32(val: fx.Float32, lane_idx: int) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(val))
    got = fx.rocdl.readlane(_ty("i32"), bits, _raw(fx.Int32(lane_idx)))
    return fx.Float32(llvm.bitcast(_ty("f32"), got))


def _perm(high, low, select: int):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _zeros_v8_f32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "f32"), ir.FloatAttr.get(_ty("f32"), 0.0)
        )
    )


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _bf16_round_f32(val: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), llvm.fptrunc(_ty("bf16"), _raw(val))))


def _unpack_nibble_quad_bf16(nibbles: fx.Uint32, centered: bool):
    """Unpack 4 uint4 codes in low nibbles of 4 bytes -> two BF16-pair dwords
    holding exact `q - 7.5` in ascending K order."""
    if centered:
        index = nibbles & fx.Uint32(0x07070707)
        low = _perm(0xF0D0B090, 0x6020C000, index)
        high = _perm(0x40404040, 0x40403F3F, index)
        high = high ^ ((nibbles << fx.Uint32(4)) & fx.Uint32(0x80808080))
    else:
        # Raw unsigned q in 0..15 -> exact sign-magnitude (q - 7.5).
        # q in 0..7  -> neg=8, inv=7, index=(q^7)&7=7-q, sign=0x80 -> -(7.5-q)
        # q in 8..15 -> neg=0, inv=0, index=q&7=q-8,     sign=0x00 -> +(q-7.5)
        neg = (nibbles ^ fx.Uint32(0x08080808)) & fx.Uint32(0x08080808)
        inv = neg - (neg >> fx.Uint32(3))
        index = (nibbles ^ inv) & fx.Uint32(0x07070707)
        low = _perm(0xF0D0B090, 0x6020C000, index)
        high = _perm(0x40404040, 0x40403F3F, index) ^ (neg << fx.Uint32(4))
    p0 = _perm(high, low, 0x05010400)
    p1 = _perm(high, low, 0x07030602)
    return _raw(p0), _raw(p1)


def _unpack_1word_v8i16(word_i32, centered: bool):
    """1 packed dword (8 uint4 codes) -> vector<8xi16> exact BF16 `q - 7.5`."""
    w = fx.Uint32(word_i32)
    d0, d1 = _unpack_nibble_quad_bf16(w, centered)
    d2, d3 = _unpack_nibble_quad_bf16(w >> fx.Uint32(4), centered)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, d0, _raw(fx.Int32(0)))
    out = llvm.insertelement(out, d1, _raw(fx.Int32(1)))
    out = llvm.insertelement(out, d2, _raw(fx.Int32(2)))
    out = llvm.insertelement(out, d3, _raw(fx.Int32(3)))
    return llvm.bitcast(_vec(8, "i16"), out)


def _unpack_2words_v16i16(w0_i32, w1_i32, centered: bool):
    """2 packed dwords (16 uint4 codes) -> vector<16xi16> exact BF16 `q - 7.5`."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i, word_i32 in enumerate((w0_i32, w1_i32)):
        w = fx.Uint32(word_i32)
        d0, d1 = _unpack_nibble_quad_bf16(w, centered)
        d2, d3 = _unpack_nibble_quad_bf16(w >> fx.Uint32(4), centered)
        out = llvm.insertelement(out, d0, _raw(fx.Int32(4 * i + 0)))
        out = llvm.insertelement(out, d1, _raw(fx.Int32(4 * i + 1)))
        out = llvm.insertelement(out, d2, _raw(fx.Int32(4 * i + 2)))
        out = llvm.insertelement(out, d3, _raw(fx.Int32(4 * i + 3)))
    return llvm.bitcast(_vec(16, "i16"), out)


def _wmma_bf16(a_op, b_op, acc, is_gfx12: bool):
    if is_gfx12:
        return llvm.call_intrinsic(
            _vec(8, "f32"),
            "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16",
            [a_op, b_op, acc],
            [],
            [],
        )
    return fx.rocdl.wmma_f32_16x16x16_bf16_(_vec(8, "f32"), a_op, b_op, acc)


def _accum_sx_v4(a_vec, sx_half: fx.Float32) -> fx.Float32:
    """Exact FP32 sum of 8 BF16 elements packed in `v4i32`."""
    mask_hi = fx.Uint32(0xFFFF0000)
    sh16 = fx.Uint32(16)
    for i in fx.range_constexpr(4):
        u = fx.Uint32(_at(a_vec, i))
        lo = fx.Float32(llvm.bitcast(_ty("f32"), _raw(u << sh16)))
        hi = fx.Float32(llvm.bitcast(_ty("f32"), _raw(u & mask_hi)))
        sx_half = sx_half + lo
        sx_half = sx_half + hi
    return sx_half


def _pack_gfx11_a_v16i16(a_mine, is_half0):
    """Exchange 4 dwords between wave halves to form `v16i16` for GFX11 WMMA."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in fx.range_constexpr(4):
        mine = _at(a_mine, i)
        peer = _permlanex16_i32(mine)
        lo = llvm.select(is_half0, mine, peer)
        hi = llvm.select(is_half0, peer, mine)
        out = llvm.insertelement(out, lo, _raw(fx.Int32(i)))
        out = llvm.insertelement(out, hi, _raw(fx.Int32(4 + i)))
    return llvm.bitcast(_vec(16, "i16"), out)


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(lds_cap_kb, 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _effective_lds_cap_kb(override: int | None, is_gfx12: bool, is_strix: bool) -> int:
    if is_gfx12 or not is_strix:
        return 0
    if override is not None:
        return max(0, int(override))
    val = getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB", None)
    if val is None:
        val = int(os.getenv("VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB", "0") or "0")
    return max(0, int(val))


@dataclass(frozen=True)
class W4A16Schedule:
    waves_m: int
    waves_n: int
    kw: int
    w_hint: int


def _pick_kw(n: int, k: int, *, swiglu: bool = False) -> int:
    """Fixed K-split wave count depending ONLY on `(N, K)` — never on `M`.

    Keeping `KW` strictly independent of `M` guarantees identical FP32 group
    accumulation and reduction order across `M = 1, 2, 4, 8, 16, 32`.
    """
    groups = k // GROUP
    if swiglu:
        # Paired gate+up strips: half as many strips as N/32, so KW=2 doubles
        # active waves on K=6656 (G=26 -> 13 groups/wave) for both TP1 and TP2.
        for cand in (2, 1):
            if groups % cand == 0:
                return cand
        return 1
    if groups == 130:  # fc K=33280
        return 5
    if groups == 78:  # down TP1 K=19968
        return 6
    if groups == 39:  # down TP2 K=9984
        return 3
    if groups == 26:  # qkv, ctx_kv, gate_up K=6656
        return 1 if n >= 19968 else 2
    if groups in (16, 8):  # o TP1 K=4096, o TP2 K=2048
        return 4
    for cand in (6, 5, 4, 3, 2, 1):
        if groups % cand == 0 and (cand == 1 or n < 19968):
            return cand
    return 1


def pick_w4a16_config(m: int, n: int, k: int, *, is_gfx12: bool) -> W4A16Schedule:
    """Choose `(waves_m, waves_n, kw, w_hint)` for 1-pass W4A16 linear."""
    kw = _pick_kw(n, k, swiglu=False)
    strips = n // 32
    waves_m = 2 if m > 16 else 1
    if waves_m == 1:
        if kw == 1 and strips % 4 == 0:
            waves_n = 4
        elif kw <= 4 and strips % 2 == 0 and strips >= 128:
            waves_n = 2
        else:
            waves_n = 1
    else:
        if kw == 1 and strips % 2 == 0 or kw <= 2 and strips % 2 == 0 and strips >= 128:
            waves_n = 2
        else:
            waves_n = 1
    w_hint = 1 if is_gfx12 else 0
    return W4A16Schedule(waves_m=waves_m, waves_n=waves_n, kw=kw, w_hint=w_hint)


def pick_w4a16_swiglu_config(
    m: int, n: int, k: int, *, is_gfx12: bool
) -> W4A16Schedule:
    """Choose `(waves_m, waves_n, kw, w_hint)` for fused W4A16 gate+up SwiGLU."""
    kw = _pick_kw(n, k, swiglu=True)
    half_strips = (n // 2) // 32
    waves_m = 2 if m > 16 else 1
    if waves_m == 1:
        waves_n = 2 if (kw <= 2 and half_strips % 2 == 0 and half_strips >= 64) else 1
    else:
        waves_n = 2 if (kw == 1 and half_strips % 2 == 0) else 1
    w_hint = 1 if is_gfx12 else 0
    return W4A16Schedule(waves_m=waves_m, waves_n=waves_n, kw=kw, w_hint=w_hint)


def _get_w4a16_launcher(
    k: int,
    waves_m: int,
    waves_n: int,
    kw: int,
    w_hint: int,
    is_gfx12: bool,
    centered: bool,
) -> tuple[Callable, int]:
    key = ("w4a16_1pass", k, waves_m, waves_n, kw, w_hint, is_gfx12, centered)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    assert groups % kw == 0, f"K={k} (G={groups}) must divide by KW={kw}"
    g_per_wave = groups // kw
    n_blk = g_per_wave * 8
    threads = 32 * waves_m * waves_n * kw
    # Only k_wave in 1..KW-1 need LDS slots (k_wave=0 keeps its own total in
    # registers). Layout: [waves_m, waves_n, kw-1, 16, 32] f32 -> 0 bank conflicts.
    lds_floats = waves_m * waves_n * (kw - 1) * 16 * 32 if kw > 1 else 0
    static_lds_bytes = lds_floats * 4
    arch_tag = "g12" if is_gfx12 else "g11"
    kname = f"glimmer_rdna_w4a16_{arch_tag}_k{k}_wm{waves_m}wn{waves_n}kw{kw}_h{w_hint}"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m_i32: fx.Int32,
        n_i32: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        y_ptr = _base(y)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid % fx.Uint32(32)
        wave = _uniform(tid // fx.Uint32(32))
        pos = lane % fx.Uint32(16)
        half = lane // fx.Uint32(16)
        is_half0 = _raw(half == fx.Uint32(0))

        k_wave = _uniform(wave % fx.Uint32(kw))
        mn_wave = _uniform(wave // fx.Uint32(kw))
        wave_n = _uniform(mn_wave % fx.Uint32(waves_n))
        wave_m = _uniform(mn_wave // fx.Uint32(waves_n))

        m_u = fx.Uint32(_raw(m_i32))
        n_u = fx.Uint32(_raw(n_i32))
        n_strips = n_u // fx.Uint32(32)

        strip = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n) + wave_n
        strip_ok = strip < n_strips
        strip_clamped = _min_u32(strip, n_strips - fx.Uint32(1))
        row0 = (fx.Uint32(fx.block_idx.y) * fx.Uint32(waves_m) + wave_m) * fx.Uint32(16)

        # Row clamped to [0, m-1] so tail lanes safely hit L0 cache.
        x_row = _min_u32(row0 + pos, m_u - fx.Uint32(1))
        x_voff = x_row * fx.Uint32(k * 2) + half * fx.Uint32(16)

        g0 = k_wave * fx.Uint32(g_per_wave)
        blk0 = g0 * fx.Uint32(8)

        # Strip-level byte bases (wave-uniform SGPR offsets).
        w_strip_base = strip_clamped * fx.Uint32(k * 16)
        f_strip_base = strip_clamped * fx.Uint32(groups * _FACTOR_BYTES)
        w_voff = lane * fx.Uint32(16)
        f_voff = lane * fx.Uint32(2)

        # Software-pipelined rolling weight prefetch (depth=2 across K256 groups).
        w_cur = _buf_load_v4(
            qw_rsrc, w_voff, w_strip_base + blk0 * fx.Uint32(512), w_hint
        )
        blk1 = blk0 + fx.Uint32(1 if n_blk > 1 else 0)
        w_nxt = _buf_load_v4(
            qw_rsrc, w_voff, w_strip_base + blk1 * fx.Uint32(512), w_hint
        )
        ws_cur = _buf_load_f16(ws_rsrc, f_voff, f_strip_base + g0 * fx.Uint32(64))
        off_cur = _buf_load_f16(off_rsrc, f_voff, f_strip_base + g0 * fx.Uint32(64))

        c_75 = fx.Float32(7.5)
        max_blk = blk0 + fx.Uint32(n_blk - 1)
        max_g = g0 + fx.Uint32(g_per_wave - 1)

        # Keep accumulators in rmem across the runtime group loop so MLIR
        # lowers clean loop-carried VGPRs with zero coalescer surprises.
        tot_r = fx.make_rmem_tensor(16, fx.Float32)
        tot_r.fill(0)
        dot_r = fx.make_rmem_tensor(16, fx.Float32)
        sx_r = fx.make_rmem_tensor(1, fx.Float32)
        w_cur_r = fx.make_rmem_tensor(4, fx.Int32)
        w_nxt_r = fx.make_rmem_tensor(4, fx.Int32)
        for j in fx.range_constexpr(4):
            w_cur_r[j] = fx.Int32(_at(w_cur, j))
            w_nxt_r[j] = fx.Int32(_at(w_nxt, j))
        sf_r = fx.make_rmem_tensor(2, fx.Float32)
        sf_r[0] = ws_cur
        sf_r[1] = off_cur

        for g_step in range(fx.Int32(g_per_wave)):
            g_loc = fx.Uint32(_raw(g_step))
            g = g0 + g_loc
            g_next = _min_u32(g + fx.Uint32(1), max_g)
            # Prefetch next group's scales and offsets right away.
            ws_nxt = _buf_load_f16(
                ws_rsrc, f_voff, f_strip_base + g_next * fx.Uint32(64)
            )
            off_nxt = _buf_load_f16(
                off_rsrc, f_voff, f_strip_base + g_next * fx.Uint32(64)
            )

            ws_mine = sf_r[0]
            off_mine = sf_r[1]
            ws_peer = _permlanex16_f32(ws_mine)
            off_peer = _permlanex16_f32(off_mine)
            ws0 = fx.Float32(llvm.select(is_half0, _raw(ws_mine), _raw(ws_peer)))
            ws1 = fx.Float32(llvm.select(is_half0, _raw(ws_peer), _raw(ws_mine)))
            z0 = (
                fx.Float32(llvm.select(is_half0, _raw(off_mine), _raw(off_peer))) + c_75
            )
            z1 = (
                fx.Float32(llvm.select(is_half0, _raw(off_peer), _raw(off_mine))) + c_75
            )

            dot_r.fill(0)
            sx_r[0] = fx.Float32(0.0)

            for b_step in range(fx.Int32(8)):
                b_u = fx.Uint32(_raw(b_step))
                blk_pref = _min_u32(g * fx.Uint32(8) + b_u + fx.Uint32(2), max_blk)
                w_pref = _buf_load_v4(
                    qw_rsrc,
                    w_voff,
                    w_strip_base + blk_pref * fx.Uint32(512),
                    w_hint,
                )
                w0 = _raw(w_cur_r[0])
                w1 = _raw(w_cur_r[1])
                w2 = _raw(w_cur_r[2])
                w3 = _raw(w_cur_r[3])

                dot0 = llvm.mlir_undef(_vec(8, "f32"))
                dot1 = llvm.mlir_undef(_vec(8, "f32"))
                for e in fx.range_constexpr(8):
                    dot0 = llvm.insertelement(dot0, _raw(dot_r[e]), _raw(fx.Int32(e)))
                    dot1 = llvm.insertelement(
                        dot1, _raw(dot_r[8 + e]), _raw(fx.Int32(e))
                    )
                sx_half = sx_r[0]

                for s in fx.range_constexpr(2):
                    x_soff = (
                        g * fx.Uint32(GROUP) + b_u * fx.Uint32(32) + fx.Uint32(s * 16)
                    ) * fx.Uint32(2)
                    a_mine = _load_x_v4(x_ptr, x_voff + x_soff)
                    sx_half = _accum_sx_v4(a_mine, sx_half)

                    wl = w0 if s == 0 else w2
                    wh = w1 if s == 0 else w3
                    if fx.const_expr(is_gfx12):
                        # Tile 0: half0 uses wl (lane 0..15), half1 uses peer(wh)
                        # Tile 1: half0 uses peer(wl), half1 uses wh (lane 16..31)
                        p_wh = _permlanex16_i32(wh)
                        p_wl = _permlanex16_i32(wl)
                        t0_w = llvm.select(is_half0, wl, p_wh)
                        t1_w = llvm.select(is_half0, p_wl, wh)
                        a_op = llvm.bitcast(_vec(8, "i16"), a_mine)
                        b0 = _unpack_1word_v8i16(t0_w, centered)
                        b1 = _unpack_1word_v8i16(t1_w, centered)
                    else:
                        p_wl = _permlanex16_i32(wl)
                        p_wh = _permlanex16_i32(wh)
                        t0_wl = llvm.select(is_half0, wl, p_wl)
                        t0_wh = llvm.select(is_half0, wh, p_wh)
                        t1_wl = llvm.select(is_half0, p_wl, wl)
                        t1_wh = llvm.select(is_half0, p_wh, wh)
                        a_op = _pack_gfx11_a_v16i16(a_mine, is_half0)
                        b0 = _unpack_2words_v16i16(t0_wl, t0_wh, centered)
                        b1 = _unpack_2words_v16i16(t1_wl, t1_wh, centered)
                    dot0 = _wmma_bf16(a_op, b0, dot0, is_gfx12)
                    dot1 = _wmma_bf16(a_op, b1, dot1, is_gfx12)
                    fx.rocdl.sched_barrier(0)

                for e in fx.range_constexpr(8):
                    dot_r[e] = fx.Float32(_at(dot0, e))
                    dot_r[8 + e] = fx.Float32(_at(dot1, e))
                sx_r[0] = sx_half

                for j in fx.range_constexpr(4):
                    w_cur_r[j] = w_nxt_r[j]
                    w_nxt_r[j] = fx.Int32(_at(w_pref, j))

            # In-register activation group sum -> 16 uniform SGPRs via readlane.
            sx_row = sx_r[0] + _permlanex16_f32(sx_r[0])
            sx_s = [_readlane_f32(sx_row, r) for r in range(16)]
            for e in fx.range_constexpr(8):
                if fx.const_expr(is_gfx12):
                    sx_e = fx.Float32(
                        llvm.select(is_half0, _raw(sx_s[e]), _raw(sx_s[8 + e]))
                    )
                else:
                    sx_e = fx.Float32(
                        llvm.select(is_half0, _raw(sx_s[2 * e]), _raw(sx_s[2 * e + 1]))
                    )
                v0 = _fma(z0, sx_e, dot_r[e])
                v1 = _fma(z1, sx_e, dot_r[8 + e])
                tot_r[e] = _fma(ws0, v0, tot_r[e])
                tot_r[8 + e] = _fma(ws1, v1, tot_r[8 + e])

            sf_r[0] = ws_nxt
            sf_r[1] = off_nxt

        def publish_col(col_half: int, e: int, val: fx.Float32):
            if fx.const_expr(is_gfx12):
                out_row = row0 + half * fx.Uint32(8) + fx.Uint32(e)
            else:
                out_row = row0 + fx.Uint32(2 * e) + half
            out_col = strip_clamped * fx.Uint32(32) + fx.Uint32(col_half * 16) + pos
            if (out_row < m_u) & strip_ok:
                llvm.store(
                    llvm.fptrunc(_ty("bf16"), _raw(val)),
                    _gep(y_ptr, (out_row * n_u + out_col) * fx.Uint32(2)),
                    alignment=2,
                )

        if fx.const_expr(kw == 1):
            for e in fx.range_constexpr(8):
                publish_col(0, e, tot_r[e])
                publish_col(1, e, tot_r[8 + e])
        else:
            shared = fx.SharedAllocator()
            buf = shared.allocate(fx.Array[fx.Float32, lds_floats, 16]).peek()
            lds_ptr = buf.ptr
            # Bank-conflict-free layout: [mn_wave, k_wave-1, slot(0..15), lane(0..31)]
            mn_stride = (kw - 1) * 16 * 32
            kw_stride = 16 * 32
            mn_off = fx.Int32(_raw(mn_wave)) * fx.Int32(mn_stride)
            ln_i = fx.Int32(_raw(lane))
            if k_wave > fx.Uint32(0):
                base_idx = (
                    mn_off
                    + (fx.Int32(_raw(k_wave)) - fx.Int32(1)) * fx.Int32(kw_stride)
                    + ln_i
                )
                for slot in fx.range_constexpr(16):
                    fx.ptr_store(
                        tot_r[slot], lds_ptr + (base_idx + fx.Int32(slot * 32))
                    )
            _lds_barrier()
            if k_wave == fx.Uint32(0):
                for slot in fx.range_constexpr(16):
                    acc = tot_r[slot]
                    slot_base = mn_off + fx.Int32(slot * 32) + ln_i
                    for p in fx.range_constexpr(kw - 1):
                        other = fx.ptr_load(
                            lds_ptr + (slot_base + fx.Int32(p * kw_stride)),
                            result_type=fx.Float32,
                        )
                        acc = acc + other
                    publish_col(slot // 8, slot % 8, acc)

    @flyc.jit
    def _launch(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m_i32: fx.Int32,
        n_i32: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(x, qw, ws, off, y, m_i32, n_i32).launch(
            grid=(grid_n, grid_m, 1),
            block=(threads, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, static_lds_bytes)
    return _launch, static_lds_bytes


def _get_w4a16_swiglu_launcher(
    k: int,
    waves_m: int,
    waves_n: int,
    kw: int,
    w_hint: int,
    is_gfx12: bool,
    centered: bool,
) -> tuple[Callable, int]:
    """Fused W4A16 `gate+up` matmul + exact BF16 SwiGLU (`silu(bf16(g)) * bf16(u)`).

    Each wave pairs gate strip `s` with up strip `s + half_strips`, reusing all
    activation loads and in-register `sx` sums across both projections and
    writing half-width BF16 `h [M, N/2]` directly for `down_proj`.
    """
    key = ("w4a16_swiglu", k, waves_m, waves_n, kw, w_hint, is_gfx12, centered)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    assert groups % kw == 0, f"K={k} (G={groups}) must divide by KW={kw}"
    g_per_wave = groups // kw
    n_blk = g_per_wave * 8
    threads = 32 * waves_m * waves_n * kw
    # Only k_wave in 1..KW-1 store gate(16) + up(16) = 32 slots per lane.
    lds_floats = waves_m * waves_n * (kw - 1) * 32 * 32 if kw > 1 else 0
    static_lds_bytes = lds_floats * 4
    arch_tag = "g12" if is_gfx12 else "g11"
    kname = (
        f"glimmer_rdna_w4a16_swiglu_{arch_tag}_k{k}"
        f"_wm{waves_m}wn{waves_n}kw{kw}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m_i32: fx.Int32,
        n_half_i32: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        out_ptr = _base(out)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid % fx.Uint32(32)
        wave = _uniform(tid // fx.Uint32(32))
        pos = lane % fx.Uint32(16)
        half = lane // fx.Uint32(16)
        is_half0 = _raw(half == fx.Uint32(0))

        k_wave = _uniform(wave % fx.Uint32(kw))
        mn_wave = _uniform(wave // fx.Uint32(kw))
        wave_n = _uniform(mn_wave % fx.Uint32(waves_n))
        wave_m = _uniform(mn_wave // fx.Uint32(waves_n))

        m_u = fx.Uint32(_raw(m_i32))
        nh_u = fx.Uint32(_raw(n_half_i32))
        half_strips = nh_u // fx.Uint32(32)

        strip = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n) + wave_n
        strip_ok = strip < half_strips
        strip_clamped = _min_u32(strip, half_strips - fx.Uint32(1))
        up_strip = strip_clamped + half_strips
        row0 = (fx.Uint32(fx.block_idx.y) * fx.Uint32(waves_m) + wave_m) * fx.Uint32(16)

        x_row = _min_u32(row0 + pos, m_u - fx.Uint32(1))
        x_voff = x_row * fx.Uint32(k * 2) + half * fx.Uint32(16)

        g0 = k_wave * fx.Uint32(g_per_wave)
        blk0 = g0 * fx.Uint32(8)

        wg_strip_base = strip_clamped * fx.Uint32(k * 16)
        wu_strip_base = up_strip * fx.Uint32(k * 16)
        fg_strip_base = strip_clamped * fx.Uint32(groups * _FACTOR_BYTES)
        fu_strip_base = up_strip * fx.Uint32(groups * _FACTOR_BYTES)
        w_voff = lane * fx.Uint32(16)
        f_voff = lane * fx.Uint32(2)

        c_75 = fx.Float32(7.5)
        max_blk = blk0 + fx.Uint32(n_blk - 1)
        max_g = g0 + fx.Uint32(g_per_wave - 1)

        # Accumulators: 16 gate + 16 up = 32 VGPRs.
        tot_g = fx.make_rmem_tensor(16, fx.Float32)
        tot_u = fx.make_rmem_tensor(16, fx.Float32)
        dot_g = fx.make_rmem_tensor(16, fx.Float32)
        dot_u = fx.make_rmem_tensor(16, fx.Float32)
        sx_r = fx.make_rmem_tensor(1, fx.Float32)
        tot_g.fill(0)
        tot_u.fill(0)

        # 1-deep rolling block prefetch for gate & up (8 VGPRs active) keeps
        # peak VGPRs well below 128 on all 3 RDNA architectures.
        wg_cur = _buf_load_v4(
            qw_rsrc, w_voff, wg_strip_base + blk0 * fx.Uint32(512), w_hint
        )
        wu_cur = _buf_load_v4(
            qw_rsrc, w_voff, wu_strip_base + blk0 * fx.Uint32(512), w_hint
        )
        wg_r = fx.make_rmem_tensor(4, fx.Int32)
        wu_r = fx.make_rmem_tensor(4, fx.Int32)
        for j in fx.range_constexpr(4):
            wg_r[j] = fx.Int32(_at(wg_cur, j))
            wu_r[j] = fx.Int32(_at(wu_cur, j))

        sf_r = fx.make_rmem_tensor(4, fx.Float32)
        sf_r[0] = _buf_load_f16(ws_rsrc, f_voff, fg_strip_base + g0 * fx.Uint32(64))
        sf_r[1] = _buf_load_f16(off_rsrc, f_voff, fg_strip_base + g0 * fx.Uint32(64))
        sf_r[2] = _buf_load_f16(ws_rsrc, f_voff, fu_strip_base + g0 * fx.Uint32(64))
        sf_r[3] = _buf_load_f16(off_rsrc, f_voff, fu_strip_base + g0 * fx.Uint32(64))

        for g_step in range(fx.Int32(g_per_wave)):
            g_loc = fx.Uint32(_raw(g_step))
            g = g0 + g_loc
            g_next = _min_u32(g + fx.Uint32(1), max_g)

            wsg_nxt = _buf_load_f16(
                ws_rsrc, f_voff, fg_strip_base + g_next * fx.Uint32(64)
            )
            offg_nxt = _buf_load_f16(
                off_rsrc, f_voff, fg_strip_base + g_next * fx.Uint32(64)
            )
            wsu_nxt = _buf_load_f16(
                ws_rsrc, f_voff, fu_strip_base + g_next * fx.Uint32(64)
            )
            offu_nxt = _buf_load_f16(
                off_rsrc, f_voff, fu_strip_base + g_next * fx.Uint32(64)
            )

            dot_g.fill(0)
            dot_u.fill(0)
            sx_r[0] = fx.Float32(0.0)

            for b_step in range(fx.Int32(8)):
                b_u = fx.Uint32(_raw(b_step))
                blk_next = _min_u32(g * fx.Uint32(8) + b_u + fx.Uint32(1), max_blk)
                wg_pref = _buf_load_v4(
                    qw_rsrc,
                    w_voff,
                    wg_strip_base + blk_next * fx.Uint32(512),
                    w_hint,
                )
                wu_pref = _buf_load_v4(
                    qw_rsrc,
                    w_voff,
                    wu_strip_base + blk_next * fx.Uint32(512),
                    w_hint,
                )

                gw0, gw1, gw2, gw3 = (
                    _raw(wg_r[0]),
                    _raw(wg_r[1]),
                    _raw(wg_r[2]),
                    _raw(wg_r[3]),
                )
                uw0, uw1, uw2, uw3 = (
                    _raw(wu_r[0]),
                    _raw(wu_r[1]),
                    _raw(wu_r[2]),
                    _raw(wu_r[3]),
                )

                dot_g0 = llvm.mlir_undef(_vec(8, "f32"))
                dot_g1 = llvm.mlir_undef(_vec(8, "f32"))
                dot_u0 = llvm.mlir_undef(_vec(8, "f32"))
                dot_u1 = llvm.mlir_undef(_vec(8, "f32"))
                for e in fx.range_constexpr(8):
                    dot_g0 = llvm.insertelement(
                        dot_g0, _raw(dot_g[e]), _raw(fx.Int32(e))
                    )
                    dot_g1 = llvm.insertelement(
                        dot_g1, _raw(dot_g[8 + e]), _raw(fx.Int32(e))
                    )
                    dot_u0 = llvm.insertelement(
                        dot_u0, _raw(dot_u[e]), _raw(fx.Int32(e))
                    )
                    dot_u1 = llvm.insertelement(
                        dot_u1, _raw(dot_u[8 + e]), _raw(fx.Int32(e))
                    )
                sx_half = sx_r[0]

                for s in fx.range_constexpr(2):
                    x_soff = (
                        g * fx.Uint32(GROUP) + b_u * fx.Uint32(32) + fx.Uint32(s * 16)
                    ) * fx.Uint32(2)
                    a_mine = _load_x_v4(x_ptr, x_voff + x_soff)
                    sx_half = _accum_sx_v4(a_mine, sx_half)

                    gwl = gw0 if s == 0 else gw2
                    gwh = gw1 if s == 0 else gw3
                    uwl = uw0 if s == 0 else uw2
                    uwh = uw1 if s == 0 else uw3

                    if fx.const_expr(is_gfx12):
                        a_op = llvm.bitcast(_vec(8, "i16"), a_mine)
                        # Gate
                        p_gwh = _permlanex16_i32(gwh)
                        p_gwl = _permlanex16_i32(gwl)
                        bg0 = _unpack_1word_v8i16(
                            llvm.select(is_half0, gwl, p_gwh), centered
                        )
                        bg1 = _unpack_1word_v8i16(
                            llvm.select(is_half0, p_gwl, gwh), centered
                        )
                        dot_g0 = _wmma_bf16(a_op, bg0, dot_g0, True)
                        dot_g1 = _wmma_bf16(a_op, bg1, dot_g1, True)
                        # Up (reuses a_op in registers!)
                        p_uwh = _permlanex16_i32(uwh)
                        p_uwl = _permlanex16_i32(uwl)
                        bu0 = _unpack_1word_v8i16(
                            llvm.select(is_half0, uwl, p_uwh), centered
                        )
                        bu1 = _unpack_1word_v8i16(
                            llvm.select(is_half0, p_uwl, uwh), centered
                        )
                        dot_u0 = _wmma_bf16(a_op, bu0, dot_u0, True)
                        dot_u1 = _wmma_bf16(a_op, bu1, dot_u1, True)
                    else:
                        a_op = _pack_gfx11_a_v16i16(a_mine, is_half0)
                        # Gate tile 0 & tile 1 sequentially so only one v16i16 B
                        # operand (8 VGPRs) is live at a time (keeps VGPR <= 128).
                        p_gwl = _permlanex16_i32(gwl)
                        p_gwh = _permlanex16_i32(gwh)
                        bg0 = _unpack_2words_v16i16(
                            llvm.select(is_half0, gwl, p_gwl),
                            llvm.select(is_half0, gwh, p_gwh),
                            centered,
                        )
                        dot_g0 = _wmma_bf16(a_op, bg0, dot_g0, False)
                        fx.rocdl.sched_barrier(0)
                        bg1 = _unpack_2words_v16i16(
                            llvm.select(is_half0, p_gwl, gwl),
                            llvm.select(is_half0, p_gwh, gwh),
                            centered,
                        )
                        dot_g1 = _wmma_bf16(a_op, bg1, dot_g1, False)
                        fx.rocdl.sched_barrier(0)
                        # Up tile 0 & tile 1 (reuses a_op in registers!)
                        p_uwl = _permlanex16_i32(uwl)
                        p_uwh = _permlanex16_i32(uwh)
                        bu0 = _unpack_2words_v16i16(
                            llvm.select(is_half0, uwl, p_uwl),
                            llvm.select(is_half0, uwh, p_uwh),
                            centered,
                        )
                        dot_u0 = _wmma_bf16(a_op, bu0, dot_u0, False)
                        fx.rocdl.sched_barrier(0)
                        bu1 = _unpack_2words_v16i16(
                            llvm.select(is_half0, p_uwl, uwl),
                            llvm.select(is_half0, p_uwh, uwh),
                            centered,
                        )
                        dot_u1 = _wmma_bf16(a_op, bu1, dot_u1, False)
                    fx.rocdl.sched_barrier(0)

                for e in fx.range_constexpr(8):
                    dot_g[e] = fx.Float32(_at(dot_g0, e))
                    dot_g[8 + e] = fx.Float32(_at(dot_g1, e))
                    dot_u[e] = fx.Float32(_at(dot_u0, e))
                    dot_u[8 + e] = fx.Float32(_at(dot_u1, e))
                sx_r[0] = sx_half

                for j in fx.range_constexpr(4):
                    wg_r[j] = fx.Int32(_at(wg_pref, j))
                    wu_r[j] = fx.Int32(_at(wu_pref, j))

            # Scale & offset for gate and up (1 permlanex16 each).
            wsg_m, offg_m = sf_r[0], sf_r[1]
            wsg_p, offg_p = _permlanex16_f32(wsg_m), _permlanex16_f32(offg_m)
            wsg0 = fx.Float32(llvm.select(is_half0, _raw(wsg_m), _raw(wsg_p)))
            wsg1 = fx.Float32(llvm.select(is_half0, _raw(wsg_p), _raw(wsg_m)))
            zg0 = fx.Float32(llvm.select(is_half0, _raw(offg_m), _raw(offg_p))) + c_75
            zg1 = fx.Float32(llvm.select(is_half0, _raw(offg_p), _raw(offg_m))) + c_75

            wsu_m, offu_m = sf_r[2], sf_r[3]
            wsu_p, offu_p = _permlanex16_f32(wsu_m), _permlanex16_f32(offu_m)
            wsu0 = fx.Float32(llvm.select(is_half0, _raw(wsu_m), _raw(wsu_p)))
            wsu1 = fx.Float32(llvm.select(is_half0, _raw(wsu_p), _raw(wsu_m)))
            zu0 = fx.Float32(llvm.select(is_half0, _raw(offu_m), _raw(offu_p))) + c_75
            zu1 = fx.Float32(llvm.select(is_half0, _raw(offu_p), _raw(offu_m))) + c_75

            sx_row = sx_r[0] + _permlanex16_f32(sx_r[0])
            sx_s = [_readlane_f32(sx_row, r) for r in range(16)]
            for e in fx.range_constexpr(8):
                if fx.const_expr(is_gfx12):
                    sx_e = fx.Float32(
                        llvm.select(is_half0, _raw(sx_s[e]), _raw(sx_s[8 + e]))
                    )
                else:
                    sx_e = fx.Float32(
                        llvm.select(is_half0, _raw(sx_s[2 * e]), _raw(sx_s[2 * e + 1]))
                    )
                tot_g[e] = _fma(wsg0, _fma(zg0, sx_e, dot_g[e]), tot_g[e])
                tot_g[8 + e] = _fma(wsg1, _fma(zg1, sx_e, dot_g[8 + e]), tot_g[8 + e])
                tot_u[e] = _fma(wsu0, _fma(zu0, sx_e, dot_u[e]), tot_u[e])
                tot_u[8 + e] = _fma(wsu1, _fma(zu1, sx_e, dot_u[8 + e]), tot_u[8 + e])

            sf_r[0] = wsg_nxt
            sf_r[1] = offg_nxt
            sf_r[2] = wsu_nxt
            sf_r[3] = offu_nxt

        def publish_swiglu(col_half: int, e: int, g_val: fx.Float32, u_val: fx.Float32):
            if fx.const_expr(is_gfx12):
                out_row = row0 + half * fx.Uint32(8) + fx.Uint32(e)
            else:
                out_row = row0 + fx.Uint32(2 * e) + half
            out_col = strip_clamped * fx.Uint32(32) + fx.Uint32(col_half * 16) + pos
            if (out_row < m_u) & strip_ok:
                # Full-precision FP32 silu(gate) * up -> BF16 (strictly higher
                # precision than unfused BF16 gate_up -> SiluAndMul).
                exp_neg = fx.Float32(llvm.intr_exp(_raw(-g_val)))
                act = g_val / (fx.Float32(1.0) + exp_neg)
                h_val = act * u_val
                llvm.store(
                    llvm.fptrunc(_ty("bf16"), _raw(h_val)),
                    _gep(out_ptr, (out_row * nh_u + out_col) * fx.Uint32(2)),
                    alignment=2,
                )

        if fx.const_expr(kw == 1):
            for e in fx.range_constexpr(8):
                publish_swiglu(0, e, tot_g[e], tot_u[e])
                publish_swiglu(1, e, tot_g[8 + e], tot_u[8 + e])
        else:
            shared = fx.SharedAllocator()
            buf = shared.allocate(fx.Array[fx.Float32, lds_floats, 16]).peek()
            lds_ptr = buf.ptr
            mn_stride = (kw - 1) * 32 * 32
            kw_stride = 32 * 32
            mn_off = fx.Int32(_raw(mn_wave)) * fx.Int32(mn_stride)
            ln_i = fx.Int32(_raw(lane))
            if k_wave > fx.Uint32(0):
                base_idx = (
                    mn_off
                    + (fx.Int32(_raw(k_wave)) - fx.Int32(1)) * fx.Int32(kw_stride)
                    + ln_i
                )
                for slot in fx.range_constexpr(16):
                    fx.ptr_store(
                        tot_g[slot], lds_ptr + (base_idx + fx.Int32(slot * 32))
                    )
                    fx.ptr_store(
                        tot_u[slot], lds_ptr + (base_idx + fx.Int32((16 + slot) * 32))
                    )
            _lds_barrier()
            if k_wave == fx.Uint32(0):
                for slot in fx.range_constexpr(16):
                    ag = tot_g[slot]
                    au = tot_u[slot]
                    g_base = mn_off + fx.Int32(slot * 32) + ln_i
                    u_base = mn_off + fx.Int32((16 + slot) * 32) + ln_i
                    for p in fx.range_constexpr(kw - 1):
                        ag = ag + fx.ptr_load(
                            lds_ptr + (g_base + fx.Int32(p * kw_stride)),
                            result_type=fx.Float32,
                        )
                        au = au + fx.ptr_load(
                            lds_ptr + (u_base + fx.Int32(p * kw_stride)),
                            result_type=fx.Float32,
                        )
                    publish_swiglu(slot // 8, slot % 8, ag, au)

    @flyc.jit
    def _launch(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m_i32: fx.Int32,
        n_half_i32: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(x, qw, ws, off, out, m_i32, n_half_i32).launch(
            grid=(grid_n, grid_m, 1),
            block=(threads, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, static_lds_bytes)
    return _launch, static_lds_bytes


def _run_dynamic(key: tuple, launch: Callable, tensors: tuple, runtime_args: tuple):
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for idx in range(len(tensors)):
            wrapped[idx].mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for idx in range(len(tensors)):
        wrapped[idx].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


def _prepare_bf16_x(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    if x.stride(1) == 1 and (m == 1 or x.stride(0) == k):
        return x.as_strided((m, k), (k, 1))
    return x.contiguous()


def _stream(tensor: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(tensor.device))


def w4a16_onepass(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_gfx12: bool,
    centered: bool,
    is_strix: bool = False,
    lds_cap_kb: int | None = None,
    config: W4A16Schedule | None = None,
) -> torch.Tensor:
    """Execute 1-pass Wave32 FlyDSL W4A16 drafter GEMM (`1 <= M <= 32`)."""
    m, k = x.shape
    n = ws.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    x = _prepare_bf16_x(x)
    cfg = config or pick_w4a16_config(m, n, k, is_gfx12=is_gfx12)
    launch, static_lds = _get_w4a16_launcher(
        k, cfg.waves_m, cfg.waves_n, cfg.kw, cfg.w_hint, is_gfx12, centered
    )
    cap_kb = _effective_lds_cap_kb(lds_cap_kb, is_gfx12, is_strix)
    extra_smem = _strix_extra_smem(static_lds, cap_kb)
    grid_n = (n // 32 + cfg.waves_n - 1) // cfg.waves_n
    grid_m = (m + 16 * cfg.waves_m - 1) // (16 * cfg.waves_m)
    tensors = (
        x.reshape(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        y.view(-1),
    )
    ckey = (
        "w4a16_1pass",
        x.device,
        k,
        cfg.waves_m,
        cfg.waves_n,
        cfg.kw,
        cfg.w_hint,
        is_gfx12,
        centered,
    )
    _run_dynamic(ckey, launch, tensors, (m, n, grid_n, grid_m, extra_smem, _stream(x)))
    return y


def w4a16_swiglu(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_gfx12: bool,
    centered: bool,
    is_strix: bool = False,
    lds_cap_kb: int | None = None,
    config: W4A16Schedule | None = None,
) -> torch.Tensor:
    """Execute fused W4A16 `gate+up` + BF16 SwiGLU (`1 <= M <= 32`) -> `[M, N/2]`."""
    m, k = x.shape
    n = ws.shape[0]
    n_half = n // 2
    out = x.new_empty((m, n_half), dtype=torch.bfloat16)
    if m == 0:
        return out
    x = _prepare_bf16_x(x)
    cfg = config or pick_w4a16_swiglu_config(m, n, k, is_gfx12=is_gfx12)
    launch, static_lds = _get_w4a16_swiglu_launcher(
        k, cfg.waves_m, cfg.waves_n, cfg.kw, cfg.w_hint, is_gfx12, centered
    )
    cap_kb = _effective_lds_cap_kb(lds_cap_kb, is_gfx12, is_strix)
    extra_smem = _strix_extra_smem(static_lds, cap_kb)
    grid_n = (n_half // 32 + cfg.waves_n - 1) // cfg.waves_n
    grid_m = (m + 16 * cfg.waves_m - 1) // (16 * cfg.waves_m)
    tensors = (
        x.reshape(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        out.view(-1),
    )
    ckey = (
        "w4a16_swiglu",
        x.device,
        k,
        cfg.waves_m,
        cfg.waves_n,
        cfg.kw,
        cfg.w_hint,
        is_gfx12,
        centered,
    )
    _run_dynamic(
        ckey, launch, tensors, (m, n_half, grid_n, grid_m, extra_smem, _stream(x))
    )
    return out


def warm_up_w4a16(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_gfx12: bool,
    centered: bool,
    is_strix: bool = False,
) -> None:
    """Pre-compile both `M <= 16` and `17 <= M <= 32` 1-pass W4A16 variants."""
    k = qw.shape[1] * 2
    for m in (16, 32):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=qw.device)
        w4a16_onepass(
            x,
            qw,
            ws,
            off,
            is_gfx12=is_gfx12,
            centered=centered,
            is_strix=is_strix,
        )


def warm_up_w4a16_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_gfx12: bool,
    centered: bool,
    is_strix: bool = False,
) -> None:
    """Pre-compile both `M <= 16` and `17 <= M <= 32` fused W4A16 SwiGLU variants."""
    k = qw.shape[1] * 2
    for m in (16, 32):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=qw.device)
        w4a16_swiglu(
            x,
            qw,
            ws,
            off,
            is_gfx12=is_gfx12,
            centered=centered,
            is_strix=is_strix,
        )


def compiled_count() -> int:
    return len(_compiled)


def reset_cache() -> None:
    _compiled.clear()
    _builders.clear()
