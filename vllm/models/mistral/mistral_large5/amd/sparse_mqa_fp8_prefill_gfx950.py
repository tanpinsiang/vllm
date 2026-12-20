# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact gfx950 (MI355X) FlyDSL FP8-KV 16-head sparse-MQA prefill kernel.

Exact drop-in replacement for `triton_sparse_mqa_fp8_fwd` when `SPLITS == 1`
(prefill / large-batch regime on MI355X for single-GPU TP1 `H=16` and TP2 `H=8`)
over the 528-byte `fp8_ds_mla` KV rows written by `write_fp8_rows`
(`[K (256 B E4M3FN) | V (256 B E4M3FN) | 4 x FP32 power-of-two scales]`).

Architecture (default `mode="auto"`: 2-Warp Cooperative Coalesced + Hardware FP8):
  - 2 warps (128 threads) per WG sharing ONE 18,944 B LDS buffer (16 KB unified
    K/V + 2 KB dots exchange + 512 B scales), `waves_per_eu=4` (16 waves/CU).
  - 100% coalesced 16-lane-per-row 256 B global loads (4 rows per
    `global_load_dwordx4`) for K and V, plus 1 coalesced scale load per warp.
  - Raw FP8 K stays compact in warp-local 4 KB XOR-swizzled LDS (0 bank
    conflicts for `ds_write_b128` and `ds_read_b64`); K dequant via CDNA4
    `v_cvt_scalef32_pk_bf16_fp8` (with `scale == 0.0` zero-mask) overlaps
    inside the 8 `Q @ K^T` MFMAs with zero cross-warp barrier before Q@K^T.
  - First 8 V rows prefetch during Q@K^T; V dequants on the fly into 16 KB
    zero-conflict XOR-swizzled BF16 LDS for `ds_read_b64_tr_b16` P@V MFMAs
    (Warp 0: `d=0..127`, Warp 1: `d=128..255`).
  - Only 2 barriers per 32-key tile (vs Triton's 8 barriers/tile -> 512/token)
    and 8-XCD L2 banding + reverse-causal scheduling (longest tokens first).
  - Also includes `mode="nobar"` (1-warp 0-barrier, 0-spill, 8.5 KB LDS) and
    `exact_f32_scales=True` (general non-power-of-two FP32 scale dequant).

Bit-exactness contract vs `vllm/models/mistral/mistral_large5/amd/sparse_mqa_triton.py`:
  1. Hardware `v_cvt_scalef32_pk_bf16_fp8` + `scale == 0.0` guard is bit-exact
     with `q.to(float8e4nv).to(fp32) * scale -> bf16` across all 254 finite
     E4M3FN codes and all non-negative power-of-two + zero scales from
     `write_fp8_rows` (and `exact_f32_scales=True` covers arbitrary FP32).
  2. Same `v_mfma_f32_16x16x32_bf16` instruction accumulating D=0..255
     sequentially in 8 chunks of 32 for Q@K^T.
  3. Same `BLOCK_N=32` tile boundaries, index masking (`0 <= row < num_rows`
     and `offs < hi`), and causal length cap `hi = min(topk, counts[token])`.
  4. Same online softmax math: `maxnum`, `v_exp_f32`, exact in-lane +
     `permlane32_swap` -> `permlane16_swap` FP32 sum tree, `fmaf` update.
  5. Same `P @ V` key layout via `v_cvt_pk_bf16_f32` and `ds_read_b64_tr_b16`,
     plus exact IEEE-754 `fdiv`, `v_log_f32` LSE, and 64-bit KV addressing.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

HEAD_SIZE = 256
FP8_ROW_BYTES = 528  # 256 B K + 256 B V + 16 B (4 x FP32 scales)
_LOG2E = 1.4426950408889634
_LOGE2 = 0.6931471805599453
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_POS_INF_BITS = 0x7F800000

# 2-warp LDS layout: 16 KB K/V + 2 KB dots + 512 B scales = 18,944 B
_LDS2W_DOTS_OFF = 16384
_LDS2W_SCALES_OFF = 18432
_LDS2W_TOTAL = 18432 + 512

# 1-warp LDS layout: 8 KB K / V_half + 512 B scales = 8,704 B
_LDS1W_SCALES_OFF = 8192
_LDS1W_TOTAL = 8192 + 512


# ---------------------------------------------------------------------------
# CDNA4 (gfx950) bit-exact device primitives
# ---------------------------------------------------------------------------


def _bits_f32(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _as_f32(x):
    return fx.Int32(x).bitcast(fx.Float32)


def _maxnum_f32(a, b):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.maxnum.f32",
            [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
            [],
            [],
        )
    )


def _exp2_hw(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.amdgcn.exp2.f32",
            [fx.as_ir_value(fx.Float32(x))],
            [],
            [],
        )
    )


def _log2_hw(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.log2.f32",
            [fx.as_ir_value(fx.Float32(x))],
            [],
            [],
        )
    )


def _fma_f32(a, b, c):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.fma.f32",
            [
                fx.as_ir_value(fx.Float32(a)),
                fx.as_ir_value(fx.Float32(b)),
                fx.as_ir_value(fx.Float32(c)),
            ],
            [],
            [],
        )
    )


def _ieee_div_f32(a, b):
    return fx.Float32(
        arith.divf(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b)))
    )


def _pk_bf16_hw(a, b):
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
            "v_cvt_pk_bf16_f32 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _cvt_fp8_pair_pow2(u32_fp8, scale_f32, word_sel: bool):
    """CDNA4 v_cvt_scalef32_pk_bf16_fp8 (exact for all positive power-of-two scales)."""
    v2bf = rocdl.cvt_scalef32_pk_bf16_fp8(
        T.vec(2, T.bf16),
        fx.as_ir_value(fx.Int32(u32_fp8)),
        fx.as_ir_value(fx.Float32(scale_f32)),
        word_sel,
    )
    return fx.Int32(llvm.bitcast(T.i32, v2bf))


def _cvt_fp8_pair_exact(u32_fp8, scale_f32, word_sel: bool):
    """Exact Triton 3-op dequant for arbitrary non-power-of-two FP32 scales."""
    one_f = fx.as_ir_value(fx.Float32(1.0))
    v2f = Vec(
        rocdl.cvt_scalef32_pk_f32_fp8(
            T.vec(2, T.f32),
            fx.as_ir_value(fx.Int32(u32_fp8)),
            one_f,
            word_sel,
        )
    )
    return _pk_bf16_hw(fx.Float32(v2f[0]) * scale_f32, fx.Float32(v2f[1]) * scale_f32)


def _cvt_8fp8_to_bf16x8(v2i32_fp8, scale_f32, EXACT_F32: bool):
    """Convert 8 E4M3FN bytes (v2i32) * scale_f32 -> bf16x8."""
    if const_expr(EXACT_F32):
        lo = fx.Int32(v2i32_fp8[0])
        hi = fx.Int32(v2i32_fp8[1])
        v4 = Vec.from_elements(
            [
                _cvt_fp8_pair_exact(lo, scale_f32, False),
                _cvt_fp8_pair_exact(lo, scale_f32, True),
                _cvt_fp8_pair_exact(hi, scale_f32, False),
                _cvt_fp8_pair_exact(hi, scale_f32, True),
            ],
            fx.Int32,
        )
        return _v4i32_to_bf16x8(v4)
    # Guard scale == 0.0 (hardware treats 0.0 exponent bits as 2^-127).
    nz = scale_f32 != fx.Float32(0.0)
    lo = nz.select(fx.Int32(v2i32_fp8[0]), fx.Int32(0))
    hi = nz.select(fx.Int32(v2i32_fp8[1]), fx.Int32(0))
    v4 = Vec.from_elements(
        [
            _cvt_fp8_pair_pow2(lo, scale_f32, False),
            _cvt_fp8_pair_pow2(lo, scale_f32, True),
            _cvt_fp8_pair_pow2(hi, scale_f32, False),
            _cvt_fp8_pair_pow2(hi, scale_f32, True),
        ],
        fx.Int32,
    )
    return _v4i32_to_bf16x8(v4)


def _cvt_16fp8_to_2xv4i32(v4i32_fp8, scale_f32, EXACT_F32: bool):
    """Convert 16 E4M3FN bytes (v4i32) * scale_f32 -> (bf_lo v4i32, bf_hi v4i32)."""
    if const_expr(EXACT_F32):
        w = [fx.Int32(v4i32_fp8[i]) for i in range_constexpr(4)]
        bf_lo = Vec.from_elements(
            [
                _cvt_fp8_pair_exact(w[0], scale_f32, False),
                _cvt_fp8_pair_exact(w[0], scale_f32, True),
                _cvt_fp8_pair_exact(w[1], scale_f32, False),
                _cvt_fp8_pair_exact(w[1], scale_f32, True),
            ],
            fx.Int32,
        )
        bf_hi = Vec.from_elements(
            [
                _cvt_fp8_pair_exact(w[2], scale_f32, False),
                _cvt_fp8_pair_exact(w[2], scale_f32, True),
                _cvt_fp8_pair_exact(w[3], scale_f32, False),
                _cvt_fp8_pair_exact(w[3], scale_f32, True),
            ],
            fx.Int32,
        )
        return bf_lo, bf_hi
    nz = scale_f32 != fx.Float32(0.0)
    w = [nz.select(fx.Int32(v4i32_fp8[i]), fx.Int32(0)) for i in range_constexpr(4)]
    bf_lo = Vec.from_elements(
        [
            _cvt_fp8_pair_pow2(w[0], scale_f32, False),
            _cvt_fp8_pair_pow2(w[0], scale_f32, True),
            _cvt_fp8_pair_pow2(w[1], scale_f32, False),
            _cvt_fp8_pair_pow2(w[1], scale_f32, True),
        ],
        fx.Int32,
    )
    bf_hi = Vec.from_elements(
        [
            _cvt_fp8_pair_pow2(w[2], scale_f32, False),
            _cvt_fp8_pair_pow2(w[2], scale_f32, True),
            _cvt_fp8_pair_pow2(w[3], scale_f32, False),
            _cvt_fp8_pair_pow2(w[3], scale_f32, True),
        ],
        fx.Int32,
    )
    return bf_lo, bf_hi


def _permlane32_swap(val_i32):
    res_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    v = fx.as_ir_value(fx.Int32(val_i32))
    f_attr = fx.as_ir_value(fx.Boolean(False))
    st = llvm.call_intrinsic(
        res_ty, "llvm.amdgcn.permlane32.swap", [v, v, f_attr, f_attr], [], []
    )
    a = fx.Int32(llvm.extractvalue(T.i32, st, [0]))
    b = fx.Int32(llvm.extractvalue(T.i32, st, [1]))
    return a, b


def _permlane16_swap(val_i32):
    res_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    v = fx.as_ir_value(fx.Int32(val_i32))
    f_attr = fx.as_ir_value(fx.Boolean(False))
    st = llvm.call_intrinsic(
        res_ty, "llvm.amdgcn.permlane16.swap", [v, v, f_attr, f_attr], [], []
    )
    a = fx.Int32(llvm.extractvalue(T.i32, st, [0]))
    b = fx.Int32(llvm.extractvalue(T.i32, st, [1]))
    return a, b


def _bpermute_i32(lane_idx, val_i32):
    addr = fx.Int32(lane_idx) << fx.Int32(2)
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.ds.bpermute",
            [fx.as_ir_value(addr), fx.as_ir_value(fx.Int32(val_i32))],
            [],
            [],
        )
    )


def _ballot64(cond):
    return fx.Int64(rocdl.ballot(T.i64, fx.as_ir_value(fx.Boolean(cond))))


def _mfma_16x16x32_bf16(a_bf16x8, b_bf16x8, c_f32x4):
    res = fx.rocdl.mfma_f32_16x16x32_bf16(
        T.f32x4,
        [a_bf16x8, b_bf16x8, c_f32x4, 0, 0, 0],
    )
    return Vec(res)


def _ds_read_tr16_v4bf16(addr_i32):
    p3 = llvm.inttoptr(
        ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int32(addr_i32))
    )
    res_bf = rocdl.ds_read_tr16_b64(T.vec(4, T.bf16), p3).result
    return Vec(llvm.bitcast(T.vec(2, T.i32), res_bf), shape=2, dtype=fx.Int32)


def _lds_wait_0():
    llvm.inline_asm(
        None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True
    )


def _lds_ptr(base_i32, elem_ty, align=16):
    return fx.inttoptr(
        fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align), fx.Int32(base_i32)
    )


def _gptr(base_i64, elem_ty, align=16):
    return fx.inttoptr(
        fx.PointerType.get(elem_ty, fx.AddressSpace.Global, align), fx.Int64(base_i64)
    )


def _gload_v4i32(addr_i64):
    return Vec(fx.ptr_load(_gptr(addr_i64, T.i32, 16), result_type=T.vec(4, T.i32)))


def _gload_v4f32(addr_i64):
    return Vec(fx.ptr_load(_gptr(addr_i64, T.f32, 16), result_type=T.vec(4, T.f32)))


def _gload_i32(addr_i64):
    return fx.Int32(fx.ptr_load(_gptr(addr_i64, T.i32, 4)))


def _gstore_v2i32(val, addr_i64):
    fx.ptr_store(val, _gptr(addr_i64, T.i32, 8))


def _gstore_f32(val, addr_i64):
    fx.ptr_store(fx.Float32(val), _gptr(addr_i64, T.f32, 4))


def _lds_store_v4i32(val, addr_i32):
    fx.ptr_store(val, _lds_ptr(addr_i32, T.i32, 16))


def _lds_load_v2i32(addr_i32):
    return Vec(fx.ptr_load(_lds_ptr(addr_i32, T.i32, 8), result_type=T.vec(2, T.i32)))


def _lds_store_v4f32(val, addr_i32):
    fx.ptr_store(val, _lds_ptr(addr_i32, T.f32, 16))


def _lds_load_v4f32(addr_i32):
    return Vec(fx.ptr_load(_lds_ptr(addr_i32, T.f32, 16), result_type=T.vec(4, T.f32)))


def _lds_load_f32(addr_i32):
    return fx.Float32(fx.ptr_load(_lds_ptr(addr_i32, T.f32, 4)))


def _v4i32_to_bf16x8(v):
    return Vec(
        llvm.bitcast(T.vec(8, T.bf16), fx.as_ir_value(v)),
        shape=8,
        dtype=fx.BFloat16,
    )


def _select_v4i32(cond, v, zero_v4i32):
    return Vec.from_elements(
        [
            cond.select(fx.Int32(v[i]), fx.Int32(zero_v4i32[i]))
            for i in range_constexpr(4)
        ],
        fx.Int32,
    )


def _select_v4f32(cond, v, zero_v4f32):
    return Vec.from_elements(
        [
            cond.select(fx.Float32(v[i]), fx.Float32(zero_v4f32[i]))
            for i in range_constexpr(4)
        ],
        fx.Float32,
    )


def _swap_halves_v4i32(v):
    return Vec.from_elements(
        [fx.Int32(v[2]), fx.Int32(v[3]), fx.Int32(v[0]), fx.Int32(v[1])],
        fx.Int32,
    )


def _triton_max_32(l0, l1):
    m01 = _maxnum_f32(l0[0], l0[1])
    m012 = _maxnum_f32(m01, l0[2])
    m34 = _maxnum_f32(l0[3], l1[0])
    m345 = _maxnum_f32(m34, l1[1])
    m67 = _maxnum_f32(l1[2], l1[3])
    lm = _maxnum_f32(_maxnum_f32(m012, m345), m67)
    a32, b32 = _permlane32_swap(_bits_f32(lm))
    m32 = _maxnum_f32(_as_f32(a32), _as_f32(b32))
    a16, b16 = _permlane16_swap(_bits_f32(m32))
    return _maxnum_f32(_as_f32(a16), _as_f32(b16))


def _triton_sum_32(p0, p1):
    s01_e = p0[0] + p0[2]
    s01_o = p0[1] + p0[3]
    s23_e = p1[0] + p1[2]
    s23_o = p1[1] + p1[3]
    lsum = (s01_e + s23_e) + (s01_o + s23_o)
    a32, b32 = _permlane32_swap(_bits_f32(lsum))
    s32 = _as_f32(a32) + _as_f32(b32)
    a16, b16 = _permlane16_swap(_bits_f32(s32))
    return _as_f32(a16) + _as_f32(b16)


def _pack_p_bf16x8(p0, p1):
    pk = Vec.from_elements(
        [
            _pk_bf16_hw(p0[0], p0[1]),
            _pk_bf16_hw(p0[2], p0[3]),
            _pk_bf16_hw(p1[0], p1[1]),
            _pk_bf16_hw(p1[2], p1[3]),
        ],
        fx.Int32,
    )
    return _v4i32_to_bf16x8(pk)


# --- Zero-bank-conflict XOR swizzles ---
def _off_kfp8_w(k_base, r_local, c16):
    return (
        k_base
        + (r_local << fx.Int32(8))
        + ((c16 ^ (r_local & fx.Int32(7))) << fx.Int32(4))
    )


def _off_kfp8_r(k_base, r_local, grp):
    c16_sw = (grp >> fx.Int32(1)) ^ (r_local & fx.Int32(7))
    sub8_sw = (grp & fx.Int32(1)) ^ ((r_local >> fx.Int32(3)) & fx.Int32(1))
    return (
        k_base
        + (r_local << fx.Int32(8))
        + (c16_sw << fx.Int32(4))
        + (sub8_sw << fx.Int32(3))
    )


def _sw_c8_v2(r, c8):
    """Avoid bank conflicts for paired ds_write_b128 and ds_read_b64_tr_b16."""
    return (
        c8
        ^ ((r & fx.Int32(3)) << fx.Int32(1))
        ^ ((r >> fx.Int32(2)) & fx.Int32(1))
        ^ ((c8 >> fx.Int32(3)) & fx.Int32(1))
    )


def _off_v_full_w(lds_base, r, c8):
    return lds_base + (r << fx.Int32(9)) + (_sw_c8_v2(r, c8) << fx.Int32(4))


def _off_v_full_tr16(lds_base, r, d_tile, c4):
    c8 = (d_tile << fx.Int32(1)) + (c4 >> fx.Int32(1))
    return (
        lds_base
        + (r << fx.Int32(9))
        + (_sw_c8_v2(r, c8) << fx.Int32(4))
        + ((c4 & fx.Int32(1)) << fx.Int32(3))
    )


def _off_v_half_w(lds_base, r, c8):
    return lds_base + (r << fx.Int32(8)) + (_sw_c8_v2(r, c8) << fx.Int32(4))


def _off_v_half_tr16(lds_base, r, d_tile, c4):
    c8 = (d_tile << fx.Int32(1)) + (c4 >> fx.Int32(1))
    return (
        lds_base
        + (r << fx.Int32(8))
        + (_sw_c8_v2(r, c8) << fx.Int32(4))
        + ((c4 & fx.Int32(1)) << fx.Int32(3))
    )


def _remap_work_id(wg_id, num_items, XCD_REMAP: bool):
    """Reverse-causal scheduling with optional bijective 8-XCD L2 banding."""
    if const_expr(not XCD_REMAP):
        return num_items - fx.Int32(1) - wg_id
    xcd = wg_id & fx.Int32(7)
    local = wg_id >> fx.Int32(3)
    chunk = fx.Int32(32)
    c_local = local // chunk
    in_c = local - c_local * chunk
    rev_idx = (c_local * fx.Int32(8) + xcd) * chunk + in_c
    return num_items - fx.Int32(1) - rev_idx


# ---------------------------------------------------------------------------
# Kernel 1 (Default): 2-Warp Cooperative Coalesced (16 waves/CU, 18.5 KB LDS)
# ---------------------------------------------------------------------------


@functools.cache
def _compile_fp8_2w(
    *,
    HAS_COUNTS: bool = True,
    XCD_REMAP: bool = True,
    EXACT_F32: bool = False,
):
    wpe = 3 if EXACT_F32 else 4
    v_batch = 4 if EXACT_F32 else 2
    name = f"flydsl_smqa_fp8_2w_c{int(HAS_COUNTS)}_x{int(XCD_REMAP)}_e{int(EXACT_F32)}"

    @fx.struct
    class Smem2W:
        raw: fx.Array[fx.Uint8, _LDS2W_TOTAL, 16]

    @flyc.kernel(name=name, known_block_size=[128, 1, 1])
    def kernel(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        idx_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        out_ptr: fx.Int64,
        max_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        q_tok_stride: fx.Int64,
        q_head_stride: fx.Int64,
        kv_row_stride: fx.Int64,
        idx_tok_stride: fx.Int64,
        out_tok_stride: fx.Int64,
        out_head_stride: fx.Int64,
        num_rows: fx.Int64,
        num_tokens: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
    ):
        lds_raw = fx.SharedAllocator().allocate(Smem2W).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        tid = fx.thread_idx.x
        wave_id = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        col = lane & fx.Int32(15)
        grp = lane >> fx.Int32(4)

        token = _remap_work_id(fx.block_idx.x, num_tokens, XCD_REMAP)

        if (token >= fx.Int32(0)) & (token < num_tokens):
            col_valid = col < num_heads
            safe_head = col_valid.select(col, fx.Int32(0))

            neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
            pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
            zero_f = fx.Float32(0.0)
            one_f = fx.Float32(1.0)
            zero_v4i = Vec.filled(4, fx.Int32(0), fx.Int32)
            zero_v4f = Vec.filled(4, zero_f, fx.Float32)

            hi = topk
            if const_expr(HAS_COUNTS):
                cnt = _gload_i32(cnt_ptr + token.to(fx.Int64) * fx.Int64(4))
                hi = (cnt < topk).select(cnt, topk)
                hi = (hi > fx.Int32(0)).select(hi, fx.Int32(0))

            q_row_addr = (
                q_ptr
                + (
                    token.to(fx.Int64) * q_tok_stride
                    + safe_head.to(fx.Int64) * q_head_stride
                )
                * fx.Int64(2)
                + (grp * fx.Int32(16)).to(fx.Int64)
            )
            q_reg = [
                _v4i32_to_bf16x8(
                    _select_v4i32(
                        col_valid,
                        _gload_v4i32(q_row_addr + fx.Int64(c * 64)),
                        zero_v4i,
                    )
                )
                for c in range_constexpr(8)
            ]

            accs = [fx.make_rmem_tensor(4, fx.Float32) for _ in range(8)]
            for dt in range_constexpr(8):
                accs[dt].fill(0)
            max_r = fx.make_rmem_tensor(1, fx.Float32)
            max_r[0] = neg_inf
            tot_r = fx.make_rmem_tensor(1, fx.Float32)
            tot_r[0] = zero_f

            idx_base = idx_ptr + token.to(fx.Int64) * idx_tok_stride * fx.Int64(4)
            my_kv_base = lds_base + (wave_id << fx.Int32(13))
            my_sc_base = (
                lds_base + fx.Int32(_LDS2W_SCALES_OFF) + (wave_id << fx.Int32(8))
            )
            dots_base = lds_base + fx.Int32(_LDS2W_DOTS_OFF)

            k_rd_my = _off_kfp8_r(my_kv_base, col, grp)
            tr_r0 = (grp << fx.Int32(2)) + (col >> fx.Int32(2))
            v_rd_my = _off_v_full_tr16(
                lds_base, tr_r0, wave_id << fx.Int32(3), col & fx.Int32(3)
            )

            c16 = col
            c16_bytes64 = (c16 << fx.Int32(4)).to(fx.Int64)
            v_c16_bytes64 = fx.Int64(HEAD_SIZE) + c16_bytes64
            w_row_off = wave_id << fx.Int32(4)
            v_sc_off_in_row = fx.Int32(8) + ((c16 >> fx.Int32(3)) << fx.Int32(2))
            c8_0 = c16 << fx.Int32(1)
            c8_1 = c8_0 | fx.Int32(1)

            num_steps = (hi + fx.Int32(31)) >> fx.Int32(5)
            idx_k = lane & fx.Int32(31)

            nxt_idx_r = fx.make_rmem_tensor(1, fx.Int32)
            if num_steps > fx.Int32(0):
                in0 = idx_k < hi
                nxt_idx_r[0] = in0.select(
                    _gload_i32(idx_base + idx_k.to(fx.Int64) * fx.Int64(4)),
                    fx.Int32(-1),
                )

            def dequant_store_v(vs, vbs, j_start: int, n_j: int):
                for dj in range_constexpr(n_j):
                    r_loc = fx.Int32(4 * (j_start + dj)) + grp
                    r_full = w_row_off + r_loc
                    sv = _lds_load_f32(
                        my_sc_base + (r_loc << fx.Int32(4)) + v_sc_off_in_row
                    )
                    raw_v = _select_v4i32(vbs[dj], vs[dj], zero_v4i)
                    bf_lo, bf_hi = _cvt_16fp8_to_2xv4i32(raw_v, sv, EXACT_F32)
                    _lds_store_v4i32(bf_lo, _off_v_full_w(lds_base, r_full, c8_0))
                    _lds_store_v4i32(bf_hi, _off_v_full_w(lds_base, r_full, c8_1))

            for step_iv in range(num_steps):
                step = fx.Int32(step_iv)
                raw_l = nxt_idx_r[0]
                if (step + fx.Int32(1)) < num_steps:
                    nxt_offs = ((step + fx.Int32(1)) << fx.Int32(5)) + idx_k
                    in_n = nxt_offs < hi
                    nxt_idx_r[0] = in_n.select(
                        _gload_i32(idx_base + nxt_offs.to(fx.Int64) * fx.Int64(4)),
                        fx.Int32(-1),
                    )

                raw_val = (raw_l >= fx.Int32(0)) & (raw_l.to(fx.Int64) < num_rows)
                vm32 = fx.Int32(arith.trunci(T.i32, fx.as_ir_value(_ballot64(raw_val))))

                # 1. Load 16 rows of K (4 coalesced 256B loads) + 16 rows of scales
                ks, kbs = [], []
                for j in range_constexpr(4):
                    r_loc = fx.Int32(4 * j) + grp
                    rid = _bpermute_i32(w_row_off + r_loc, raw_l)
                    r64 = rid.to(fx.Int64)
                    vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
                    ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_stride
                    ks.append(_gload_v4i32(ptr + c16_bytes64))
                    kbs.append(vb)
                rid_s = _bpermute_i32(w_row_off + col, raw_l)
                r64_s = rid_s.to(fx.Int64)
                vb_s = (rid_s >= fx.Int32(0)) & (r64_s < num_rows)
                ptr_s = kv_ptr + vb_s.select(r64_s, fx.Int64(0)) * kv_row_stride
                sc_v = _gload_v4f32(ptr_s + fx.Int64(2 * HEAD_SIZE))
                fx.rocdl.sched_barrier(0)

                for j in range_constexpr(4):
                    r_loc = fx.Int32(4 * j) + grp
                    val = _select_v4i32(kbs[j], ks[j], zero_v4i)
                    if const_expr(j >= 2):
                        val = _swap_halves_v4i32(val)
                    _lds_store_v4i32(val, _off_kfp8_w(my_kv_base, r_loc, c16))
                sc_clean = _select_v4f32(vb_s, sc_v, zero_v4f)
                if grp == fx.Int32(0):
                    _lds_store_v4f32(sc_clean, my_sc_base + (col << fx.Int32(4)))
                fx.rocdl.sched_barrier(0)
                _lds_wait_0()

                sk0 = fx.Float32(sc_clean[0])
                sk1 = fx.Float32(sc_clean[1])

                # 2. Prefetch V rows behind Q@K^T MFMAs
                vs0, vbs0 = [], []
                for dj in range_constexpr(v_batch):
                    r_loc = fx.Int32(4 * dj) + grp
                    rid = _bpermute_i32(w_row_off + r_loc, raw_l)
                    r64 = rid.to(fx.Int64)
                    vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
                    ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_stride
                    vs0.append(_gload_v4i32(ptr + v_c16_bytes64))
                    vbs0.append(vb)
                fx.rocdl.sched_barrier(0)

                # 3. Warp 0 computes Q@K[0..15]^T; Warp 1 computes Q@K[16..31]^T
                my_dots = zero_v4f
                kf = _lds_load_v2i32(k_rd_my)
                for c in range_constexpr(8):
                    cur_k = kf
                    if const_expr(c + 1 < 8):
                        kf = _lds_load_v2i32(k_rd_my ^ fx.Int32((c + 1) << 5))
                    sk = sk0 if const_expr(c < 4) else sk1
                    my_dots = _mfma_16x16x32_bf16(
                        _cvt_8fp8_to_bf16x8(cur_k, sk, EXACT_F32), q_reg[c], my_dots
                    )
                    fx.rocdl.sched_barrier(0)

                _lds_store_v4f32(
                    my_dots,
                    dots_base + ((wave_id << fx.Int32(6)) + lane) * fx.Int32(16),
                )

                # 4. Dequant V -> 16 KB XOR-swizzled BF16 LDS
                dequant_store_v(vs0, vbs0, 0, v_batch)
                if const_expr(v_batch == 2):
                    vs1, vbs1 = [], []
                    for dj in range_constexpr(2):
                        r_loc = fx.Int32(4 * (2 + dj)) + grp
                        rid = _bpermute_i32(w_row_off + r_loc, raw_l)
                        r64 = rid.to(fx.Int64)
                        vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
                        ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_stride
                        vs1.append(_gload_v4i32(ptr + v_c16_bytes64))
                        vbs1.append(vb)
                    fx.rocdl.sched_barrier(0)
                    dequant_store_v(vs1, vbs1, 2, 2)

                # BARRIER 1: dots0/dots1 + all 32 rows of BF16 V ready in LDS
                fx.barrier()

                dots0 = _lds_load_v4f32(dots_base + lane * fx.Int32(16))
                dots1 = _lds_load_v4f32(
                    dots_base + (fx.Int32(64) + lane) * fx.Int32(16)
                )

                # 5. Exact Triton online softmax
                l0, l1, m0, m1 = [], [], [], []
                for i in range_constexpr(4):
                    sh0 = grp * fx.Int32(4) + fx.Int32(i)
                    sh1 = sh0 + fx.Int32(16)
                    iv0 = (((vm32 >> sh0) & fx.Int32(1)) != fx.Int32(0)) & col_valid
                    iv1 = (((vm32 >> sh1) & fx.Int32(1)) != fx.Int32(0)) & col_valid
                    m0.append(iv0)
                    m1.append(iv1)
                    l0.append(iv0.select(fx.Float32(dots0[i]) * scale_log2, neg_inf))
                    l1.append(iv1.select(fx.Float32(dots1[i]) * scale_log2, neg_inf))

                tile_max = _triton_max_32(l0, l1)
                cur_max = max_r[0]
                next_max = _maxnum_f32(cur_max, tile_max)
                safe_max = (next_max == neg_inf).select(zero_f, next_max)
                rescale = _exp2_hw(cur_max - safe_max)

                p0 = [
                    m0[i].select(_exp2_hw(l0[i] - safe_max), zero_f)
                    for i in range_constexpr(4)
                ]
                p1 = [
                    m1[i].select(_exp2_hw(l1[i] - safe_max), zero_f)
                    for i in range_constexpr(4)
                ]

                tile_sum = _triton_sum_32(p0, p1)
                tot_r[0] = _fma_f32(tot_r[0], rescale, tile_sum)
                max_r[0] = next_max
                p_bf16 = _pack_p_bf16x8(p0, p1)

                # 6. P @ V (Warp 0: d=0..127, Warp 1: d=128..255)
                tr0 = _ds_read_tr16_v4bf16(v_rd_my)
                tr1 = _ds_read_tr16_v4bf16(v_rd_my + fx.Int32(8192))
                for dt in range_constexpr(8):
                    cur_t0, cur_t1 = tr0, tr1
                    if const_expr(dt + 1 < 8):
                        nxt_dt = dt + 1
                        rd_nxt = v_rd_my ^ fx.Int32(
                            (nxt_dt << 5) ^ ((nxt_dt >> 2) << 4)
                        )
                        tr0 = _ds_read_tr16_v4bf16(rd_nxt)
                        tr1 = _ds_read_tr16_v4bf16(rd_nxt + fx.Int32(8192))
                    v_tr = _v4i32_to_bf16x8(
                        Vec.from_elements(
                            [cur_t0[0], cur_t0[1], cur_t1[0], cur_t1[1]], fx.Int32
                        )
                    )
                    old_acc = accs[dt].load()
                    scaled_acc = Vec.from_elements(
                        [fx.Float32(old_acc[i]) * rescale for i in range_constexpr(4)],
                        fx.Float32,
                    )
                    accs[dt].store(_mfma_16x16x32_bf16(v_tr, p_bf16, scaled_acc))
                    fx.rocdl.sched_barrier(0)

                # BARRIER 2: V reads complete before next tile writes K LDS
                fx.barrier()

            if col_valid:
                tot = tot_r[0]
                ml = max_r[0]
                nonempty = tot > zero_f
                denom = nonempty.select(tot, one_f)
                out_row_base = (
                    out_ptr
                    + (
                        token.to(fx.Int64) * out_tok_stride
                        + col.to(fx.Int64) * out_head_stride
                    )
                    * fx.Int64(2)
                    + ((wave_id << fx.Int32(8)) + (grp * fx.Int32(8))).to(fx.Int64)
                )
                for dt in range_constexpr(8):
                    av = accs[dt].load()
                    out2 = Vec.from_elements(
                        [
                            _pk_bf16_hw(
                                _ieee_div_f32(av[0], denom),
                                _ieee_div_f32(av[1], denom),
                            ),
                            _pk_bf16_hw(
                                _ieee_div_f32(av[2], denom),
                                _ieee_div_f32(av[3], denom),
                            ),
                        ],
                        fx.Int32,
                    )
                    _gstore_v2i32(out2, out_row_base + fx.Int64(dt * 32))
                if (wave_id == fx.Int32(0)) & (grp == fx.Int32(0)):
                    s_idx = token.to(fx.Int64) * num_heads.to(fx.Int64) + col.to(
                        fx.Int64
                    )
                    ln2 = fx.Float32(_LOGE2)
                    _gstore_f32(
                        nonempty.select((ml + _log2_hw(denom)) * ln2, pos_inf),
                        lse_ptr + s_idx * fx.Int64(4),
                    )
                    _gstore_f32(ml * ln2, max_ptr + s_idx * fx.Int64(4))

    @flyc.jit
    def launch(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        idx_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        out_ptr: fx.Int64,
        max_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        q_tok_stride: fx.Int64,
        q_head_stride: fx.Int64,
        kv_row_stride: fx.Int64,
        idx_tok_stride: fx.Int64,
        out_tok_stride: fx.Int64,
        out_head_stride: fx.Int64,
        num_rows: fx.Int64,
        num_tokens: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        gx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q_ptr,
            kv_ptr,
            idx_ptr,
            cnt_ptr,
            out_ptr,
            max_ptr,
            lse_ptr,
            q_tok_stride,
            q_head_stride,
            kv_row_stride,
            idx_tok_stride,
            out_tok_stride,
            out_head_stride,
            num_rows,
            num_tokens,
            num_heads,
            topk,
            scale_log2,
        ).launch(grid=(gx, 1, 1), block=(128, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": wpe}
    return launch


# ---------------------------------------------------------------------------
# Kernel 2 (Optional): 1-Warp ZERO-BARRIER (64 threads/WG, 8.5 KB LDS, 0 spills)
# ---------------------------------------------------------------------------


@functools.cache
def _compile_fp8_1w_nobar(
    *,
    HAS_COUNTS: bool = True,
    XCD_REMAP: bool = False,
    EXACT_F32: bool = False,
):
    name = f"flydsl_smqa_fp8_1w_c{int(HAS_COUNTS)}_x{int(XCD_REMAP)}_e{int(EXACT_F32)}"

    @fx.struct
    class Smem1W:
        raw: fx.Array[fx.Uint8, _LDS1W_TOTAL, 16]

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        idx_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        out_ptr: fx.Int64,
        max_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        q_tok_stride: fx.Int64,
        q_head_stride: fx.Int64,
        kv_row_stride: fx.Int64,
        idx_tok_stride: fx.Int64,
        out_tok_stride: fx.Int64,
        out_head_stride: fx.Int64,
        num_rows: fx.Int64,
        num_tokens: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
    ):
        lds_raw = fx.SharedAllocator().allocate(Smem1W).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        lane = fx.thread_idx.x & fx.Int32(63)
        col = lane & fx.Int32(15)
        grp = lane >> fx.Int32(4)

        token = _remap_work_id(fx.block_idx.x, num_tokens, XCD_REMAP)

        if (token >= fx.Int32(0)) & (token < num_tokens):
            col_valid = col < num_heads
            safe_head = col_valid.select(col, fx.Int32(0))

            neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
            pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
            zero_f = fx.Float32(0.0)
            one_f = fx.Float32(1.0)
            zero_v4i = Vec.filled(4, fx.Int32(0), fx.Int32)
            zero_v4f = Vec.filled(4, zero_f, fx.Float32)

            hi = topk
            if const_expr(HAS_COUNTS):
                cnt = _gload_i32(cnt_ptr + token.to(fx.Int64) * fx.Int64(4))
                hi = (cnt < topk).select(cnt, topk)
                hi = (hi > fx.Int32(0)).select(hi, fx.Int32(0))

            q_row_addr = (
                q_ptr
                + (
                    token.to(fx.Int64) * q_tok_stride
                    + safe_head.to(fx.Int64) * q_head_stride
                )
                * fx.Int64(2)
                + (grp * fx.Int32(16)).to(fx.Int64)
            )
            q_reg = [
                _v4i32_to_bf16x8(
                    _select_v4i32(
                        col_valid,
                        _gload_v4i32(q_row_addr + fx.Int64(c * 64)),
                        zero_v4i,
                    )
                )
                for c in range_constexpr(8)
            ]

            accs = [fx.make_rmem_tensor(4, fx.Float32) for _ in range(16)]
            for dt in range_constexpr(16):
                accs[dt].fill(0)
            max_r = fx.make_rmem_tensor(1, fx.Float32)
            max_r[0] = neg_inf
            tot_r = fx.make_rmem_tensor(1, fx.Float32)
            tot_r[0] = zero_f

            idx_base = idx_ptr + token.to(fx.Int64) * idx_tok_stride * fx.Int64(4)
            sc_base = lds_base + fx.Int32(_LDS1W_SCALES_OFF)
            k_rd0 = _off_kfp8_r(lds_base, col, grp)
            k_rd1 = _off_kfp8_r(lds_base + fx.Int32(4096), col, grp)
            tr_r0 = (grp << fx.Int32(2)) + (col >> fx.Int32(2))
            v_rd_half = _off_v_half_tr16(
                lds_base, tr_r0, fx.Int32(0), col & fx.Int32(3)
            )

            c16 = col
            c16_bytes64 = (c16 << fx.Int32(4)).to(fx.Int64)
            c8_v = lane & fx.Int32(7)
            r_in_8 = lane >> fx.Int32(3)
            vlo_bytes64 = fx.Int64(HEAD_SIZE) + (c8_v << fx.Int32(4)).to(fx.Int64)
            vhi_bytes64 = fx.Int64(HEAD_SIZE + 128) + (c8_v << fx.Int32(4)).to(fx.Int64)
            c8_0 = c8_v << fx.Int32(1)
            c8_1 = c8_0 | fx.Int32(1)

            num_steps = (hi + fx.Int32(31)) >> fx.Int32(5)
            idx_k = lane & fx.Int32(31)

            nxt_idx_r = fx.make_rmem_tensor(1, fx.Int32)
            if num_steps > fx.Int32(0):
                in0 = idx_k < hi
                nxt_idx_r[0] = in0.select(
                    _gload_i32(idx_base + idx_k.to(fx.Int64) * fx.Int64(4)),
                    fx.Int32(-1),
                )

            def load_v_half(raw_l, is_hi: bool):
                off64 = vhi_bytes64 if const_expr(is_hi) else vlo_bytes64
                vs, vbs = [], []
                for j in range_constexpr(4):
                    r_full = fx.Int32(8 * j) + r_in_8
                    rid = _bpermute_i32(r_full, raw_l)
                    r64 = rid.to(fx.Int64)
                    vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
                    ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_stride
                    vs.append(_gload_v4i32(ptr + off64))
                    vbs.append(vb)
                return vs, vbs

            def dequant_store_v_half(vs, vbs, is_hi: bool):
                sc_off = fx.Int32(12) if const_expr(is_hi) else fx.Int32(8)
                for j in range_constexpr(4):
                    r_full = fx.Int32(8 * j) + r_in_8
                    sv = _lds_load_f32(sc_base + (r_full << fx.Int32(4)) + sc_off)
                    raw_v = _select_v4i32(vbs[j], vs[j], zero_v4i)
                    bf_lo, bf_hi = _cvt_16fp8_to_2xv4i32(raw_v, sv, EXACT_F32)
                    _lds_store_v4i32(bf_lo, _off_v_half_w(lds_base, r_full, c8_0))
                    _lds_store_v4i32(bf_hi, _off_v_half_w(lds_base, r_full, c8_1))

            for step_iv in range(num_steps):
                step = fx.Int32(step_iv)
                raw_l = nxt_idx_r[0]
                if (step + fx.Int32(1)) < num_steps:
                    nxt_offs = ((step + fx.Int32(1)) << fx.Int32(5)) + idx_k
                    in_n = nxt_offs < hi
                    nxt_idx_r[0] = in_n.select(
                        _gload_i32(idx_base + nxt_offs.to(fx.Int64) * fx.Int64(4)),
                        fx.Int32(-1),
                    )

                raw_val = (raw_l >= fx.Int32(0)) & (raw_l.to(fx.Int64) < num_rows)
                vm32 = fx.Int32(arith.trunci(T.i32, fx.as_ir_value(_ballot64(raw_val))))

                ptr_s = (
                    kv_ptr
                    + raw_val.select(raw_l.to(fx.Int64), fx.Int64(0)) * kv_row_stride
                )
                sc_v = _gload_v4f32(ptr_s + fx.Int64(2 * HEAD_SIZE))

                ks0, kbs0 = [], []
                for j in range_constexpr(4):
                    r_loc = fx.Int32(4 * j) + grp
                    rid = _bpermute_i32(r_loc, raw_l)
                    r64 = rid.to(fx.Int64)
                    vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
                    ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_stride
                    ks0.append(_gload_v4i32(ptr + c16_bytes64))
                    kbs0.append(vb)
                fx.rocdl.sched_barrier(0)

                sc_clean = _select_v4f32(raw_val, sc_v, zero_v4f)
                if lane < fx.Int32(32):
                    _lds_store_v4f32(sc_clean, sc_base + (lane << fx.Int32(4)))
                for j in range_constexpr(4):
                    r_loc = fx.Int32(4 * j) + grp
                    val = _select_v4i32(kbs0[j], ks0[j], zero_v4i)
                    if const_expr(j >= 2):
                        val = _swap_halves_v4i32(val)
                    _lds_store_v4i32(val, _off_kfp8_w(lds_base, r_loc, c16))

                ks1, kbs1 = [], []
                for j in range_constexpr(4):
                    r_loc = fx.Int32(4 * j) + grp
                    rid = _bpermute_i32(fx.Int32(16) + r_loc, raw_l)
                    r64 = rid.to(fx.Int64)
                    vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
                    ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_stride
                    ks1.append(_gload_v4i32(ptr + c16_bytes64))
                    kbs1.append(vb)
                fx.rocdl.sched_barrier(0)
                _lds_wait_0()

                sk0_a = _lds_load_f32(sc_base + (col << fx.Int32(4)))
                sk1_a = _lds_load_f32(sc_base + (col << fx.Int32(4)) + fx.Int32(4))
                sk0_b = _lds_load_f32(sc_base + ((fx.Int32(16) + col) << fx.Int32(4)))
                sk1_b = _lds_load_f32(
                    sc_base + ((fx.Int32(16) + col) << fx.Int32(4)) + fx.Int32(4)
                )

                dots0 = zero_v4f
                kf = _lds_load_v2i32(k_rd0)
                for c in range_constexpr(8):
                    cur_k = kf
                    if const_expr(c + 1 < 8):
                        kf = _lds_load_v2i32(k_rd0 ^ fx.Int32((c + 1) << 5))
                    sk = sk0_a if const_expr(c < 4) else sk1_a
                    dots0 = _mfma_16x16x32_bf16(
                        _cvt_8fp8_to_bf16x8(cur_k, sk, EXACT_F32), q_reg[c], dots0
                    )
                    fx.rocdl.sched_barrier(0)

                for j in range_constexpr(4):
                    r_loc = fx.Int32(4 * j) + grp
                    val = _select_v4i32(kbs1[j], ks1[j], zero_v4i)
                    if const_expr(j >= 2):
                        val = _swap_halves_v4i32(val)
                    _lds_store_v4i32(
                        val, _off_kfp8_w(lds_base + fx.Int32(4096), r_loc, c16)
                    )

                vlo, vlob = load_v_half(raw_l, False)
                fx.rocdl.sched_barrier(0)
                _lds_wait_0()

                dots1 = zero_v4f
                kf = _lds_load_v2i32(k_rd1)
                for c in range_constexpr(8):
                    cur_k = kf
                    if const_expr(c + 1 < 8):
                        kf = _lds_load_v2i32(k_rd1 ^ fx.Int32((c + 1) << 5))
                    sk = sk0_b if const_expr(c < 4) else sk1_b
                    dots1 = _mfma_16x16x32_bf16(
                        _cvt_8fp8_to_bf16x8(cur_k, sk, EXACT_F32), q_reg[c], dots1
                    )
                    fx.rocdl.sched_barrier(0)

                l0, l1, m0, m1 = [], [], [], []
                for i in range_constexpr(4):
                    sh0 = grp * fx.Int32(4) + fx.Int32(i)
                    sh1 = sh0 + fx.Int32(16)
                    iv0 = (((vm32 >> sh0) & fx.Int32(1)) != fx.Int32(0)) & col_valid
                    iv1 = (((vm32 >> sh1) & fx.Int32(1)) != fx.Int32(0)) & col_valid
                    m0.append(iv0)
                    m1.append(iv1)
                    l0.append(iv0.select(fx.Float32(dots0[i]) * scale_log2, neg_inf))
                    l1.append(iv1.select(fx.Float32(dots1[i]) * scale_log2, neg_inf))

                tile_max = _triton_max_32(l0, l1)
                cur_max = max_r[0]
                next_max = _maxnum_f32(cur_max, tile_max)
                safe_max = (next_max == neg_inf).select(zero_f, next_max)
                rescale = _exp2_hw(cur_max - safe_max)

                p0 = [
                    m0[i].select(_exp2_hw(l0[i] - safe_max), zero_f)
                    for i in range_constexpr(4)
                ]
                p1 = [
                    m1[i].select(_exp2_hw(l1[i] - safe_max), zero_f)
                    for i in range_constexpr(4)
                ]

                tile_sum = _triton_sum_32(p0, p1)
                tot_r[0] = _fma_f32(tot_r[0], rescale, tile_sum)
                max_r[0] = next_max
                p_bf16 = _pack_p_bf16x8(p0, p1)

                dequant_store_v_half(vlo, vlob, False)
                vhi, vhib = load_v_half(raw_l, True)
                fx.rocdl.sched_barrier(0)
                _lds_wait_0()

                tr0 = _ds_read_tr16_v4bf16(v_rd_half)
                tr1 = _ds_read_tr16_v4bf16(v_rd_half + fx.Int32(4096))
                for dt in range_constexpr(8):
                    cur_t0, cur_t1 = tr0, tr1
                    if const_expr(dt + 1 < 8):
                        nxt_dt = dt + 1
                        rd_nxt = v_rd_half ^ fx.Int32(
                            (nxt_dt << 5) ^ ((nxt_dt >> 2) << 4)
                        )
                        tr0 = _ds_read_tr16_v4bf16(rd_nxt)
                        tr1 = _ds_read_tr16_v4bf16(rd_nxt + fx.Int32(4096))
                    v_tr = _v4i32_to_bf16x8(
                        Vec.from_elements(
                            [cur_t0[0], cur_t0[1], cur_t1[0], cur_t1[1]], fx.Int32
                        )
                    )
                    old_acc = accs[dt].load()
                    scaled_acc = Vec.from_elements(
                        [fx.Float32(old_acc[i]) * rescale for i in range_constexpr(4)],
                        fx.Float32,
                    )
                    accs[dt].store(_mfma_16x16x32_bf16(v_tr, p_bf16, scaled_acc))
                    fx.rocdl.sched_barrier(0)

                dequant_store_v_half(vhi, vhib, True)
                fx.rocdl.sched_barrier(0)
                _lds_wait_0()

                tr0 = _ds_read_tr16_v4bf16(v_rd_half)
                tr1 = _ds_read_tr16_v4bf16(v_rd_half + fx.Int32(4096))
                for dt in range_constexpr(8):
                    cur_t0, cur_t1 = tr0, tr1
                    if const_expr(dt + 1 < 8):
                        nxt_dt = dt + 1
                        rd_nxt = v_rd_half ^ fx.Int32(
                            (nxt_dt << 5) ^ ((nxt_dt >> 2) << 4)
                        )
                        tr0 = _ds_read_tr16_v4bf16(rd_nxt)
                        tr1 = _ds_read_tr16_v4bf16(rd_nxt + fx.Int32(4096))
                    v_tr = _v4i32_to_bf16x8(
                        Vec.from_elements(
                            [cur_t0[0], cur_t0[1], cur_t1[0], cur_t1[1]], fx.Int32
                        )
                    )
                    old_acc = accs[8 + dt].load()
                    scaled_acc = Vec.from_elements(
                        [fx.Float32(old_acc[i]) * rescale for i in range_constexpr(4)],
                        fx.Float32,
                    )
                    accs[8 + dt].store(_mfma_16x16x32_bf16(v_tr, p_bf16, scaled_acc))
                    fx.rocdl.sched_barrier(0)

            if col_valid:
                tot = tot_r[0]
                ml = max_r[0]
                nonempty = tot > zero_f
                denom = nonempty.select(tot, one_f)
                out_row_base = (
                    out_ptr
                    + (
                        token.to(fx.Int64) * out_tok_stride
                        + col.to(fx.Int64) * out_head_stride
                    )
                    * fx.Int64(2)
                    + (grp * fx.Int32(8)).to(fx.Int64)
                )
                for dt in range_constexpr(16):
                    av = accs[dt].load()
                    out2 = Vec.from_elements(
                        [
                            _pk_bf16_hw(
                                _ieee_div_f32(av[0], denom),
                                _ieee_div_f32(av[1], denom),
                            ),
                            _pk_bf16_hw(
                                _ieee_div_f32(av[2], denom),
                                _ieee_div_f32(av[3], denom),
                            ),
                        ],
                        fx.Int32,
                    )
                    _gstore_v2i32(out2, out_row_base + fx.Int64(dt * 32))
                if grp == fx.Int32(0):
                    s_idx = token.to(fx.Int64) * num_heads.to(fx.Int64) + col.to(
                        fx.Int64
                    )
                    ln2 = fx.Float32(_LOGE2)
                    _gstore_f32(
                        nonempty.select((ml + _log2_hw(denom)) * ln2, pos_inf),
                        lse_ptr + s_idx * fx.Int64(4),
                    )
                    _gstore_f32(ml * ln2, max_ptr + s_idx * fx.Int64(4))

    @flyc.jit
    def launch(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        idx_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        out_ptr: fx.Int64,
        max_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        q_tok_stride: fx.Int64,
        q_head_stride: fx.Int64,
        kv_row_stride: fx.Int64,
        idx_tok_stride: fx.Int64,
        out_tok_stride: fx.Int64,
        out_head_stride: fx.Int64,
        num_rows: fx.Int64,
        num_tokens: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        gx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q_ptr,
            kv_ptr,
            idx_ptr,
            cnt_ptr,
            out_ptr,
            max_ptr,
            lse_ptr,
            q_tok_stride,
            q_head_stride,
            kv_row_stride,
            idx_tok_stride,
            out_tok_stride,
            out_head_stride,
            num_rows,
            num_tokens,
            num_heads,
            topk,
            scale_log2,
        ).launch(grid=(gx, 1, 1), block=(64, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 2}
    return launch


# ---------------------------------------------------------------------------
# Public Python entry point (drop-in for triton_sparse_mqa_fp8_fwd on gfx950)
# ---------------------------------------------------------------------------


def can_use_gfx950_fp8_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    num_cus: int = 256,
) -> bool:
    """Return True iff the call matches our bit-exact SPLITS=1 gfx950 FP8 kernel."""
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or q.shape[-1] != HEAD_SIZE
        or q.stride(-1) != 1
    ):
        return False
    tokens, heads, _ = q.shape
    if tokens == 0 or heads < 1 or heads > 16:
        return False
    if num_splits is not None:
        if num_splits != 1:
            return False
    else:
        if (num_cus // tokens) >= 2 and (indices.shape[-1] // 128) >= 2:
            return False
    if (
        kv.device != q.device
        or kv.dtype != torch.uint8
        or kv.ndim != 3
        or kv.shape[1:] != (1, FP8_ROW_BYTES)
        or kv.stride(-1) != 1
        or kv.shape[0] <= 0
    ):
        return False
    if (
        q.data_ptr() % 16 != 0
        or (q.stride(0) * 2) % 16 != 0
        or (q.stride(1) * 2) % 16 != 0
        or kv.data_ptr() % 16 != 0
        or kv.stride(0) % 16 != 0
    ):
        return False
    if (
        indices.ndim != 3
        or indices.shape[:2] != (tokens, 1)
        or indices.stride(-1) != 1
        or indices.dtype != torch.int32
        or indices.device != q.device
    ):
        return False
    if topk_length is not None and (
        topk_length.shape != (tokens,)
        or not topk_length.is_contiguous()
        or topk_length.dtype != torch.int32
        or topk_length.device != q.device
    ):
        return False
    return out is None or not (
        out.shape != q.shape
        or out.dtype != q.dtype
        or out.stride(-1) != 1
        or out.device != q.device
        or out.data_ptr() % 8 != 0
        or (out.stride(0) * 2) % 8 != 0
        or (out.stride(1) * 2) % 8 != 0
    )


_COMPILED_CACHE = {}


def _get_compiled(fn, *args):
    c = _COMPILED_CACHE.get(fn)
    if c is None:
        c = flyc.compile(fn, *args)
        _COMPILED_CACHE[fn] = c
    return c


def flydsl_sparse_mqa_fp8_prefill_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    *,
    mode: str = "auto",
    xcd_remap: bool | None = None,
    exact_f32_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact gfx950 FlyDSL FP8-KV sparse-MQA prefill (SPLITS=1).

    `mode="auto"` dispatches the 2-warp cooperative coalesced kernel with
    8-XCD L2 banding (3.1x-3.35x across 4K/8K/32K/128K TP1 H=16 prefill, 0 BF16
    bit diffs vs `triton_sparse_mqa_fp8_fwd` on `write_fp8_rows` caches).
    `mode="nobar"` selects the 1-warp 0-barrier, 0-spill, 8.5 KB LDS kernel.
    Set `exact_f32_scales=True` if non-power-of-two FP32 scales are passed.
    """
    if attn_sink is not None:
        raise NotImplementedError("AMD sparse MQA does not support attention sinks")
    tokens, heads, _ = q.shape
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    if tokens == 0:
        return out, max_logits, lse

    has_counts = topk_length is not None
    cnt_ptr = topk_length.data_ptr() if has_counts else indices.data_ptr()
    if mode in ("auto", "coop2w"):
        use_xcd = True if xcd_remap is None else bool(xcd_remap)
        fn = _compile_fp8_2w(
            HAS_COUNTS=has_counts, XCD_REMAP=use_xcd, EXACT_F32=exact_f32_scales
        )
    elif mode == "nobar":
        use_xcd = False if xcd_remap is None else bool(xcd_remap)
        fn = _compile_fp8_1w_nobar(
            HAS_COUNTS=has_counts, XCD_REMAP=use_xcd, EXACT_F32=exact_f32_scales
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    gx = ((tokens + 255) // 256) * 256 if use_xcd else tokens
    stream = torch.cuda.current_stream(q.device)
    args = (
        int(q.data_ptr()),
        int(kv.data_ptr()),
        int(indices.data_ptr()),
        int(cnt_ptr),
        int(out.data_ptr()),
        int(max_logits.data_ptr()),
        int(lse.data_ptr()),
        int(q.stride(0)),
        int(q.stride(1)),
        int(kv.stride(0)),
        int(indices.stride(0)),
        int(out.stride(0)),
        int(out.stride(1)),
        int(kv.shape[0]),
        int(tokens),
        int(heads),
        int(indices.shape[-1]),
        float(sm_scale * _LOG2E),
        int(gx),
        stream,
    )
    cfn = _get_compiled(fn, *args)
    cfn(*args)
    return out, max_logits, lse
