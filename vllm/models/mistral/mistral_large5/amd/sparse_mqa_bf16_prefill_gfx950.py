# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact gfx950 (MI355X) FlyDSL BF16 sparse-MQA prefill kernel.

Exact drop-in replacement for `triton_sparse_mqa_fwd` when `SPLITS == 1`
(prefill / large-batch regime on MI355X for both TP2 `H=8` and TP1 `H=16`).

Architecture (2-Warp Cooperative Zero-Redundancy Coalesced):
  - 2 warps (128 threads) per WG sharing ONE 16 KB unified XOR-swizzled K/V LDS
    buffer + 2 KB dots exchange buffer (18,432 B total, 0 bank conflicts for
    writes, K reads, and `ds_read_b64_tr_b16` V reads).
  - 100% coalesced 32-lane-per-row 512 B global loads (only 2 unique row ptrs
    per `global_load_dwordx4` instead of 16-way scattered gathers).
  - Zero redundant Q@K^T: Warp 0 loads K[0..15] into its 8 KB half of LDS and
    computes `dots0 = Q @ K[0..15]^T` (exact sequential `d=0..255` order);
    Warp 1 loads K[16..31] into its 8 KB half of LDS and computes
    `dots1 = Q @ K[16..31]^T`. Zero cross-warp barrier needed before Q@K^T!
  - Overlapping V prefetch: first 8 V rows (4 `global_load_dwordx4`) are
    issued before Q@K^T and hidden behind the 8 Q@K^T MFMAs.
  - Zero redundant P@V: Warp 0 computes `P @ V[:, 0..127]` (8 MFMAs) and
    Warp 1 computes `P @ V[:, 128..255]` (8 MFMAs) in parallel. Each warp
    holds only `acc[0..7]` (32 VGPRs) -> 164 VGPRs, 0 spills, 12 waves/CU
    (`waves_per_eu=3`) and only 2 barriers per 32-key tile.

Bit-exactness contract vs `vllm/models/mistral/mistral_large5/amd/sparse_mqa_triton.py`:
  1. Same `v_mfma_f32_16x16x32_bf16` instruction (32-wide K-chunk dot),
     accumulating D = 0..255 sequentially in 8 chunks of 32 for Q @ K^T.
  2. Same `BLOCK_N = 32` tile boundaries, index masking (`0 <= row < num_rows`
     and `offs < hi`), and causal length cap `hi = min(topk, counts[token])`.
  3. Same online softmax math: `maxnum`, `v_exp_f32` rescale/probs, exact
     in-lane + `permlane32_swap` -> `permlane16_swap` FP32 probability sum
     tree, and `fmaf(total, rescale, tile_sum)` update.
  4. Same `P @ V` key permutation (`k_lo = grp*4+0..3`, `k_hi = 16+grp*4+0..3`)
     via hardware `v_cvt_pk_bf16_f32` (in-register, zero P-LDS) and
     `ds_read_b64_tr_b16`, passing `acc * rescale` as the MFMA C operand.
  5. Same epilogue: IEEE-754 `fdiv` (`acc / denom`), `v_cvt_pk_bf16_f32`
     BF16 conversion, `v_log_f32` LSE, and `LOGE2` scaling.
  6. Full 64-bit KV global addressing for >4 GiB / paged KV caches.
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
_KV_ROW_ELEMS = 2 * HEAD_SIZE  # 512 BF16 = 1024 bytes (minimum contiguous row)
_LOG2E = 1.4426950408889634
_LOGE2 = 0.6931471805599453
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_POS_INF_BITS = 0x7F800000

# 16 KB unified XOR-swizzled K/V LDS + 2 KB dots exchange (2 warps x 64 lanes x 16 B)
_KV_LDS_BYTES = 16384
_DOTS_LDS_OFF = 16384
_TOTAL_LDS_BYTES = 16384 + 2048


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
    """Exact IEEE-754 FP32 division (lowers to v_div_scale/fmas/fixup_f32)."""
    return fx.Float32(
        arith.divf(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b)))
    )


def _pk_bf16_hw(a, b):
    """Hardware CDNA4 RNE pack of two FP32 values into packed BF16x2 (i32)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
            "v_cvt_pk_bf16_f32 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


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
    """CDNA4 ds_read_b64_tr_b16 returning <4 x bfloat> bitcast to 2 x i32."""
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


def _gload_i32(addr_i64):
    return fx.Int32(fx.ptr_load(_gptr(addr_i64, T.i32, 4)))


def _gstore_v2i32(val, addr_i64):
    fx.ptr_store(val, _gptr(addr_i64, T.i32, 8))


def _gstore_f32(val, addr_i64):
    fx.ptr_store(fx.Float32(val), _gptr(addr_i64, T.f32, 4))


def _lds_store_v4i32(val, addr_i32):
    fx.ptr_store(val, _lds_ptr(addr_i32, T.i32, 16))


def _lds_load_v4i32(addr_i32):
    return Vec(fx.ptr_load(_lds_ptr(addr_i32, T.i32, 16), result_type=T.vec(4, T.i32)))


def _lds_store_v4f32(val, addr_i32):
    fx.ptr_store(val, _lds_ptr(addr_i32, T.f32, 16))


def _lds_load_v4f32(addr_i32):
    return Vec(fx.ptr_load(_lds_ptr(addr_i32, T.f32, 16), result_type=T.vec(4, T.f32)))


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


def _triton_max_32(l0, l1):
    """Exact 32-key maxnum reduction across lane's 8 logits + grp=0..3."""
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
    """EXACT Triton 32-key probability sum tree."""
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
    """Pack 8 probs directly into MFMA B layout: [k=grp*4..+3, 16+grp*4..+3]."""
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


def _sw_c8(r, c8):
    """Unified 16 KB bijective XOR swizzle: 0 conflicts for write, K-read, V-tr16."""
    return c8 ^ ((r & fx.Int32(3)) << fx.Int32(1)) ^ ((r >> fx.Int32(2)) & fx.Int32(1))


def _off_c8(lds_base, r, c8):
    return lds_base + (r << fx.Int32(9)) + (_sw_c8(r, c8) << fx.Int32(4))


def _off_v_tr16(lds_base, r, d_tile, c4):
    c8 = (d_tile << fx.Int32(1)) + (c4 >> fx.Int32(1))
    return (
        lds_base
        + (r << fx.Int32(9))
        + (_sw_c8(r, c8) << fx.Int32(4))
        + ((c4 & fx.Int32(1)) << fx.Int32(3))
    )


def _remap_work_id(wg_id, num_items, XCD_REMAP: bool):
    """Reverse-order (longest causal first) with optional 8-XCD L2 banding."""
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
# 2-Warp Cooperative Zero-Redundancy Coalesced 32-key Tile Body
# ---------------------------------------------------------------------------


def _emit_coop_tile(
    *,
    src_rows_l,
    base_lane_idx,
    vmask32_col,
    tok_active,
    col_valid,
    kv_ptr,
    kv_row_bytes,
    num_rows,
    q_reg,
    accs,
    max_r,
    tot_r,
    scale_log2,
    lds_base,
    k_rd_my,
    v_rd_my,
    neg_inf,
    zero_f,
    zero_v4i,
    zero_v4f,
    wave_id,
    lane,
    col,
    grp,
    MASKED_UPDATE: bool,
):
    """2-warp cooperative 32-key tile: each warp loads 16 K + 16 V rows (8+8 loads)."""
    c8_lane = lane & fx.Int32(31)
    half_lane = lane >> fx.Int32(5)
    c8_bytes64 = (c8_lane << fx.Int32(4)).to(fx.Int64)
    v_c8_bytes64 = fx.Int64(HEAD_SIZE * 2) + c8_bytes64
    w_row_off = wave_id << fx.Int32(4)  # 0 for warp 0, 16 for warp 1

    def load_8_rows_to_lds(p_start, is_v: bool):
        off64 = v_c8_bytes64 if const_expr(is_v) else c8_bytes64
        vs = []
        vbs = []
        for j in range_constexpr(4):
            r_idx = w_row_off + fx.Int32(2 * (p_start + j)) + half_lane
            rid = _bpermute_i32(base_lane_idx + r_idx, src_rows_l)
            r64 = rid.to(fx.Int64)
            vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
            ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_bytes
            vs.append(_gload_v4i32(ptr + off64))
            vbs.append(vb)
        fx.rocdl.sched_barrier(0)
        for j in range_constexpr(4):
            r_idx = w_row_off + fx.Int32(2 * (p_start + j)) + half_lane
            _lds_store_v4i32(
                _select_v4i32(vbs[j], vs[j], zero_v4i),
                _off_c8(lds_base, r_idx, c8_lane),
            )

    # 1. Each warp loads its OWN 16 rows of K into its OWN 8 KB half of LDS.
    #    Zero cross-warp barrier needed before Q@K^T!
    load_8_rows_to_lds(0, False)
    load_8_rows_to_lds(4, False)
    fx.rocdl.sched_barrier(0)
    _lds_wait_0()

    # Prefetch first 8 rows of my V (4 global_load_dwordx4 = 16 VGPRs) during Q@K!
    v0_vs = []
    v0_vbs = []
    for j in range_constexpr(4):
        r_idx = w_row_off + fx.Int32(2 * j) + half_lane
        rid = _bpermute_i32(base_lane_idx + r_idx, src_rows_l)
        r64 = rid.to(fx.Int64)
        vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
        ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_bytes
        v0_vs.append(_gload_v4i32(ptr + v_c8_bytes64))
        v0_vbs.append(vb)
    fx.rocdl.sched_barrier(0)

    # 2. Warp 0 computes dots0 = Q @ K[0..15]^T; Warp 1 computes dots1 = Q @
    # K[16..31]^T!
    my_dots = zero_v4f
    kf = _lds_load_v4i32(k_rd_my)
    for c in range_constexpr(8):
        cur_k = kf
        if const_expr(c + 1 < 8):
            kf = _lds_load_v4i32(k_rd_my ^ fx.Int32((c + 1) << 6))
        my_dots = _mfma_16x16x32_bf16(_v4i32_to_bf16x8(cur_k), q_reg[c], my_dots)
        fx.rocdl.sched_barrier(0)

    dots_base = lds_base + fx.Int32(_DOTS_LDS_OFF)
    _lds_store_v4f32(
        my_dots, dots_base + ((wave_id << fx.Int32(6)) + lane) * fx.Int32(16)
    )

    # Store first 8 V rows (K in my 8 KB half is now dead) & load+store next 8 V rows!
    for j in range_constexpr(4):
        r_idx = w_row_off + fx.Int32(2 * j) + half_lane
        _lds_store_v4i32(
            _select_v4i32(v0_vbs[j], v0_vs[j], zero_v4i),
            _off_c8(lds_base, r_idx, c8_lane),
        )
    load_8_rows_to_lds(4, True)

    # BARRIER 1: synchronizes BOTH dots0/dots1 exchange AND all 32 rows of V in LDS
    fx.barrier()

    dots0 = _lds_load_v4f32(dots_base + lane * fx.Int32(16))
    dots1 = _lds_load_v4f32(dots_base + (fx.Int32(64) + lane) * fx.Int32(16))

    # 3. Exact Triton online softmax (both warps compute identical p_bf16 + rescale)
    l0 = []
    l1 = []
    m0 = []
    m1 = []
    for i in range_constexpr(4):
        sh0 = grp * fx.Int32(4) + fx.Int32(i)
        sh1 = sh0 + fx.Int32(16)
        iv0 = (((vmask32_col >> sh0) & fx.Int32(1)) != fx.Int32(0)) & col_valid
        iv1 = (((vmask32_col >> sh1) & fx.Int32(1)) != fx.Int32(0)) & col_valid
        if const_expr(MASKED_UPDATE):
            iv0 = iv0 & tok_active
            iv1 = iv1 & tok_active
        m0.append(iv0)
        m1.append(iv1)
        l0.append(iv0.select(fx.Float32(dots0[i]) * scale_log2, neg_inf))
        l1.append(iv1.select(fx.Float32(dots1[i]) * scale_log2, neg_inf))

    tile_max = _triton_max_32(l0, l1)
    cur_max = max_r[0]
    next_max = _maxnum_f32(cur_max, tile_max)
    safe_max = (next_max == neg_inf).select(zero_f, next_max)
    rescale = _exp2_hw(cur_max - safe_max)

    p0 = [m0[i].select(_exp2_hw(l0[i] - safe_max), zero_f) for i in range_constexpr(4)]
    p1 = [m1[i].select(_exp2_hw(l1[i] - safe_max), zero_f) for i in range_constexpr(4)]

    tile_sum = _triton_sum_32(p0, p1)
    new_tot = _fma_f32(tot_r[0], rescale, tile_sum)
    if const_expr(MASKED_UPDATE):
        tot_r[0] = tok_active.select(new_tot, tot_r[0])
        max_r[0] = tok_active.select(next_max, cur_max)
    else:
        tot_r[0] = new_tot
        max_r[0] = next_max

    p_bf16 = _pack_p_bf16x8(p0, p1)

    # 4. P @ V: Warp 0 computes D-tiles 0..7 (d=0..127), Warp 1 computes 8..15
    # (128..255)
    tr0 = _ds_read_tr16_v4bf16(v_rd_my)
    tr1 = _ds_read_tr16_v4bf16(v_rd_my + fx.Int32(8192))
    for dt in range_constexpr(8):
        cur_t0, cur_t1 = tr0, tr1
        if const_expr(dt + 1 < 8):
            rd_nxt = v_rd_my ^ fx.Int32((dt + 1) << 5)
            tr0 = _ds_read_tr16_v4bf16(rd_nxt)
            tr1 = _ds_read_tr16_v4bf16(rd_nxt + fx.Int32(8192))
        v_tr = _v4i32_to_bf16x8(
            Vec.from_elements([cur_t0[0], cur_t0[1], cur_t1[0], cur_t1[1]], fx.Int32)
        )
        old_acc = accs[dt].load()
        scaled_acc = Vec.from_elements(
            [fx.Float32(old_acc[i]) * rescale for i in range_constexpr(4)],
            fx.Float32,
        )
        upd_acc = _mfma_16x16x32_bf16(v_tr, p_bf16, scaled_acc)
        if const_expr(MASKED_UPDATE):
            upd_acc = Vec.from_elements(
                [
                    tok_active.select(fx.Float32(upd_acc[i]), fx.Float32(old_acc[i]))
                    for i in range_constexpr(4)
                ],
                fx.Float32,
            )
        accs[dt].store(upd_acc)
        fx.rocdl.sched_barrier(0)

    # BARRIER 2: ensure both warps finished reading V LDS before next iter writes K LDS
    fx.barrier()


# ---------------------------------------------------------------------------
# Kernel 1: Single-Token 2-Warp Cooperative (H <= 16, TP2 & TP1 default)
# ---------------------------------------------------------------------------


@functools.cache
def _compile_bf16_single(*, HAS_COUNTS: bool = True, XCD_REMAP: bool = False):
    name = f"flydsl_smqa_bf16_single_c{int(HAS_COUNTS)}_x{int(XCD_REMAP)}"

    @fx.struct
    class SmemSingle:
        raw: fx.Array[fx.Uint8, _TOTAL_LDS_BYTES, 16]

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
        lds_raw = fx.SharedAllocator().allocate(SmemSingle).peek().raw.ptr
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
                        col_valid, _gload_v4i32(q_row_addr + fx.Int64(c * 64)), zero_v4i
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
            kv_row_bytes = kv_row_stride * fx.Int64(2)

            k_rd_my = _off_c8(lds_base, col, grp) + (wave_id << fx.Int32(13))
            tr_r0 = (grp << fx.Int32(2)) + (col >> fx.Int32(2))
            v_rd_my = _off_v_tr16(
                lds_base, tr_r0, wave_id << fx.Int32(3), col & fx.Int32(3)
            )

            num_steps = (hi + fx.Int32(31)) >> fx.Int32(5)
            idx_k = lane & fx.Int32(31)

            nxt_idx_r = fx.make_rmem_tensor(1, fx.Int32)
            if num_steps > fx.Int32(0):
                in0 = idx_k < hi
                nxt_idx_r[0] = in0.select(
                    _gload_i32(idx_base + idx_k.to(fx.Int64) * fx.Int64(4)),
                    fx.Int32(-1),
                )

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
                _emit_coop_tile(
                    src_rows_l=raw_l,
                    base_lane_idx=fx.Int32(0),
                    vmask32_col=vm32,
                    tok_active=fx.Boolean(True),
                    col_valid=col_valid,
                    kv_ptr=kv_ptr,
                    kv_row_bytes=kv_row_bytes,
                    num_rows=num_rows,
                    q_reg=q_reg,
                    accs=accs,
                    max_r=max_r,
                    tot_r=tot_r,
                    scale_log2=scale_log2,
                    lds_base=lds_base,
                    k_rd_my=k_rd_my,
                    v_rd_my=v_rd_my,
                    neg_inf=neg_inf,
                    zero_f=zero_f,
                    zero_v4i=zero_v4i,
                    zero_v4f=zero_v4f,
                    wave_id=wave_id,
                    lane=lane,
                    col=col,
                    grp=grp,
                    MASKED_UPDATE=False,
                )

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
                                _ieee_div_f32(av[0], denom), _ieee_div_f32(av[1], denom)
                            ),
                            _pk_bf16_hw(
                                _ieee_div_f32(av[2], denom), _ieee_div_f32(av[3], denom)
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

    launch.compile_hints = {"waves_per_eu": 3}
    return launch


# ---------------------------------------------------------------------------
# Kernel 2: Paired-Query 2-Warp Cooperative (optional, H <= 8, 2.4x when shared)
# ---------------------------------------------------------------------------


@functools.cache
def _compile_bf16_paired(*, HAS_COUNTS: bool = True, XCD_REMAP: bool = False):
    name = f"flydsl_smqa_bf16_paired_c{int(HAS_COUNTS)}_x{int(XCD_REMAP)}"

    @fx.struct
    class SmemPaired:
        raw: fx.Array[fx.Uint8, _TOTAL_LDS_BYTES, 16]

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
        lds_raw = fx.SharedAllocator().allocate(SmemPaired).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        tid = fx.thread_idx.x
        wave_id = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        col = lane & fx.Int32(15)
        grp = lane >> fx.Int32(4)

        num_pairs = (num_tokens + fx.Int32(1)) >> fx.Int32(1)
        pair_idx = _remap_work_id(fx.block_idx.x, num_pairs, XCD_REMAP)

        if (pair_idx >= fx.Int32(0)) & (pair_idx < num_pairs):
            tokA = pair_idx << fx.Int32(1)
            tokB = tokA + fx.Int32(1)
            has_B = tokB < num_tokens
            tokB_safe = has_B.select(tokB, tokA)

            is_B_col = col >= fx.Int32(8)
            col_valid = ((col & fx.Int32(7)) < num_heads) & ((~is_B_col) | has_B)

            neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
            pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
            zero_f = fx.Float32(0.0)
            one_f = fx.Float32(1.0)
            zero_v4i = Vec.filled(4, fx.Int32(0), fx.Int32)
            zero_v4f = Vec.filled(4, zero_f, fx.Float32)

            hiA = topk
            hiB = has_B.select(topk, fx.Int32(0))
            if const_expr(HAS_COUNTS):
                cA = _gload_i32(cnt_ptr + tokA.to(fx.Int64) * fx.Int64(4))
                hiA = (cA < topk).select(cA, topk)
                hiA = (hiA > fx.Int32(0)).select(hiA, fx.Int32(0))
                cB = has_B.select(
                    _gload_i32(cnt_ptr + tokB_safe.to(fx.Int64) * fx.Int64(4)),
                    fx.Int32(0),
                )
                hiB = (cB < topk).select(cB, topk)
                hiB = (hiB > fx.Int32(0)).select(hiB, fx.Int32(0))
            hi_max = (hiA > hiB).select(hiA, hiB)

            q_tok_init = is_B_col.select(tokB_safe, tokA)
            q_head_init = col_valid.select(col & fx.Int32(7), fx.Int32(0))
            q_row_addr = (
                q_ptr
                + (
                    q_tok_init.to(fx.Int64) * q_tok_stride
                    + q_head_init.to(fx.Int64) * q_head_stride
                )
                * fx.Int64(2)
                + (grp * fx.Int32(16)).to(fx.Int64)
            )
            q_reg = [
                _v4i32_to_bf16x8(
                    _select_v4i32(
                        col_valid, _gload_v4i32(q_row_addr + fx.Int64(c * 64)), zero_v4i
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

            idxA_base = idx_ptr + tokA.to(fx.Int64) * idx_tok_stride * fx.Int64(4)
            idxB_base = idx_ptr + tokB_safe.to(fx.Int64) * idx_tok_stride * fx.Int64(4)
            kv_row_bytes = kv_row_stride * fx.Int64(2)

            k_rd_my = _off_c8(lds_base, col, grp) + (wave_id << fx.Int32(13))
            tr_r0 = (grp << fx.Int32(2)) + (col >> fx.Int32(2))
            v_rd_my = _off_v_tr16(
                lds_base, tr_r0, wave_id << fx.Int32(3), col & fx.Int32(3)
            )

            num_steps = (hi_max + fx.Int32(31)) >> fx.Int32(5)
            is_hi_half = lane >= fx.Int32(32)
            idx_k = lane & fx.Int32(31)

            nxt_idx_r = fx.make_rmem_tensor(1, fx.Int32)
            if num_steps > fx.Int32(0):
                hi_l0 = is_hi_half.select(hiB, hiA)
                in0 = idx_k < hi_l0
                base_l0 = is_hi_half.select(idxB_base, idxA_base)
                nxt_idx_r[0] = in0.select(
                    _gload_i32(base_l0 + idx_k.to(fx.Int64) * fx.Int64(4)),
                    fx.Int32(-1),
                )

            for step_iv in range(num_steps):
                step = fx.Int32(step_iv)
                pos = step << fx.Int32(5)
                raw_l = nxt_idx_r[0]
                if (step + fx.Int32(1)) < num_steps:
                    nxt_offs = ((step + fx.Int32(1)) << fx.Int32(5)) + idx_k
                    hi_ln = is_hi_half.select(hiB, hiA)
                    in_n = nxt_offs < hi_ln
                    base_ln = is_hi_half.select(idxB_base, idxA_base)
                    nxt_idx_r[0] = in_n.select(
                        _gload_i32(base_ln + nxt_offs.to(fx.Int64) * fx.Int64(4)),
                        fx.Int32(-1),
                    )

                raw_val = (raw_l >= fx.Int32(0)) & (raw_l.to(fx.Int64) < num_rows)
                vm_all = _ballot64(raw_val)
                vmA32 = fx.Int32(arith.trunci(T.i32, fx.as_ir_value(vm_all)))
                vmB32 = fx.Int32(
                    arith.trunci(T.i32, fx.as_ir_value(vm_all >> fx.Int64(32)))
                )

                peer_raw = _bpermute_i32(lane ^ fx.Int32(32), raw_l)
                peer_val = (peer_raw >= fx.Int32(0)) & (
                    peer_raw.to(fx.Int64) < num_rows
                )
                slot_ok = (~(raw_val & peer_val)) | (raw_l == peer_raw)
                both_agree = _ballot64(slot_ok) == fx.Int64(-1)
                n_passes = both_agree.select(fx.Int32(1), fx.Int32(2))

                actA = pos < hiA
                actB = pos < hiB

                for pass_iv in range(n_passes):
                    is_p0 = fx.Int32(pass_iv) == fx.Int32(0)
                    src_l = both_agree.select(raw_val.select(raw_l, peer_raw), raw_l)
                    base_lane = (both_agree | is_p0).select(fx.Int32(0), fx.Int32(32))
                    vm32_col = both_agree.select(
                        is_B_col.select(vmB32, vmA32), is_p0.select(vmA32, vmB32)
                    )
                    tok_act = both_agree.select(
                        is_B_col.select(actB, actA), is_p0.select(~is_B_col, is_B_col)
                    )
                    _emit_coop_tile(
                        src_rows_l=src_l,
                        base_lane_idx=base_lane,
                        vmask32_col=vm32_col,
                        tok_active=tok_act,
                        col_valid=col_valid,
                        kv_ptr=kv_ptr,
                        kv_row_bytes=kv_row_bytes,
                        num_rows=num_rows,
                        q_reg=q_reg,
                        accs=accs,
                        max_r=max_r,
                        tot_r=tot_r,
                        scale_log2=scale_log2,
                        lds_base=lds_base,
                        k_rd_my=k_rd_my,
                        v_rd_my=v_rd_my,
                        neg_inf=neg_inf,
                        zero_f=zero_f,
                        zero_v4i=zero_v4i,
                        zero_v4f=zero_v4f,
                        wave_id=wave_id,
                        lane=lane,
                        col=col,
                        grp=grp,
                        MASKED_UPDATE=True,
                    )

            if col_valid:
                tot = tot_r[0]
                ml = max_r[0]
                nonempty = tot > zero_f
                denom = nonempty.select(tot, one_f)
                my_tok = is_B_col.select(tokB_safe, tokA)
                my_head = col & fx.Int32(7)
                out_row_base = (
                    out_ptr
                    + (
                        my_tok.to(fx.Int64) * out_tok_stride
                        + my_head.to(fx.Int64) * out_head_stride
                    )
                    * fx.Int64(2)
                    + ((wave_id << fx.Int32(8)) + (grp * fx.Int32(8))).to(fx.Int64)
                )
                for dt in range_constexpr(8):
                    av = accs[dt].load()
                    out2 = Vec.from_elements(
                        [
                            _pk_bf16_hw(
                                _ieee_div_f32(av[0], denom), _ieee_div_f32(av[1], denom)
                            ),
                            _pk_bf16_hw(
                                _ieee_div_f32(av[2], denom), _ieee_div_f32(av[3], denom)
                            ),
                        ],
                        fx.Int32,
                    )
                    _gstore_v2i32(out2, out_row_base + fx.Int64(dt * 32))
                if (wave_id == fx.Int32(0)) & (grp == fx.Int32(0)):
                    s_idx = my_tok.to(fx.Int64) * num_heads.to(fx.Int64) + my_head.to(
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

    launch.compile_hints = {"waves_per_eu": 3}
    return launch


# ---------------------------------------------------------------------------
# Public Python entry point (drop-in for triton_sparse_mqa_fwd on gfx950)
# ---------------------------------------------------------------------------


def can_use_gfx950_bf16_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    num_cus: int = 256,
) -> bool:
    """Return True iff the call matches our bit-exact SPLITS=1 gfx950 kernel."""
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
        or kv.dtype != torch.bfloat16
        or kv.ndim != 3
        or kv.shape[1:] != (1, _KV_ROW_ELEMS)
        or kv.stride(-1) != 1
        or kv.shape[0] <= 0
    ):
        return False
    if (
        q.data_ptr() % 16 != 0
        or (q.stride(0) * 2) % 16 != 0
        or (q.stride(1) * 2) % 16 != 0
        or kv.data_ptr() % 16 != 0
        or (kv.stride(0) * 2) % 16 != 0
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


def flydsl_sparse_mqa_bf16_prefill_fwd(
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
    xcd_remap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact gfx950 FlyDSL BF16 sparse-MQA prefill (SPLITS=1).

    `mode="auto"` dispatches the 2-warp cooperative single-query kernel, which
    achieves 1.64x-1.68x on realistic 8K prefill for both TP2 (H=8) and TP1
    (H=16) with 0 spills and 0 BF16 bit diffs vs `triton_sparse_mqa_fwd`.
    `mode="paired"` (H <= 8) enables adjacent-query KV sharing (2.38x when
    adjacent tokens select identical 32-key tiles).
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
    use_paired = mode == "paired"
    if use_paired:
        assert heads <= 8, "paired mode requires num_heads <= 8"
        fn = _compile_bf16_paired(HAS_COUNTS=has_counts, XCD_REMAP=xcd_remap)
        num_items = (tokens + 1) // 2
    else:
        fn = _compile_bf16_single(HAS_COUNTS=has_counts, XCD_REMAP=xcd_remap)
        num_items = tokens

    gx = ((num_items + 255) // 256) * 256 if xcd_remap else num_items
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
