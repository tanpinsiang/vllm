# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic (stable) per-row top-k kernel in FlyDSL for RDNA (gfx1151, gfx1201).

Output contract:
- Selects the top-k elements per row (by float32 score descending), breaking all
  ties deterministically to the smallest column index.
- Output indices are emitted in strictly ascending column-index order
  (out[0] < out[1] < ... < out[k-1]), relative to row_start (0-based for decode,
  row_start-relative for prefill).
- Rows shorter than k emit [0, 1, ..., row_len - 1, -1, ..., -1].
- Zero output-slot atomics; bitwise identical across runs and CUDA graph replays.

Algorithm overview (pure wave32 FlyDSL, <= 32 KB LDS):
- Short rows (`row_len <= k`): coalesced `v4i32` store of `[0..row_len-1, -1..]`.
- Pass 1: 11-bit monotonic fp16 histogram (2048 bins) with dedicated single-value
  bins for NaN (0), +inf (31), exact 0.0 (1024), and -inf (2047). Exact 0.0 and
  -inf accumulate in wave registers before a single LDS atomic, eliminating
  contention on tie-heavy ReLU indexer rows.
- Path B (common finite threshold bin with `bin_size <= 2000`):
  - Pass 2 streams the row in ascending index order using a 1-instruction fp32
    lower-bound reject `~(x < thresh_lo)` and a packed 3-bit ballot/mbcnt wave32
    prefix scan, storing `bin <= thresh_bin` candidates into LDS (`cand_idx`,
    `bin_desc`) in strictly ascending index order.
  - In-LDS exact 32-bit threshold refinement checks if all `bin_desc` share the
    same top 14 bits (~98% of rows): if so, a single 11-bit pass over bits 17..7
    isolates the exact threshold when `r1_cnt == 1` (else a 7-bit pass resolves
    the remaining bits); otherwise a general 11-11-10 pass runs in LDS.
  - In-LDS deterministic compaction writes the exact `k` winners in ascending
    index order via coalesced `v4i32` stores.
- Path A (exact single-value special bin: 0.0 / -inf / +inf / NaN) and Path C
  (adversarial finite bin with `bin_size > 2000`):
  - Path A already knows exact `ord_t`; Path C resolves exact 32-bit `ord_t` via
    global 11-11-10 radix histogram.
  - Deterministic streaming emit in ascending index order with early exit once
    `k` winners are emitted.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, fly, gpu, llvm
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, ptrtoint, range_constexpr
from flydsl.expr.typing import T

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_INT32_MIN = -2147483648  # 0x80000000
_F32_INF_BITS = 0x7F800000
_F32_NINF_BITS = -8388608  # 0xFF800000
_F32_NAN_ORD = 0x7FFFFFFF
_F32_NINF_ORD = -2139095041  # 0x807FFFFF = 0xFF800000 ^ 0x7FFFFFFF
_F32_NEG_MAX_BITS = -8388609  # 0xFF7FFFFF = -FLT_MAX

_BIN_NAN = 0
_BIN_PINF = 31
_BIN_ZERO = 1024
_BIN_NINF = 2047
_NUM_BINS = 2048


def _base_view(t: torch.Tensor) -> torch.Tensor:
    """Fixed shape to avoid recompilation as sequence lengths change."""
    return t.as_strided((1,), (1,))


def _shrui(a, b):
    return fx.Int32(arith.shrui(fx.Int32(a).ir_value(), fx.Int32(b).ir_value()))


def _ballot32(pred):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.ballot.i32", [pred.ir_value()], [], [])
    )


def _mbcnt_lo(mask, init=0):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32,
            "llvm.amdgcn.mbcnt.lo",
            [fx.Int32(mask).ir_value(), fx.Int32(init).ir_value()],
            [],
            [],
        )
    )


def _ctpop32(val):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.ctpop.i32", [fx.Int32(val).ir_value()], [], [])
    )


def _buf_base_i64(tensor):
    raw = extract_to_ir_values(tensor)[0]
    if str(raw.type).startswith(("!fly.ptr", "!llvm.ptr")):
        return fx.Int64(ptrtoint(tensor))
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    return fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)


def _make_bt(base_i64, num_records_bytes):
    pt = fx.PointerType.get(
        fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
    )
    view = fx.make_view(fx.inttoptr(pt, base_i64), fx.make_layout((0xFFFFFFFF,), (1,)))
    return fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)


def _raw_load_i32(bt, voff_bytes, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(bt))
    i32 = ir.IntegerType.get_signless(32)
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(res)


def _raw_load_v4i32(bt, voff_bytes, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(bt))
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


@flyc.jit
def _load_4_guarded(bt, base, row_len):
    """Use scalar loads for the final partial vector."""
    out = fx.make_rmem_tensor(4, fx.Int32)
    if base + fx.Int32(4) <= row_len:
        v = _raw_load_v4i32(bt, base * fx.Int32(4))
        for j in range_constexpr(4):
            out[j] = v[j]
    else:
        for j in range_constexpr(4):
            idx = base + fx.Int32(j)
            if idx < row_len:
                out[j] = _raw_load_i32(bt, idx * fx.Int32(4))
            else:
                out[j] = fx.Int32(0)
    return out


def _raw_store_v4i32(bt, voff_bytes, vec4, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(bt))
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _ord_signed_f32_from_bits(bits):
    """Map raw fp32 bit pattern (Int32) to signed Int32 preserving <, ==, >.

    -0.0 and +0.0 both map to 0. NaN maps to +0x7FFFFFFF (highest).
    """
    b = (bits == fx.Int32(_INT32_MIN)).select(fx.Int32(0), bits)
    ordered = b ^ ((b >> fx.Int32(31)) & fx.Int32(0x7FFFFFFF))
    is_nan = (b & fx.Int32(0x7FFFFFFF)) > fx.Int32(_F32_INF_BITS)
    return is_nan.select(fx.Int32(_F32_NAN_ORD), ordered)


def _bits_to_bin11_nonzero(bits):
    """Map fp32 bits other than signed zero and -inf to a bin."""
    abs_bits = bits & fx.Int32(0x7FFFFFFF)
    fval = bits.bitcast(fx.Float32)
    h = fval.to(fx.Float16).bitcast(fx.Int16).to(fx.Int32) & fx.Int32(0xFFFF)

    hp = fx.min(fx.max(h, fx.Int32(1)), fx.Int32(0x7BFF))
    bin_pos = ((hp ^ fx.Int32(0x7FFF)) & fx.Int32(0x7FFF)) >> fx.Int32(5)

    hn = fx.min(fx.max(h, fx.Int32(0x8001)), fx.Int32(0xFBFF))
    bin_neg = (hn >> fx.Int32(5)) + fx.Int32(1)

    b = (bits < fx.Int32(0)).select(bin_neg, bin_pos)
    b = (bits == fx.Int32(_F32_INF_BITS)).select(fx.Int32(_BIN_PINF), b)
    b = (abs_bits > fx.Int32(_F32_INF_BITS)).select(fx.Int32(_BIN_NAN), b)
    return b


def _bits_to_bin11(bits):
    """Full monotonic 11-bit bin mapping in [0, 2047] (smaller bin == larger float)."""
    abs_bits = bits & fx.Int32(0x7FFFFFFF)
    b = _bits_to_bin11_nonzero(bits)
    b = (abs_bits == fx.Int32(0)).select(fx.Int32(_BIN_ZERO), b)
    b = (bits == fx.Int32(_F32_NINF_BITS)).select(fx.Int32(_BIN_NINF), b)
    return b


def _thresh_bin_lower_f32(thresh_bin):
    """Sound fp32 lower bound for a finite `thresh_bin` in [32, 1023] U [1025, 2016].

    If x < bound, its bin is strictly greater than thresh_bin.
    """
    desc16_max = (thresh_bin << fx.Int32(5)) | fx.Int32(31)
    h_pos_min = (desc16_max ^ fx.Int32(0x7FFF)) & fx.Int32(0x7FFF)
    h_pos_safe = fx.max(h_pos_min - fx.Int32(1), fx.Int32(0))
    f_pos = h_pos_safe.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32)

    h_neg_max = ((thresh_bin - fx.Int32(1)) << fx.Int32(5)) | fx.Int32(31)
    h_neg_safe = fx.min(h_neg_max + fx.Int32(1), fx.Int32(0xFBFF))
    f_neg = h_neg_safe.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32)
    f_neg = (thresh_bin >= fx.Int32(2016)).select(
        fx.Int32(_F32_NEG_MAX_BITS).bitcast(fx.Float32), f_neg
    )
    return (thresh_bin > fx.Int32(_BIN_ZERO)).select(f_neg, f_pos)


def _wave32_incl_scan_i32(val, lane, max_lanes: int = 32):
    """Wave32 inclusive prefix sum using ds_bpermute (gfx11 & gfx12 portable)."""
    v = fx.Int32(val)
    shift = 1
    while shift < max_lanes:
        src = (lane >= fx.Int32(shift)).select(lane - fx.Int32(shift), lane)
        rem = fx.Int32(fx.rocdl.ds_bpermute(T.i32, src * fx.Int32(4), v))
        v = (lane >= fx.Int32(shift)).select(v + rem, v)
        shift *= 2
    return v


@flyc.jit
def _block_excl_scan_i32(
    val, lds_wave, wave_off, lane, wave, num_waves: fx.Constexpr[int]
):
    """Block-wide exclusive prefix sum of Int32 across wave32 workgroup."""
    v = fx.Int32(val)
    incl = _wave32_incl_scan_i32(v, lane, 32)
    if lane == fx.Int32(31):
        lds_wave[wave_off + wave] = incl
    gpu.barrier()
    has_w = lane < fx.Int32(num_waves)
    wv = has_w.select(lds_wave[wave_off + has_w.select(lane, fx.Int32(0))], fx.Int32(0))
    w_incl = _wave32_incl_scan_i32(wv, lane, num_waves)
    w_excl = w_incl - wv
    wave_prefix = fx.Int32(fx.rocdl.readlane(T.i32, w_excl, wave))
    block_total = fx.Int32(fx.rocdl.readlane(T.i32, w_incl, fx.Int32(num_waves - 1)))
    return wave_prefix + incl - v, block_total


@flyc.jit
def _block_excl_scan_bit(
    pred, lds_wave, wave_off, lane, wave, num_waves: fx.Constexpr[int]
):
    """Exclusive prefix sum of predicate via ballot and mbcnt."""
    mask = _ballot32(pred)
    w_excl_lane = _mbcnt_lo(mask, 0)
    w_tot = _ctpop32(mask)
    if lane == fx.Int32(0):
        lds_wave[wave_off + wave] = w_tot
    gpu.barrier()
    has_w = lane < fx.Int32(num_waves)
    wv = has_w.select(lds_wave[wave_off + has_w.select(lane, fx.Int32(0))], fx.Int32(0))
    w_incl = _wave32_incl_scan_i32(wv, lane, num_waves)
    w_excl = w_incl - wv
    wave_prefix = fx.Int32(fx.rocdl.readlane(T.i32, w_excl, wave))
    block_total = fx.Int32(fx.rocdl.readlane(T.i32, w_incl, fx.Int32(num_waves - 1)))
    return wave_prefix + w_excl_lane, block_total


@flyc.jit
def _block_excl_scan_small4(
    cnt, lds_wave, wave_off, lane, wave, num_waves: fx.Constexpr[int]
):
    """Block-wide exclusive prefix sum of an integer in [0, 4] via 3-bit ballot."""
    m0 = _ballot32((cnt & fx.Int32(1)) != fx.Int32(0))
    m1 = _ballot32((cnt & fx.Int32(2)) != fx.Int32(0))
    m2 = _ballot32((cnt & fx.Int32(4)) != fx.Int32(0))
    w_excl_lane = (
        _mbcnt_lo(m0, 0)
        + (_mbcnt_lo(m1, 0) << fx.Int32(1))
        + (_mbcnt_lo(m2, 0) << fx.Int32(2))
    )
    w_tot = _ctpop32(m0) + (_ctpop32(m1) << fx.Int32(1)) + (_ctpop32(m2) << fx.Int32(2))
    if lane == fx.Int32(0):
        lds_wave[wave_off + wave] = w_tot
    gpu.barrier()
    has_w = lane < fx.Int32(num_waves)
    wv = has_w.select(lds_wave[wave_off + has_w.select(lane, fx.Int32(0))], fx.Int32(0))
    w_incl = _wave32_incl_scan_i32(wv, lane, num_waves)
    w_excl = w_incl - wv
    wave_prefix = fx.Int32(fx.rocdl.readlane(T.i32, w_excl, wave))
    block_total = fx.Int32(fx.rocdl.readlane(T.i32, w_incl, fx.Int32(num_waves - 1)))
    return wave_prefix + w_excl_lane, block_total


@flyc.jit
def _block_excl_scan_pair_small4(
    c_cnt, e_cnt, lds_wave, wave_off, lane, wave, num_waves: fx.Constexpr[int]
):
    """Scan two counts in [0, 4] with one barrier."""
    cm0 = _ballot32((c_cnt & fx.Int32(1)) != fx.Int32(0))
    cm1 = _ballot32((c_cnt & fx.Int32(2)) != fx.Int32(0))
    cm2 = _ballot32((c_cnt & fx.Int32(4)) != fx.Int32(0))
    wc_excl = (
        _mbcnt_lo(cm0, 0)
        + (_mbcnt_lo(cm1, 0) << fx.Int32(1))
        + (_mbcnt_lo(cm2, 0) << fx.Int32(2))
    )
    wc_tot = (
        _ctpop32(cm0) + (_ctpop32(cm1) << fx.Int32(1)) + (_ctpop32(cm2) << fx.Int32(2))
    )

    em0 = _ballot32((e_cnt & fx.Int32(1)) != fx.Int32(0))
    em1 = _ballot32((e_cnt & fx.Int32(2)) != fx.Int32(0))
    em2 = _ballot32((e_cnt & fx.Int32(4)) != fx.Int32(0))
    we_excl = (
        _mbcnt_lo(em0, 0)
        + (_mbcnt_lo(em1, 0) << fx.Int32(1))
        + (_mbcnt_lo(em2, 0) << fx.Int32(2))
    )
    we_tot = (
        _ctpop32(em0) + (_ctpop32(em1) << fx.Int32(1)) + (_ctpop32(em2) << fx.Int32(2))
    )

    if lane == fx.Int32(0):
        lds_wave[wave_off + wave] = (we_tot << fx.Int32(16)) | wc_tot
    gpu.barrier()

    has_w = lane < fx.Int32(num_waves)
    wv = has_w.select(lds_wave[wave_off + has_w.select(lane, fx.Int32(0))], fx.Int32(0))
    w_incl = _wave32_incl_scan_i32(wv, lane, num_waves)
    w_excl = w_incl - wv
    w_pref = fx.Int32(fx.rocdl.readlane(T.i32, w_excl, wave))
    b_tot = fx.Int32(fx.rocdl.readlane(T.i32, w_incl, fx.Int32(num_waves - 1)))

    c_excl = (w_pref & fx.Int32(0xFFFF)) + wc_excl
    e_excl = _shrui(w_pref, 16) + we_excl
    return c_excl, e_excl, b_tot & fx.Int32(0xFFFF), _shrui(b_tot, 16)


@flyc.jit
def _find_threshold_in_hist(
    hist,
    lds_wave,
    lds_scalars,
    tid,
    lane,
    wave,
    num_bins: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    num_waves: fx.Constexpr[int],
    target_k,
    base_count,
):
    """Find the first bin whose cumulative count reaches target_k."""
    bins_per_thread = num_bins // threads
    b0 = tid * fx.Int32(bins_per_thread)
    vals = fx.make_rmem_tensor(bins_per_thread, fx.Int32)
    s = fx.Int32(0)
    for j in range_constexpr(bins_per_thread):
        hv = hist[b0 + fx.Int32(j)]
        vals[j] = hv
        s = s + hv
    excl, _ = _block_excl_scan_i32(s, lds_wave, fx.Int32(0), lane, wave, num_waves)
    running = base_count + excl
    for j in range_constexpr(bins_per_thread):
        hv = vals[j]
        nxt = running + hv
        if (running < target_k) & (nxt >= target_k):
            lds_scalars[0] = b0 + fx.Int32(j)
            lds_scalars[1] = running
            lds_scalars[2] = hv
        running = nxt
    gpu.barrier()
    return lds_scalars[0], lds_scalars[1], lds_scalars[2]


@functools.cache
def _build_stable_topk_kernel(
    TOPK: int,
    IS_PREFILL: bool,
    SEQLENS_IS_2D: bool,
    THREADS: int = 1024,
):
    assert TOPK > 0 and TOPK <= 2048 and TOPK % 4 == 0
    assert THREADS in (256, 512, 1024)
    WAVES = THREADS // 32
    VEC = 4
    CHUNK = THREADS * VEC
    MAX_BIN_CAND = 2000
    MAX_CAND = TOPK + MAX_BIN_CAND  # <= 4048 -> total LDS <= 32,704 bytes (<= 32 KB)

    @flyc.kernel
    def rdna_stable_topk(
        logits_t: fx.Tensor,
        aux0_t: fx.Tensor,  # prefill: row_starts; decode: seq_lens
        aux1_t: fx.Tensor,  # prefill: row_ends;   decode: unused
        out_t: fx.Tensor,
        stride0: fx.Int32,
        out_stride0: fx.Int32,
        max_cols: fx.Int32,
        next_n: fx.Int32,
    ):
        # Total LDS allocation is 32,704 bytes.
        shared = fx.SharedAllocator()
        hist = (
            shared.allocate(fx.Array[fx.Int32, _NUM_BINS, 16])
            .peek()
            .view(fx.make_layout(_NUM_BINS, 1))
        )
        hist_ptr = fx.get_iter(hist)
        cand_idx = (
            shared.allocate(fx.Array[fx.Int32, MAX_CAND, 16])
            .peek()
            .view(fx.make_layout(MAX_CAND, 1))
        )
        bin_desc = (
            shared.allocate(fx.Array[fx.Int32, MAX_BIN_CAND, 16])
            .peek()
            .view(fx.make_layout(MAX_BIN_CAND, 1))
        )
        wave_buf = (
            shared.allocate(fx.Array[fx.Int32, 64, 16])
            .peek()
            .view(fx.make_layout(64, 1))
        )
        scalars = (
            shared.allocate(fx.Array[fx.Int32, 16, 16])
            .peek()
            .view(fx.make_layout(16, 1))
        )

        row = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid >> fx.Int32(5)
        lane = tid & fx.Int32(31)

        aux0_bt = _make_bt(_buf_base_i64(aux0_t), fx.Int32(0x7FFFFFFF))

        if const_expr(IS_PREFILL):
            aux1_bt = _make_bt(_buf_base_i64(aux1_t), fx.Int32(0x7FFFFFFF))
            row_start = _raw_load_i32(aux0_bt, row * fx.Int32(4))
            row_end = _raw_load_i32(aux1_bt, row * fx.Int32(4))
            row_len = fx.max(row_end - row_start, fx.Int32(0))
        else:
            row_start = fx.Int32(0)
            if const_expr(SEQLENS_IS_2D):
                row_len = fx.max(_raw_load_i32(aux0_bt, row * fx.Int32(4)), fx.Int32(0))
            else:
                b_idx = row // next_n
                n_idx = row % next_n
                seq_len = (
                    _raw_load_i32(aux0_bt, b_idx * fx.Int32(4))
                    - next_n
                    + n_idx
                    + fx.Int32(1)
                )
                row_len = fx.max(seq_len, fx.Int32(0))
            row_len = fx.min(row_len, max_cols)

        out_base = _buf_base_i64(out_t) + fx.Int64(row) * fx.Int64(
            out_stride0
        ) * fx.Int64(4)
        out_bt = _make_bt(out_base, fx.Int32(TOPK * 4))

        # Fast path: row_len <= TOPK -> coalesced v4i32 store of [0..row_len-1, -1..]
        if row_len <= fx.Int32(TOPK):
            out_vecs = TOPK // 4
            v_it = tid
            while v_it < fx.Int32(out_vecs):
                base_c = v_it * fx.Int32(4)
                e0 = (base_c < row_len).select(base_c, fx.Int32(-1))
                e1 = (base_c + fx.Int32(1) < row_len).select(
                    base_c + fx.Int32(1), fx.Int32(-1)
                )
                e2 = (base_c + fx.Int32(2) < row_len).select(
                    base_c + fx.Int32(2), fx.Int32(-1)
                )
                e3 = (base_c + fx.Int32(3) < row_len).select(
                    base_c + fx.Int32(3), fx.Int32(-1)
                )
                _raw_store_v4i32(
                    out_bt,
                    base_c * fx.Int32(4),
                    fx.Vector.from_elements([e0, e1, e2, e3], fx.Int32),
                )
                v_it = v_it + fx.Int32(THREADS)
        else:
            logits_base = _buf_base_i64(logits_t) + (
                fx.Int64(row) * fx.Int64(stride0) + fx.Int64(row_start)
            ) * fx.Int64(4)
            logits_bt = _make_bt(logits_base, row_len * fx.Int32(4))

            # ------------------------------------------------------------------
            # Pass 1: 11-bit monotonic histogram (2048 bins)
            # ------------------------------------------------------------------
            for i in range_constexpr(_NUM_BINS // THREADS):
                hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
            if tid < fx.Int32(8):
                scalars[tid] = fx.Int32(0)
            gpu.barrier()

            zero_cnt = fx.Int32(0)
            ninf_cnt = fx.Int32(0)
            full_chunks_end = (row_len // fx.Int32(CHUNK)) * fx.Int32(CHUNK)

            chunk_start = fx.Int32(0)
            while chunk_start < full_chunks_end:
                base = chunk_start + tid * fx.Int32(VEC)
                v = _raw_load_v4i32(logits_bt, base * fx.Int32(4))
                for j in range_constexpr(VEC):
                    bits = v[j]
                    abs_bits = bits & fx.Int32(0x7FFFFFFF)
                    if abs_bits == fx.Int32(0):
                        zero_cnt = zero_cnt + fx.Int32(1)
                    elif bits == fx.Int32(_F32_NINF_BITS):
                        ninf_cnt = ninf_cnt + fx.Int32(1)
                    else:
                        b = _bits_to_bin11_nonzero(bits)
                        fx.atomic_add(hist_ptr + b, fx.Int32(1), syncscope="workgroup")
                chunk_start = chunk_start + fx.Int32(CHUNK)

            if full_chunks_end < row_len:
                base = full_chunks_end + tid * fx.Int32(VEC)
                v_tail = _load_4_guarded(logits_bt, base, row_len)
                for j in range_constexpr(VEC):
                    idx = base + fx.Int32(j)
                    if idx < row_len:
                        bits = v_tail[j]
                        abs_bits = bits & fx.Int32(0x7FFFFFFF)
                        if abs_bits == fx.Int32(0):
                            zero_cnt = zero_cnt + fx.Int32(1)
                        elif bits == fx.Int32(_F32_NINF_BITS):
                            ninf_cnt = ninf_cnt + fx.Int32(1)
                        else:
                            b = _bits_to_bin11_nonzero(bits)
                            fx.atomic_add(
                                hist_ptr + b, fx.Int32(1), syncscope="workgroup"
                            )

            for s in range_constexpr(5):
                zero_cnt = zero_cnt + zero_cnt.shuffle_xor(1 << s, 32)
                ninf_cnt = ninf_cnt + ninf_cnt.shuffle_xor(1 << s, 32)
            if lane == fx.Int32(0):
                if zero_cnt > fx.Int32(0):
                    fx.atomic_add(
                        hist_ptr + fx.Int32(_BIN_ZERO), zero_cnt, syncscope="workgroup"
                    )
                if ninf_cnt > fx.Int32(0):
                    fx.atomic_add(
                        hist_ptr + fx.Int32(_BIN_NINF), ninf_cnt, syncscope="workgroup"
                    )
            gpu.barrier()

            thresh_bin, count_gt_bin, bin_size = _find_threshold_in_hist(
                hist,
                wave_buf,
                scalars,
                tid,
                lane,
                wave,
                _NUM_BINS,
                THREADS,
                WAVES,
                fx.Int32(TOPK),
                fx.Int32(0),
            )
            is_exact_special = (
                (thresh_bin == fx.Int32(_BIN_ZERO))
                | (thresh_bin == fx.Int32(_BIN_NINF))
                | (thresh_bin == fx.Int32(_BIN_PINF))
                | (thresh_bin == fx.Int32(_BIN_NAN))
            )

            # ------------------------------------------------------------------
            # Path B: Ascending-order Pass 2 + fast 1-pass in-LDS refinement
            #         + LDS compaction + coalesced v4i32 store
            # ------------------------------------------------------------------
            if (~is_exact_special) & (bin_size <= fx.Int32(MAX_BIN_CAND)):
                thresh_lo = _thresh_bin_lower_f32(thresh_bin)
                cand_total = fx.Int32(0)
                bin_total = fx.Int32(0)
                toggle = fx.Int32(0)

                cs = fx.Int32(0)
                while cs < full_chunks_end:
                    base = cs + tid * fx.Int32(VEC)
                    v = _raw_load_v4i32(logits_bt, base * fx.Int32(4))

                    ic0 = fx.Int32(0)
                    ie0 = fx.Int32(0)
                    ic1 = fx.Int32(0)
                    ie1 = fx.Int32(0)
                    ic2 = fx.Int32(0)
                    ie2 = fx.Int32(0)
                    ic3 = fx.Int32(0)
                    ie3 = fx.Int32(0)

                    b0_bits = v[0]
                    if ~(b0_bits.bitcast(fx.Float32) < thresh_lo):
                        bb = _bits_to_bin11(b0_bits)
                        ic0 = (bb <= thresh_bin).select(fx.Int32(1), fx.Int32(0))
                        ie0 = (bb == thresh_bin).select(fx.Int32(1), fx.Int32(0))
                    b1_bits = v[1]
                    if ~(b1_bits.bitcast(fx.Float32) < thresh_lo):
                        bb = _bits_to_bin11(b1_bits)
                        ic1 = (bb <= thresh_bin).select(fx.Int32(1), fx.Int32(0))
                        ie1 = (bb == thresh_bin).select(fx.Int32(1), fx.Int32(0))
                    b2_bits = v[2]
                    if ~(b2_bits.bitcast(fx.Float32) < thresh_lo):
                        bb = _bits_to_bin11(b2_bits)
                        ic2 = (bb <= thresh_bin).select(fx.Int32(1), fx.Int32(0))
                        ie2 = (bb == thresh_bin).select(fx.Int32(1), fx.Int32(0))
                    b3_bits = v[3]
                    if ~(b3_bits.bitcast(fx.Float32) < thresh_lo):
                        bb = _bits_to_bin11(b3_bits)
                        ic3 = (bb <= thresh_bin).select(fx.Int32(1), fx.Int32(0))
                        ie3 = (bb == thresh_bin).select(fx.Int32(1), fx.Int32(0))

                    t_cand = ic0 + ic1 + ic2 + ic3
                    t_eq = ie0 + ie1 + ie2 + ie3

                    c_excl, e_excl, c_tot, e_tot = _block_excl_scan_pair_small4(
                        t_cand, t_eq, wave_buf, toggle * fx.Int32(32), lane, wave, WAVES
                    )
                    toggle = toggle ^ fx.Int32(1)

                    if t_cand > fx.Int32(0):
                        c_pos = cand_total + c_excl
                        e_pos = bin_total + e_excl
                        if ic0 != fx.Int32(0):
                            cand_idx[c_pos] = base | (ie0 << fx.Int32(31))
                            c_pos = c_pos + fx.Int32(1)
                            if ie0 != fx.Int32(0):
                                bin_desc[e_pos] = _ord_signed_f32_from_bits(
                                    b0_bits
                                ) ^ fx.Int32(0x7FFFFFFF)
                                e_pos = e_pos + fx.Int32(1)
                        if ic1 != fx.Int32(0):
                            cand_idx[c_pos] = (base + fx.Int32(1)) | (
                                ie1 << fx.Int32(31)
                            )
                            c_pos = c_pos + fx.Int32(1)
                            if ie1 != fx.Int32(0):
                                bin_desc[e_pos] = _ord_signed_f32_from_bits(
                                    b1_bits
                                ) ^ fx.Int32(0x7FFFFFFF)
                                e_pos = e_pos + fx.Int32(1)
                        if ic2 != fx.Int32(0):
                            cand_idx[c_pos] = (base + fx.Int32(2)) | (
                                ie2 << fx.Int32(31)
                            )
                            c_pos = c_pos + fx.Int32(1)
                            if ie2 != fx.Int32(0):
                                bin_desc[e_pos] = _ord_signed_f32_from_bits(
                                    b2_bits
                                ) ^ fx.Int32(0x7FFFFFFF)
                                e_pos = e_pos + fx.Int32(1)
                        if ic3 != fx.Int32(0):
                            cand_idx[c_pos] = (base + fx.Int32(3)) | (
                                ie3 << fx.Int32(31)
                            )
                            c_pos = c_pos + fx.Int32(1)
                            if ie3 != fx.Int32(0):
                                bin_desc[e_pos] = _ord_signed_f32_from_bits(
                                    b3_bits
                                ) ^ fx.Int32(0x7FFFFFFF)
                                e_pos = e_pos + fx.Int32(1)

                    cand_total = cand_total + c_tot
                    bin_total = bin_total + e_tot
                    cs = cs + fx.Int32(CHUNK)

                if full_chunks_end < row_len:
                    base = full_chunks_end + tid * fx.Int32(VEC)
                    vt = _load_4_guarded(logits_bt, base, row_len)
                    is_c_r = fx.make_rmem_tensor(VEC, fx.Int32)
                    is_e_r = fx.make_rmem_tensor(VEC, fx.Int32)
                    t_cand = fx.Int32(0)
                    t_eq = fx.Int32(0)
                    for j in range_constexpr(VEC):
                        idx = base + fx.Int32(j)
                        ic = fx.Int32(0)
                        ie = fx.Int32(0)
                        if idx < row_len:
                            bits = vt[j]
                            if ~(bits.bitcast(fx.Float32) < thresh_lo):
                                bb = _bits_to_bin11(bits)
                                ic = (bb <= thresh_bin).select(fx.Int32(1), fx.Int32(0))
                                ie = (bb == thresh_bin).select(fx.Int32(1), fx.Int32(0))
                        is_c_r[j] = ic
                        is_e_r[j] = ie
                        t_cand = t_cand + ic
                        t_eq = t_eq + ie
                    c_excl, e_excl, c_tot, e_tot = _block_excl_scan_pair_small4(
                        t_cand, t_eq, wave_buf, toggle * fx.Int32(32), lane, wave, WAVES
                    )
                    if t_cand > fx.Int32(0):
                        c_pos = cand_total + c_excl
                        e_pos = bin_total + e_excl
                        for j in range_constexpr(VEC):
                            if is_c_r[j] != fx.Int32(0):
                                ief = is_e_r[j]
                                cand_idx[c_pos] = (base + fx.Int32(j)) | (
                                    ief << fx.Int32(31)
                                )
                                c_pos = c_pos + fx.Int32(1)
                                if ief != fx.Int32(0):
                                    bin_desc[e_pos] = _ord_signed_f32_from_bits(
                                        vt[j]
                                    ) ^ fx.Int32(0x7FFFFFFF)
                                    e_pos = e_pos + fx.Int32(1)
                    cand_total = cand_total + c_tot
                    bin_total = bin_total + e_tot

                gpu.barrier()

                # Refine the threshold using exact 32-bit scores in LDS.
                rem_k = fx.Int32(TOPK) - count_gt_bin
                ord_t = fx.Int32(0)
                need_eq = fx.Int32(1)
                eq_cnt_t = fx.Int32(1)

                if bin_total == fx.Int32(1):
                    ord_t = bin_desc[fx.Int32(0)] ^ fx.Int32(0x7FFFFFFF)
                    need_eq = rem_k
                    eq_cnt_t = fx.Int32(1)
                else:
                    # Check for a shared 14-bit prefix.
                    ref_hi14 = _shrui(bin_desc[fx.Int32(0)], 18)
                    it = tid
                    while it < bin_total:
                        if _shrui(bin_desc[it], 18) != ref_hi14:
                            scalars[6] = fx.Int32(1)
                        it = it + fx.Int32(THREADS)
                    gpu.barrier()

                    if scalars[6] == fx.Int32(0):
                        # First refine using bits 17..7.
                        for i in range_constexpr(_NUM_BINS // THREADS):
                            hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                        gpu.barrier()
                        it = tid
                        while it < bin_total:
                            b11 = _shrui(bin_desc[it], 7) & fx.Int32(0x7FF)
                            fx.atomic_add(
                                hist_ptr + b11, fx.Int32(1), syncscope="workgroup"
                            )
                            it = it + fx.Int32(THREADS)
                        gpu.barrier()
                        r1_bin, r1_gt, r1_cnt = _find_threshold_in_hist(
                            hist,
                            wave_buf,
                            scalars,
                            tid,
                            lane,
                            wave,
                            _NUM_BINS,
                            THREADS,
                            WAVES,
                            rem_k,
                            fx.Int32(0),
                        )
                        pat = (ref_hi14 << fx.Int32(18)) | (r1_bin << fx.Int32(7))
                        pat_hi7 = _shrui(pat, 7)

                        if r1_cnt == fx.Int32(1):
                            # A unique match needs no further pass.
                            it = tid
                            while it < bin_total:
                                d = bin_desc[it]
                                if _shrui(d, 7) == pat_hi7:
                                    scalars[7] = d
                                it = it + fx.Int32(THREADS)
                            gpu.barrier()
                            ord_t = scalars[7] ^ fx.Int32(0x7FFFFFFF)
                            need_eq = rem_k - r1_gt
                            eq_cnt_t = fx.Int32(1)
                        else:
                            # Resolve bottom 7 bits (0..127 inside 1024-bin hist)
                            for i in range_constexpr(1024 // THREADS):
                                hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                            gpu.barrier()
                            it = tid
                            while it < bin_total:
                                d = bin_desc[it]
                                if _shrui(d, 7) == pat_hi7:
                                    fx.atomic_add(
                                        hist_ptr + (d & fx.Int32(0x7F)),
                                        fx.Int32(1),
                                        syncscope="workgroup",
                                    )
                                it = it + fx.Int32(THREADS)
                            gpu.barrier()
                            r2_bin, r2_gt, r2_eq_cnt = _find_threshold_in_hist(
                                hist,
                                wave_buf,
                                scalars,
                                tid,
                                lane,
                                wave,
                                1024,
                                THREADS,
                                WAVES,
                                rem_k,
                                r1_gt,
                            )
                            ord_t = (pat | r2_bin) ^ fx.Int32(0x7FFFFFFF)
                            need_eq = rem_k - r2_gt
                            eq_cnt_t = r2_eq_cnt
                    else:
                        # General 3-step (11-11-10) in-LDS refinement
                        for i in range_constexpr(_NUM_BINS // THREADS):
                            hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                        gpu.barrier()
                        it = tid
                        while it < bin_total:
                            fx.atomic_add(
                                hist_ptr + _shrui(bin_desc[it], 21),
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                            it = it + fx.Int32(THREADS)
                        gpu.barrier()
                        r0_bin, r0_gt, _ = _find_threshold_in_hist(
                            hist,
                            wave_buf,
                            scalars,
                            tid,
                            lane,
                            wave,
                            _NUM_BINS,
                            THREADS,
                            WAVES,
                            rem_k,
                            fx.Int32(0),
                        )
                        pat = r0_bin << fx.Int32(21)

                        for i in range_constexpr(_NUM_BINS // THREADS):
                            hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                        gpu.barrier()
                        it = tid
                        while it < bin_total:
                            d = bin_desc[it]
                            if _shrui(d, 21) == r0_bin:
                                fx.atomic_add(
                                    hist_ptr + (_shrui(d, 10) & fx.Int32(0x7FF)),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                            it = it + fx.Int32(THREADS)
                        gpu.barrier()
                        r1_bin, r1_gt, _ = _find_threshold_in_hist(
                            hist,
                            wave_buf,
                            scalars,
                            tid,
                            lane,
                            wave,
                            _NUM_BINS,
                            THREADS,
                            WAVES,
                            rem_k,
                            r0_gt,
                        )
                        pat = pat | (r1_bin << fx.Int32(10))

                        for i in range_constexpr(1024 // THREADS):
                            hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                        gpu.barrier()
                        pat_hi = _shrui(pat, 10)
                        it = tid
                        while it < bin_total:
                            d = bin_desc[it]
                            if _shrui(d, 10) == pat_hi:
                                fx.atomic_add(
                                    hist_ptr + (d & fx.Int32(0x3FF)),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                            it = it + fx.Int32(THREADS)
                        gpu.barrier()
                        r2_bin, r2_gt, r2_eq_cnt = _find_threshold_in_hist(
                            hist,
                            wave_buf,
                            scalars,
                            tid,
                            lane,
                            wave,
                            1024,
                            THREADS,
                            WAVES,
                            rem_k,
                            r1_gt,
                        )
                        ord_t = (pat | r2_bin) ^ fx.Int32(0x7FFFFFFF)
                        need_eq = rem_k - r2_gt
                        eq_cnt_t = r2_eq_cnt

                # In-LDS compaction into hist[0..TOPK-1] -> coalesced v4i32 global store
                bin_cur = fx.Int32(0)
                eq_cur = fx.Int32(0)
                out_cur = fx.Int32(0)
                c_base = fx.Int32(0)
                no_tie_split = eq_cnt_t <= need_eq
                while c_base < cand_total:
                    ci = c_base + tid
                    valid = ci < cand_total
                    raw = valid.select(
                        cand_idx[valid.select(ci, fx.Int32(0))], fx.Int32(0)
                    )
                    is_in_bin = valid & (raw < fx.Int32(0))
                    idx_val = raw & fx.Int32(0x7FFFFFFF)

                    b_excl, b_tot = _block_excl_scan_bit(
                        is_in_bin, wave_buf, fx.Int32(0), lane, wave, WAVES
                    )
                    b_slot = bin_cur + b_excl
                    d_val = is_in_bin.select(
                        bin_desc[is_in_bin.select(b_slot, fx.Int32(0))], fx.Int32(0)
                    )
                    o_val = d_val ^ fx.Int32(0x7FFFFFFF)
                    is_gt_t = is_in_bin.select(o_val > ord_t, valid)
                    is_eq_t = is_in_bin & (o_val == ord_t)

                    if no_tie_split:
                        is_sel = is_gt_t | is_eq_t
                        sel_excl, sel_tot = _block_excl_scan_bit(
                            is_sel, wave_buf, fx.Int32(32), lane, wave, WAVES
                        )
                        if is_sel:
                            hist[out_cur + sel_excl] = idx_val
                        out_cur = out_cur + sel_tot
                    else:
                        eq_excl, eq_tot = _block_excl_scan_bit(
                            is_eq_t, wave_buf, fx.Int32(32), lane, wave, WAVES
                        )
                        is_sel = is_gt_t | (is_eq_t & ((eq_cur + eq_excl) < need_eq))
                        sel_excl, sel_tot = _block_excl_scan_bit(
                            is_sel, wave_buf, fx.Int32(0), lane, wave, WAVES
                        )
                        if is_sel:
                            hist[out_cur + sel_excl] = idx_val
                        eq_cur = eq_cur + eq_tot
                        out_cur = out_cur + sel_tot
                        gpu.barrier()

                    bin_cur = bin_cur + b_tot
                    c_base = c_base + fx.Int32(THREADS)

                gpu.barrier()
                out_vecs = TOPK // 4
                v_it = tid
                while v_it < fx.Int32(out_vecs):
                    base_c = v_it * fx.Int32(4)
                    vec = fx.Vector.from_elements(
                        [
                            hist[base_c],
                            hist[base_c + fx.Int32(1)],
                            hist[base_c + fx.Int32(2)],
                            hist[base_c + fx.Int32(3)],
                        ],
                        fx.Int32,
                    )
                    _raw_store_v4i32(out_bt, base_c * fx.Int32(4), vec)
                    v_it = v_it + fx.Int32(THREADS)
            else:
                # ------------------------------------------------------------------
                # Path A (exact special bin: 0.0 / -inf / +inf / NaN)
                # OR Path C (adversarial finite bin with bin_size > MAX_BIN_CAND)
                # ------------------------------------------------------------------
                ord_t = fx.Int32(0)
                need_eq = fx.Int32(TOPK) - count_gt_bin
                if is_exact_special:
                    ord_t = (thresh_bin == fx.Int32(_BIN_ZERO)).select(
                        fx.Int32(0), ord_t
                    )
                    ord_t = (thresh_bin == fx.Int32(_BIN_NINF)).select(
                        fx.Int32(_F32_NINF_ORD), ord_t
                    )
                    ord_t = (thresh_bin == fx.Int32(_BIN_PINF)).select(
                        fx.Int32(_F32_INF_BITS), ord_t
                    )
                    ord_t = (thresh_bin == fx.Int32(_BIN_NAN)).select(
                        fx.Int32(_F32_NAN_ORD), ord_t
                    )
                else:
                    for i in range_constexpr(_NUM_BINS // THREADS):
                        hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                    gpu.barrier()
                    cs = fx.Int32(0)
                    while cs < row_len:
                        base = cs + tid * fx.Int32(VEC)
                        v = _load_4_guarded(logits_bt, base, row_len)
                        for j in range_constexpr(VEC):
                            if base + fx.Int32(j) < row_len:
                                d = _ord_signed_f32_from_bits(v[j]) ^ fx.Int32(
                                    0x7FFFFFFF
                                )
                                fx.atomic_add(
                                    hist_ptr + _shrui(d, 21),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                        cs = cs + fx.Int32(CHUNK)
                    gpu.barrier()
                    g0_bin, g0_gt, _ = _find_threshold_in_hist(
                        hist,
                        wave_buf,
                        scalars,
                        tid,
                        lane,
                        wave,
                        _NUM_BINS,
                        THREADS,
                        WAVES,
                        fx.Int32(TOPK),
                        fx.Int32(0),
                    )
                    gpat = g0_bin << fx.Int32(21)

                    for i in range_constexpr(_NUM_BINS // THREADS):
                        hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                    gpu.barrier()
                    cs = fx.Int32(0)
                    while cs < row_len:
                        base = cs + tid * fx.Int32(VEC)
                        v = _load_4_guarded(logits_bt, base, row_len)
                        for j in range_constexpr(VEC):
                            if base + fx.Int32(j) < row_len:
                                d = _ord_signed_f32_from_bits(v[j]) ^ fx.Int32(
                                    0x7FFFFFFF
                                )
                                if _shrui(d, 21) == g0_bin:
                                    fx.atomic_add(
                                        hist_ptr + (_shrui(d, 10) & fx.Int32(0x7FF)),
                                        fx.Int32(1),
                                        syncscope="workgroup",
                                    )
                        cs = cs + fx.Int32(CHUNK)
                    gpu.barrier()
                    g1_bin, g1_gt, _ = _find_threshold_in_hist(
                        hist,
                        wave_buf,
                        scalars,
                        tid,
                        lane,
                        wave,
                        _NUM_BINS,
                        THREADS,
                        WAVES,
                        fx.Int32(TOPK),
                        g0_gt,
                    )
                    gpat = gpat | (g1_bin << fx.Int32(10))

                    for i in range_constexpr(1024 // THREADS):
                        hist[tid + fx.Int32(i * THREADS)] = fx.Int32(0)
                    gpu.barrier()
                    gpat_hi = _shrui(gpat, 10)
                    cs = fx.Int32(0)
                    while cs < row_len:
                        base = cs + tid * fx.Int32(VEC)
                        v = _load_4_guarded(logits_bt, base, row_len)
                        for j in range_constexpr(VEC):
                            if base + fx.Int32(j) < row_len:
                                d = _ord_signed_f32_from_bits(v[j]) ^ fx.Int32(
                                    0x7FFFFFFF
                                )
                                if _shrui(d, 10) == gpat_hi:
                                    fx.atomic_add(
                                        hist_ptr + (d & fx.Int32(0x3FF)),
                                        fx.Int32(1),
                                        syncscope="workgroup",
                                    )
                        cs = cs + fx.Int32(CHUNK)
                    gpu.barrier()
                    g2_bin, g2_gt, _ = _find_threshold_in_hist(
                        hist,
                        wave_buf,
                        scalars,
                        tid,
                        lane,
                        wave,
                        1024,
                        THREADS,
                        WAVES,
                        fx.Int32(TOPK),
                        g1_gt,
                    )
                    ord_t = (gpat | g2_bin) ^ fx.Int32(0x7FFFFFFF)
                    need_eq = fx.Int32(TOPK) - g2_gt

                # Emit in index order until TOPK winners are found.
                eq_cur = fx.Int32(0)
                out_cur = fx.Int32(0)
                cs = fx.Int32(0)
                while (cs < row_len) & (out_cur < fx.Int32(TOPK)):
                    base = cs + tid * fx.Int32(VEC)
                    v = _load_4_guarded(logits_bt, base, row_len)

                    is_gt_r = fx.make_rmem_tensor(VEC, fx.Int32)
                    is_eq_r = fx.make_rmem_tensor(VEC, fx.Int32)
                    t_eq = fx.Int32(0)
                    for j in range_constexpr(VEC):
                        valid = (base + fx.Int32(j)) < row_len
                        o = _ord_signed_f32_from_bits(v[j])
                        ig = (valid & (o > ord_t)).select(fx.Int32(1), fx.Int32(0))
                        ie = (valid & (o == ord_t)).select(fx.Int32(1), fx.Int32(0))
                        is_gt_r[j] = ig
                        is_eq_r[j] = ie
                        t_eq = t_eq + ie

                    eq_excl, eq_tot = _block_excl_scan_small4(
                        t_eq, wave_buf, fx.Int32(0), lane, wave, WAVES
                    )
                    eq_pos = eq_cur + eq_excl
                    is_sel_r = fx.make_rmem_tensor(VEC, fx.Int32)
                    t_sel = fx.Int32(0)
                    for j in range_constexpr(VEC):
                        ie = is_eq_r[j]
                        take_eq = (ie != fx.Int32(0)) & (eq_pos < need_eq)
                        isel = ((is_gt_r[j] != fx.Int32(0)) | take_eq).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                        is_sel_r[j] = isel
                        t_sel = t_sel + isel
                        eq_pos = eq_pos + ie

                    sel_excl, sel_tot = _block_excl_scan_small4(
                        t_sel, wave_buf, fx.Int32(32), lane, wave, WAVES
                    )
                    if t_sel > fx.Int32(0):
                        opos = out_cur + sel_excl
                        for j in range_constexpr(VEC):
                            if is_sel_r[j] != fx.Int32(0):
                                hist[opos] = base + fx.Int32(j)
                                opos = opos + fx.Int32(1)

                    eq_cur = eq_cur + eq_tot
                    out_cur = out_cur + sel_tot
                    cs = cs + fx.Int32(CHUNK)

                gpu.barrier()
                out_vecs = TOPK // 4
                v_it = tid
                while v_it < fx.Int32(out_vecs):
                    base_c = v_it * fx.Int32(4)
                    vec = fx.Vector.from_elements(
                        [
                            hist[base_c],
                            hist[base_c + fx.Int32(1)],
                            hist[base_c + fx.Int32(2)],
                            hist[base_c + fx.Int32(3)],
                        ],
                        fx.Int32,
                    )
                    _raw_store_v4i32(out_bt, base_c * fx.Int32(4), vec)
                    v_it = v_it + fx.Int32(THREADS)

    @flyc.jit
    def run(
        logits_t: fx.Tensor,
        aux0_t: fx.Tensor,
        aux1_t: fx.Tensor,
        out_t: fx.Tensor,
        num_rows: fx.Int32,
        stride0: fx.Int32,
        out_stride0: fx.Int32,
        max_cols: fx.Int32,
        next_n: fx.Int32,
        stream: fx.Stream,
    ):
        rdna_stable_topk(
            logits_t, aux0_t, aux1_t, out_t, stride0, out_stride0, max_cols, next_n
        ).launch(grid=(num_rows,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, run)


def flydsl_stable_top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    top_k: int,
    *,
    threads: int = 1024,
) -> None:
    """Drop-in deterministic replacement for torch.ops._C.top_k_per_row_decode."""
    assert stride1 == 1, f"Expected unit column stride, got {stride1}"
    assert logits.dtype == torch.float32 and indices.dtype == torch.int32
    assert seq_lens.dtype == torch.int32
    if num_rows == 0:
        return
    seqlens_is_2d = seq_lens.numel() == num_rows
    seq_flat = seq_lens.reshape(-1).contiguous()
    launcher = _build_stable_topk_kernel(top_k, False, seqlens_is_2d, threads)
    launcher(
        _base_view(logits),
        _base_view(seq_flat),
        _base_view(seq_flat),
        _base_view(indices),
        int(num_rows),
        int(stride0),
        int(indices.stride(0)),
        int(logits.shape[1]),
        int(next_n),
        torch.cuda.current_stream(),
    )


def flydsl_stable_top_k_per_row_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    top_k: int,
    *,
    threads: int = 1024,
) -> None:
    """Drop-in deterministic replacement for torch.ops._C.top_k_per_row_prefill."""
    assert stride1 == 1, f"Expected unit column stride, got {stride1}"
    assert logits.dtype == torch.float32 and indices.dtype == torch.int32
    assert row_starts.dtype == torch.int32 and row_ends.dtype == torch.int32
    if num_rows == 0:
        return
    rs = row_starts.reshape(-1).contiguous()
    re = row_ends.reshape(-1).contiguous()
    launcher = _build_stable_topk_kernel(top_k, True, False, threads)
    launcher(
        _base_view(logits),
        _base_view(rs),
        _base_view(re),
        _base_view(indices),
        int(num_rows),
        int(stride0),
        int(indices.stride(0)),
        int(logits.shape[1]),
        1,
        torch.cuda.current_stream(),
    )
