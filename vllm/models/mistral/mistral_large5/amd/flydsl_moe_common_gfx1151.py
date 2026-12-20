# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL primitives and route sorting for gfx1151 MXFP4 experts."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

# E2M1 magnitude byte lookup tables for zero-multiply v_perm_b32 MXFP4 -> BF16 decode.
_SIGN_BYTES = 0x80808080 - (1 << 32)
_LO_ODD0 = 0xC0800000 - (1 << 32)
_LO_ODD1 = 0xC0804000 - (1 << 32)
_LO_EVEN0 = 0x40008000
_LO_EVEN1 = 0x4000C080
_HI_BASE_TAB0 = 0x3F3F3F00
_HI_BASE_TAB1 = 0x40404040

_NEG_2_LOG2E = -2.0 * math.log2(math.e)
_MAX_BUF_BYTES = (1 << 31) - 1


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _wave32_any(cond):
    """Wave-uniform boolean: True iff any active lane in wave32 has cond=True."""
    i32 = ir.IntegerType.get_signless(32)
    mask = llvm.call_intrinsic(
        i32, "llvm.amdgcn.ballot.i32", [fx.Boolean(cond).ir_value()], [], []
    )
    return fx.Int32(mask) != fx.Int32(0)


def _shfl_up_i32(val, offset: int, width: int = 32):
    res, _ = gpu.shuffle(
        fx.Int32(val).ir_value(),
        fx.Int32(offset).ir_value(),
        fx.Int32(width).ir_value(),
        gpu.ShuffleMode.UP,
    )
    return fx.Int32(res)


def _lds_atomic_add_i32(smem_ptr, idx, val):
    """Atomic add on LDS i32 element; returns previous value."""
    ptr_val = smem_ptr + idx
    if hasattr(ptr_val, "ir_value"):
        ptr_val = ptr_val.ir_value()
    p = fly.to_llvm_ptr(ptr_val, 3)
    old = llvm.atomicrmw(
        llvm.AtomicBinOp.add,
        p,
        fx.Int32(val).ir_value(),
        llvm.AtomicOrdering.monotonic,
    )
    return fx.Int32(old)


def _exp2_f32(x):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type, "llvm.exp2.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def _rcp_f32(x):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.rcp.f32",
            [fx.Float32(x).ir_value()],
            [],
            [],
        )
    )


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _raw_load_i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(res)


def _raw_store_v4i32(ptr, voff_bytes, vec4, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = fx.Int32(voff_bytes).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4.ir_value(), rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )


def _load_i32(ptr, off):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, fx.Int32)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(32), fx.Int32), view, frag)
    return frag.load()[0]


def _store_i32(ptr, off, val):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, fx.Int32)
    frag.store(fx.Vector.from_elements([fx.Int32(val)], fx.Int32))
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(32), fx.Int32), frag, view)


def _pack_bf16_pair(bf0, bf1):
    lo = bf0.bitcast(fx.Int16).to(fx.Int32) & 0xFFFF
    hi = bf1.bitcast(fx.Int16).to(fx.Int32) << 16
    return lo | hi


def _activate_hw(val, clamp, inv_clamp, neg_2log2e_inv_clamp):
    """Clamped squared ReLU with BF16 rounding as in scalar decode."""
    gate = val.to(fx.BFloat16).to(fx.Float32)
    gpos = (gate > fx.Float32(0.0)).select(gate, fx.Float32(0.0))
    e = _exp2_f32(gpos * neg_2log2e_inv_clamp)
    th = (fx.Float32(1.0) - e) * _rcp_f32(fx.Float32(1.0) + e)
    x = gpos * inv_clamp
    th_safe = (x < fx.Float32(0.0625)).select(x, th)
    clamped = (clamp * th_safe).to(fx.BFloat16).to(fx.Float32)
    return (clamped * clamped).to(fx.BFloat16)


def _make_mxfp4_perm_tables(sb):
    """Build the four E2M1 to BF16 lookup tables for 2 <= sb <= 252."""
    h = sb >> 1
    is_odd = (sb & 1) != 0
    hb0 = _perm(0, h, 0x0000000C)
    hi_tab0 = is_odd.select(hb0, _perm(h - 1, h, 0x0000040C))
    hp1 = h + 1
    hi_tab1 = is_odd.select(_perm(0, hp1, 0x00000000), _perm(hp1, h, 0x04040000))
    lo_tab0 = is_odd.select(fx.Int32(_LO_ODD0), fx.Int32(_LO_EVEN0))
    lo_tab1 = is_odd.select(fx.Int32(_LO_ODD1), fx.Int32(_LO_EVEN1))
    return hi_tab0, hi_tab1, lo_tab0, lo_tab1


def _decode_mxfp4_word_fast(w, hi_tab0, hi_tab1, lo_tab0, lo_tab1):
    """Decode eight E2M1 nibbles into four packed BF16 pairs."""
    odd = w >> 4
    out = []
    for p in (_perm(odd, w, 0x05010400), _perm(odd, w, 0x07030602)):
        m = p & 0x07070707
        s = (p << 4) & _SIGN_BYTES
        hi = _perm(hi_tab1, hi_tab0, m) | s
        lo = _perm(lo_tab1, lo_tab0, m)
        out.append(_perm(hi, lo, 0x05010400))
        out.append(_perm(hi, lo, 0x07030602))
    return out


def _decode_mxfp4_word_slow(w, scale_f32):
    """Use FP32 scaling for exponents outside the fast path."""
    odd = w >> 4
    out = []
    for p in (_perm(odd, w, 0x05010400), _perm(odd, w, 0x07030602)):
        m = p & 0x07070707
        s = (p << 4) & _SIGN_BYTES
        hi = _perm(_HI_BASE_TAB1, _HI_BASE_TAB0, m) | s
        lo = _perm(_LO_ODD1, _LO_ODD0, m)
        f0 = _perm(hi, lo, 0x04000C0C).bitcast(fx.Float32) * scale_f32
        f1 = _perm(hi, lo, 0x05010C0C).bitcast(fx.Float32) * scale_f32
        f2 = _perm(hi, lo, 0x06020C0C).bitcast(fx.Float32) * scale_f32
        f3 = _perm(hi, lo, 0x07030C0C).bitcast(fx.Float32) * scale_f32
        out.append(_pack_bf16_pair(f0.to(fx.BFloat16), f1.to(fx.BFloat16)))
        out.append(_pack_bf16_pair(f2.to(fx.BFloat16), f3.to(fx.BFloat16)))
    return out


def _wmma_bf16_gfx11(a, b, c):
    """Wave32 16x16x16 BF16 WMMA with FP32 accumulators."""
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out_ty = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out_ty, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _make_b_pair_gfx11(raw8, half):
    """Assemble duplicated-half gfx11 WMMA operands for k0..15 and k16..31."""
    b0 = []
    b1 = []
    for t in range_constexpr(8):
        d = raw8[t]
        od = d.shuffle_xor(16, 32)
        b0.append((half == 0).select(d, od))
        b1.append((half == 0).select(od, d))
    return (
        fx.Vector.from_elements(b0, fx.Int32),
        fx.Vector.from_elements(b1, fx.Int32),
    )


@functools.cache
def _build_compact_sort(NUM_EXPERTS: int, TILE_M: int):
    """Build single-WG 512-thread LDS compact expert-tile sorter.

    Produces a compact array of tiles `[0..num_tiles-1]`, eliminating all empty
    expert slots and splitting hot experts with `count > TILE_M` into balanced
    `TILE_M`-sized tiles. Padding routes (`expert < 0`) are grouped into tiles
    at the end with `expert = -1`.
    """
    assert NUM_EXPERTS == 512 and TILE_M >= 1
    THREADS = 512
    WAVES = THREADS // 32  # 16
    CNT_OFF = 0
    OFF_OFF = 516
    TSTART_OFF = 1032
    CUR_OFF = 1548
    WSUM_R_OFF = 2064
    WSUM_T_OFF = 2080
    TOTAL_LDS_DW = 2096

    @flyc.kernel
    def compact_sort_kernel(
        ids: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        routes: fx.Int32,
    ):
        idp, metap, toffp, srtp, ntilep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (ids, tile_meta, tile_off, sorted_routes, num_tiles)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32

        # 1. Zero histogram buckets 0..512.
        smem[CNT_OFF + tid] = fx.Int32(0)
        if tid == 0:
            smem[CNT_OFF + NUM_EXPERTS] = fx.Int32(0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # 2. Histogram all routes into LDS.
        for idx in range(tid, routes, THREADS):
            e = _load_i32(idp, idx)
            bucket = (e < 0).select(fx.Int32(NUM_EXPERTS), e)
            _lds_atomic_add_i32(smem_ptr, CNT_OFF + bucket, fx.Int32(1))
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # 3. Dual 512-wide exclusive prefix sum of `cnt[0..511]` and `tile_cnt[0..511]`.
        c = smem[CNT_OFF + tid]
        tc = (c + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)

        sr = c
        st = tc
        for d in range_constexpr(5):
            step = 1 << d
            up_r = _shfl_up_i32(sr, step)
            up_t = _shfl_up_i32(st, step)
            sr = (lane >= step).select(sr + up_r, sr)
            st = (lane >= step).select(st + up_t, st)

        if lane == 31:
            smem[WSUM_R_OFF + wave] = sr
            smem[WSUM_T_OFF + wave] = st
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if wave == 0:
            wr = (lane < WAVES).select(smem[WSUM_R_OFF + (lane % WAVES)], fx.Int32(0))
            wt = (lane < WAVES).select(smem[WSUM_T_OFF + (lane % WAVES)], fx.Int32(0))
            for d in range_constexpr(4):
                step = 1 << d
                up_r = _shfl_up_i32(wr, step)
                up_t = _shfl_up_i32(wt, step)
                wr = (lane >= step).select(wr + up_r, wr)
                wt = (lane >= step).select(wt + up_t, wt)
            if lane < WAVES:
                smem[WSUM_R_OFF + lane] = wr
                smem[WSUM_T_OFF + lane] = wt
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        wave_base_r = (wave > 0).select(smem[WSUM_R_OFF + wave - 1], fx.Int32(0))
        wave_base_t = (wave > 0).select(smem[WSUM_T_OFF + wave - 1], fx.Int32(0))
        exc_r = wave_base_r + sr - c
        exc_t = wave_base_t + st - tc

        smem[OFF_OFF + tid] = exc_r
        smem[TSTART_OFF + tid] = exc_t
        smem[CUR_OFF + tid] = exc_r

        if tid == NUM_EXPERTS - 1:
            tot_r = exc_r + c
            tot_t = exc_t + tc
            pad_c = smem[CNT_OFF + NUM_EXPERTS]
            pad_tc = (pad_c + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)
            smem[OFF_OFF + NUM_EXPERTS] = tot_r
            smem[TSTART_OFF + NUM_EXPERTS] = tot_t
            smem[CUR_OFF + NUM_EXPERTS] = tot_r
            _store_i32(ntilep, fx.Int32(0), tot_t + pad_tc)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # 4. Emit compact tile descriptors for active experts (and padding if any).
        if c > 0:
            for k in range(tc):
                t_idx = exc_t + k
                rem = c - k * fx.Int32(TILE_M)
                t_cnt = (rem < fx.Int32(TILE_M)).select(rem, fx.Int32(TILE_M))
                _store_i32(metap, t_idx, (tid << 16) | t_cnt)
                _store_i32(toffp, t_idx, exc_r + k * fx.Int32(TILE_M))

        if tid == 0:
            pad_c = smem[CNT_OFF + NUM_EXPERTS]
            if pad_c > 0:
                pad_tc = (pad_c + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)
                pad_base_r = smem[OFF_OFF + NUM_EXPERTS]
                pad_base_t = smem[TSTART_OFF + NUM_EXPERTS]
                for k in range(pad_tc):
                    t_idx = pad_base_t + k
                    rem = pad_c - k * fx.Int32(TILE_M)
                    t_cnt = (rem < fx.Int32(TILE_M)).select(rem, fx.Int32(TILE_M))
                    _store_i32(metap, t_idx, (fx.Int32(-1) << 16) | t_cnt)
                    _store_i32(toffp, t_idx, pad_base_r + k * fx.Int32(TILE_M))

        # 5. Scatter original route indices into sorted_routes.
        for idx in range(tid, routes, THREADS):
            e = _load_i32(idp, idx)
            bucket = (e < 0).select(fx.Int32(NUM_EXPERTS), e)
            pos = _lds_atomic_add_i32(smem_ptr, CUR_OFF + bucket, fx.Int32(1))
            _store_i32(srtp, pos, idx)

    @flyc.jit
    def go(
        ids: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        compact_sort_kernel(
            ids, tile_meta, tile_off, sorted_routes, num_tiles, routes
        ).launch(grid=(1,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def flydsl_compact_sort(
    topk_ids: torch.Tensor,
    tile_m: int,
    num_experts: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort routes into compact `tile_m`-capped expert tiles in a single WG."""
    routes = topk_ids.numel()
    dev = topk_ids.device
    tile_meta = torch.empty((routes,), dtype=torch.int32, device=dev)
    tile_off = torch.empty((routes,), dtype=torch.int32, device=dev)
    sorted_routes = torch.empty((routes,), dtype=torch.int32, device=dev)
    num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    fn = _build_compact_sort(num_experts, tile_m)
    fn(
        topk_ids.contiguous().view(-1),
        tile_meta,
        tile_off,
        sorted_routes,
        num_tiles,
        routes,
        torch.cuda.current_stream(),
    )
    return tile_meta, tile_off, sorted_routes, num_tiles


@functools.cache
def _build_sum_top10(H: int, LOAD_AUX: int):
    """Vectorized v4i32 bit-exact top-10 FP32 -> BF16 reduction matching torch.sum."""
    assert H % 4 == 0 and H <= 4096
    COLS4 = H // 4

    @flyc.kernel
    def sum_top10_v4(down: fx.Tensor, out: fx.Tensor):
        dp, op = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (down, out)]
        t = fx.block_idx.x
        c4 = fx.thread_idx.x
        base_b = (t * 10 * H + c4 * 4) * 4
        row_b = H * 4

        acc = [fx.Float32(0.0) for _ in range(4)]
        for i in range_constexpr(4):
            v0 = _raw_load_v4i32(dp, base_b + i * row_b, 0, LOAD_AUX)
            v4 = _raw_load_v4i32(dp, base_b + (i + 4) * row_b, 0, LOAD_AUX)
            if const_expr(i < 2):
                v8 = _raw_load_v4i32(dp, base_b + (i + 8) * row_b, 0, LOAD_AUX)
                for k in range_constexpr(4):
                    p = (v0[k].bitcast(fx.Float32) + v4[k].bitcast(fx.Float32)) + v8[
                        k
                    ].bitcast(fx.Float32)
                    acc[k] = acc[k] + p
            else:
                for k in range_constexpr(4):
                    p = v0[k].bitcast(fx.Float32) + v4[k].bitcast(fx.Float32)
                    acc[k] = acc[k] + p

        p0 = _pack_bf16_pair(acc[0].to(fx.BFloat16), acc[1].to(fx.BFloat16))
        p1 = _pack_bf16_pair(acc[2].to(fx.BFloat16), acc[3].to(fx.BFloat16))
        dst = t * (H // 2) + c4 * 2
        _store_i32(op, dst, p0)
        _store_i32(op, dst + 1, p1)

    @flyc.jit
    def go(down: fx.Tensor, out: fx.Tensor, tokens: fx.Int32, stream: fx.Stream):
        sum_top10_v4(down, out).launch(grid=(tokens,), block=(COLS4,), stream=stream)

    return functools.partial(_run_compiled, go)


def flydsl_sum_top10(
    down: torch.Tensor,
    tokens: int,
    hidden: int,
    output: torch.Tensor,
    *,
    load_aux: int = 0,
) -> bool:
    """Bit-exact vectorized top-10 FP32 -> BF16 reduction."""
    if (
        down.dtype != torch.float32
        or output.dtype != torch.bfloat16
        or not down.is_contiguous()
        or not output.is_contiguous()
        or down.nbytes > _MAX_BUF_BYTES
        or output.nbytes > _MAX_BUF_BYTES
        or hidden % 4 != 0
        or hidden > 4096
        or tokens <= 0
    ):
        return False
    fn = _build_sum_top10(hidden, load_aux)
    fn(
        down.view(-1).view(torch.int32),
        output.view(-1).view(torch.int32),
        tokens,
        torch.cuda.current_stream(),
    )
    return True
