# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 MXFP4 prefill with compact, expert-sorted activation slabs.

The sort omits masked routes and records the inverse permutation. W1 stores
each tile as contiguous 128-column slabs for W2. The final gather reduces
in the original top-10 order, including explicit zeros for masked routes.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd.flydsl_moe_common_gfx1151 import (
    _activate_hw,
    _lds_atomic_add_i32,
    _pack_bf16_pair,
    _perm,
    _shfl_up_i32,
    _wave32_any,
    _wmma_bf16_gfx11,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

logger = init_logger(__name__)

# E2M1 magnitude lookup tables (signed int32) for unified 256-scale v_perm_b32 decode.
_LO_ODD0 = 0xC0800000 - (1 << 32)
_LO_ODD1 = 0xC0804000 - (1 << 32)
_LO_EVEN0 = 0x40008000
_LO_EVEN1 = 0x4000C080
_E0_HI0, _E0_HI1, _E0_LO0, _E0_LO1 = 0x00000000, 0x01010000, 0x60402000, 0x4000C080
_E1_HI0, _E1_HI1, _E1_LO0, _E1_LO1 = (
    0x00000000,
    0x01010101,
    0xC0804000 - (1 << 32),
    0xC0804000 - (1 << 32),
)
_E253_HI0, _E253_HI1, _E253_LO0, _E253_LO1 = (
    0x7E7E7E00,
    0x7F7F7F7F,
    0xC0800000 - (1 << 32),
    0x80804000 - (1 << 32),
)
_E254_HI0, _E254_HI1, _E254_LO0, _E254_LO1 = (
    0x7F7F7E00,
    0x7F7F7F7F,
    0x40008000,
    0x80808080 - (1 << 32),
)
_E255_HI0, _E255_HI1, _E255_LO0, _E255_LO1 = (
    0x7F7F7F7F,
    0x7F7F7F7F,
    0x808080C0 - (1 << 32),
    0x80808080 - (1 << 32),
)

_NEG_2_LOG2E = -2.0 * math.log2(math.e)
_SLC_AUX = 2  # gfx11 slc: cache in L2, bypass MALL
_NT_AUX = 6  # gfx11 slc | dlc: streaming bypass
_MAX_BUF_BYTES = (1 << 31) - 1


def _raw_load_v4i32_soff(ptr, voff_bytes, soff_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _raw_load_v2i32_soff(ptr, voff_bytes, soff_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v2i32 = ir.VectorType.get([2], i32)
    res = llvm.call_intrinsic(
        v2i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=2, dtype=fx.Int32)


def _raw_load_i32_soff(ptr, voff_bytes, soff_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(res)


def _raw_store_v2i32_soff(ptr, voff_bytes, soff_bytes, vec2, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
        [
            vec2.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _raw_store_i32_soff(ptr, voff_bytes, soff_bytes, val_i32, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            fx.Int32(val_i32).ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _raw_store_f32_soff(ptr, voff_bytes, soff_bytes, val_f32, aux=_NT_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            val_f32.bitcast(fx.Int32).ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _raw_store_bf16_soff(ptr, voff_bytes, soff_bytes, val_bf16, aux=_SLC_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i16",
        [
            val_bf16.bitcast(fx.Int16).ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _e8m0_fast_lut(sb):
    h = sb >> fx.Int32(1)
    is_odd = (sb & fx.Int32(1)) != fx.Int32(0)
    hb0 = _perm(0, h, 0x0000000C)
    hi_tab0 = is_odd.select(hb0, _perm(h - fx.Int32(1), h, 0x0000040C))
    hp1 = h + fx.Int32(1)
    hi_tab1 = is_odd.select(_perm(0, hp1, 0x00000000), _perm(hp1, h, 0x04040000))
    lo_tab0 = is_odd.select(fx.Int32(_LO_ODD0), fx.Int32(_LO_EVEN0))
    lo_tab1 = is_odd.select(fx.Int32(_LO_ODD1), fx.Int32(_LO_EVEN1))
    return hi_tab0, hi_tab1, lo_tab0, lo_tab1


def _e8m0_patch_edge(sb, hi_tab0, hi_tab1, lo_tab0, lo_tab1):
    e0 = sb == fx.Int32(0)
    e1 = sb == fx.Int32(1)
    e253 = sb == fx.Int32(253)
    e254 = sb == fx.Int32(254)
    e255 = sb == fx.Int32(255)
    hi_tab0 = e0.select(
        fx.Int32(_E0_HI0),
        e1.select(
            fx.Int32(_E1_HI0),
            e253.select(
                fx.Int32(_E253_HI0),
                e254.select(
                    fx.Int32(_E254_HI0), e255.select(fx.Int32(_E255_HI0), hi_tab0)
                ),
            ),
        ),
    )
    hi_tab1 = e0.select(
        fx.Int32(_E0_HI1),
        e1.select(
            fx.Int32(_E1_HI1),
            e253.select(
                fx.Int32(_E253_HI1),
                e254.select(
                    fx.Int32(_E254_HI1), e255.select(fx.Int32(_E255_HI1), hi_tab1)
                ),
            ),
        ),
    )
    lo_tab0 = e0.select(
        fx.Int32(_E0_LO0),
        e1.select(
            fx.Int32(_E1_LO0),
            e253.select(
                fx.Int32(_E253_LO0),
                e254.select(
                    fx.Int32(_E254_LO0), e255.select(fx.Int32(_E255_LO0), lo_tab0)
                ),
            ),
        ),
    )
    lo_tab1 = e0.select(
        fx.Int32(_E0_LO1),
        e1.select(
            fx.Int32(_E1_LO1),
            e253.select(
                fx.Int32(_E253_LO1),
                e254.select(
                    fx.Int32(_E254_LO1), e255.select(fx.Int32(_E255_LO1), lo_tab1)
                ),
            ),
        ),
    )
    return hi_tab0, hi_tab1, lo_tab0, lo_tab1


@functools.cache
def _build_compact_sort_3pass(
    NUM_EXPERTS: int = 512, TOPK: int = 10, BM: int = 128, GROUPS: int = 32
):
    assert NUM_EXPERTS == 512 and GROUPS in (16, 32, 64)
    THREADS_P1 = 256
    THREADS_P2 = 512
    WAVES_P2 = 16

    @flyc.kernel
    def p1_hist(ids: fx.Tensor, part_counts: fx.Tensor, routes: fx.Int32):
        idp, pcp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (ids, part_counts)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, 512, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((512,), (1,)))

        tid = fx.thread_idx.x
        gid = fx.block_idx.x
        smem[tid] = fx.Int32(0)
        smem[tid + fx.Int32(256)] = fx.Int32(0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        chunk = (routes + fx.Int32(GROUPS - 1)) // fx.Int32(GROUPS)
        start = gid * chunk
        end_raw = start + chunk
        end = (end_raw < routes).select(end_raw, routes)

        for idx in range(start + tid, end, THREADS_P1):
            e = _raw_load_i32_soff(idp, idx * fx.Int32(4), 0, 0)
            if (e >= fx.Int32(0)) & (e < fx.Int32(NUM_EXPERTS)):
                _lds_atomic_add_i32(smem_ptr, e, fx.Int32(1))
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        base_out = gid * fx.Int32(512)
        _raw_store_i32_soff(pcp, (base_out + tid) * fx.Int32(4), 0, smem[tid], 0)
        _raw_store_i32_soff(
            pcp,
            (base_out + tid + fx.Int32(256)) * fx.Int32(4),
            0,
            smem[tid + fx.Int32(256)],
            0,
        )

    @flyc.kernel
    def p2_prefix_plan(
        part_counts: fx.Tensor,
        part_offsets: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        num_tiles: fx.Tensor,
    ):
        pcp, pop, mp, op, np = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (part_counts, part_offsets, tile_meta, tile_off, num_tiles)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, 32, 16]).peek()
        smem = smem_arr.view(fx.make_layout((32,), (1,)))

        tid = fx.thread_idx.x
        wave = tid >> fx.Int32(5)
        lane = tid & fx.Int32(31)

        running = fx.Int32(0)
        p_regs = []
        for g in range_constexpr(GROUPS):
            c_g = _raw_load_i32_soff(pcp, (fx.Int32(g * 512) + tid) * fx.Int32(4), 0, 0)
            p_regs.append(running)
            running = running + c_g
        c = running
        t1 = (c + fx.Int32(BM - 1)) // fx.Int32(BM)

        sr, st = c, t1
        for d in range_constexpr(5):
            step = 1 << d
            ur = _shfl_up_i32(sr, step)
            ut = _shfl_up_i32(st, step)
            sr = (lane >= fx.Int32(step)).select(sr + ur, sr)
            st = (lane >= fx.Int32(step)).select(st + ut, st)

        if lane == fx.Int32(31):
            smem[wave] = sr
            smem[fx.Int32(16) + wave] = st
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if wave == fx.Int32(0):
            wr = (lane < fx.Int32(WAVES_P2)).select(
                smem[lane & fx.Int32(15)], fx.Int32(0)
            )
            wt = (lane < fx.Int32(WAVES_P2)).select(
                smem[fx.Int32(16) + (lane & fx.Int32(15))], fx.Int32(0)
            )
            for d in range_constexpr(4):
                step = 1 << d
                ur = _shfl_up_i32(wr, step)
                ut = _shfl_up_i32(wt, step)
                wr = (lane >= fx.Int32(step)).select(wr + ur, wr)
                wt = (lane >= fx.Int32(step)).select(wt + ut, wt)
            if lane < fx.Int32(WAVES_P2):
                smem[lane] = wr
                smem[fx.Int32(16) + lane] = wt
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        wb_r = (wave > fx.Int32(0)).select(smem[wave - fx.Int32(1)], fx.Int32(0))
        wb_t = (wave > fx.Int32(0)).select(
            smem[fx.Int32(16) + wave - fx.Int32(1)], fx.Int32(0)
        )
        exc_r = wb_r + sr - c
        exc_t = wb_t + st - t1

        for g in range_constexpr(GROUPS):
            _raw_store_i32_soff(
                pop, (fx.Int32(g * 512) + tid) * fx.Int32(4), 0, exc_r + p_regs[g], 0
            )

        if c > fx.Int32(0):
            for k in range(t1):
                b = exc_t + k
                rem = c - k * fx.Int32(BM)
                cnt = (rem < fx.Int32(BM)).select(rem, fx.Int32(BM))
                _raw_store_i32_soff(
                    mp, b * fx.Int32(4), 0, (tid << fx.Int32(16)) | cnt, 0
                )
                _raw_store_i32_soff(op, b * fx.Int32(4), 0, exc_r + k * fx.Int32(BM), 0)

        if tid == fx.Int32(511):
            _raw_store_i32_soff(np, 0, 0, exc_t + t1, 0)

    @flyc.kernel
    def p3_scatter(
        ids: fx.Tensor,
        wts: fx.Tensor,
        part_offsets: fx.Tensor,
        sorted_tok: fx.Tensor,
        sorted_wt: fx.Tensor,
        inv_pos: fx.Tensor,
        routes: fx.Int32,
    ):
        idp, wtp, pop, stokp, swtp, invp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (ids, wts, part_offsets, sorted_tok, sorted_wt, inv_pos)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, 512, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((512,), (1,)))

        tid = fx.thread_idx.x
        gid = fx.block_idx.x
        base_in = gid * fx.Int32(512)
        smem[tid] = _raw_load_i32_soff(pop, (base_in + tid) * fx.Int32(4), 0, 0)
        smem[tid + fx.Int32(256)] = _raw_load_i32_soff(
            pop, (base_in + tid + fx.Int32(256)) * fx.Int32(4), 0, 0
        )
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        chunk = (routes + fx.Int32(GROUPS - 1)) // fx.Int32(GROUPS)
        start = gid * chunk
        end_raw = start + chunk
        end = (end_raw < routes).select(end_raw, routes)

        for idx in range(start + tid, end, THREADS_P1):
            e = _raw_load_i32_soff(idp, idx * fx.Int32(4), 0, 0)
            if (e >= fx.Int32(0)) & (e < fx.Int32(NUM_EXPERTS)):
                pos = _lds_atomic_add_i32(smem_ptr, e, fx.Int32(1))
                w_bits = _raw_load_i32_soff(wtp, idx * fx.Int32(4), 0, 0)
                _raw_store_i32_soff(
                    stokp, pos * fx.Int32(4), 0, idx // fx.Int32(TOPK), 0
                )
                _raw_store_i32_soff(swtp, pos * fx.Int32(4), 0, w_bits, 0)
                _raw_store_i32_soff(invp, idx * fx.Int32(4), 0, pos, 0)
            else:
                _raw_store_i32_soff(invp, idx * fx.Int32(4), 0, fx.Int32(-1), 0)

    @flyc.jit
    def go_p1(
        ids: fx.Tensor, part_counts: fx.Tensor, routes: fx.Int32, stream: fx.Stream
    ):
        p1_hist(ids, part_counts, routes).launch(
            grid=(GROUPS,), block=(THREADS_P1,), stream=stream
        )

    @flyc.jit
    def go_p2(
        part_counts: fx.Tensor,
        part_offsets: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        num_tiles: fx.Tensor,
        stream: fx.Stream,
    ):
        p2_prefix_plan(
            part_counts, part_offsets, tile_meta, tile_off, num_tiles
        ).launch(grid=(1,), block=(THREADS_P2,), stream=stream)

    @flyc.jit
    def go_p3(
        ids: fx.Tensor,
        wts: fx.Tensor,
        part_offsets: fx.Tensor,
        sorted_tok: fx.Tensor,
        sorted_wt: fx.Tensor,
        inv_pos: fx.Tensor,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        p3_scatter(
            ids, wts, part_offsets, sorted_tok, sorted_wt, inv_pos, routes
        ).launch(grid=(GROUPS,), block=(THREADS_P1,), stream=stream)

    return (
        functools.partial(_run_compiled, go_p1),
        functools.partial(_run_compiled, go_p2),
        functools.partial(_run_compiled, go_p3),
    )


@functools.cache
def _build_w1_coop_slab(
    N: int = 4096,
    K: int = 768,
    K_LOAD: int = 128,
    EPI_AUX: int = _SLC_AUX,
    SWZ: int = 4,
):
    WM, MT, NT, BK = 2, 4, 2, 64
    BM, BN, THREADS = 128, 128, 256
    assert N % BN == 0 and K % BK == 0 and K % K_LOAD == 0
    STEPS = K // BK
    W_GROUP = K_LOAD // BK
    OUTER_STEPS = STEPS // W_GROUP
    N_TILES_GRID = N // BN
    ROW_DW = 32
    A_STAGE_DW = BM * ROW_DW
    B_STAGE_DW = BN * ROW_DW
    TOTAL_LDS_DW = A_STAGE_DW + B_STAGE_DW
    A_LD_TOTAL = 4
    A_ROWS_PER_ITER = 32
    S_ROW_BYTES = K // 32

    @flyc.kernel
    def w1_coop_slab(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        act_out: fx.Tensor,
        sorted_tok: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_c: fx.Float32,
    ):
        ap, wp, sp, op, stokp, metap, toffp, ntilep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, w, s, act_out, sorted_tok, tile_meta, tile_off, num_tiles)
        ]
        if const_expr(SWZ > 1):
            lin = fx.block_idx.y * fx.Int32(N_TILES_GRID) + fx.block_idx.x
            grp = lin // fx.Int32(SWZ * N_TILES_GRID)
            rem = lin % fx.Int32(SWZ * N_TILES_GRID)
            pid_n = rem // fx.Int32(SWZ)
            block = grp * fx.Int32(SWZ) + (rem % fx.Int32(SWZ))
        else:
            block = fx.block_idx.y
            pid_n = fx.block_idx.x
        ntiles = fx.rocdl.s_buffer_load(ntilep, 0)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        if block < ntiles:
            tid = fx.thread_idx.x
            wave = tid >> fx.Int32(5)
            lane = tid & fx.Int32(31)
            cc = lane & fx.Int32(15)
            half = lane >> fx.Int32(4)
            wm_id = wave >> fx.Int32(2)
            wn_id = wave & fx.Int32(3)
            cc_swz = cc & fx.Int32(7)

            meta = fx.rocdl.s_buffer_load(metap, block)
            expert = meta >> fx.Int32(16)
            r_len = meta & fx.Int32(0xFFFF)
            r_start = fx.rocdl.s_buffer_load(toffp, block)

            n_blk = pid_n * fx.Int32(BN)
            n_wave = wn_id * fx.Int32(NT * 16)

            ld_ar0 = tid >> fx.Int32(3)
            ld_ac0 = tid & fx.Int32(7)
            a_swz_col = (ld_ac0 ^ (ld_ar0 & fx.Int32(7))) * fx.Int32(4)
            a_lds_st_base = ld_ar0 * fx.Int32(ROW_DW) + a_swz_col
            a_g_offs = []
            for it in range_constexpr(A_LD_TOTAL):
                row_loc = ld_ar0 + fx.Int32(it * A_ROWS_PER_ITER)
                valid_r = row_loc < r_len
                pos_safe = valid_r.select(r_start + row_loc, fx.Int32(0))
                tok = _raw_load_i32_soff(stokp, pos_safe * fx.Int32(4), 0, 0)
                row_safe = valid_r.select(tok, fx.Int32(0))
                a_g_offs.append(row_safe * fx.Int32(K * 2) + ld_ac0 * fx.Int32(16))

            b_n0 = tid >> fx.Int32(1)
            b_k32 = tid & fx.Int32(1)
            b_swz_dws = [
                ((b_k32 * fx.Int32(4) + fx.Int32(wi)) ^ (b_n0 & fx.Int32(7)))
                * fx.Int32(4)
                for wi in range_constexpr(4)
            ]
            b_lds_row_base = fx.Int32(A_STAGE_DW) + b_n0 * fx.Int32(ROW_DW)
            e_n_blk = expert * fx.Int32(N) + n_blk
            w_g_off = (e_n_blk + b_n0) * fx.Int32(K // 2) + b_k32 * fx.Int32(16)
            s_g_off = (e_n_blk + b_n0) * fx.Int32(S_ROW_BYTES)

            a_rd_base = (wm_id * fx.Int32(16) + cc) * fx.Int32(ROW_DW)
            a_rd_m16 = cc * fx.Int32(ROW_DW)
            b_rd_base = fx.Int32(A_STAGE_DW) + (n_wave + cc) * fx.Int32(ROW_DW)
            b_rd_m16 = fx.Int32(A_STAGE_DW) + (wave * fx.Int32(16) + cc) * fx.Int32(
                ROW_DW
            )
            rd_swz_dws = [
                (fx.Int32(c) ^ cc_swz) * fx.Int32(4) for c in range_constexpr(8)
            ]

            accs = [
                [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                for _ in range(MT)
            ]
            for mt in range_constexpr(MT):
                for nt in range_constexpr(NT):
                    accs[mt][nt].fill(0)

            def issue_a(step, n_a_iters):
                k_b = step * fx.Int32(BK * 2)
                return [
                    _raw_load_v4i32_soff(ap, a_g_offs[it], k_b, 0)
                    for it in range_constexpr(n_a_iters)
                ]

            def store_a(a_regs, n_a_iters):
                for it in range_constexpr(n_a_iters):
                    fx.ptr_store(
                        a_regs[it],
                        smem_ptr
                        + (a_lds_st_base + fx.Int32(it * A_ROWS_PER_ITER * ROW_DW)),
                    )

            def issue_w_group(og_idx):
                k_b = og_idx * fx.Int32(K_LOAD // 2)
                return [
                    _raw_load_v4i32_soff(wp, w_g_off, k_b + fx.Int32(sub * 32), 0)
                    for sub in range_constexpr(W_GROUP)
                ]

            def issue_s_group(step0):
                k_s = (step0 >> fx.Int32(2)) * fx.Int32(8)
                return _raw_load_v2i32_soff(sp, s_g_off, k_s, 0)

            def decode_b(wv, sv, step):
                sub_s = step & fx.Int32(3)
                wsel = (sub_s & fx.Int32(2)) != fx.Int32(0)
                sh = ((sub_s & fx.Int32(1)) << fx.Int32(4)) + (b_k32 << fx.Int32(3))
                sb = (wsel.select(sv[1], sv[0]) >> sh) & fx.Int32(255)
                ht0, ht1, lt0, lt1 = _e8m0_fast_lut(sb)
                if _wave32_any((sb < fx.Int32(2)) | (sb > fx.Int32(252))):
                    ht0, ht1, lt0, lt1 = _e8m0_patch_edge(sb, ht0, ht1, lt0, lt1)
                for wi in range_constexpr(4):
                    w_val = wv[wi]
                    odd = w_val >> fx.Int32(4)
                    elems = []
                    for p in (
                        _perm(odd, w_val, 0x05010400),
                        _perm(odd, w_val, 0x07030602),
                    ):
                        m = p & fx.Int32(0x07070707)
                        s_lo = p & fx.Int32(0x08080808)
                        hi = (s_lo << fx.Int32(4)) | _perm(ht1, ht0, m)
                        lo = _perm(lt1, lt0, m)
                        elems.append(_perm(hi, lo, 0x05010400))
                        elems.append(_perm(hi, lo, 0x07030602))
                    fx.ptr_store(
                        fx.Vector.from_elements(elems, fx.Int32),
                        smem_ptr + (b_lds_row_base + b_swz_dws[wi]),
                    )

            def load_a_at(r_off, k16):
                o0 = r_off + rd_swz_dws[k16 * 2]
                o1 = r_off + rd_swz_dws[k16 * 2 + 1]
                return fx.Vector.from_elements(
                    [smem[o0 + fx.Int32(i)] for i in range_constexpr(4)]
                    + [smem[o1 + fx.Int32(i)] for i in range_constexpr(4)],
                    fx.Int32,
                )

            def load_a(mt, k16):
                return load_a_at(a_rd_base + fx.Int32(mt * WM * 16 * ROW_DW), k16)

            def load_b(nt, k16):
                return load_a_at(b_rd_base + fx.Int32(nt * 16 * ROW_DW), k16)

            def compute_bk_2x4(active_mt, skip_last_wm1):
                if const_expr(active_mt >= 2 and not skip_last_wm1):
                    a_slots = [load_a(0, 0), load_a(1, 0), None]
                    b_cur = [load_b(nt, 0) for nt in range_constexpr(NT)]
                    for k16 in range_constexpr(4):
                        for mt in range_constexpr(active_mt):
                            cur_s = (k16 * active_mt + mt) % 3
                            g_idx = k16 * active_mt + mt + 2
                            if const_expr(g_idx < 4 * active_mt):
                                a_slots[g_idx % 3] = load_a(
                                    g_idx % active_mt, g_idx // active_mt
                                )
                            for nt in range_constexpr(NT):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        a_slots[cur_s], b_cur[nt], accs[mt][nt].load()
                                    )
                                )
                                if const_expr(
                                    mt == active_mt - 1 and k16 + 1 < 4 and nt > 0
                                ):
                                    b_cur[nt - 1] = load_b(nt - 1, k16 + 1)
                                if const_expr(mt == 0 and k16 > 0 and nt == 0):
                                    b_cur[NT - 1] = load_b(NT - 1, k16)
                elif const_expr(skip_last_wm1):
                    for k16 in range_constexpr(4):
                        b_vs = [load_b(nt, k16) for nt in range_constexpr(NT)]
                        for mt in range_constexpr(active_mt - 1):
                            av = load_a(mt, k16)
                            for nt in range_constexpr(NT):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(av, b_vs[nt], accs[mt][nt].load())
                                )
                        if wm_id == fx.Int32(0):
                            av = load_a(active_mt - 1, k16)
                            for nt in range_constexpr(NT):
                                accs[active_mt - 1][nt].store(
                                    _wmma_bf16_gfx11(
                                        av, b_vs[nt], accs[active_mt - 1][nt].load()
                                    )
                                )
                else:
                    a_cur = load_a(0, 0)
                    b0_cur = load_b(0, 0)
                    b1_cur = load_b(1, 0)
                    for k16 in range_constexpr(4):
                        if const_expr(k16 + 1 < 4):
                            a_nxt = load_a(0, k16 + 1)
                            b0_nxt = load_b(0, k16 + 1)
                        accs[0][0].store(
                            _wmma_bf16_gfx11(a_cur, b0_cur, accs[0][0].load())
                        )
                        if const_expr(k16 + 1 < 4):
                            b1_nxt = load_b(1, k16 + 1)
                        accs[0][1].store(
                            _wmma_bf16_gfx11(a_cur, b1_cur, accs[0][1].load())
                        )
                        if const_expr(k16 + 1 < 4):
                            a_cur, b0_cur, b1_cur = a_nxt, b0_nxt, b1_nxt

            def compute_bk_1x8():
                a_cur = load_a_at(a_rd_m16, 0)
                b_cur = load_a_at(b_rd_m16, 0)
                for k16 in range_constexpr(4):
                    if const_expr(k16 + 1 < 4):
                        a_nxt = load_a_at(a_rd_m16, k16 + 1)
                        b_nxt = load_a_at(b_rd_m16, k16 + 1)
                    accs[0][0].store(_wmma_bf16_gfx11(a_cur, b_cur, accs[0][0].load()))
                    if const_expr(k16 + 1 < 4):
                        a_cur, b_cur = a_nxt, b_nxt

            def run_k_loop(active_mt, mode_1x8=False, skip_last_wm1=False):
                a_cur = issue_a(fx.Int32(0), active_mt)
                w_cur_g = issue_w_group(fx.Int32(0))
                s_cur = issue_s_group(fx.Int32(0))
                store_a(a_cur, active_mt)
                decode_b(w_cur_g[0], s_cur, fx.Int32(0))
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                w_buf = [fx.make_rmem_tensor(4, fx.Int32) for _ in range(W_GROUP)]
                for sub in range_constexpr(W_GROUP):
                    w_buf[sub].store(w_cur_g[sub])
                s_buf = fx.make_rmem_tensor(2, fx.Int32)
                s_buf.store(s_cur)

                for og in range(OUTER_STEPS):
                    base_s = og * fx.Int32(W_GROUP)
                    for sub in range_constexpr(W_GROUP - 1):
                        nxt_s = base_s + fx.Int32(sub + 1)
                        a_nxt = issue_a(nxt_s, active_mt)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(mode_1x8):
                            compute_bk_1x8()
                        else:
                            compute_bk_2x4(active_mt, skip_last_wm1)
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )
                        store_a(a_nxt, active_mt)
                        decode_b(w_buf[sub + 1].load(), s_buf.load(), nxt_s)
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )

                    has_nxt_og = og + fx.Int32(1) < fx.Int32(OUTER_STEPS)
                    nxt_og = has_nxt_og.select(
                        og + fx.Int32(1), fx.Int32(OUTER_STEPS - 1)
                    )
                    nxt_s0 = nxt_og * fx.Int32(W_GROUP)
                    a_nxt = issue_a(nxt_s0, active_mt)
                    w_nxt_g = issue_w_group(nxt_og)
                    need_s = (nxt_s0 & fx.Int32(3)) == fx.Int32(0)
                    s_nxt = issue_s_group(nxt_s0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(mode_1x8):
                        compute_bk_1x8()
                    else:
                        compute_bk_2x4(active_mt, skip_last_wm1)
                    if has_nxt_og:
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )
                        store_a(a_nxt, active_mt)
                        if const_expr(W_GROUP == 4):
                            s_buf.store(s_nxt)
                        else:
                            if need_s:
                                s_buf.store(s_nxt)
                        for k2 in range_constexpr(W_GROUP):
                            w_buf[k2].store(w_nxt_g[k2])
                        decode_b(w_buf[0].load(), s_buf.load(), nxt_s0)
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )

            soff_b = (r_start * fx.Int32(N) + pid_n * r_len * fx.Int32(BN)) * fx.Int32(
                2
            )

            if r_len <= fx.Int32(16):
                run_k_loop(1, mode_1x8=True)
                for j in range_constexpr(8):
                    row = fx.Int32(2 * j) + half
                    if row < r_len:
                        res = _activate_hw(accs[0][0][j], clamp, inv_clamp, neg_c)
                        c_loc = wave * fx.Int32(16) + cc
                        _raw_store_bf16_soff(
                            op,
                            (row * fx.Int32(BN) + c_loc) * fx.Int32(2),
                            soff_b,
                            res,
                            EPI_AUX,
                        )
            else:
                if r_len <= fx.Int32(32):
                    run_k_loop(1, False, False)
                elif r_len <= fx.Int32(48):
                    run_k_loop(2, False, True)
                elif r_len <= fx.Int32(64):
                    run_k_loop(2, False, False)
                elif r_len <= fx.Int32(80):
                    run_k_loop(3, False, True)
                elif r_len <= fx.Int32(96):
                    run_k_loop(3, False, False)
                elif r_len <= fx.Int32(112):
                    run_k_loop(4, False, True)
                else:
                    run_k_loop(4, False, False)

                for mt in range_constexpr(MT):
                    row_base = fx.Int32(mt * WM * 16) + wm_id * fx.Int32(16)
                    if row_base < r_len:
                        for j in range_constexpr(8):
                            row = row_base + fx.Int32(2 * j) + half
                            if row < r_len:
                                for nt in range_constexpr(NT):
                                    res = _activate_hw(
                                        accs[mt][nt][j], clamp, inv_clamp, neg_c
                                    )
                                    c_loc = n_wave + fx.Int32(nt * 16) + cc
                                    _raw_store_bf16_soff(
                                        op,
                                        (row * fx.Int32(BN) + c_loc) * fx.Int32(2),
                                        soff_b,
                                        res,
                                        EPI_AUX,
                                    )

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        act_out: fx.Tensor,
        sorted_tok: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_c: fx.Float32,
        grid_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        w1_coop_slab(
            a,
            w,
            s,
            act_out,
            sorted_tok,
            tile_meta,
            tile_off,
            num_tiles,
            clamp,
            inv_clamp,
            neg_c,
        ).launch(grid=(N_TILES_GRID, grid_blocks), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_w2_coop_slab(
    N: int = 768,
    K: int = 4096,
    A_AUX: int = _SLC_AUX,
    W_AUX: int = 0,
    EPI_AUX: int = _NT_AUX,
    SWZ: int = 4,
):
    WM, MT, NT, BK = 2, 4, 2, 64
    BM, BN, THREADS = 128, 128, 256
    assert N % BN == 0 and K % 256 == 0
    STEPS = K // BK
    W_GROUP = 4
    OUTER_STEPS = STEPS // W_GROUP
    N_TILES_GRID = N // BN
    ROW_DW = 32
    A_STAGE_DW = BM * ROW_DW
    B_STAGE_DW = BN * ROW_DW
    TOTAL_LDS_DW = A_STAGE_DW + B_STAGE_DW
    A_LD_TOTAL = 4
    A_ROWS_PER_ITER = 32
    S_ROW_BYTES = K // 32

    @flyc.kernel
    def w2_coop_slab(
        act_in: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        down_out: fx.Tensor,
        sorted_wt: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        num_tiles: fx.Tensor,
    ):
        ap, wp, sp, op, swtp, metap, toffp, ntilep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (act_in, w, s, down_out, sorted_wt, tile_meta, tile_off, num_tiles)
        ]
        if const_expr(SWZ > 1):
            lin = fx.block_idx.y * fx.Int32(N_TILES_GRID) + fx.block_idx.x
            grp = lin // fx.Int32(SWZ * N_TILES_GRID)
            rem = lin % fx.Int32(SWZ * N_TILES_GRID)
            pid_n = rem // fx.Int32(SWZ)
            block = grp * fx.Int32(SWZ) + (rem % fx.Int32(SWZ))
        else:
            block = fx.block_idx.y
            pid_n = fx.block_idx.x
        ntiles = fx.rocdl.s_buffer_load(ntilep, 0)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        if block < ntiles:
            tid = fx.thread_idx.x
            wave = tid >> fx.Int32(5)
            lane = tid & fx.Int32(31)
            cc = lane & fx.Int32(15)
            half = lane >> fx.Int32(4)
            wm_id = wave >> fx.Int32(2)
            wn_id = wave & fx.Int32(3)
            cc_swz = cc & fx.Int32(7)

            meta = fx.rocdl.s_buffer_load(metap, block)
            expert = meta >> fx.Int32(16)
            r_len = meta & fx.Int32(0xFFFF)
            r_start = fx.rocdl.s_buffer_load(toffp, block)

            n_blk = pid_n * fx.Int32(BN)
            n_wave = wn_id * fx.Int32(NT * 16)

            ld_ar0 = tid >> fx.Int32(3)
            ld_ac0 = tid & fx.Int32(7)
            a_swz_col = (ld_ac0 ^ (ld_ar0 & fx.Int32(7))) * fx.Int32(4)
            a_lds_st_base = ld_ar0 * fx.Int32(ROW_DW) + a_swz_col
            a_voffs = []
            for it in range_constexpr(A_LD_TOTAL):
                row_loc = ld_ar0 + fx.Int32(it * A_ROWS_PER_ITER)
                r_safe = (row_loc < r_len).select(row_loc, fx.Int32(0))
                a_voffs.append(r_safe * fx.Int32(256) + ld_ac0 * fx.Int32(16))

            b_n0 = tid >> fx.Int32(1)
            b_k32 = tid & fx.Int32(1)
            b_swz_dws = [
                ((b_k32 * fx.Int32(4) + fx.Int32(wi)) ^ (b_n0 & fx.Int32(7)))
                * fx.Int32(4)
                for wi in range_constexpr(4)
            ]
            b_lds_row_base = fx.Int32(A_STAGE_DW) + b_n0 * fx.Int32(ROW_DW)
            e_n_blk = expert * fx.Int32(N) + n_blk
            w_g_off = (e_n_blk + b_n0) * fx.Int32(K // 2) + b_k32 * fx.Int32(16)
            s_g_off = (e_n_blk + b_n0) * fx.Int32(S_ROW_BYTES)

            a_rd_base = (wm_id * fx.Int32(16) + cc) * fx.Int32(ROW_DW)
            a_rd_m16 = cc * fx.Int32(ROW_DW)
            b_rd_base = fx.Int32(A_STAGE_DW) + (n_wave + cc) * fx.Int32(ROW_DW)
            b_rd_m16 = fx.Int32(A_STAGE_DW) + (wave * fx.Int32(16) + cc) * fx.Int32(
                ROW_DW
            )
            rd_swz_dws = [
                (fx.Int32(c) ^ cc_swz) * fx.Int32(4) for c in range_constexpr(8)
            ]

            accs = [
                [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                for _ in range(MT)
            ]
            for mt in range_constexpr(MT):
                for nt in range_constexpr(NT):
                    accs[mt][nt].fill(0)

            def a_soff(step):
                return (
                    r_start * fx.Int32(K * 2)
                    + (step >> fx.Int32(1)) * r_len * fx.Int32(256)
                    + (step & fx.Int32(1)) * fx.Int32(128)
                )

            def issue_a(step, n_a_iters):
                sb = a_soff(step)
                return [
                    _raw_load_v4i32_soff(ap, a_voffs[it], sb, A_AUX)
                    for it in range_constexpr(n_a_iters)
                ]

            def store_a(a_regs, n_a_iters):
                for it in range_constexpr(n_a_iters):
                    fx.ptr_store(
                        a_regs[it],
                        smem_ptr
                        + (a_lds_st_base + fx.Int32(it * A_ROWS_PER_ITER * ROW_DW)),
                    )

            def issue_w_group(og_idx):
                k_b = og_idx * fx.Int32(128)
                return [
                    _raw_load_v4i32_soff(wp, w_g_off, k_b + fx.Int32(sub * 32), W_AUX)
                    for sub in range_constexpr(4)
                ]

            def issue_s_og(og_idx):
                return _raw_load_v2i32_soff(sp, s_g_off, og_idx * fx.Int32(8), W_AUX)

            def decode_b(wv, sv, sub_c):
                wsel = sub_c >= 2
                sh = ((sub_c & 1) << 4) + (b_k32 << fx.Int32(3))
                sb = ((sv[1] if const_expr(wsel) else sv[0]) >> sh) & fx.Int32(255)
                ht0, ht1, lt0, lt1 = _e8m0_fast_lut(sb)
                if _wave32_any((sb < fx.Int32(2)) | (sb > fx.Int32(252))):
                    ht0, ht1, lt0, lt1 = _e8m0_patch_edge(sb, ht0, ht1, lt0, lt1)
                for wi in range_constexpr(4):
                    w_val = wv[wi]
                    odd = w_val >> fx.Int32(4)
                    elems = []
                    for p in (
                        _perm(odd, w_val, 0x05010400),
                        _perm(odd, w_val, 0x07030602),
                    ):
                        m = p & fx.Int32(0x07070707)
                        s_lo = p & fx.Int32(0x08080808)
                        hi = (s_lo << fx.Int32(4)) | _perm(ht1, ht0, m)
                        lo = _perm(lt1, lt0, m)
                        elems.append(_perm(hi, lo, 0x05010400))
                        elems.append(_perm(hi, lo, 0x07030602))
                    fx.ptr_store(
                        fx.Vector.from_elements(elems, fx.Int32),
                        smem_ptr + (b_lds_row_base + b_swz_dws[wi]),
                    )

            def load_a_at(r_off, k16):
                o0 = r_off + rd_swz_dws[k16 * 2]
                o1 = r_off + rd_swz_dws[k16 * 2 + 1]
                return fx.Vector.from_elements(
                    [smem[o0 + fx.Int32(i)] for i in range_constexpr(4)]
                    + [smem[o1 + fx.Int32(i)] for i in range_constexpr(4)],
                    fx.Int32,
                )

            def load_a(mt, k16):
                return load_a_at(a_rd_base + fx.Int32(mt * WM * 16 * ROW_DW), k16)

            def load_b(nt, k16):
                return load_a_at(b_rd_base + fx.Int32(nt * 16 * ROW_DW), k16)

            def compute_bk_2x4(active_mt, skip_last_wm1):
                if const_expr(active_mt >= 2 and not skip_last_wm1):
                    a_slots = [load_a(0, 0), load_a(1, 0), None]
                    b_cur = [load_b(nt, 0) for nt in range_constexpr(NT)]
                    for k16 in range_constexpr(4):
                        for mt in range_constexpr(active_mt):
                            cur_s = (k16 * active_mt + mt) % 3
                            g_idx = k16 * active_mt + mt + 2
                            if const_expr(g_idx < 4 * active_mt):
                                a_slots[g_idx % 3] = load_a(
                                    g_idx % active_mt, g_idx // active_mt
                                )
                            for nt in range_constexpr(NT):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        a_slots[cur_s], b_cur[nt], accs[mt][nt].load()
                                    )
                                )
                                if const_expr(
                                    mt == active_mt - 1 and k16 + 1 < 4 and nt > 0
                                ):
                                    b_cur[nt - 1] = load_b(nt - 1, k16 + 1)
                                if const_expr(mt == 0 and k16 > 0 and nt == 0):
                                    b_cur[NT - 1] = load_b(NT - 1, k16)
                elif const_expr(skip_last_wm1):
                    for k16 in range_constexpr(4):
                        b_vs = [load_b(nt, k16) for nt in range_constexpr(NT)]
                        for mt in range_constexpr(active_mt - 1):
                            av = load_a(mt, k16)
                            for nt in range_constexpr(NT):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(av, b_vs[nt], accs[mt][nt].load())
                                )
                        if wm_id == fx.Int32(0):
                            av = load_a(active_mt - 1, k16)
                            for nt in range_constexpr(NT):
                                accs[active_mt - 1][nt].store(
                                    _wmma_bf16_gfx11(
                                        av, b_vs[nt], accs[active_mt - 1][nt].load()
                                    )
                                )
                else:
                    a_cur = load_a(0, 0)
                    b0_cur = load_b(0, 0)
                    b1_cur = load_b(1, 0)
                    for k16 in range_constexpr(4):
                        if const_expr(k16 + 1 < 4):
                            a_nxt = load_a(0, k16 + 1)
                            b0_nxt = load_b(0, k16 + 1)
                        accs[0][0].store(
                            _wmma_bf16_gfx11(a_cur, b0_cur, accs[0][0].load())
                        )
                        if const_expr(k16 + 1 < 4):
                            b1_nxt = load_b(1, k16 + 1)
                        accs[0][1].store(
                            _wmma_bf16_gfx11(a_cur, b1_cur, accs[0][1].load())
                        )
                        if const_expr(k16 + 1 < 4):
                            a_cur, b0_cur, b1_cur = a_nxt, b0_nxt, b1_nxt

            def compute_bk_1x8():
                a_cur = load_a_at(a_rd_m16, 0)
                b_cur = load_a_at(b_rd_m16, 0)
                for k16 in range_constexpr(4):
                    if const_expr(k16 + 1 < 4):
                        a_nxt = load_a_at(a_rd_m16, k16 + 1)
                        b_nxt = load_a_at(b_rd_m16, k16 + 1)
                    accs[0][0].store(_wmma_bf16_gfx11(a_cur, b_cur, accs[0][0].load()))
                    if const_expr(k16 + 1 < 4):
                        a_cur, b_cur = a_nxt, b_nxt

            def run_k_loop(active_mt, mode_1x8=False, skip_last_wm1=False):
                a_cur = issue_a(fx.Int32(0), active_mt)
                w0_g = issue_w_group(fx.Int32(0))
                s_cur = issue_s_og(fx.Int32(0))
                store_a(a_cur, active_mt)
                decode_b(w0_g[0], s_cur, 0)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                w_buf = [fx.make_rmem_tensor(4, fx.Int32) for _ in range(4)]
                for sub in range_constexpr(4):
                    w_buf[sub].store(w0_g[sub])
                s_buf = fx.make_rmem_tensor(2, fx.Int32)
                s_buf.store(s_cur)

                for og in range(OUTER_STEPS):
                    base_s = og * fx.Int32(4)
                    for sub in range_constexpr(3):
                        nxt_s = base_s + fx.Int32(sub + 1)
                        a_nxt = issue_a(nxt_s, active_mt)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(mode_1x8):
                            compute_bk_1x8()
                        else:
                            compute_bk_2x4(active_mt, skip_last_wm1)
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )
                        store_a(a_nxt, active_mt)
                        decode_b(w_buf[sub + 1].load(), s_buf.load(), sub + 1)
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )

                    has_nxt_og = og + fx.Int32(1) < fx.Int32(OUTER_STEPS)
                    nxt_og = has_nxt_og.select(
                        og + fx.Int32(1), fx.Int32(OUTER_STEPS - 1)
                    )
                    a_nxt = issue_a(nxt_og * fx.Int32(4), active_mt)
                    w_nxt_g = issue_w_group(nxt_og)
                    s_nxt = issue_s_og(nxt_og)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(mode_1x8):
                        compute_bk_1x8()
                    else:
                        compute_bk_2x4(active_mt, skip_last_wm1)
                    if has_nxt_og:
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )
                        store_a(a_nxt, active_mt)
                        s_buf.store(s_nxt)
                        for k2 in range_constexpr(4):
                            w_buf[k2].store(w_nxt_g[k2])
                        decode_b(w_buf[0].load(), s_buf.load(), 0)
                        fx.barrier(
                            address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                        )

            out_soff_b = (r_start * fx.Int32(N) + n_blk) * fx.Int32(4)

            if r_len <= fx.Int32(16):
                run_k_loop(1, mode_1x8=True)
                for j in range_constexpr(8):
                    row = fx.Int32(2 * j) + half
                    if row < r_len:
                        re = fx.Int32(2 * j)
                        ro = fx.Int32(2 * j + 1)
                        re_c = (re < r_len).select(r_start + re, fx.Int32(0))
                        ro_c = (ro < r_len).select(r_start + ro, fx.Int32(0))
                        wt = (half == fx.Int32(0)).select(
                            fx.rocdl.s_buffer_load(swtp, re_c).bitcast(fx.Float32),
                            fx.rocdl.s_buffer_load(swtp, ro_c).bitcast(fx.Float32),
                        )
                        c_loc = wave * fx.Int32(16) + cc
                        _raw_store_f32_soff(
                            op,
                            (row * fx.Int32(N) + c_loc) * fx.Int32(4),
                            out_soff_b,
                            accs[0][0][j] * wt,
                            EPI_AUX,
                        )
            else:
                if r_len <= fx.Int32(32):
                    run_k_loop(1, False, False)
                elif r_len <= fx.Int32(48):
                    run_k_loop(2, False, True)
                elif r_len <= fx.Int32(64):
                    run_k_loop(2, False, False)
                elif r_len <= fx.Int32(80):
                    run_k_loop(3, False, True)
                elif r_len <= fx.Int32(96):
                    run_k_loop(3, False, False)
                elif r_len <= fx.Int32(112):
                    run_k_loop(4, False, True)
                else:
                    run_k_loop(4, False, False)

                for mt in range_constexpr(MT):
                    row_base = fx.Int32(mt * WM * 16) + wm_id * fx.Int32(16)
                    if row_base < r_len:
                        for j in range_constexpr(8):
                            row = row_base + fx.Int32(2 * j) + half
                            if row < r_len:
                                re = row_base + fx.Int32(2 * j)
                                ro = row_base + fx.Int32(2 * j + 1)
                                re_c = (re < r_len).select(r_start + re, fx.Int32(0))
                                ro_c = (ro < r_len).select(r_start + ro, fx.Int32(0))
                                wt = (half == fx.Int32(0)).select(
                                    fx.rocdl.s_buffer_load(swtp, re_c).bitcast(
                                        fx.Float32
                                    ),
                                    fx.rocdl.s_buffer_load(swtp, ro_c).bitcast(
                                        fx.Float32
                                    ),
                                )
                                for nt in range_constexpr(NT):
                                    c_loc = n_wave + fx.Int32(nt * 16) + cc
                                    _raw_store_f32_soff(
                                        op,
                                        (row * fx.Int32(N) + c_loc) * fx.Int32(4),
                                        out_soff_b,
                                        accs[mt][nt][j] * wt,
                                        EPI_AUX,
                                    )

    @flyc.jit
    def go(
        act_in: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        down_out: fx.Tensor,
        sorted_wt: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        num_tiles: fx.Tensor,
        grid_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        w2_coop_slab(
            act_in, w, s, down_out, sorted_wt, tile_meta, tile_off, num_tiles
        ).launch(grid=(N_TILES_GRID, grid_blocks), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_sum_top10_gather(H: int = 768, AUX: int = _NT_AUX):
    assert H % 4 == 0
    THREADS = H // 4
    ROW_BYTES = H * 4

    @flyc.kernel
    def sum_top10_gather(down_sorted: fx.Tensor, inv_pos: fx.Tensor, out: fx.Tensor):
        dp, ip, op = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (down_sorted, inv_pos, out)
        ]
        t = fx.block_idx.x
        tid = fx.thread_idx.x
        z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)

        p_base = t * fx.Int32(10)
        ps = [
            fx.rocdl.s_buffer_load(ip, p_base + fx.Int32(k))
            for k in range_constexpr(10)
        ]
        voff_b = tid * fx.Int32(16)

        vs = []
        for k in range_constexpr(10):
            pk = ps[k]
            reg = fx.make_rmem_tensor(4, fx.Int32)
            reg.store(z4)
            if pk >= fx.Int32(0):
                reg.store(
                    _raw_load_v4i32_soff(dp, voff_b, pk * fx.Int32(ROW_BYTES), AUX)
                )
            vs.append(reg.load())

        acc = [fx.Float32(0.0) for _ in range(4)]
        for i in range_constexpr(4):
            v0, v4 = vs[i], vs[i + 4]
            if const_expr(i < 2):
                v8 = vs[i + 8]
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
        _raw_store_v2i32_soff(
            op,
            tid * fx.Int32(8),
            t * fx.Int32(H * 2),
            fx.Vector.from_elements([p0, p1], fx.Int32),
            0,
        )

    @flyc.jit
    def go(
        down_sorted: fx.Tensor,
        inv_pos: fx.Tensor,
        out: fx.Tensor,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        sum_top10_gather(down_sorted, inv_pos, out).launch(
            grid=(tokens,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def flydsl_prefill_sorted_experts(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
    output: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Complete exact sorted-route W1 + W2 + ordered top-10 sum for gfx1151 prefill.

    Returns None to fall back to the incumbent path for unsupported inputs.
    """
    tokens, hidden = x.shape
    num_experts, inter = w1.shape[0], w1.shape[1]
    topk = topk_ids.shape[1]
    routes = tokens * topk
    if (
        tokens <= 0
        or hidden != 768
        or inter != 4096
        or num_experts != 512
        or topk != 10
        or w1.shape != (512, 4096, 384)
        or s1.shape != (512, 4096, 24)
        or w2.shape != (512, 768, 2048)
        or s2.shape != (512, 768, 128)
        or topk_ids.shape != (tokens, topk)
        or topk_weights.shape != topk_ids.shape
        or not x.is_cuda
        or any(t.device != x.device for t in (w1, s1, w2, s2, topk_ids, topk_weights))
        or not (0.0 < clamp_scale < math.inf)
        or x.dtype != torch.bfloat16
        or w1.dtype != torch.uint8
        or s1.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or s2.dtype != torch.uint8
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
        or routes * inter * 2 > _MAX_BUF_BYTES
        or routes * hidden * 4 > _MAX_BUF_BYTES
    ):
        return None
    x = x.contiguous()
    if not (
        w1.is_contiguous()
        and s1.is_contiguous()
        and w2.is_contiguous()
        and s2.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and x.storage_offset() % 2 == 0
        and w1.storage_offset() % 4 == 0
        and s1.storage_offset() % 4 == 0
        and w2.storage_offset() % 4 == 0
        and s2.storage_offset() % 4 == 0
    ):
        return None

    if output is None:
        output = x.new_empty(x.shape)
    elif (
        output.device != x.device
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or output.numel() < x.numel()
        or output.storage_offset() % 2 != 0
    ):
        return None

    bm = 128
    swz = 4
    max_b = (routes + bm - 1) // bm + num_experts
    # A whole swizzle group keeps the tile mapping bijective.
    grid_blocks = ((max_b + swz - 1) // swz) * swz
    if grid_blocks > 65535:
        return None

    logger.info_once("Using gfx1151 sorted-route MXFP4 prefill")
    dev = x.device
    part_counts = torch.empty((32, num_experts), dtype=torch.int32, device=dev)
    part_offsets = torch.empty((32, num_experts), dtype=torch.int32, device=dev)
    sorted_tok = torch.empty((routes,), dtype=torch.int32, device=dev)
    sorted_wt = torch.empty((routes,), dtype=torch.float32, device=dev)
    inv_pos = torch.empty((routes,), dtype=torch.int32, device=dev)
    tile_meta = torch.empty((max_b,), dtype=torch.int32, device=dev)
    tile_off = torch.empty((max_b,), dtype=torch.int32, device=dev)
    num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    act_sorted = torch.empty((routes, inter), dtype=torch.bfloat16, device=dev)
    down_sorted = torch.empty((routes, hidden), dtype=torch.float32, device=dev)

    p1, p2, p3 = _build_compact_sort_3pass(num_experts, topk, bm, 32)
    fn_w1 = _build_w1_coop_slab(inter, hidden, 128, _SLC_AUX, swz)
    fn_w2 = _build_w2_coop_slab(hidden, inter, _SLC_AUX, 0, _NT_AUX, swz)
    fn_sum = _build_sum_top10_gather(hidden, _NT_AUX)

    stream = torch.cuda.current_stream()
    p1(topk_ids.view(-1), part_counts.view(-1), routes, stream)
    p2(
        part_counts.view(-1),
        part_offsets.view(-1),
        tile_meta,
        tile_off,
        num_tiles,
        stream,
    )
    p3(
        topk_ids.view(-1),
        topk_weights.view(-1).view(torch.int32),
        part_offsets.view(-1),
        sorted_tok,
        sorted_wt.view(torch.int32),
        inv_pos,
        routes,
        stream,
    )
    inv_clamp = 1.0 / float(clamp_scale)
    fn_w1(
        x.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        s1.view(-1).view(torch.int32),
        act_sorted.view(-1),
        sorted_tok,
        tile_meta,
        tile_off,
        num_tiles,
        float(clamp_scale),
        inv_clamp,
        _NEG_2_LOG2E * inv_clamp,
        grid_blocks,
        stream,
    )
    fn_w2(
        act_sorted.view(-1).view(torch.int32),
        w2.view(-1).view(torch.int32),
        s2.view(-1).view(torch.int32),
        down_sorted.view(-1),
        sorted_wt.view(torch.int32),
        tile_meta,
        tile_off,
        num_tiles,
        grid_blocks,
        stream,
    )
    fn_sum(
        down_sorted.view(-1).view(torch.int32),
        inv_pos,
        output.view(-1).view(torch.int32),
        tokens,
        stream,
    )
    return output
