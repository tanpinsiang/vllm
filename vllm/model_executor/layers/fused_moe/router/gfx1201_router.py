# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nano FP32 routing for gfx1201 with the checkpoint's BK512 reduction tree.

A workgroup computes 16 tokens by four experts. Each thread owns two
adjacent K columns and accumulates six products per column in FP32.
The reduction pairs K bits in order 0, 1, 2, 6, 5, 4, 3, 7, 8. Changing
this order can change top-10 selections even when logits are close.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_HI16_MASK = 0xFFFF0000 - (1 << 32)
_PERM_ID_LO = 0x76543210
_PERM_ID_HI = 0xFEDCBA98 - (1 << 32)


def _fma_f32(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32,
            "llvm.fma.f32",
            [a.ir_value(), b.ir_value(), c.ir_value()],
            [],
            [],
        )
    )


def _raw_load_i32(ptr, voff_bytes, imm_bytes: int = 0, aux: int = 0) -> fx.Int32:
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


def _raw_load_v2i32(ptr, voff_bytes, imm_bytes: int = 0, aux: int = 0) -> fx.Vector:
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v2i32 = ir.VectorType.get([2], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        v2i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=2, dtype=fx.Int32)


def _unpack_bf16x2(word: fx.Int32) -> tuple[fx.Float32, fx.Float32]:
    lo = (word << 16).bitcast(fx.Float32)
    hi = (word & _HI16_MASK).bitcast(fx.Float32)
    return lo, hi


def _dpp_xmask_add_poison(val: fx.Float32, mask: int) -> fx.Float32:
    """Use a poison old value so the lane-XOR add fuses into v_add_f32_dpp."""
    f32 = fx.Float32.ir_type
    poison = llvm.PoisonOp(f32).result
    ctrl = 0x160 | mask
    other = llvm.call_intrinsic(
        f32,
        "llvm.amdgcn.update.dpp.f32",
        [
            poison,
            val.ir_value(),
            fx.Int32(ctrl).ir_value(),
            fx.Int32(15).ir_value(),
            fx.Int32(15).ir_value(),
            fx.Boolean(True).ir_value(),
        ],
        [],
        [],
    )
    return val + fx.Float32(other)


def _permlanex16_swap_poison(val: fx.Float32) -> fx.Float32:
    """Exchange lane i <-> lane (i ^ 16) with poison `old`."""
    i32 = ir.IntegerType.get_signless(32)
    poison = llvm.PoisonOp(i32).result
    v_i32 = val.bitcast(fx.Int32).ir_value()
    swapped = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.permlanex16.i32",
        [
            poison,
            v_i32,
            fx.Int32(_PERM_ID_LO).ir_value(),
            fx.Int32(_PERM_ID_HI).ir_value(),
            fx.Boolean(False).ir_value(),
            fx.Boolean(True).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(swapped).bitcast(fx.Float32)


def _raw_store_v4f32(ptr, voff_bytes, v0, v1, v2, v3, aux: int = 0) -> None:
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vec = fx.Vector.from_elements(
        [
            v0.bitcast(fx.Int32),
            v1.bitcast(fx.Int32),
            v2.bitcast(fx.Int32),
            v3.bitcast(fx.Int32),
        ],
        fx.Int32,
    )
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _lds_store_v4f32(smem_v, off, v0, v1, v2, v3) -> None:
    smem_v[off + 0] = v0
    smem_v[off + 1] = v1
    smem_v[off + 2] = v2
    smem_v[off + 3] = v3


@functools.cache
def _build():
    BM, BN, K, N = 16, 4, 3072, 512
    K_ITERS = K // 512
    N_TILES = N // BN
    NUM_OUTS = BM * BN
    K4_PER_SUB = NUM_OUTS // 16
    LDS_FLOATS = 8 * K4_PER_SUB * 128

    @flyc.kernel(known_block_size=[256, 1, 1])
    def gfx1201_fp32_router_16x4(
        x_t: fx.Tensor, w_t: fx.Tensor, out_t: fx.Tensor, M: fx.Int32
    ):
        xp, wp, op = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x_t, w_t, out_t)
        ]
        pid = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32
        lane_sub = lane % 4
        u345_w = lane // 4

        m_base = (pid // N_TILES) * BM
        n_base = (pid % N_TILES) * BN
        k_local = tid * 2

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem = (
            shared.allocate(fx.Array[fx.Float32, LDS_FLOATS, 16])
            .peek()
            .view(fx.make_layout((LDS_FLOATS,), (1,)))
        )

        w78 = lane // 8
        u345_r = lane % 8

        x_row_offs = [
            ((m_base + mi) < M).select(m_base + mi, fx.Int32(0)) * (K * 2) + k_local * 2
            for mi in range_constexpr(BM)
        ]
        w_row_offs = [
            (n_base + ni) * (K * 4) + k_local * 4 for ni in range_constexpr(BN)
        ]
        acc = [
            [[fx.Float32(0.0), fx.Float32(0.0)] for _ in range(BN)] for _ in range(BM)
        ]

        def do_load(step):
            xk = step * (512 * 2)
            wk = step * (512 * 4)
            xv = [
                _raw_load_i32(xp, x_row_offs[mi], xk, 0) for mi in range_constexpr(BM)
            ]
            wv = [
                _raw_load_v2i32(wp, w_row_offs[ni], wk, 0) for ni in range_constexpr(BN)
            ]
            return xv, wv

        def do_math(step, xv, wv):
            xf = [_unpack_bf16x2(xv[mi]) for mi in range_constexpr(BM)]
            wf = [
                (wv[ni][0].bitcast(fx.Float32), wv[ni][1].bitcast(fx.Float32))
                for ni in range_constexpr(BN)
            ]
            for ni in range_constexpr(BN):
                for mi in range_constexpr(BM):
                    if const_expr(step == 0):
                        acc[mi][ni][0] = xf[mi][0] * wf[ni][0]
                        acc[mi][ni][1] = xf[mi][1] * wf[ni][1]
                    else:
                        acc[mi][ni][0] = _fma_f32(xf[mi][0], wf[ni][0], acc[mi][ni][0])
                        acc[mi][ni][1] = _fma_f32(xf[mi][1], wf[ni][1], acc[mi][ni][1])

        for step in range_constexpr(K_ITERS):
            xv_c, wv_c = do_load(step)
            fx.rocdl.sched_barrier(0)
            do_math(step, xv_c, wv_c)
            fx.rocdl.sched_barrier(0)
        qs = [
            acc[mi][ni][0] + acc[mi][ni][1]
            for mi in range_constexpr(BM)
            for ni in range_constexpr(BN)
        ]
        qs = [_dpp_xmask_add_poison(qs[i], 1) for i in range_constexpr(NUM_OUTS)]
        qs = [_dpp_xmask_add_poison(qs[i], 2) for i in range_constexpr(NUM_OUTS)]

        # Transpose partial sums through XOR-swizzled LDS. All lanes
        # store four consecutive floats before the inter-wave reduction.
        swiz_sub_w = lane_sub ^ (u345_w & 3)
        w_base_slot = u345_w * 16 + swiz_sub_w * 4
        sub_stride_outs = NUM_OUTS // 4
        is_s1 = lane_sub == 1
        is_s2 = lane_sub == 2
        is_s3 = lane_sub == 3
        for k4 in range_constexpr(K4_PER_SUB):
            base_off = (wave * K4_PER_SUB + k4) * 128 + w_base_slot
            vals4 = []
            for c in range_constexpr(4):
                o0 = qs[0 * sub_stride_outs + k4 * 4 + c]
                o1 = qs[1 * sub_stride_outs + k4 * 4 + c]
                o2 = qs[2 * sub_stride_outs + k4 * 4 + c]
                o3 = qs[3 * sub_stride_outs + k4 * 4 + c]
                vals4.append(is_s3.select(o3, is_s2.select(o2, is_s1.select(o1, o0))))
            _lds_store_v4f32(smem, base_off, vals4[0], vals4[1], vals4[2], vals4[3])
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        sub_src = wave // 2
        half_k = wave & 1
        K4_PER_WAVE = K4_PER_SUB // 2
        swiz_sub_r = sub_src ^ (u345_r & 3)
        r_slot = u345_r * 16 + swiz_sub_r * 4
        for rk in range_constexpr(K4_PER_WAVE):
            k4 = half_k * K4_PER_WAVE + rk
            e_off = ((w78 * 2 + 0) * K4_PER_SUB + k4) * 128 + r_slot
            o_off = ((w78 * 2 + 1) * K4_PER_SUB + k4) * 128 + r_slot
            r4 = [smem[e_off + c] + smem[o_off + c] for c in range_constexpr(4)]
            r4 = [_dpp_xmask_add_poison(r4[c], 4) for c in range_constexpr(4)]
            r4 = [_dpp_xmask_add_poison(r4[c], 2) for c in range_constexpr(4)]
            r4 = [_dpp_xmask_add_poison(r4[c], 1) for c in range_constexpr(4)]
            r4 = [_dpp_xmask_add_poison(r4[c], 8) for c in range_constexpr(4)]
            r4 = [r4[c] + _permlanex16_swap_poison(r4[c]) for c in range_constexpr(4)]
            if lane == 0:
                out_start = sub_src * sub_stride_outs + k4 * 4
                mi = out_start // BN
                ni = out_start - mi * BN
                row = m_base + mi
                if row < M:
                    # Canonicalize signed zero as in the FP32 reference.
                    r4 = [r4[c] + fx.Float32(0.0) for c in range_constexpr(4)]
                    _raw_store_v4f32(
                        op, (row * N + n_base + ni) * 4, r4[0], r4[1], r4[2], r4[3]
                    )

    @flyc.jit
    def launch(
        x: fx.Tensor,
        w: fx.Tensor,
        out: fx.Tensor,
        rows: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gfx1201_fp32_router_16x4(x, w, out, rows).launch(
            grid=(blocks,), block=(256,), stream=stream
        )

    return launch


def router_gemm(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    rows = x.shape[0]
    blocks = ((rows + 15) // 16) * 128
    _run_compiled(
        _build(), x, weight, out, rows, blocks, torch.cuda.current_stream(x.device)
    )
