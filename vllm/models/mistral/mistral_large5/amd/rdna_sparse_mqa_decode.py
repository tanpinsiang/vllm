# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split the selected FP8 keys across workgroups and merge partial
softmax statistics in a fixed order on gfx1151."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    HEAD_SIZE,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .rdna_sparse_mqa_prefill import (
    _LOG2E,
    _LOGE2,
    _MAX_BUF_BYTES,
    _NEG_INF_BITS,
    _NT_STORE_AUX,
    _POS_INF_BITS,
    _ballot32,
    _decode_4fp8_fast,
    _exp2_hw,
    _flat_span_view,
    _kv_load,
    _log2_f32,
    _make_wmma_pair_gfx11,
    _maxnum_f32,
    _pack_probs_fast,
    _perm,
    _raw_load_i32,
    _raw_load_v4i32,
    _store_raw_f32,
    _wmma_bf16_gfx11,
)


def _store_raw_v4i32(ptr, voff_bytes, vec4, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = fx.Int32(voff_bytes).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


@functools.cache
def _build_stage1(
    SPLITS: int,
    BN: int = 16,
    HAS_COUNTS: bool = True,
):
    assert SPLITS >= 1 and BN in (16, 32)
    W_D = 4
    D_W = 64
    D_TILES = 4
    D_HALF = 32
    K_LOADS = 2
    THREADS = 128

    DOT_STAGE_ELEMS = (2 if BN == 32 else 1) * W_D * 8 * 32
    DOT_ELEMS = 2 * DOT_STAGE_ELEMS
    V_WAVE_DW = 8 * 32
    V_TOTAL_DW = W_D * V_WAVE_DW

    @flyc.kernel
    def flydsl_sparse_mqa_decode_s1_kernel(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        mid_acc_t: fx.Tensor,
        mid_max_t: fx.Tensor,
        mid_sum_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        num_groups: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
    ):
        qp, idxp, cntp, maccp, mmaxp, msump = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (q_t, idx_t, cnt_t, mid_acc_t, mid_max_t, mid_sum_t)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_dot = (
            shared.allocate(fx.Array[fx.Float32, DOT_ELEMS, 16])
            .peek()
            .view(fx.make_layout((DOT_ELEMS,), (1,)))
        )
        smem_v = (
            shared.allocate(fx.Array[fx.Int32, V_TOTAL_DW, 16])
            .peek()
            .view(fx.make_layout((V_TOTAL_DW,), (1,)))
        )

        # Neighboring workgroups reuse the same KV split across tokens.
        token = fx.block_idx.x
        split = fx.block_idx.y
        h_grp = fx.block_idx.z
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        hi = topk
        if const_expr(HAS_COUNTS):
            cnt = _raw_load_i32(cntp, token * 4, 0, 0)
            hi = (cnt < topk).select(cnt, topk)
            hi = (hi > fx.Int32(0)).select(hi, fx.Int32(0))

        # Active splits are contiguous from zero.
        total_tiles = (hi + fx.Int32(BN - 1)) // fx.Int32(BN)
        chunk_tiles = (total_tiles + fx.Int32(SPLITS - 1)) // fx.Int32(SPLITS)
        tile_lo = split * chunk_tiles
        tile_hi_raw = tile_lo + chunk_tiles
        tile_hi = (tile_hi_raw < total_tiles).select(tile_hi_raw, total_tiles)
        num_steps = tile_hi - tile_lo

        if num_steps > fx.Int32(0):
            neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
            tg = token * num_groups + h_grp
            scalar_base = (tg * fx.Int32(SPLITS) + split) * fx.Int32(16)

            d_wave = wk * D_W
            scale_grp = wk // 2
            head = h_grp * 16 + cc
            head_valid = head < num_heads
            head_safe = head_valid.select(head, fx.Int32(0))

            is_odd_r = (cc & 1) != 0
            sel_v = is_odd_r.select(fx.Int32(0x03020706), fx.Int32(0x05040100))
            sel_p = (half == 0).select(fx.Int32(0x07060302), fx.Int32(0x03020706))

            q_base_bytes = (
                token * q_tok_stride + head_safe * q_head_stride + d_wave
            ) * 2
            q_reg = []
            for dt in range_constexpr(D_TILES):
                v0 = _raw_load_v4i32(qp, q_base_bytes, dt * 32, 0)
                v1 = _raw_load_v4i32(qp, q_base_bytes, dt * 32 + 16, 0)
                elems = [
                    head_valid.select(e, fx.Int32(0))
                    for e in (v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3])
                ]
                q_reg.append(fx.Vector.from_elements(elems, fx.Int32))

            max_logit = fx.make_rmem_tensor(1, fx.Float32)
            max_logit[0] = neg_inf
            total = fx.make_rmem_tensor(1, fx.Float32)
            total[0] = fx.Float32(0.0)

            accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(D_TILES)]
            for dt in range_constexpr(D_TILES):
                accs[dt].fill(0)

            idx_base_bytes = token * idx_tok_stride * 4
            v_wave_base = wk * V_WAVE_DW
            r_pair = cc >> 1
            swiz_mask = r_pair * 2
            k_off = d_wave + half * D_HALF
            v_off = HEAD_SIZE + d_wave + half * 16

            def compute_dot(rb, sk):
                dot = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
                k_a = _kv_load(kv_addr, kv_row_stride, rb, k_off)
                k_b = _kv_load(kv_addr, kv_row_stride, rb, k_off + 16)
                fx.rocdl.sched_barrier(0)
                for vi, kv4 in ((0, k_a), (1, k_b)):
                    k_bf = []
                    for wj in range_constexpr(4):
                        p0, p1 = _decode_4fp8_fast(kv4[wj], sk)
                        k_bf.append(p0)
                        k_bf.append(p1)
                    ka0, ka1 = _make_wmma_pair_gfx11(k_bf, half)
                    dot = _wmma_bf16_gfx11(ka0, q_reg[vi], dot)
                    dot = _wmma_bf16_gfx11(ka1, q_reg[K_LOADS + vi], dot)
                    fx.rocdl.sched_barrier(0)
                return dot

            def run_pv_chunk(ch, vv4, sv_row, p_b_vec, do_rescale, rescale_val):
                for wj in range_constexpr(4):
                    p0, p1 = _decode_4fp8_fast(vv4[wj], sv_row)
                    for sub, p in ((0, p0), (1, p1)):
                        ot = p.shuffle_xor(1, 32)
                        packed = _perm(ot, p, sel_v)
                        col_full = half * 16 + (wj * 2 + sub) * 2 + (cc & 1)
                        smem_v[v_wave_base + r_pair * 32 + (col_full ^ swiz_mask)] = (
                            packed
                        )
                fx.rocdl.sched_barrier(0)
                for ldt in range_constexpr(2):
                    dt = ch * 2 + ldt
                    cur_acc = accs[dt].load()
                    if const_expr(do_rescale):
                        cur_acc = fx.Vector.from_elements(
                            [cur_acc[j] * rescale_val for j in range_constexpr(8)],
                            fx.Float32,
                        )
                    d_col = ldt * 16 + cc
                    v_a = fx.Vector.from_elements(
                        [
                            smem_v[v_wave_base + rp * 32 + (d_col ^ (rp * 2))]
                            for rp in range_constexpr(8)
                        ],
                        fx.Int32,
                    )
                    accs[dt].store(_wmma_bf16_gfx11(v_a, p_b_vec, cur_acc))
                fx.rocdl.sched_barrier(0)

            def reduce_dot_smem(stage_off, block_idx_in_bn, j):
                bw = block_idx_in_bn * 4
                return (
                    smem_dot[stage_off + (bw * 8 + j) * 32 + lane]
                    + smem_dot[stage_off + ((bw + 1) * 8 + j) * 32 + lane]
                ) + (
                    smem_dot[stage_off + ((bw + 2) * 8 + j) * 32 + lane]
                    + smem_dot[stage_off + ((bw + 3) * 8 + j) * 32 + lane]
                )

            if const_expr(BN == 32):

                def issue_idx32(tile_idx):
                    offs = tile_idx * fx.Int32(32) + lane
                    in_r = offs < hi
                    raw = in_r.select(
                        _raw_load_i32(idxp, idx_base_bytes + offs * 4, 0, 0),
                        fx.Int32(-1),
                    )
                    val = in_r & (raw >= fx.Int32(0)) & (raw < num_rows)
                    safe = val.select(raw, fx.Int32(0))
                    vm32 = _ballot32(val)
                    return val, vm32, safe

                def issue_scales32(val32, rb32):
                    sc_v4 = _kv_load(kv_addr, kv_row_stride, rb32, 2 * HEAD_SIZE)
                    sk_my = val32.select(
                        (scale_grp == 0).select(sc_v4[0], sc_v4[1]).bitcast(fx.Float32)
                        * fx.Float32(256.0),
                        fx.Float32(0.0),
                    )
                    sv_my = val32.select(
                        (scale_grp == 0).select(sc_v4[2], sc_v4[3]).bitcast(fx.Float32)
                        * fx.Float32(256.0),
                        fx.Float32(0.0),
                    )
                    rb_o = rb32.shuffle_xor(16, 32)
                    rb0 = (half == 0).select(rb32, rb_o)
                    rb1 = (half == 0).select(rb_o, rb32)
                    sk_o = sk_my.shuffle_xor(16, 32)
                    sk0 = (half == 0).select(sk_my, sk_o)
                    sk1 = (half == 0).select(sk_o, sk_my)
                    sv_o = sv_my.shuffle_xor(16, 32)
                    sv0 = (half == 0).select(sv_my, sv_o)
                    sv1 = (half == 0).select(sv_o, sv_my)
                    return rb0, rb1, sk0, sk1, sv0, sv1

                vm_b = fx.make_rmem_tensor(1, fx.Int32)
                rb0_b = fx.make_rmem_tensor(1, fx.Int32)
                rb1_b = fx.make_rmem_tensor(1, fx.Int32)
                sk0_b = fx.make_rmem_tensor(1, fx.Float32)
                sk1_b = fx.make_rmem_tensor(1, fx.Float32)
                sv0_b = fx.make_rmem_tensor(1, fx.Float32)
                sv1_b = fx.make_rmem_tensor(1, fx.Float32)

                v_i0, vm_i0, rb_i0 = issue_idx32(tile_lo)
                r0, r1, k0s, k1s, v0s, v1s = issue_scales32(v_i0, rb_i0)
                vm_b[0] = vm_i0
                rb0_b[0] = r0
                rb1_b[0] = r1
                sk0_b[0] = k0s
                sk1_b[0] = k1s
                sv0_b[0] = v0s
                sv1_b[0] = v1s

                for step in range(num_steps):
                    dot_stage_off = (step & fx.Int32(1)) * fx.Int32(DOT_STAGE_ELEMS)
                    vm32 = vm_b[0]
                    rb0 = rb0_b[0]
                    rb1 = rb1_b[0]
                    sk0 = sk0_b[0]
                    sk1 = sk1_b[0]
                    sv0 = sv0_b[0]
                    sv1 = sv1_b[0]
                    vmask0 = vm32 & fx.Int32(0xFFFF)
                    vmask1 = (vm32 >> 16) & fx.Int32(0xFFFF)

                    has_nxt = step + fx.Int32(1) < num_steps
                    nxt_t = has_nxt.select(tile_lo + step + fx.Int32(1), tile_lo)
                    val_n, vm_n, rb32_n = issue_idx32(nxt_t)

                    dot0 = compute_dot(rb0, sk0)
                    for j in range_constexpr(8):
                        smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot0[j]

                    v0_c0 = _kv_load(kv_addr, kv_row_stride, rb0, v_off)
                    v0_c1 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 32)

                    dot1 = compute_dot(rb1, sk1)
                    for j in range_constexpr(8):
                        smem_dot[dot_stage_off + ((4 + wk) * 8 + j) * 32 + lane] = dot1[
                            j
                        ]

                    fx.barrier(
                        address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                    )

                    logits0, valids0 = [], []
                    lmax = neg_inf
                    for j in range_constexpr(8):
                        s0 = reduce_dot_smem(dot_stage_off, 0, j)
                        s1 = reduce_dot_smem(dot_stage_off, 1, j)
                        iv0 = (((vmask0 >> (2 * j + half)) & 1) != 0) & head_valid
                        iv1 = (((vmask1 >> (2 * j + half)) & 1) != 0) & head_valid
                        lg0 = iv0.select(s0 * scale_log2, neg_inf)
                        lg1 = iv1.select(s1 * scale_log2, neg_inf)
                        valids0.append(iv0)
                        logits0.append(lg0)
                        lmax = _maxnum_f32(lmax, _maxnum_f32(lg0, lg1))

                    tmax = _maxnum_f32(lmax, lmax.shuffle_xor(16, 32))
                    cur_max = max_logit[0]
                    next_max = _maxnum_f32(cur_max, tmax)
                    safe_max = (next_max == neg_inf).select(fx.Float32(0.0), next_max)
                    rescale = _exp2_hw(cur_max - safe_max)

                    probs0 = [
                        valids0[j].select(
                            _exp2_hw(logits0[j] - safe_max), fx.Float32(0.0)
                        )
                        for j in range_constexpr(8)
                    ]
                    lsum0 = ((probs0[0] + probs0[1]) + (probs0[2] + probs0[3])) + (
                        (probs0[4] + probs0[5]) + (probs0[6] + probs0[7])
                    )
                    tsum0 = lsum0 + lsum0.shuffle_xor(16, 32)
                    p_b0 = _pack_probs_fast(probs0, sel_p)

                    v1_c0 = _kv_load(kv_addr, kv_row_stride, rb1, v_off)
                    v1_c1 = _kv_load(kv_addr, kv_row_stride, rb1, v_off + 32)
                    fx.rocdl.sched_barrier(0)
                    run_pv_chunk(0, v0_c0, sv0, p_b0, True, rescale)
                    run_pv_chunk(1, v0_c1, sv0, p_b0, True, rescale)

                    sc_v4_n = _kv_load(kv_addr, kv_row_stride, rb32_n, 2 * HEAD_SIZE)

                    if vmask1 != fx.Int32(0):
                        probs1 = []
                        for j in range_constexpr(8):
                            s1 = reduce_dot_smem(dot_stage_off, 1, j)
                            iv1 = (((vmask1 >> (2 * j + half)) & 1) != 0) & head_valid
                            probs1.append(
                                iv1.select(
                                    _exp2_hw(s1 * scale_log2 - safe_max),
                                    fx.Float32(0.0),
                                )
                            )
                        lsum1 = ((probs1[0] + probs1[1]) + (probs1[2] + probs1[3])) + (
                            (probs1[4] + probs1[5]) + (probs1[6] + probs1[7])
                        )
                        tsum1 = lsum1 + lsum1.shuffle_xor(16, 32)
                        total[0] = total[0] * rescale + (tsum0 + tsum1)
                        p_b1 = _pack_probs_fast(probs1, sel_p)
                        fx.rocdl.sched_barrier(0)
                        run_pv_chunk(0, v1_c0, sv1, p_b1, False, fx.Float32(1.0))
                        run_pv_chunk(1, v1_c1, sv1, p_b1, False, fx.Float32(1.0))
                    else:
                        total[0] = total[0] * rescale + tsum0
                    max_logit[0] = next_max

                    sk_my_n = val_n.select(
                        (scale_grp == 0)
                        .select(sc_v4_n[0], sc_v4_n[1])
                        .bitcast(fx.Float32)
                        * fx.Float32(256.0),
                        fx.Float32(0.0),
                    )
                    sv_my_n = val_n.select(
                        (scale_grp == 0)
                        .select(sc_v4_n[2], sc_v4_n[3])
                        .bitcast(fx.Float32)
                        * fx.Float32(256.0),
                        fx.Float32(0.0),
                    )
                    rb_on = rb32_n.shuffle_xor(16, 32)
                    sk_on = sk_my_n.shuffle_xor(16, 32)
                    sv_on = sv_my_n.shuffle_xor(16, 32)
                    vm_b[0] = vm_n
                    rb0_b[0] = (half == 0).select(rb32_n, rb_on)
                    rb1_b[0] = (half == 0).select(rb_on, rb32_n)
                    sk0_b[0] = (half == 0).select(sk_my_n, sk_on)
                    sk1_b[0] = (half == 0).select(sk_on, sk_my_n)
                    sv0_b[0] = (half == 0).select(sv_my_n, sv_on)
                    sv1_b[0] = (half == 0).select(sv_on, sv_my_n)
            else:
                # BN == 16
                def issue_idx16(tile_idx):
                    offs = tile_idx * fx.Int32(16) + cc
                    in_r = offs < hi
                    raw = in_r.select(
                        _raw_load_i32(idxp, idx_base_bytes + offs * 4, 0, 0),
                        fx.Int32(-1),
                    )
                    val = in_r & (raw >= fx.Int32(0)) & (raw < num_rows)
                    safe = val.select(raw, fx.Int32(0))
                    vm16 = _ballot32(val) & fx.Int32(0xFFFF)
                    return val, vm16, safe

                vm_b = fx.make_rmem_tensor(1, fx.Int32)
                rb_b = fx.make_rmem_tensor(1, fx.Int32)
                sk_b = fx.make_rmem_tensor(1, fx.Float32)
                sv_b = fx.make_rmem_tensor(1, fx.Float32)

                v_i0, vm_i0, rb_i0 = issue_idx16(tile_lo)
                sc_i0 = _kv_load(kv_addr, kv_row_stride, rb_i0, 2 * HEAD_SIZE)
                vm_b[0] = vm_i0
                rb_b[0] = rb_i0
                sk_b[0] = v_i0.select(
                    (scale_grp == 0).select(sc_i0[0], sc_i0[1]).bitcast(fx.Float32)
                    * fx.Float32(256.0),
                    fx.Float32(0.0),
                )
                sv_b[0] = v_i0.select(
                    (scale_grp == 0).select(sc_i0[2], sc_i0[3]).bitcast(fx.Float32)
                    * fx.Float32(256.0),
                    fx.Float32(0.0),
                )

                for step in range(num_steps):
                    dot_stage_off = (step & fx.Int32(1)) * fx.Int32(DOT_STAGE_ELEMS)
                    vmask0 = vm_b[0]
                    rb0 = rb_b[0]
                    sk0 = sk_b[0]
                    sv0 = sv_b[0]

                    has_nxt = step + fx.Int32(1) < num_steps
                    nxt_t = has_nxt.select(tile_lo + step + fx.Int32(1), tile_lo)
                    val_n, vm_n, rb_n = issue_idx16(nxt_t)

                    dot0 = compute_dot(rb0, sk0)
                    for j in range_constexpr(8):
                        smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot0[j]

                    v0_c0 = _kv_load(kv_addr, kv_row_stride, rb0, v_off)
                    v0_c1 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 32)

                    fx.barrier(
                        address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                    )

                    logits0, valids0 = [], []
                    lmax = neg_inf
                    for j in range_constexpr(8):
                        s0 = reduce_dot_smem(dot_stage_off, 0, j)
                        iv0 = (((vmask0 >> (2 * j + half)) & 1) != 0) & head_valid
                        lg0 = iv0.select(s0 * scale_log2, neg_inf)
                        valids0.append(iv0)
                        logits0.append(lg0)
                        lmax = _maxnum_f32(lmax, lg0)

                    tmax = _maxnum_f32(lmax, lmax.shuffle_xor(16, 32))
                    cur_max = max_logit[0]
                    next_max = _maxnum_f32(cur_max, tmax)
                    safe_max = (next_max == neg_inf).select(fx.Float32(0.0), next_max)
                    rescale = _exp2_hw(cur_max - safe_max)

                    probs0 = [
                        valids0[j].select(
                            _exp2_hw(logits0[j] - safe_max), fx.Float32(0.0)
                        )
                        for j in range_constexpr(8)
                    ]
                    lsum0 = ((probs0[0] + probs0[1]) + (probs0[2] + probs0[3])) + (
                        (probs0[4] + probs0[5]) + (probs0[6] + probs0[7])
                    )
                    tsum0 = lsum0 + lsum0.shuffle_xor(16, 32)
                    p_b0 = _pack_probs_fast(probs0, sel_p)

                    sc_v4_n = _kv_load(kv_addr, kv_row_stride, rb_n, 2 * HEAD_SIZE)
                    fx.rocdl.sched_barrier(0)
                    run_pv_chunk(0, v0_c0, sv0, p_b0, True, rescale)
                    run_pv_chunk(1, v0_c1, sv0, p_b0, True, rescale)

                    total[0] = total[0] * rescale + tsum0
                    max_logit[0] = next_max

                    vm_b[0] = vm_n
                    rb_b[0] = rb_n
                    sk_b[0] = val_n.select(
                        (scale_grp == 0)
                        .select(sc_v4_n[0], sc_v4_n[1])
                        .bitcast(fx.Float32)
                        * fx.Float32(256.0),
                        fx.Float32(0.0),
                    )
                    sv_b[0] = val_n.select(
                        (scale_grp == 0)
                        .select(sc_v4_n[2], sc_v4_n[3])
                        .bitcast(fx.Float32)
                        * fx.Float32(256.0),
                        fx.Float32(0.0),
                    )

            # Coalesced v4i32 stores into L2/MALL-cached mid_acc (aux=0)
            split_acc_base_bytes = (
                (tg * fx.Int32(SPLITS) + split) * fx.Int32(16) + wk * fx.Int32(D_TILES)
            ) * fx.Int32(1024) + lane * fx.Int32(16)
            for dt in range_constexpr(D_TILES):
                av = accs[dt].load()
                dt_off = split_acc_base_bytes + fx.Int32(dt * 1024)
                v_lo = fx.Vector.from_elements(
                    [av[j].bitcast(fx.Int32) for j in range_constexpr(4)], fx.Int32
                )
                v_hi = fx.Vector.from_elements(
                    [av[4 + j].bitcast(fx.Int32) for j in range_constexpr(4)], fx.Int32
                )
                _store_raw_v4i32(maccp, dt_off, v_lo, 0)
                _store_raw_v4i32(maccp, dt_off + fx.Int32(512), v_hi, 0)

            if (wk == fx.Int32(0)) & (half == fx.Int32(0)):
                _store_raw_f32(mmaxp, scalar_base + cc, max_logit[0], 0)
                _store_raw_f32(msump, scalar_base + cc, total[0], 0)

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        mid_acc_t: fx.Tensor,
        mid_max_t: fx.Tensor,
        mid_sum_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        num_groups: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        grid_z: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_sparse_mqa_decode_s1_kernel(
            q_t,
            kv_addr,
            idx_t,
            cnt_t,
            mid_acc_t,
            mid_max_t,
            mid_sum_t,
            q_tok_stride,
            q_head_stride,
            kv_row_stride,
            idx_tok_stride,
            num_tokens,
            num_rows,
            num_heads,
            num_groups,
            topk,
            scale_log2,
        ).launch(grid=[grid_x, grid_y, grid_z], block=[THREADS, 1, 1], stream=stream)

    return go


@functools.cache
def _build_stage2(SPLITS: int, BN: int = 16, HAS_COUNTS: bool = True):
    assert SPLITS >= 1 and BN in (16, 32)

    @flyc.kernel
    def flydsl_sparse_mqa_decode_s2_kernel(
        cnt_t: fx.Tensor,
        mid_acc_t: fx.Tensor,
        mid_max_t: fx.Tensor,
        mid_sum_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_heads: fx.Int32,
        num_groups: fx.Int32,
        topk: fx.Int32,
    ):
        cntp, maccp, mmaxp, msump, op, maxp, lsep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (cnt_t, mid_acc_t, mid_max_t, mid_sum_t, out_t, max_t, lse_t)
        ]

        token = fx.block_idx.x
        h_grp = fx.block_idx.y
        tile_d = fx.block_idx.z  # 0..15
        lane = fx.thread_idx.x  # 0..31
        cc = lane % 16
        half = lane // 16

        head = h_grp * 16 + cc
        head_valid = head < num_heads
        tg = token * num_groups + h_grp

        hi = topk
        if const_expr(HAS_COUNTS):
            cnt = _raw_load_i32(cntp, token * 4, 0, 0)
            hi = (cnt < topk).select(cnt, topk)
            hi = (hi > fx.Int32(0)).select(hi, fx.Int32(0))

        total_tiles = (hi + fx.Int32(BN - 1)) // fx.Int32(BN)
        chunk_tiles = (total_tiles + fx.Int32(SPLITS - 1)) // fx.Int32(SPLITS)
        chunk_safe = (chunk_tiles > fx.Int32(0)).select(chunk_tiles, fx.Int32(1))
        num_active = (total_tiles > fx.Int32(0)).select(
            (total_tiles + chunk_safe - fx.Int32(1)) // chunk_safe, fx.Int32(0)
        )

        neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
        pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)

        sc_tg_base = tg * fx.Int32(SPLITS * 16) + cc
        n4 = num_active // fx.Int32(4)
        rem_start = n4 * fx.Int32(4)
        rem_cnt = num_active - rem_start

        # Pass 1: 4-way unrolled max reduction over active splits
        g_max_buf = fx.make_rmem_tensor(1, fx.Float32)
        g_max_buf[0] = neg_inf
        for bi in range(n4):
            sp0 = bi * fx.Int32(4)
            m0 = _raw_load_i32(
                mmaxp, (sc_tg_base + sp0 * fx.Int32(16)) * fx.Int32(4), 0, 0
            ).bitcast(fx.Float32)
            m1 = _raw_load_i32(
                mmaxp,
                (sc_tg_base + (sp0 + fx.Int32(1)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            m2 = _raw_load_i32(
                mmaxp,
                (sc_tg_base + (sp0 + fx.Int32(2)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            m3 = _raw_load_i32(
                mmaxp,
                (sc_tg_base + (sp0 + fx.Int32(3)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            g_max_buf[0] = _maxnum_f32(
                g_max_buf[0], _maxnum_f32(_maxnum_f32(m0, m1), _maxnum_f32(m2, m3))
            )
        for ri in range(rem_cnt):
            sp = rem_start + ri
            mv = _raw_load_i32(
                mmaxp, (sc_tg_base + sp * fx.Int32(16)) * fx.Int32(4), 0, 0
            ).bitcast(fx.Float32)
            g_max_buf[0] = _maxnum_f32(g_max_buf[0], mv)

        g_max = g_max_buf[0]
        safe_max = (g_max == neg_inf).select(fx.Float32(0.0), g_max)

        # Pass 2: 4-way unrolled branchless accumulate from L2/MALL-cached mid_acc
        acc_buf = fx.make_rmem_tensor(8, fx.Float32)
        acc_buf.fill(0)
        g_sum_buf = fx.make_rmem_tensor(1, fx.Float32)
        g_sum_buf[0] = fx.Float32(0.0)
        base_acc_bytes = (tg * fx.Int32(SPLITS * 16) + tile_d) * fx.Int32(
            1024
        ) + lane * fx.Int32(16)

        for bi in range(n4):
            sp0 = bi * fx.Int32(4)
            m0 = _raw_load_i32(
                mmaxp, (sc_tg_base + sp0 * fx.Int32(16)) * fx.Int32(4), 0, 0
            ).bitcast(fx.Float32)
            m1 = _raw_load_i32(
                mmaxp,
                (sc_tg_base + (sp0 + fx.Int32(1)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            m2 = _raw_load_i32(
                mmaxp,
                (sc_tg_base + (sp0 + fx.Int32(2)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            m3 = _raw_load_i32(
                mmaxp,
                (sc_tg_base + (sp0 + fx.Int32(3)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            s0 = _raw_load_i32(
                msump, (sc_tg_base + sp0 * fx.Int32(16)) * fx.Int32(4), 0, 0
            ).bitcast(fx.Float32)
            s1 = _raw_load_i32(
                msump,
                (sc_tg_base + (sp0 + fx.Int32(1)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            s2 = _raw_load_i32(
                msump,
                (sc_tg_base + (sp0 + fx.Int32(2)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)
            s3 = _raw_load_i32(
                msump,
                (sc_tg_base + (sp0 + fx.Int32(3)) * fx.Int32(16)) * fx.Int32(4),
                0,
                0,
            ).bitcast(fx.Float32)

            o0 = base_acc_bytes + sp0 * fx.Int32(16384)
            o1 = o0 + fx.Int32(16384)
            o2 = o0 + fx.Int32(32768)
            o3 = o0 + fx.Int32(49152)
            v0l = _raw_load_v4i32(maccp, o0, 0, 0)
            v0h = _raw_load_v4i32(maccp, o0, 512, 0)
            v1l = _raw_load_v4i32(maccp, o1, 0, 0)
            v1h = _raw_load_v4i32(maccp, o1, 512, 0)
            v2l = _raw_load_v4i32(maccp, o2, 0, 0)
            v2h = _raw_load_v4i32(maccp, o2, 512, 0)
            v3l = _raw_load_v4i32(maccp, o3, 0, 0)
            v3h = _raw_load_v4i32(maccp, o3, 512, 0)
            fx.rocdl.sched_barrier(0)

            w0 = _exp2_hw(m0 - safe_max)
            w1 = _exp2_hw(m1 - safe_max)
            w2 = _exp2_hw(m2 - safe_max)
            w3 = _exp2_hw(m3 - safe_max)
            g_sum_buf[0] = g_sum_buf[0] + ((s0 * w0 + s1 * w1) + (s2 * w2 + s3 * w3))
            cur = acc_buf.load()
            new_e = []
            for j in range_constexpr(4):
                t01 = v0l[j].bitcast(fx.Float32) * w0 + v1l[j].bitcast(fx.Float32) * w1
                t23 = v2l[j].bitcast(fx.Float32) * w2 + v3l[j].bitcast(fx.Float32) * w3
                new_e.append(cur[j] + (t01 + t23))
            for j in range_constexpr(4):
                t01 = v0h[j].bitcast(fx.Float32) * w0 + v1h[j].bitcast(fx.Float32) * w1
                t23 = v2h[j].bitcast(fx.Float32) * w2 + v3h[j].bitcast(fx.Float32) * w3
                new_e.append(cur[4 + j] + (t01 + t23))
            acc_buf.store(fx.Vector.from_elements(new_e, fx.Float32))

        for ri in range(rem_cnt):
            sp = rem_start + ri
            off_b = (sc_tg_base + sp * fx.Int32(16)) * fx.Int32(4)
            mv = _raw_load_i32(mmaxp, off_b, 0, 0).bitcast(fx.Float32)
            sv = _raw_load_i32(msump, off_b, 0, 0).bitcast(fx.Float32)
            sp_off = base_acc_bytes + sp * fx.Int32(16384)
            v_lo = _raw_load_v4i32(maccp, sp_off, 0, 0)
            v_hi = _raw_load_v4i32(maccp, sp_off, 512, 0)
            w = _exp2_hw(mv - safe_max)
            g_sum_buf[0] = g_sum_buf[0] + sv * w
            cur = acc_buf.load()
            new_e = []
            for j in range_constexpr(4):
                new_e.append(cur[j] + v_lo[j].bitcast(fx.Float32) * w)
            for j in range_constexpr(4):
                new_e.append(cur[4 + j] + v_hi[j].bitcast(fx.Float32) * w)
            acc_buf.store(fx.Vector.from_elements(new_e, fx.Float32))

        g_sum = g_sum_buf[0]
        nonempty = g_sum > fx.Float32(0.0)
        denom = nonempty.select(g_sum, fx.Float32(1.0))
        inv_denom = fx.Float32(1.0) / denom

        # Pair BF16 lanes into a coalesced 128-bit store.
        av = acc_buf.load()
        b_i32 = [
            (av[j] * inv_denom).to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32)
            for j in range_constexpr(8)
        ]
        packed4 = []
        for js in range_constexpr(4):
            b_lo = b_i32[js]
            b_lo_o = b_lo.shuffle_xor(16, 32)
            b_hi = b_i32[js + 4]
            b_hi_o = b_hi.shuffle_xor(16, 32)
            ev = (half == fx.Int32(0)).select(b_lo, b_hi_o)
            od = (half == fx.Int32(0)).select(b_lo_o, b_hi)
            packed4.append(_perm(od, ev, 0x05040100))

        if head_valid:
            out_off_bytes = (
                token * out_tok_stride
                + head * out_head_stride
                + tile_d * fx.Int32(16)
                + half * fx.Int32(8)
            ) * fx.Int32(2)
            _store_raw_v4i32(
                op,
                out_off_bytes,
                fx.Vector.from_elements(packed4, fx.Int32),
                _NT_STORE_AUX,
            )
            if (tile_d == fx.Int32(0)) & (half == fx.Int32(0)):
                sidx = token * num_heads + head
                _store_raw_f32(
                    lsep,
                    sidx,
                    nonempty.select(
                        (g_max + _log2_f32(denom)) * fx.Float32(_LOGE2), pos_inf
                    ),
                    _NT_STORE_AUX,
                )
                _store_raw_f32(maxp, sidx, g_max * fx.Float32(_LOGE2), _NT_STORE_AUX)

    @flyc.jit
    def go(
        cnt_t: fx.Tensor,
        mid_acc_t: fx.Tensor,
        mid_max_t: fx.Tensor,
        mid_sum_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_heads: fx.Int32,
        num_groups: fx.Int32,
        topk: fx.Int32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_sparse_mqa_decode_s2_kernel(
            cnt_t,
            mid_acc_t,
            mid_max_t,
            mid_sum_t,
            out_t,
            max_t,
            lse_t,
            out_tok_stride,
            out_head_stride,
            num_heads,
            num_groups,
            topk,
        ).launch(grid=[grid_x, grid_y, 16], block=[32, 1, 1], stream=stream)

    return go


def _select_decode_config(tokens: int, groups: int) -> tuple[int, int]:
    """Return (SPLITS, BN) tuned for gfx1151 (40 CUs / 20 WGPs)."""
    tg = tokens * groups
    # Plain decode and MTP3 verification must use the same reduction.
    if tg <= 4:
        return 30, 16
    if tg <= 8:
        return 10, 32
    if tg <= 16:
        return 8, 32
    return 4, 32


def _can_use_flydsl_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    out: torch.Tensor,
    num_splits: int | None,
) -> bool:
    if not GFX1151:
        return False
    if num_splits == 1:
        return False
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or q.shape[-1] != HEAD_SIZE
        or q.stride(-1) != 1
    ):
        return False
    if (
        kv.device != q.device
        or kv.dtype != torch.uint8
        or kv.shape[1:] != (1, FP8_ROW_BYTES)
        or kv.stride(-1) != 1
    ):
        return False
    tokens, heads, _ = q.shape
    if (
        tokens <= 0
        or tokens > 32
        or heads <= 0
        or out.device != q.device
        or out.shape != q.shape
        or out.dtype != q.dtype
        or out.stride(-1) != 1
        or (out.stride(0) % 8 != 0)
        or (out.stride(1) % 8 != 0)
        or not kv.shape[0]
    ):
        return False
    if (
        indices.ndim != 3
        or not indices.shape[-1]
        or indices.shape[:2] != (tokens, 1)
        or indices.stride(-1) != 1
        or indices.device != q.device
        or indices.dtype != torch.int32
    ):
        return False
    if topk_length is not None and (
        topk_length.shape != (tokens,)
        or not topk_length.is_contiguous()
        or topk_length.device != q.device
        or topk_length.dtype != torch.int32
    ):
        return False
    q_max_bytes = (
        (tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE
    ) * 2
    out_max_bytes = (
        (tokens - 1) * out.stride(0) + (heads - 1) * out.stride(1) + HEAD_SIZE
    ) * 2
    if max(kv.shape[0], kv.stride(0)) >= (1 << 31):
        return False
    idx_max_bytes = ((tokens - 1) * indices.stride(0) + indices.shape[-1]) * 4
    return max(q_max_bytes, out_max_bytes, idx_max_bytes) <= _MAX_BUF_BYTES


def flydsl_sparse_mqa_fp8_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return None for layouts requiring prefill FlyDSL or Triton fallback."""
    if out is None:
        out = q.new_empty(q.shape)
    if not _can_use_flydsl_decode(q, kv, indices, topk_length, out, num_splits):
        return None
    tokens, heads, _ = q.shape
    groups = (heads + 15) // 16
    topk = indices.shape[-1]
    def_sp, bn_use = _select_decode_config(tokens, groups)
    splits = def_sp if num_splits is None else num_splits
    if splits < 1:
        return None

    mid_acc_elems = tokens * groups * splits * 4096
    if mid_acc_elems * 4 > _MAX_BUF_BYTES:
        return None

    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    mid_acc = torch.empty((mid_acc_elems,), dtype=torch.float32, device=q.device)
    mid_max = torch.empty(
        (tokens * groups * splits * 16,), dtype=torch.float32, device=q.device
    )
    mid_sum = torch.empty(
        (tokens * groups * splits * 16,), dtype=torch.float32, device=q.device
    )

    has_counts = topk_length is not None
    q_span = (tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE
    out_span = (tokens - 1) * out.stride(0) + (heads - 1) * out.stride(1) + HEAD_SIZE
    idx_span = (tokens - 1) * indices.stride(0) + topk
    q_arg = _flat_span_view(q, q_span)
    out_arg = _flat_span_view(out, out_span)
    idx_arg = _flat_span_view(indices, idx_span)
    cnt_arg = topk_length if has_counts else idx_arg
    kv_arg = kv.data_ptr()

    stream = torch.cuda.current_stream(q.device)
    s1 = _build_stage1(splits, bn_use, has_counts)
    s2 = _build_stage2(splits, bn_use, has_counts)

    _run_compiled(
        s1,
        q_arg,
        kv_arg,
        idx_arg,
        cnt_arg,
        mid_acc,
        mid_max,
        mid_sum,
        int(q.stride(0)),
        int(q.stride(1)),
        int(kv.stride(0)),
        int(indices.stride(0)),
        int(tokens),
        int(kv.shape[0]),
        int(heads),
        int(groups),
        int(topk),
        float(sm_scale * _LOG2E),
        int(tokens),
        int(splits),
        int(groups),
        stream,
    )
    _run_compiled(
        s2,
        cnt_arg,
        mid_acc,
        mid_max,
        mid_sum,
        out_arg,
        max_logits,
        lse,
        int(out.stride(0)),
        int(out.stride(1)),
        int(heads),
        int(groups),
        int(topk),
        int(tokens),
        int(groups),
        stream,
    )
    return out, max_logits, lse
