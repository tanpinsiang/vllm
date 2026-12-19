# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 index scores for four-head DSA decode on gfx1151.

Each workgroup scores one 64-key page for up to four consecutive queries.
Each wave handles 16 tokens, sharing keys across queries via BF16 WMMA.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from . import _run_compiled
from .rdna_stable_topk import (
    flydsl_stable_top_k_per_row_decode,
)

_SIGN_HI16 = 0x80008000 - (1 << 32)
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_PAGE_SIZE = 64
_HEAD_DIM = 128
_NUM_HEADS = 4
_ROW_BYTES = _HEAD_DIM + 4
_GFX1151_TARGET_WGS = 80


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _maxnum_f32(a, b):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32,
            "llvm.maxnum.f32",
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            [],
            [],
        )
    )


def _wmma_bf16_gfx11(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _gload_v4i32(addr_i64, align=1):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    ty = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    return fx.Vector(llvm.load(ty, ptr, alignment=align), shape=4, dtype=fx.Int32)


def _gload_i32(addr_i64, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    ty = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.load(ty, ptr, alignment=align))


def _gload_f32(addr_i64, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    return fx.Float32(llvm.load(fx.Float32.ir_type, ptr, alignment=align))


def _gstore_f32(addr_i64, val_f32, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    llvm.store(fx.Float32(val_f32).ir_value(), ptr, alignment=align)


def _decode_4fp8_to_bf16x2(word, scale):
    """Exact OCP E4M3FN -> BF16x2 (all normals & subnormals map to normal BF16)."""
    bits13 = ((word >> 1) & fx.Int32(0x3F803F80)) | (word & fx.Int32(_SIGN_HI16))
    bits02 = ((word << 7) & fx.Int32(0x3F803F80)) | ((word << 8) & fx.Int32(_SIGN_HI16))
    f0 = bits02.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale
    f1 = bits13.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale
    f2 = (bits02 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale
    f3 = (bits13 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale
    return (
        _perm(f1.bitcast(fx.Int32), f0.bitcast(fx.Int32), 0x07060302),
        _perm(f3.bitcast(fx.Int32), f2.bitcast(fx.Int32), 0x07060302),
    )


def _make_wmma_pair_gfx11(raw8, half):
    b0, b1 = [], []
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
def _build_scores_wmma_kernel(
    CTX_PER_ROW: bool = True,
    SKIP_SHORT: bool = False,
    N_ACTIVE_Q: int = 4,
):
    assert 1 <= N_ACTIVE_Q <= 4
    THREADS = (
        128  # 4 waves x 32 lanes = 4 x 16 = 64 tokens/page (zero LDS, zero barriers)
    )

    @flyc.kernel
    def flydsl_indexer_scores_kernel(
        q_addr: fx.Int64,
        kv_addr: fx.Int64,
        w_addr: fx.Int64,
        ctx_addr: fx.Int64,
        bt_addr: fx.Int64,
        logits_addr: fx.Int64,
        sq_b: fx.Int64,
        sq_n: fx.Int64,
        sq_h: fx.Int64,
        kv_blk_stride: fx.Int64,
        sw_row: fx.Int64,
        sbt_b: fx.Int64,
        sl_row: fx.Int64,
        next_n: fx.Int32,
        q_groups_per_b: fx.Int32,
        num_pages: fx.Int32,
        max_blocks: fx.Int32,
        max_model_len: fx.Int32,
        n_splits: fx.Int32,
        skip_topk: fx.Int32,
    ):
        bx = fx.block_idx.x
        split = fx.block_idx.y
        tid = fx.thread_idx.x
        wk = tid >> fx.Int32(5)
        lane = tid & fx.Int32(31)
        cc = lane & fx.Int32(15)
        half = lane >> fx.Int32(4)

        b = bx // q_groups_per_b
        q_grp = bx - b * q_groups_per_b
        n_base = q_grp * fx.Int32(4)
        row_base = b * next_n + n_base

        # Load per-query seq_lens (up to 4 queries in this group)
        eff_sl = []
        grp_max = fx.Int32(0)
        b_ctx_base = fx.Int32(0)
        if const_expr(not CTX_PER_ROW):
            b_ctx_base = _gload_i32(ctx_addr + fx.Int64(b) * fx.Int64(4))

        for qi in range_constexpr(N_ACTIVE_Q):
            n_cur = n_base + fx.Int32(qi)
            in_q = n_cur < next_n
            if const_expr(CTX_PER_ROW):
                raw_sl = in_q.select(
                    _gload_i32(
                        ctx_addr
                        + fx.Int64(in_q.select(row_base + fx.Int32(qi), fx.Int32(0)))
                        * fx.Int64(4)
                    ),
                    fx.Int32(0),
                )
            else:
                raw_sl = in_q.select(
                    b_ctx_base - next_n + n_cur + fx.Int32(1),
                    fx.Int32(0),
                )
            clamped = fx.min(fx.max(raw_sl, fx.Int32(0)), max_model_len)
            if const_expr(SKIP_SHORT):
                e_sl = (clamped > skip_topk).select(clamped, fx.Int32(0))
            else:
                e_sl = clamped
            eff_sl.append(e_sl)
            grp_max = fx.max(grp_max, e_sl)

        total_pages = (grp_max + fx.Int32(_PAGE_SIZE - 1)) // fx.Int32(_PAGE_SIZE)
        total_pages = fx.min(total_pages, max_blocks)

        if split < total_pages:
            # Load Q[16, 128] once into VGPRs for this wave.
            q_local = cc >> fx.Int32(2)
            h_local = ((cc & fx.Int32(1)) << fx.Int32(1)) | (
                (cc >> fx.Int32(1)) & fx.Int32(1)
            )
            n_q = n_base + q_local
            q_valid = (q_local < fx.Int32(N_ACTIVE_Q)) & (n_q < next_n)
            n_q_safe = q_valid.select(n_q, fx.Int32(0))

            q_row_addr = (
                q_addr
                + fx.Int64(b) * sq_b
                + fx.Int64(n_q_safe) * sq_n
                + fx.Int64(h_local) * sq_h
                + fx.Int64(half * 64)
            )
            q_reg = [None] * 8
            scale256 = fx.Float32(256.0)
            for vi in range_constexpr(4):
                qv = _gload_v4i32(q_row_addr + fx.Int64(vi * 16), align=1)
                q_dec = []
                for wj in range_constexpr(4):
                    w_val = q_valid.select(qv[wj], fx.Int32(0))
                    p0, p1 = _decode_4fp8_to_bf16x2(w_val, scale256)
                    q_dec.append(p0)
                    q_dec.append(p1)
                qa0, qa1 = _make_wmma_pair_gfx11(q_dec, half)
                q_reg[vi] = qa0
                q_reg[4 + vi] = qa1

            # Per-query weights (half=0 -> h=0,1; half=1 -> h=2,3).
            # Q is exact E4M3FN; K is decoded at 2^-8 (normal BF16 down to 2^-17);
            w_lo = []
            w_hi = []
            h_lo_off = half * fx.Int32(2)
            for qi in range_constexpr(N_ACTIVE_Q):
                n_cur = n_base + fx.Int32(qi)
                in_q = n_cur < next_n
                r_safe = in_q.select(row_base + fx.Int32(qi), fx.Int32(0))
                w_base = w_addr + fx.Int64(r_safe) * sw_row * fx.Int64(4)
                wl = in_q.select(
                    _gload_f32(w_base + fx.Int64(h_lo_off) * fx.Int64(4)),
                    fx.Float32(0.0),
                )
                wh = in_q.select(
                    _gload_f32(w_base + fx.Int64(h_lo_off + fx.Int32(1)) * fx.Int64(4)),
                    fx.Float32(0.0),
                )
                w_lo.append(wl * scale256)
                w_hi.append(wh * scale256)

            bt_row_addr = bt_addr + fx.Int64(b) * sbt_b * fx.Int64(4)
            zero_f = fx.Float32(0.0)
            neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
            scale1 = fx.Float32(1.0)
            logits_row_addrs = [
                logits_addr + fx.Int64(row_base + fx.Int32(qi)) * sl_row * fx.Int64(4)
                for qi in range_constexpr(N_ACTIVE_Q)
            ]

            tok_in_page = wk * fx.Int32(16) + cc
            page_idx = split
            phys_cur = _gload_i32(bt_row_addr + fx.Int64(page_idx) * fx.Int64(4))
            while page_idx < total_pages:
                nxt_idx = page_idx + n_splits
                has_nxt = nxt_idx < total_pages
                phys_nxt = has_nxt.select(
                    _gload_i32(
                        bt_row_addr
                        + fx.Int64(has_nxt.select(nxt_idx, fx.Int32(0))) * fx.Int64(4)
                    ),
                    fx.Int32(-1),
                )
                pos = page_idx * fx.Int32(_PAGE_SIZE) + tok_in_page
                if (phys_cur >= fx.Int32(0)) & (phys_cur < num_pages):
                    page_base = kv_addr + fx.Int64(phys_cur) * kv_blk_stride
                    tok_safe = (pos < grp_max).select(tok_in_page, fx.Int32(0))
                    k_row_addr = (
                        page_base
                        + fx.Int64(tok_safe) * fx.Int64(_HEAD_DIM)
                        + fx.Int64(half * 64)
                    )
                    kv0 = _gload_v4i32(k_row_addr, align=16)
                    kv1 = _gload_v4i32(k_row_addr + fx.Int64(16), align=16)
                    kv2 = _gload_v4i32(k_row_addr + fx.Int64(32), align=16)
                    kv3 = _gload_v4i32(k_row_addr + fx.Int64(48), align=16)
                    sc = _gload_f32(
                        page_base
                        + fx.Int64(_PAGE_SIZE * _HEAD_DIM)
                        + fx.Int64(tok_safe) * fx.Int64(4),
                        align=4,
                    )

                    dot = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
                    fx.rocdl.sched_barrier(0)
                    for vi, kv_v4 in ((0, kv0), (1, kv1), (2, kv2), (3, kv3)):
                        k_dec = []
                        for wj in range_constexpr(4):
                            p0, p1 = _decode_4fp8_to_bf16x2(kv_v4[wj], scale1)
                            k_dec.append(p0)
                            k_dec.append(p1)
                        kb0, kb1 = _make_wmma_pair_gfx11(k_dec, half)
                        dot = _wmma_bf16_gfx11(q_reg[vi], kb0, dot)
                        dot = _wmma_bf16_gfx11(q_reg[4 + vi], kb1, dot)
                        fx.rocdl.sched_barrier(0)

                    for qi in range_constexpr(N_ACTIVE_Q):
                        r0 = _maxnum_f32(dot[2 * qi], zero_f) * w_lo[qi]
                        r1 = _maxnum_f32(dot[2 * qi + 1], zero_f) * w_hi[qi]
                        psum = r0 + r1
                        hsum = psum + psum.shuffle_xor(16, 32)
                        score = hsum * sc
                        if (half == fx.Int32(0)) & (pos < eff_sl[qi]):
                            _gstore_f32(
                                logits_row_addrs[qi] + fx.Int64(pos) * fx.Int64(4),
                                score,
                                align=4,
                            )
                else:
                    if half == fx.Int32(0):
                        for qi in range_constexpr(N_ACTIVE_Q):
                            if pos < eff_sl[qi]:
                                _gstore_f32(
                                    logits_row_addrs[qi] + fx.Int64(pos) * fx.Int64(4),
                                    neg_inf,
                                    align=4,
                                )
                phys_cur = phys_nxt
                page_idx = nxt_idx

    @flyc.jit
    def launch(
        q_addr: fx.Int64,
        kv_addr: fx.Int64,
        w_addr: fx.Int64,
        ctx_addr: fx.Int64,
        bt_addr: fx.Int64,
        logits_addr: fx.Int64,
        sq_b: fx.Int64,
        sq_n: fx.Int64,
        sq_h: fx.Int64,
        kv_blk_stride: fx.Int64,
        sw_row: fx.Int64,
        sbt_b: fx.Int64,
        sl_row: fx.Int64,
        next_n: fx.Int32,
        q_groups_per_b: fx.Int32,
        num_pages: fx.Int32,
        max_blocks: fx.Int32,
        max_model_len: fx.Int32,
        n_splits: fx.Int32,
        skip_topk: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_indexer_scores_kernel(
            q_addr,
            kv_addr,
            w_addr,
            ctx_addr,
            bt_addr,
            logits_addr,
            sq_b,
            sq_n,
            sq_h,
            kv_blk_stride,
            sw_row,
            sbt_b,
            sl_row,
            next_n,
            q_groups_per_b,
            num_pages,
            max_blocks,
            max_model_len,
            n_splits,
            skip_topk,
        ).launch(grid=[grid_x, n_splits, 1], block=[THREADS, 1, 1], stream=stream)

    return functools.partial(_run_compiled, launch)


def choose_n_splits(grid_x: int, max_pages: int) -> int:
    """Static HIP-graph-safe split-KV factor targeting 80 WGs (2 WGs/CU on gfx1151)."""
    if max_pages <= 0:
        return 1
    target = max(1, _GFX1151_TARGET_WGS // grid_x)
    return max(1, min(max_pages, target))


def flydsl_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    *,
    out_logits: torch.Tensor | None = None,
    skip_short_topk: int = 0,
    n_splits: int | None = None,
) -> torch.Tensor:
    """Compute paged FP8 MQA indexer logits on gfx1151 using FlyDSL BF16 WMMA."""
    assert q_fp8.ndim == 4, f"Expected 4D q_fp8 [B, NEXT_N, H, D], got {q_fp8.shape}"
    batch_size, next_n, num_heads, head_size = q_fp8.shape
    assert num_heads == _NUM_HEADS and head_size == _HEAD_DIM
    assert kv_cache_fp8.shape[1] == _PAGE_SIZE
    assert kv_cache_fp8.shape[-1] == _ROW_BYTES
    assert kv_cache_fp8.stride(-1) == 1 and kv_cache_fp8.stride(1) == _ROW_BYTES
    assert (
        q_fp8.stride(-1) == 1
        and weights.stride(-1) == 1
        and block_tables.stride(-1) == 1
    )

    rows = batch_size * next_n
    if out_logits is None:
        out_logits = torch.empty(
            (rows, max_model_len), dtype=torch.float32, device=q_fp8.device
        )
    if rows == 0:
        return out_logits

    cl = context_lens.reshape(-1)
    if not cl.is_contiguous():
        cl = cl.contiguous()
    ctx_per_row = not (next_n > 1 and cl.numel() == batch_size)

    q_groups_per_b = (next_n + 3) // 4
    grid_x = batch_size * q_groups_per_b
    n_active_q = min(4, next_n)
    max_blocks = block_tables.shape[1]
    max_pages = min(max_blocks, (max_model_len + _PAGE_SIZE - 1) // _PAGE_SIZE)

    if n_splits is None:
        n_splits = choose_n_splits(grid_x, max_pages)

    kv_blk_stride_bytes = int(kv_cache_fp8.stride(0)) * kv_cache_fp8.element_size()
    skip_short = skip_short_topk > 0

    launcher = _build_scores_wmma_kernel(
        CTX_PER_ROW=ctx_per_row,
        SKIP_SHORT=skip_short,
        N_ACTIVE_Q=n_active_q,
    )
    launcher(
        int(q_fp8.data_ptr()),
        int(kv_cache_fp8.data_ptr()),
        int(weights.data_ptr()),
        int(cl.data_ptr()),
        int(block_tables.data_ptr()),
        int(out_logits.data_ptr()),
        int(q_fp8.stride(0)),
        int(q_fp8.stride(1)),
        int(q_fp8.stride(2)),
        kv_blk_stride_bytes,
        int(weights.stride(0)),
        int(block_tables.stride(0)),
        int(out_logits.stride(0)),
        int(next_n),
        int(q_groups_per_b),
        int(kv_cache_fp8.shape[0]),
        int(max_blocks),
        int(max_model_len),
        int(n_splits),
        int(skip_short_topk),
        int(grid_x),
        torch.cuda.current_stream(),
    )
    return out_logits


@functools.cache
def warmup(device: torch.device, top_k: int, skip_short: bool) -> None:
    """Compile score and selection variants in the profiling forward."""
    cache = torch.zeros(1, 64, 1, 132, device=device, dtype=torch.uint8)
    table = torch.zeros(1, 1, device=device, dtype=torch.int32)
    counts = torch.ones(4, device=device, dtype=torch.int32)
    weights = torch.zeros(4, 4, device=device, dtype=torch.float32)
    q = torch.zeros(1, 4, 4, 128, device=device, dtype=torch.float8_e4m3fn)
    out = torch.empty(4, top_k, device=device, dtype=torch.int32)
    for n in range(1, 5):
        for size in {1, n}:
            lens = counts[:size]
            scores = flydsl_fp8_paged_mqa_logits(
                q[:, :n],
                cache,
                weights,
                lens,
                table,
                max(top_k, 64),
                skip_short_topk=top_k if skip_short else 0,
            )
            flydsl_stable_top_k_per_row_decode(
                scores, n, lens, out, n, scores.stride(0), 1, top_k
            )
