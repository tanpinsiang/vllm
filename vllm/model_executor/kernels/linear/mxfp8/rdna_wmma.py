# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed E4M3FN x E8M0 projection with wave32 BF16 WMMA and FP32 accumulation."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.platforms.rocm import on_gfx1201
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .rdna_flydsl import (
    _NT_LOAD_AUX,
    _SIGN_BYTES,
    _decode_byte_slow,
    _load_bias,
    _load_elem,
    _raw_load_v4i32,
    _store,
)

_SIGN_HI16 = 0x80008000 - (1 << 32)
_GFX12 = on_gfx1201()


def _cvt_f32_fp8(word_i32, byte_sel: int):
    """RDNA4 (gfx12) hardware OCP E4M3FN byte -> FP32 (`v_cvt_f32_fp8`)."""
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32,
            "llvm.amdgcn.cvt.f32.fp8",
            [fx.Int32(word_i32).ir_value(), fx.Int32(byte_sel).ir_value()],
            [],
            [],
        )
    )


def _wmma_bf16(a, b, c):
    # ROCDL selects the gfx12 overload for 8-element wave32 operands.
    ty = ir.VectorType.get([8 if _GFX12 else 16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _pack_bf16_pair(bf0, bf1):
    """Pack two fx.BFloat16 scalars into one fx.Int32 (bf0 in lo16, bf1 in hi16)."""
    lo = bf0.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) & 0xFFFF
    hi = bf1.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) << 16
    return lo | hi


def _select_config(m: int, n: int, k: int, panel: bool) -> tuple[int, int, bool, int]:
    """Return waves, K stagger, half-tile X staging and split count.

    Only waves and staging can depend on M. Keep the K order fixed across
    batches, including when the number of waves sharing X changes.
    """
    tiles = n // 16
    steps = k // 128
    if panel:
        # Match the 128-column K stagger of the narrow Triton panel path.
        waves = 2 if k % 4096 == 0 or m < 24 or k == 2048 else 4
        return waves if tiles >= steps else 1, steps, False, 1
    if _GFX12:
        # Fill the 32 WGPs with split-K for narrow TP2 projections.
        if (n, k) == (512, 3072):
            return 1, 2, m > 24, 12
        if (n, k) == (2048, 3072):
            return 2 if m > 24 else 1, 8, False, 3
        if (n, k) == (2560, 3072):
            return 1, 12, m > 24, 2
        if (n, k) == (3072, 2048):
            return 1, 16, False, 1
        if (n, k) == (6144, 3072):
            return 2 if m <= 16 else 4, 8, False, 1
        if (n, k) == (3072, 6144):
            return 2, 12, False, 2
    if tiles <= 64 and k % 512 == 0 and k >= 1024:
        return 1, min(6, steps // 4), False, 4
    if k % 4096 == 0:
        return 1, 32, m > 24, 1
    if k == 2048 or k % 6144 == 0:
        waves = 2 if (k == 2048 or m > 24) and tiles % 32 == 0 else 1
        return waves, 16, False, 1
    stagger = min(8, steps)
    if tiles >= 256 and tiles % (4 * stagger) == 0:
        waves = 2 if m < 24 and tiles <= 288 else 4
    elif tiles >= 128 and tiles % (2 * stagger) == 0 and m > 24:
        waves = 2
    else:
        waves = 1
    return waves, stagger, False, 1


@functools.cache
def _build_mxfp8_wmma(
    M: int, N: int, K: int, HAS_BIAS: bool, BIAS_BF16: bool, PANEL: bool
):
    WAVES, STAGGER, HALF_X, SPLIT_K = _select_config(M, N, K, PANEL)
    MT = (M + 15) // 16
    NTILES = N // 16
    K_PART = K // SPLIT_K
    STEPS = K_PART // 128
    STG_STEP = STEPS // STAGGER
    # Waves sharing X must start on the same K slice. Pad the last group
    # when a panel has fewer than WAVES tiles at the same stagger.
    GROUP = WAVES * STAGGER if WAVES > 1 else 1
    GRID = ((NTILES + GROUP - 1) // GROUP) * GROUP // WAVES
    PAD = NTILES % GROUP != 0

    W_ROW_DW = 34 if _GFX12 else 36  # 32 data dwords plus bank padding
    W_K_STRIDE = 16 if PANEL else 1
    W_LD_STEP = 512 if PANEL else 4 * K
    W_ST_STEP = 8 if PANEL else 4 * W_ROW_DW
    W_WAVE_DW = 16 * W_ROW_DW
    X_ROW_DW = 36 if HALF_X else 68  # 32+4 dwords (64 bf16) or 64+4 dwords (128 bf16)
    X_TOTAL_DW = M * X_ROW_DW
    TOTAL_LDS_DW = WAVES * W_WAVE_DW + X_TOTAL_DW

    THREADS = WAVES * 32
    X_CHUNKS_PER_ROW = 8 if HALF_X else 16  # 16B chunks per row of X tile
    X_TOTAL_CHUNKS = M * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS
    EMIT_BIAS = HAS_BIAS and (SPLIT_K == 1)

    @flyc.kernel
    def mxfp8_wmma_kernel(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        b: fx.Tensor,
        y: fx.Tensor,
    ):
        xp, wp, sp, bp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, b, y)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        if const_expr(WAVES > 1):
            stg = fx.block_idx.x % STAGGER
            grp = fx.block_idx.x // STAGGER
            tile = (grp * WAVES + wk) * STAGGER + stg
        else:
            tile = fx.block_idx.x * WAVES + wk

        sk = fx.block_idx.y if const_expr(SPLIT_K > 1) else fx.Int32(0)
        k_base = sk * K_PART
        if const_expr(PAD):
            valid = tile < NTILES
            tile = valid.select(tile, tile % STAGGER)
        n = tile * 16 + cc
        wbase_lds = wk * W_WAVE_DW
        xbase_lds = WAVES * W_WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        x_lds_rows = [
            (xbase_lds + ((mt * 16 + cc) % M) * X_ROW_DW) for mt in range_constexpr(MT)
        ]
        s_row_i32 = n * (K // 128)
        rd_lds_base = wbase_lds + cc * W_ROW_DW + half * (2 if _GFX12 else 4)

        if const_expr(PANEL):
            # [N/16, K/32, 16, 32]. Scales still use the row-major copy.
            w_ld_base = tile * 16 * K + lane * 16
            w_st_base = wbase_lds + (lane // 2) * W_ROW_DW + (lane % 2) * 4
        else:
            r4 = lane // 8
            c4 = lane % 8
            w_ld_base = (tile * 16 + r4) * K + c4 * 16
            w_st_base = wbase_lds + r4 * W_ROW_DW + c4 * 4

        if const_expr(STAGGER > 1):
            st0 = ((tile % STAGGER) * STG_STEP) % STEPS
        else:
            st0 = fx.Int32(0)

        def step_k(ii):
            if const_expr(STAGGER > 1):
                si = ii + st0
                si = (si >= STEPS).select(si - STEPS, si)
                return k_base + si * 128
            return k_base + ii * 128

        def load_x_to_lds(k_col):
            k_bytes = k_col * 2
            if const_expr(HALF_X and not _GFX12):
                for it in range(X_LD_ITERS):
                    cid = it * THREADS + tid
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    if cid < X_TOTAL_CHUNKS:
                        xv = _raw_load_v4i32(xp, xr * K * 2 + k_bytes + xc * 16, 0, 0)
                        fx.ptr_store(
                            xv, smem_ptr + (xbase_lds + xr * X_ROW_DW + xc * 4)
                        )
            else:
                for b_start in range_constexpr(0, X_LD_ITERS, 4):
                    b_end = min(b_start + 4, X_LD_ITERS)
                    x_regs = []
                    for it in range_constexpr(b_start, b_end):
                        cid = it * THREADS + tid
                        xr = cid // X_CHUNKS_PER_ROW
                        xc = cid % X_CHUNKS_PER_ROW
                        xr_c = (xr < M).select(xr, fx.Int32(0))
                        x_regs.append(
                            _raw_load_v4i32(xp, xr_c * K * 2 + k_bytes + xc * 16, 0, 0)
                        )
                    for j, it in enumerate(range(b_start, b_end)):
                        cid = it * THREADS + tid
                        xr = cid // X_CHUNKS_PER_ROW
                        xc = cid % X_CHUNKS_PER_ROW
                        if cid < X_TOTAL_CHUNKS:
                            fx.ptr_store(
                                x_regs[j],
                                smem_ptr + (xbase_lds + xr * X_ROW_DW + xc * 4),
                            )

        def issue_w128(k_start):
            return [
                _raw_load_v4i32(
                    wp, w_ld_base + k_start * W_K_STRIDE, g * W_LD_STEP, _NT_LOAD_AUX
                )
                for g in range_constexpr(4)
            ]

        def store_w128(w_regs):
            for g in range_constexpr(4):
                fx.ptr_store(w_regs[g], smem_ptr + (w_st_base + g * W_ST_STEP))

        def load_x_a(mt, x_blk, k16_sub):
            off = x_lds_rows[mt] + x_blk * 16 + k16_sub * 8
            if const_expr(_GFX12):
                off = off + half * 4
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4 if _GFX12 else 8)], fx.Int32
            )

        def decode_blks(blk_base, n_blks, s_word):
            for sub in range(n_blks):
                blk = blk_base + sub
                sb = (s_word >> (blk * 8)) & 255
                lds_off = rd_lds_base + blk * 8
                w4_0 = smem[lds_off]
                w4_1 = smem[lds_off + 1]
                # On gfx12 each lane owns 8 bytes from each K16 step.
                second = 4 if const_expr(_GFX12) else 2
                w4_2 = smem[lds_off + second]
                w4_3 = smem[lds_off + second + 1]
                w4 = [w4_0, w4_1, w4_2, w4_3]

                m0 = (w4_0 & 0x7F7F7F7F) + 0x01010101
                m1 = (w4_1 & 0x7F7F7F7F) + 0x01010101
                m2 = (w4_2 & 0x7F7F7F7F) + 0x01010101
                m3 = (w4_3 & 0x7F7F7F7F) + 0x01010101
                has_nan = (((m0 | m1) | (m2 | m3)) & _SIGN_BYTES) != 0

                raw8 = fx.make_rmem_tensor(8, fx.Int32)
                if (sb < 10) | (sb > 246) | has_nan:
                    scale = (
                        (sb == 0)
                        .select(fx.Int32(0x400000), sb << 23)
                        .bitcast(fx.Float32)
                    )
                    for wi in range_constexpr(4):
                        wd = w4[wi]
                        bf0 = _decode_byte_slow(wd & 255, scale)
                        bf1 = _decode_byte_slow((wd >> 8) & 255, scale)
                        bf2 = _decode_byte_slow((wd >> 16) & 255, scale)
                        bf3 = _decode_byte_slow((wd >> 24) & 255, scale)
                        raw8[wi * 2] = _pack_bf16_pair(bf0, bf1)
                        raw8[wi * 2 + 1] = _pack_bf16_pair(bf2, bf3)
                else:
                    if const_expr(_GFX12):
                        scale = (sb << 23).bitcast(fx.Float32)
                        for wi in range_constexpr(4):
                            wd = w4[wi]
                            v0 = _cvt_f32_fp8(wd, 0) * scale
                            v1 = _cvt_f32_fp8(wd, 1) * scale
                            v2 = _cvt_f32_fp8(wd, 2) * scale
                            v3 = _cvt_f32_fp8(wd, 3) * scale
                            raw8[wi * 2] = fx.rocdl.perm_b32(
                                v1.bitcast(fx.Int32), v0.bitcast(fx.Int32), 0x07060302
                            )
                            raw8[wi * 2 + 1] = fx.rocdl.perm_b32(
                                v3.bitcast(fx.Int32), v2.bitcast(fx.Int32), 0x07060302
                            )
                    else:
                        scale256 = ((sb + 8) << 23).bitcast(fx.Float32)
                        for wi in range_constexpr(4):
                            wd = w4[wi]
                            f16_02 = ((wd & 0x007F007F) << 7) | ((wd & 0x00800080) << 8)
                            f16_13 = ((wd & 0x7F007F00) >> 1) | (wd & _SIGN_HI16)
                            v0 = (
                                f16_02.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32)
                                * scale256
                            )
                            v2 = (f16_02 >> 16).to(fx.Int16).bitcast(fx.Float16).to(
                                fx.Float32
                            ) * scale256
                            v1 = (
                                f16_13.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32)
                                * scale256
                            )
                            v3 = (f16_13 >> 16).to(fx.Int16).bitcast(fx.Float16).to(
                                fx.Float32
                            ) * scale256
                            raw8[wi * 2] = fx.rocdl.perm_b32(
                                v1.bitcast(fx.Int32), v0.bitcast(fx.Int32), 0x07060302
                            )
                            raw8[wi * 2 + 1] = fx.rocdl.perm_b32(
                                v3.bitcast(fx.Int32), v2.bitcast(fx.Int32), 0x07060302
                            )

                if const_expr(_GFX12):
                    b0_elems = [raw8[t] for t in range_constexpr(4)]
                    b1_elems = [raw8[t + 4] for t in range_constexpr(4)]
                else:
                    # Gfx11 duplicates each K16 operand across the wave halves.
                    b0_elems = []
                    b1_elems = []
                    for t in range_constexpr(8):
                        d = raw8[t]
                        od = d.shuffle_xor(16, 32)
                        b0_elems.append((half == 0).select(d, od))
                        b1_elems.append((half == 0).select(od, d))
                b_k0 = fx.Vector.from_elements(b0_elems, fx.Int32)
                b_k1 = fx.Vector.from_elements(b1_elems, fx.Int32)

                for mt in range_constexpr(MT):
                    a0 = load_x_a(mt, sub, 0)
                    accs[mt].store(_wmma_bf16(a0, b_k0, accs[mt].load()))
                for mt in range_constexpr(MT):
                    a1 = load_x_a(mt, sub, 1)
                    accs[mt].store(_wmma_bf16(a1, b_k1, accs[mt].load()))

        s_buf = fx.make_rmem_tensor(1, fx.Int32)
        k0 = step_k(fx.Int32(0))
        w_f0 = issue_w128(k0)
        s_buf[0] = _load_elem(sp, s_row_i32 + k0 // 128, fx.Int32)
        store_w128(w_f0)

        def sync_x():
            if const_expr(WAVES > 1):
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        def stage_x(k_cur):
            load_x_to_lds(k_cur)
            sync_x()
            if const_expr(HALF_X):
                fx.rocdl.sched_barrier(0)
                decode_blks(fx.Int32(0), 2, s_buf[0])
                sync_x()
                load_x_to_lds(k_cur + 64)
                sync_x()

        for ii in range(STEPS - 1):
            k_cur = step_k(ii)
            k_nxt = step_k(ii + 1)
            stage_x(k_cur)
            w_nxt = issue_w128(k_nxt)
            s_nxt = _load_elem(sp, s_row_i32 + k_nxt // 128, fx.Int32)
            fx.rocdl.sched_barrier(0)
            decode_blks(fx.Int32(2 if HALF_X else 0), 2 if HALF_X else 4, s_buf[0])
            fx.rocdl.sched_barrier(0)
            store_w128(w_nxt)
            s_buf[0] = s_nxt
            sync_x()
        stage_x(step_k(fx.Int32(STEPS - 1)))
        decode_blks(fx.Int32(2 if HALF_X else 0), 2 if HALF_X else 4, s_buf[0])

        bias_val = fx.Float32(0.0)
        if const_expr(EMIT_BIAS):
            bias_val = _load_bias(bp, n, BIAS_BF16)

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                if const_expr(_GFX12):
                    row_out = mt * 16 + half * 8 + j
                else:
                    row_out = mt * 16 + 2 * j + half
                write = row_out < M
                if const_expr(PAD):
                    write = write & valid
                if write:
                    if const_expr(SPLIT_K > 1):
                        _store(yp, (sk * M + row_out) * N + n, accs[mt][j], fx.Float32)
                    else:
                        v = accs[mt][j]
                        if const_expr(EMIT_BIAS):
                            v = v + bias_val
                        _store(yp, row_out * N + n, v.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        b: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        mxfp8_wmma_kernel(x, w, s, b, y).launch(
            grid=(GRID, SPLIT_K), block=(WAVES * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_splitk_reduce(M: int, N: int, SPLIT_K: int, HAS_BIAS: bool, BIAS_BF16: bool):
    """Fixed-order vectorized FP32 split-K reduction + optional bias -> BF16."""
    assert (M * N) % 4 == 0 and N % 4 == 0
    TOTAL4 = (M * N) // 4
    THREADS = 256
    BLOCKS = (TOTAL4 + THREADS - 1) // THREADS
    STRIDE_BYTES = M * N * 4

    @flyc.kernel
    def splitk_reduce(p: fx.Tensor, b: fx.Tensor, y: fx.Tensor):
        pp, bp, yp = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (p, b, y)]
        idx4 = fx.block_idx.x * THREADS + fx.thread_idx.x
        if idx4 < TOTAL4:
            off_b = idx4 * 16
            v = _raw_load_v4i32(pp, off_b, 0, 0)
            a0 = v[0].bitcast(fx.Float32)
            a1 = v[1].bitcast(fx.Float32)
            a2 = v[2].bitcast(fx.Float32)
            a3 = v[3].bitcast(fx.Float32)
            for s in range_constexpr(SPLIT_K - 1):
                vn = _raw_load_v4i32(pp, off_b, (s + 1) * STRIDE_BYTES, 0)
                a0 = a0 + vn[0].bitcast(fx.Float32)
                a1 = a1 + vn[1].bitcast(fx.Float32)
                a2 = a2 + vn[2].bitcast(fx.Float32)
                a3 = a3 + vn[3].bitcast(fx.Float32)
            base = idx4 * 4
            if const_expr(HAS_BIAS):
                col = base % N
                a0 = a0 + _load_bias(bp, col, BIAS_BF16)
                a1 = a1 + _load_bias(bp, col + 1, BIAS_BF16)
                a2 = a2 + _load_bias(bp, col + 2, BIAS_BF16)
                a3 = a3 + _load_bias(bp, col + 3, BIAS_BF16)
            _store(yp, base, a0.to(fx.BFloat16), fx.BFloat16)
            _store(yp, base + 1, a1.to(fx.BFloat16), fx.BFloat16)
            _store(yp, base + 2, a2.to(fx.BFloat16), fx.BFloat16)
            _store(yp, base + 3, a3.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(p: fx.Tensor, b: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        splitk_reduce(p, b, y).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def flydsl_mxfp8_wmma(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    panel: bool = False,
) -> torch.Tensor | None:
    n, k = weight.shape
    if (
        not n
        or not k
        or n % 16 != 0
        or k % 128 != 0
        or k < 256
        or weight.dtype != torch.float8_e4m3fn
        or x.dtype != torch.bfloat16
        or x.shape[-1] != k
        or not weight.is_contiguous()
        or scales.dtype != torch.uint8
        or not scales.is_contiguous()
        or scales.shape != (n, k // 32)
    ):
        return None
    m = x.numel() // k
    if (
        m <= 0
        or m > 48
        or n * k >= 2**31
        or m * k * 2 >= 2**31
        or (
            bias is not None
            and (
                bias.shape != (n,)
                or not bias.is_contiguous()
                or bias.dtype not in (torch.bfloat16, torch.float32)
            )
        )
    ):
        return None

    split_k = _select_config(m, n, k, panel)[-1]
    has_bias = bias is not None
    bias_bf16 = bias is None or bias.dtype == torch.bfloat16
    x_c = x.contiguous()
    b_arg = (bias if bias is not None else x_c).view(-1)
    stream = torch.cuda.current_stream()

    y = torch.empty((*x.shape[:-1], n), dtype=torch.bfloat16, device=x.device)
    out = y if split_k == 1 else x.new_empty((split_k, m, n), dtype=torch.float32)
    _build_mxfp8_wmma(m, n, k, has_bias, bias_bf16, panel)(
        x_c.view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1).view(torch.int32),
        b_arg,
        out.view(-1),
        stream,
    )
    if split_k > 1:
        _build_splitk_reduce(m, n, split_k, has_bias, bias_bf16)(
            out.view(-1).view(torch.int32), b_arg, y.view(-1), stream
        )
    return y
