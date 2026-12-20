# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1201 BF16 WMMA with one fixed K traversal per TP2 projection."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .rdna import _use_decode_wmma, _wide_wmma
from .rdna_flydsl import _load_bias, _raw_load_v4i32, _store
from .rdna_wmma import _wmma_bf16

# (output, input) -> K tile, column stagger, K waves.
# Wide batches use the same partitions and FP32 reduction in Triton.
_CONFIG = {
    (131072, 3072): (128, 24, 1),
    (9216, 3072): (128, 24, 1),
    (3072, 768): (128, 6, 1),
    (768, 3072): (64, 4, 6),
    (48, 3072): (64, 1, 16),
    (132, 3072): (64, 1, 12),
}


@functools.cache
def _build_bf16_wmma(
    M: int,
    N: int,
    K: int,
    STRIDE_W: int,
    HEAD: bool,
    HAS_BIAS: bool,
    BIAS_BF16: bool,
    BK: int,
    STAGGER: int,
    WAVES_K: int,
    X_LDS: bool,
):
    assert M >= 1 and N >= 1 and K >= BK
    assert BK in (64, 128)
    assert not HEAD or WAVES_K == 1
    assert 1 <= WAVES_K <= 32
    assert K % (BK * WAVES_K) == 0
    assert STRIDE_W >= K and STRIDE_W % 8 == 0

    MT = (M + 15) // 16
    NTILES = (N + 15) // 16
    N_TAIL = (N % 16) != 0
    K_PART = K // WAVES_K
    STEPS = K_PART // BK
    assert STEPS >= 1
    assert STAGGER >= 1 and (STAGGER == 1 or STEPS >= STAGGER)
    STG_STEP = max(1, STEPS // STAGGER)
    W_ROW_DW = 36 if BK == 64 else 68
    W_WAVE_DW = 16 * W_ROW_DW
    X_ROW_DW = W_ROW_DW
    X_EXTRA = M * X_ROW_DW if X_LDS else 0
    TOTAL_LDS_DW = WAVES_K * (W_WAVE_DW + X_EXTRA)
    assert TOTAL_LDS_DW * 4 <= 65536
    THREADS_X = 32
    X_CHUNKS_PER_ROW = BK // 8  # 8 (BK=64) or 16 (BK=128) 16B chunks per row
    X_TOTAL_CHUNKS = M * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS_X - 1) // THREADS_X
    K16_SUBS = BK // 16  # 4 (BK=64) or 8 (BK=128)
    KH_HALVES = BK // 64  # 1 (BK=64) or 2 (BK=128)
    W_ROW_BYTES = STRIDE_W * 2
    X_ROW_BYTES = K * 2
    NT_LOAD_AUX = 1

    @flyc.kernel
    def bf16_wmma_kernel(
        x: fx.Tensor,
        w: fx.Tensor,
        b: fx.Tensor,
        y: fx.Tensor,
    ):
        xp, wp, bp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, b, y)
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
        tile = fx.block_idx.x
        k_base = wk * K_PART
        n = tile * 16 + cc
        wbase_lds = wk * W_WAVE_DW
        xbase_lds = WAVES_K * W_WAVE_DW + wk * X_EXTRA

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        # Row-major coalesced W load coordinates:
        # r4 in 0..3, c8 in 0..7 -> 8 lanes read one full 128B cache line (64 BF16s).
        r4 = lane // 8
        c8 = lane % 8
        w_st_base = wbase_lds + r4 * W_ROW_DW + c8 * 4
        if const_expr(N_TAIL):
            w_ld_rows = []
            for g in range_constexpr(4):
                rw = tile * 16 + g * 4 + r4
                rw_c = (rw < N).select(rw, fx.Int32(0))
                w_ld_rows.append(rw_c * W_ROW_BYTES + c8 * 16)
        else:
            w_ld_base = (tile * 16 + r4) * W_ROW_BYTES + c8 * 16

        rd_w_base = wbase_lds + cc * W_ROW_DW + (half * 4)
        if const_expr(X_LDS):
            x_lds_rows = [
                (xbase_lds + ((mt * 16 + cc) % M) * X_ROW_DW)
                for mt in range_constexpr(MT)
            ]
        else:
            x_gmem_rows = [
                (((mt * 16 + cc) % M) * X_ROW_BYTES + (half * 16))
                for mt in range_constexpr(MT)
            ]

        if const_expr(STAGGER > 1):
            st0 = ((tile % STAGGER) * STG_STEP) % STEPS
        else:
            st0 = fx.Int32(0)

        def step_k(ii):
            if const_expr(STAGGER > 1):
                si = ii + st0
                si = (si >= STEPS).select(si - STEPS, si)
                return k_base + si * BK
            return k_base + ii * BK

        def issue_w(k_start):
            k_bytes = k_start * 2
            regs = []
            for kh in range_constexpr(KH_HALVES):
                kh_bytes = kh * 128
                for g in range_constexpr(4):
                    if const_expr(N_TAIL):
                        regs.append(
                            _raw_load_v4i32(
                                wp, w_ld_rows[g] + k_bytes, kh_bytes, NT_LOAD_AUX
                            )
                        )
                    else:
                        regs.append(
                            _raw_load_v4i32(
                                wp,
                                w_ld_base + k_bytes,
                                g * 4 * W_ROW_BYTES + kh_bytes,
                                NT_LOAD_AUX,
                            )
                        )
            return regs

        def store_w(w_regs):
            for kh in range_constexpr(KH_HALVES):
                kh_dw = kh * 32
                for g in range_constexpr(4):
                    fx.ptr_store(
                        w_regs[kh * 4 + g],
                        smem_ptr + (w_st_base + g * 4 * W_ROW_DW + kh_dw),
                    )

        def load_x_to_lds(k_col):
            k_bytes = k_col * 2
            for b_start in range_constexpr(0, X_LD_ITERS, 4):
                b_end = min(b_start + 4, X_LD_ITERS)
                x_regs = []
                for it in range_constexpr(b_start, b_end):
                    cid = it * THREADS_X + lane
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    xr_c = (xr < M).select(xr, fx.Int32(0))
                    x_regs.append(
                        _raw_load_v4i32(
                            xp, xr_c * X_ROW_BYTES + k_bytes + xc * 16, 0, 0
                        )
                    )
                for j, it in enumerate(range(b_start, b_end)):
                    cid = it * THREADS_X + lane
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    if cid < X_TOTAL_CHUNKS:
                        fx.ptr_store(
                            x_regs[j],
                            smem_ptr + (xbase_lds + xr * X_ROW_DW + xc * 4),
                        )

        def load_x_direct(k_col):
            k_bytes = k_col * 2
            x_cur = []
            for k16 in range_constexpr(K16_SUBS):
                sub_bytes = k16 * 32
                x_sub = []
                for mt in range_constexpr(MT):
                    x_sub.append(
                        _raw_load_v4i32(xp, x_gmem_rows[mt] + k_bytes, sub_bytes, 0)
                    )
                x_cur.append(x_sub)
            return x_cur

        def load_b_lds(k16):
            off = rd_w_base + k16 * 8
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)],
                fx.Int32,
            )

        def load_a_lds(mt, k16):
            off = x_lds_rows[mt] + k16 * 8 + (half * 4)
            return fx.Vector.from_elements(
                [smem[off + i] for i in range_constexpr(4)],
                fx.Int32,
            )

        def mma_step_lds():
            for k16 in range_constexpr(K16_SUBS):
                b_vec = load_b_lds(k16)
                for mt in range_constexpr(MT):
                    a_vec = load_a_lds(mt, k16)
                    accs[mt].store(_wmma_bf16(a_vec, b_vec, accs[mt].load()))

        def mma_step_direct(x_cur):
            for k16 in range_constexpr(K16_SUBS):
                b_vec = load_b_lds(k16)
                for mt in range_constexpr(MT):
                    accs[mt].store(_wmma_bf16(x_cur[k16][mt], b_vec, accs[mt].load()))

        # Stage the first weight tile in LDS.
        k0 = step_k(fx.Int32(0))
        w_f0 = issue_w(k0)
        store_w(w_f0)

        # Fetch the next weight tile while computing this one.
        for ii in range(STEPS - 1):
            k_cur = step_k(ii)
            k_nxt = step_k(ii + 1)
            if const_expr(X_LDS):
                load_x_to_lds(k_cur)
                fx.rocdl.sched_barrier(0)
                w_nxt = issue_w(k_nxt)
                fx.rocdl.sched_barrier(0)
                mma_step_lds()
                fx.rocdl.sched_barrier(0)
                store_w(w_nxt)
                fx.rocdl.sched_barrier(0)
            else:
                x_cur = load_x_direct(k_cur)
                fx.rocdl.sched_barrier(0)
                w_nxt = issue_w(k_nxt)
                fx.rocdl.sched_barrier(0)
                mma_step_direct(x_cur)
                fx.rocdl.sched_barrier(0)
                store_w(w_nxt)

        k_last = step_k(fx.Int32(STEPS - 1))
        if const_expr(X_LDS):
            load_x_to_lds(k_last)
            fx.rocdl.sched_barrier(0)
            mma_step_lds()
        else:
            x_last = load_x_direct(k_last)
            fx.rocdl.sched_barrier(0)
            mma_step_direct(x_last)

        bias_val = fx.Float32(0.0)
        if const_expr(HAS_BIAS):
            n_b = (n < N).select(n, fx.Int32(0)) if const_expr(N_TAIL) else n
            bias_val = _load_bias(bp, n_b, BIAS_BF16)

        if const_expr(WAVES_K > 1):
            for mt in range_constexpr(MT):
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
                for j in range_constexpr(8):
                    row_local = half * 8 + j
                    smem[wk * 256 + row_local * 16 + cc] = accs[mt][j].bitcast(fx.Int32)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
                if wk == 0:
                    for j in range_constexpr(8):
                        row_local = half * 8 + j
                        row_out = mt * 16 + row_local
                        write = row_out < M
                        if const_expr(N_TAIL):
                            write = write & (n < N)
                        if write:
                            base_off = row_local * 16 + cc
                            tot = smem[base_off].bitcast(fx.Float32)
                            for s in range_constexpr(WAVES_K - 1):
                                tot = tot + smem[(s + 1) * 256 + base_off].bitcast(
                                    fx.Float32
                                )
                            if const_expr(HAS_BIAS):
                                tot = tot + bias_val
                            _store(
                                yp, row_out * N + n, tot.to(fx.BFloat16), fx.BFloat16
                            )
        else:
            for mt in range_constexpr(MT):
                for j in range_constexpr(8):
                    row_out = mt * 16 + half * 8 + j
                    write = row_out < M
                    if const_expr(N_TAIL):
                        write = write & (n < N)
                    if write:
                        v = accs[mt][j]
                        if const_expr(HAS_BIAS):
                            v = v + bias_val
                        if const_expr(HEAD):
                            _store(yp, row_out * N + n, v, fx.Float32)
                        else:
                            _store(yp, row_out * N + n, v.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        b: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        bf16_wmma_kernel(x, w, b, y).launch(
            grid=(NTILES,), block=(WAVES_K * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def bf16_linear(x, weight, bias=None, *, head=False):
    n, k = weight.shape
    config = _CONFIG.get((n, k))
    if (
        config is None
        or head != (n == 131072)
        or weight.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or weight.stride(1) != 1
        or weight.stride(0) % 8
        or x.shape[-1] != k
        or not x.numel()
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
    m = x.numel() // k
    bk, stagger, waves_k = config
    if not _use_decode_wmma(m):
        return _wide_wmma(x, weight, None, bias, head, stagger, waves_k)
    stride = weight.stride(0)
    span = (n - 1) * stride + k
    if stride < k or span >= 1 << 30:
        return None
    x_lds = bk == 128 and (k == 768 or m > 32)
    kernel = _build_bf16_wmma(
        m,
        n,
        k,
        stride,
        head,
        bias is not None,
        bias is None or bias.dtype == torch.bfloat16,
        bk,
        stagger,
        waves_k,
        x_lds,
    )
    flat = x.contiguous().view(-1)
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32 if head else torch.bfloat16)
    kernel(
        flat.view(torch.int32),
        weight.as_strided((span,), (1,)).view(torch.int32),
        bias if bias is not None else flat,
        y.view(-1),
        torch.cuda.current_stream(),
    )
    return y
