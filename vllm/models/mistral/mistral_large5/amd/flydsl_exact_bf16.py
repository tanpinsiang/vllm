# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 BF16 kernels with the reduction order of each served projection.

The four-row path follows wvSplitK's DOT2 and DPP tree. Larger projections
use MFMA with the same 512-element shards, Stream-K splits and StaggerU
rotation as their corresponding wvSplitKrc and hipBLASLt solutions.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import create_llvm_ptr
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
    ptr_arg,
)
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T

WAVE_SIZE = 64
DMA_VEC = 8
MFMA_K = 32
GFX950_NUM_XCDS = 8
A_CHUNK = 8
K_STEP = WAVE_SIZE * A_CHUNK


@functools.lru_cache(maxsize=256)
def compile_exact_small_gemm(
    n: int,
    k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    k_waves: int,
    mode: str,
    use_xcd: bool = True,
):
    """Compile a bit-exact gfx950 skinny BF16 GEMM kernel."""
    assert block_m in (16, 32), f"block_m={block_m} must be 16 or 32"
    assert block_n % 16 == 0
    assert block_k % MFMA_K == 0 and WAVE_SIZE % (block_k // DMA_VEC) == 0
    assert k % block_k == 0

    TA, TN, KC, K_WAVES = block_m, block_n, block_k, k_waves
    MF = TA // 16
    NF = TN // 16
    N_BLOCKS = (n + TN - 1) // TN
    CPR = KC // DMA_VEC
    ROWS_PER_INST = WAVE_SIZE // CPR
    assert TA % ROWS_PER_INST == 0 and TN % ROWS_PER_INST == 0
    R = TA + TN
    IPC = R // ROWS_PER_INST
    A_INSTS = TA // ROWS_PER_INST
    STEPS = KC // MFMA_K
    STAGE_ELEMS = R * KC
    BLOCK_THREADS = K_WAVES * WAVE_SIZE
    ROW_GROUP = max(1, 16 // CPR)
    XCD = (
        GFX950_NUM_XCDS
        if (use_xcd and N_BLOCKS >= GFX950_NUM_XCDS and N_BLOCKS % GFX950_NUM_XCDS == 0)
        else 0
    )
    N_ALIGNED = n % TN == 0

    # Determine per-wave K chunks and stages
    if mode == "seq":
        assert K_WAVES == 1
        CHUNKS = k // KC
        KS = k
    elif mode == "wvsplitkrc":
        if K_WAVES > 1:
            assert k % 512 == 0 and k // 512 == K_WAVES
            KS = 512
            CHUNKS = KS // KC
        else:
            KS = k
            CHUNKS = k // KC
    elif mode in ("lsu4_m", "lsu4_n"):
        assert k % 1024 == 0 and K_WAVES == 4 and 256 % KC == 0
        KS = k // 4  # 768 for K=3072
        CHUNKS = KS // KC  # 3 DUs * (256 // KC)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    max_lds_st = max(1, (163840 // 2) // (K_WAVES * STAGE_ELEMS))
    ST = min(stages, CHUNKS, max_lds_st)
    assert (ST - 1) * IPC <= 63, f"vmcnt overflow: ST={ST}, IPC={IPC}"

    WAVE_ELEMS = ST * STAGE_ELEMS
    # Check LDS capacity for both mainloop ring and K_WAVES > 1 reduction
    RED_ELEMS_F32 = MF * NF * WAVE_SIZE * 4  # per wave in swapped accumulator order
    if K_WAVES > 1:
        WAVE_ELEMS = max(WAVE_ELEMS, RED_ELEMS_F32 * 2)  # bf16 elems = 2 * f32 elems
    LDS_ELEMS = K_WAVES * WAVE_ELEMS
    assert LDS_ELEMS * 2 <= 163840, f"LDS overflow: {LDS_ELEMS * 2} bytes"

    EPI_SLOTS = MF * (TN // 4) * 16

    def swz(r, c):
        return c ^ ((r // ROW_GROUP) % CPR)

    @fx.struct
    class ExactSmem:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    KERNEL_NAME = f"exact_bf16_{mode}_n{n}_k{k}_t{TA}x{TN}x{KC}x{ST}_kw{K_WAVES}"

    def mfma(b_fr, a_fr, acc):
        return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [b_fr, a_fr, acc, 0, 0, 0])

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        C: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        m: fx.Int32,
    ):
        acc_init = fx.Vector.filled(4, 0.0, fx.Float32)

        lds = fx.SharedAllocator().allocate(ExactSmem).peek()
        buf_ptr = lds.buf.ptr
        red_ptr = fx.recast_iter(fx.Float32, buf_ptr)

        tid = fx.Index(fx.thread_idx.x)
        wid = tid // WAVE_SIZE
        lane = tid % WAVE_SIZE
        ln = lane % 16
        lg = lane // 16

        bid_x = fx.Index(fx.block_idx.x)
        bid_y = fx.Index(fx.block_idx.y)

        if const_expr(XCD > 0):
            n0 = ((bid_x % XCD) * (N_BLOCKS // XCD) + bid_x // XCD) * TN
        else:
            n0 = bid_x * TN
        m0 = bid_y * TA

        m_i32 = m
        m0_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(m0).ir_value()))
        n0_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(n0).ir_value()))
        rem_m = m_i32 - m0_i32
        rem_m = (rem_m < fx.Int32(0)).select(fx.Int32(0), rem_m)
        rem_m = (rem_m > fx.Int32(TA)).select(fx.Int32(TA), rem_m)
        rem_m = fx.Int32(rocdl.readfirstlane(T.i32, rem_m.ir_value()))

        if const_expr(N_ALIGNED):
            rem_n = fx.Int32(TN)
        else:
            rn = fx.Int32(n) - n0_i32
            rn = (rn < fx.Int32(0)).select(fx.Int32(0), rn)
            rn = (rn > fx.Int32(TN)).select(fx.Int32(TN), rn)
            rem_n = fx.Int32(rocdl.readfirstlane(T.i32, rn.ir_value()))

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)) + fx.Int64(m0_i32) * (k * 2),
            num_records_bytes=fx.Int64(rem_m) * (k * 2),
        )
        b_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(B)) + fx.Int64(n0_i32) * (k * 2),
            num_records_bytes=fx.Int64(rem_n) * (k * 2),
        )
        c_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(C)) + fx.Int64(m0_i32) * (n * 2),
            num_records_bytes=fx.Int64(rem_m) * (n * 2),
        )

        buf_i64 = fx.Int64(fx.ptrtoint(buf_ptr))
        wave_off = rocdl.readfirstlane(
            T.i64, fx.Int64(wid * (WAVE_ELEMS * 2)).ir_value()
        )
        wave_lds = buffer_ops.get_element_ptr(
            create_llvm_ptr(buf_i64, fx.AddressSpace.Shared), wave_off
        )

        if const_expr(mode in ("lsu4_m", "lsu4_n")):
            # Each wave w in 0..3 takes offset w*256 inside each DU=1024;
            k_wave_off = wid * 256
            num_du = k // 1024
            chunks_per_du = 256 // KC
            if const_expr(mode == "lsu4_m"):
                stag_raw = fx.Int32(bid_y) & fx.Int32(1)
            else:
                stag_raw = (n0_i32 // fx.Int32(16)) & fx.Int32(1)
            stag = fx.Int32(rocdl.readfirstlane(T.i32, stag_raw.ir_value()))
            chunk_soff = []
            for d_i in range_constexpr(num_du):
                du_idx = (stag + fx.Int32(d_i)) % fx.Int32(num_du)
                for c_i in range_constexpr(chunks_per_du):
                    soff = (du_idx * fx.Int32(1024) + fx.Int32(c_i * KC)) * fx.Int32(2)
                    chunk_soff.append(
                        fx.Int32(rocdl.readfirstlane(T.i32, soff.ir_value()))
                    )
        else:
            k_wave_off = wid * KS
            chunk_soff = [fx.Int32(j * KC * 2) for j in range_constexpr(CHUNKS)]

        def chunk0_offset(i):
            p = lane + i * WAVE_SIZE
            r = p // CPR
            c = swz(r, p % CPR)
            if const_expr(i < A_INSTS):
                g = (r * k + k_wave_off + c * DMA_VEC) * 2
            else:
                g = ((r - TA) * k + k_wave_off + c * DMA_VEC) * 2
            return fx.Int32(g)

        vofs = [None] * IPC

        def issue_chunk(j):
            stage = j % ST
            for i in range_constexpr(IPC):
                lds_p = buffer_ops.get_element_ptr(
                    wave_lds,
                    static_byte_offset=stage * STAGE_ELEMS * 2 + i * WAVE_SIZE * 16,
                )
                rsrc = a_rsrc if const_expr(i < A_INSTS) else b_rsrc
                cpol = "" if const_expr(i < A_INSTS) else " nt"
                if const_expr(vofs[i] is None):
                    vofs[i] = chunk0_offset(i)
                llvm.InlineAsmOp(
                    None,
                    [
                        lds_p,
                        vofs[i].ir_value(),
                        rsrc,
                        chunk_soff[j].ir_value(),
                    ],
                    "s_mov_b32 m0, $0\n\t"
                    "buffer_load_dwordx4 $1, $2, $3 off"
                    "en" + cpol + " lds",
                    "s,v,s,s",
                    has_side_effects=True,
                )
                if const_expr(j == 0):
                    rocdl.sched_barrier(0)

        def read_frag(stage, row, s):
            c = s * 4 + lg
            slot = row * CPR + swz(row, c)
            return fx.ptr_load(
                buf_ptr
                + fx.Int64(wid * WAVE_ELEMS + (stage * STAGE_ELEMS) + slot * DMA_VEC),
                result_type=fx.Vector.make_type(DMA_VEC, fx.BFloat16),
            )

        for j in range_constexpr(ST):
            issue_chunk(j)
        rocdl.sched_barrier(0)

        if const_expr(K_WAVES == 1 and mode == "wvsplitkrc"):
            chunks_per_shard = 512 // KC
            totals = [[acc_init] * NF for _ in range_constexpr(MF)]
            accs = [[acc_init] * NF for _ in range_constexpr(MF)]
            for j in range_constexpr(CHUNKS):
                stage = j % ST
                younger = min(CHUNKS, j + ST) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({younger * IPC})",
                    "",
                    has_side_effects=True,
                )
                rocdl.sched_barrier(0)
                frags = []
                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_frag(stage, ln + mf * 16, s) for mf in range_constexpr(MF)
                    ]
                    b_fr = [
                        read_frag(stage, ln + (TA + nf * 16), s)
                        for nf in range_constexpr(NF)
                    ]
                    frags.append((a_fr, b_fr))
                if const_expr(j + ST < CHUNKS):
                    llvm.InlineAsmOp(
                        None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                    )
                    issue_chunk(j + ST)
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr, b_fr = frags[s]
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            accs[mf][nf] = mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                rocdl.sched_barrier(0)
                # Flush shard into totals at shard boundary or last chunk
                if const_expr(((j + 1) % chunks_per_shard == 0) or (j + 1 == CHUNKS)):
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            if const_expr(j < chunks_per_shard):
                                totals[mf][nf] = accs[mf][nf]
                            else:
                                totals[mf][nf] = fx.as_ir_value(
                                    fx.Vector(totals[mf][nf]) + fx.Vector(accs[mf][nf])
                                )
                            accs[mf][nf] = acc_init
            accs = totals
        else:
            accs = [[acc_init] * NF for _ in range_constexpr(MF)]
            for j in range_constexpr(CHUNKS):
                stage = j % ST
                younger = min(CHUNKS, j + ST) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({younger * IPC})",
                    "",
                    has_side_effects=True,
                )
                rocdl.sched_barrier(0)
                frags = []
                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_frag(stage, ln + mf * 16, s) for mf in range_constexpr(MF)
                    ]
                    b_fr = [
                        read_frag(stage, ln + (TA + nf * 16), s)
                        for nf in range_constexpr(NF)
                    ]
                    frags.append((a_fr, b_fr))
                if const_expr(j + ST < CHUNKS):
                    llvm.InlineAsmOp(
                        None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                    )
                    issue_chunk(j + ST)
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr, b_fr = frags[s]
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            accs[mf][nf] = mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                rocdl.sched_barrier(0)

        if const_expr(K_WAVES == 1):
            for mf in range_constexpr(MF):
                for nf in range_constexpr(NF):
                    out_v = fx.Vector(accs[mf][nf]).to(fx.BFloat16)
                    col = fx.Int32(n0) + fx.Int32(nf * 16) + fx.Int32(lg * 4)
                    c_off = fx.Int32(mf * 16 + ln) * fx.Int32(n) + col
                    if const_expr(N_ALIGNED):
                        buffer_ops.buffer_store(out_v, c_rsrc, c_off)
                    else:
                        buffer_ops.buffer_store(
                            out_v, c_rsrc, c_off, mask=(col < fx.Int32(n))
                        )
            return

        red_wave0 = wid * (WAVE_ELEMS // 2)
        for mf in range_constexpr(MF):
            for nf in range_constexpr(NF):
                fx.ptr_store(
                    accs[mf][nf],
                    red_ptr
                    + fx.Int64(red_wave0 + (mf * NF + nf) * (WAVE_SIZE * 4) + lane * 4),
                )
        gpu.barrier()

        for base in range_constexpr(0, EPI_SLOTS, BLOCK_THREADS):
            sl = tid + base
            mf_s = sl // ((TN // 4) * 16)
            rem = sl % ((TN // 4) * 16)
            cg = rem // 16
            rr = rem % 16

            def reduce_store(mf_s, cg, rr):
                src = (mf_s * NF + cg // 4) * (WAVE_SIZE * 4) + ((cg % 4) * 16 + rr) * 4
                tot = fx.Vector.filled(4, 0.0, fx.Float32)
                for w in range_constexpr(K_WAVES):
                    v = fx.ptr_load(
                        red_ptr + fx.Int64(src + w * (WAVE_ELEMS // 2)),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                    tot = v if const_expr(w == 0) else tot + v
                out_v = tot.to(fx.BFloat16)
                col = fx.Int32(n0) + fx.Int32(cg * 4)
                c_off = fx.Int32(mf_s * 16 + rr) * fx.Int32(n) + col
                if const_expr(N_ALIGNED):
                    buffer_ops.buffer_store(out_v, c_rsrc, c_off)
                else:
                    buffer_ops.buffer_store(
                        out_v, c_rsrc, c_off, mask=(col < fx.Int32(n))
                    )

            if const_expr(base + BLOCK_THREADS <= EPI_SLOTS):
                reduce_store(mf_s, cg, rr)
            else:
                if sl < EPI_SLOTS:
                    reduce_store(mf_s, cg, rr)

    @flyc.jit
    def launch(
        C: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        m: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel._func.__name__ = KERNEL_NAME
        kernel(C, A, B, m).launch(
            grid=(N_BLOCKS, gy, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


@functools.lru_cache(maxsize=128)
def compile_coop_wide_gemm(
    n: int,
    k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    m_waves: int,
    n_waves: int,
    mode: str,
    stagger_mt_n: int = 0,
    stagger_du: int = 0,
    stagger_mask: int = 0,
    fused_n2: int = 0,
):
    """Multi-wave cooperative LSU=1 BF16 GEMM."""
    assert block_m % (16 * m_waves) == 0
    assert block_n % (16 * n_waves) == 0
    assert n % block_n == 0
    assert k % block_k == 0
    assert block_k % MFMA_K == 0 and WAVE_SIZE % (block_k // DMA_VEC) == 0
    if mode == "staggeru":
        assert stagger_mt_n % block_n == 0 and stagger_du % block_k == 0
    assert fused_n2 == 96
    assert fused_n2 % 16 == 0 and k % 512 == 0 and 512 % block_k == 0

    TA, TN, KC = block_m, block_n, block_k
    NW_TOTAL = m_waves * n_waves
    BLOCK_THREADS = NW_TOTAL * WAVE_SIZE
    MF_W = (TA // m_waves) // 16
    NF_W = (TN // n_waves) // 16
    N_BLOCKS = n // TN
    N_BLOCKS2 = (fused_n2 + TN - 1) // TN
    TOTAL_BLOCKS = N_BLOCKS + N_BLOCKS2

    CPR = KC // DMA_VEC
    ROWS_PER_INST = WAVE_SIZE // CPR
    assert TA % ROWS_PER_INST == 0 and TN % ROWS_PER_INST == 0
    A_INSTS = TA // ROWS_PER_INST
    B_INSTS = TN // ROWS_PER_INST
    A_PER_W = (A_INSTS + NW_TOTAL - 1) // NW_TOTAL
    B_PER_W = (B_INSTS + NW_TOTAL - 1) // NW_TOTAL
    MAX_WAVE_INSTS = A_PER_W + B_PER_W

    STEPS = KC // MFMA_K
    STAGE_ELEMS = (TA + TN) * KC
    CHUNKS = k // KC
    max_lds_st = max(1, (163840 // 2) // STAGE_ELEMS)
    max_vmcnt_st = max(1, 63 // max(1, MAX_WAVE_INSTS) + 1)
    ST = min(stages, CHUNKS, max_lds_st, max_vmcnt_st)

    LDS_ELEMS = ST * STAGE_ELEMS
    ROW_GROUP = max(1, 16 // CPR)
    XCD = (
        GFX950_NUM_XCDS
        if (N_BLOCKS >= GFX950_NUM_XCDS and N_BLOCKS % GFX950_NUM_XCDS == 0)
        else 0
    )

    def swz(r, c):
        return c ^ ((r // ROW_GROUP) % CPR)

    @fx.struct
    class CoopSmem:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    KERNEL_NAME = (
        f"exact_wide_{mode}_n{n}_f{fused_n2}_k{k}_t{TA}x{TN}x{KC}x{ST}"
        f"_w{m_waves}x{n_waves}"
    )

    def mfma(b_fr, a_fr, acc):
        return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [b_fr, a_fr, acc, 0, 0, 0])

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
    ):
        acc_init = fx.Vector.filled(4, 0.0, fx.Float32)

        lds = fx.SharedAllocator().allocate(CoopSmem).peek()
        buf_ptr = lds.buf.ptr

        tid = fx.Index(fx.thread_idx.x)
        wid = tid // WAVE_SIZE
        lane = tid % WAVE_SIZE
        ln = lane % 16
        lg = lane // 16
        wm = wid // n_waves
        wn = wid % n_waves

        bid = fx.Index(fx.block_idx.x)
        bid_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(bid).ir_value()))

        is_f2 = bid_i32 >= fx.Int32(N_BLOCKS)
        bid1 = bid_i32
        if const_expr(XCD > 0):
            n0_1 = (
                (bid1 % fx.Int32(XCD)) * fx.Int32(N_BLOCKS // XCD)
                + bid1 // fx.Int32(XCD)
            ) * fx.Int32(TN)
        else:
            n0_1 = bid1 * fx.Int32(TN)
        n0_2 = (bid_i32 - fx.Int32(N_BLOCKS)) * fx.Int32(TN)
        n0_i32 = fx.Int32(
            rocdl.readfirstlane(T.i32, is_f2.select(n0_2, n0_1).ir_value())
        )
        cur_n = fx.Int32(
            rocdl.readfirstlane(
                T.i32, is_f2.select(fx.Int32(fused_n2), fx.Int32(n)).ir_value()
            )
        )
        rn2 = fx.Int32(fused_n2) - n0_2
        rn2 = (rn2 < fx.Int32(0)).select(fx.Int32(0), rn2)
        rn2 = (rn2 > fx.Int32(TN)).select(fx.Int32(TN), rn2)
        rem_n = fx.Int32(
            rocdl.readfirstlane(T.i32, is_f2.select(rn2, fx.Int32(TN)).ir_value())
        )
        b_base = fx.Int64(
            rocdl.readfirstlane(
                T.i64,
                is_f2.select(fx.Int64(ptrtoint(B2)), fx.Int64(ptrtoint(B1))).ir_value(),
            )
        )
        c_base = fx.Int64(
            rocdl.readfirstlane(
                T.i64,
                is_f2.select(fx.Int64(ptrtoint(C2)), fx.Int64(ptrtoint(C1))).ir_value(),
            )
        )

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)),
            num_records_bytes=fx.Int64(m) * (k * 2),
        )
        b_rsrc = buffer_ops.create_buffer_resource_from_addr(
            b_base + fx.Int64(n0_i32) * (k * 2),
            num_records_bytes=fx.Int64(rem_n) * (k * 2),
        )
        c_rsrc = buffer_ops.create_buffer_resource_from_addr(
            c_base,
            num_records_bytes=fx.Int64(m) * fx.Int64(cur_n) * 2,
        )

        buf_i64 = fx.Int64(fx.ptrtoint(buf_ptr))
        lds_base = create_llvm_ptr(buf_i64, fx.AddressSpace.Shared)

        # Build chunk_soff[j] (in bytes)
        if const_expr(mode == "staggeru"):
            num_du = k // stagger_du
            chunks_per_du = stagger_du // KC
            tile_idx = n0_i32 // fx.Int32(stagger_mt_n)
            start_du_raw = (tile_idx & fx.Int32(stagger_mask)) % fx.Int32(num_du)
            start_du = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, is_f2.select(fx.Int32(0), start_du_raw).ir_value()
                )
            )
            chunk_soff = []
            for d_i in range_constexpr(num_du):
                du_idx = (start_du + fx.Int32(d_i)) % fx.Int32(num_du)
                for c_i in range_constexpr(chunks_per_du):
                    soff = (
                        du_idx * fx.Int32(stagger_du) + fx.Int32(c_i * KC)
                    ) * fx.Int32(2)
                    chunk_soff.append(
                        fx.Int32(rocdl.readfirstlane(T.i32, soff.ir_value()))
                    )
        else:
            chunk_soff = [fx.Int32(j * KC * 2) for j in range_constexpr(CHUNKS)]

        A_PER_W = (A_INSTS + NW_TOTAL - 1) // NW_TOTAL
        B_PER_W = (B_INSTS + NW_TOTAL - 1) // NW_TOTAL

        # Precompute voffsets and LDS offsets for A and B
        a_vofs = []
        a_lds_offs = []
        for ai in range_constexpr(A_PER_W):
            inst = wid + ai * NW_TOTAL
            p = lane + inst * WAVE_SIZE
            r = p // CPR
            c = swz(r, p % CPR)
            a_vofs.append(fx.Int32((r * k + c * DMA_VEC) * 2))
            a_lds_offs.append(
                rocdl.readfirstlane(T.i64, fx.Int64(inst * WAVE_SIZE * 16).ir_value())
            )

        b_vofs = []
        b_lds_offs = []
        for bi in range_constexpr(B_PER_W):
            inst = wid + bi * NW_TOTAL
            p = lane + inst * WAVE_SIZE
            r = p // CPR
            c = swz(r, p % CPR)
            b_vofs.append(fx.Int32((r * k + c * DMA_VEC) * 2))
            b_lds_offs.append(
                rocdl.readfirstlane(
                    T.i64, fx.Int64((A_INSTS + inst) * WAVE_SIZE * 16).ir_value()
                )
            )

        def issue_chunk(j):
            stage = j % ST
            stage_byte = stage * STAGE_ELEMS * 2
            for ai in range_constexpr(A_PER_W):
                if const_expr((ai + 1) * NW_TOTAL <= A_INSTS):
                    llvm.InlineAsmOp(
                        None,
                        [
                            buffer_ops.get_element_ptr(
                                lds_base, a_lds_offs[ai], static_byte_offset=stage_byte
                            ),
                            a_vofs[ai].ir_value(),
                            a_rsrc,
                            chunk_soff[j].ir_value(),
                        ],
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 off"  # Offset enable
                        "en lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )
                else:
                    if wid + ai * NW_TOTAL < A_INSTS:
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(
                                    lds_base,
                                    a_lds_offs[ai],
                                    static_byte_offset=stage_byte,
                                ),
                                a_vofs[ai].ir_value(),
                                a_rsrc,
                                chunk_soff[j].ir_value(),
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 off"
                            "en lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )
            for bi in range_constexpr(B_PER_W):
                if const_expr((bi + 1) * NW_TOTAL <= B_INSTS):
                    llvm.InlineAsmOp(
                        None,
                        [
                            buffer_ops.get_element_ptr(
                                lds_base, b_lds_offs[bi], static_byte_offset=stage_byte
                            ),
                            b_vofs[bi].ir_value(),
                            b_rsrc,
                            chunk_soff[j].ir_value(),
                        ],
                        "s_mov_b32 m0, $0\n\t"
                        "buffer_load_dwordx4 $1, $2, $3 off"
                        "en nt lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )
                else:
                    if wid + bi * NW_TOTAL < B_INSTS:
                        llvm.InlineAsmOp(
                            None,
                            [
                                buffer_ops.get_element_ptr(
                                    lds_base,
                                    b_lds_offs[bi],
                                    static_byte_offset=stage_byte,
                                ),
                                b_vofs[bi].ir_value(),
                                b_rsrc,
                                chunk_soff[j].ir_value(),
                            ],
                            "s_mov_b32 m0, $0\n\t"
                            "buffer_load_dwordx4 $1, $2, $3 off"
                            "en nt lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )

        def read_frag(stage, row, s):
            c = s * 4 + lg
            slot = row * CPR + swz(row, c)
            return fx.ptr_load(
                buf_ptr + fx.Int64(stage * STAGE_ELEMS + slot * DMA_VEC),
                result_type=fx.Vector.make_type(DMA_VEC, fx.BFloat16),
            )

        # Prefetch ST stages
        for j in range_constexpr(ST):
            issue_chunk(j)

        wm_row0 = wm * (MF_W * 16)
        wn_row0 = wn * (NF_W * 16)

        # Only decay blocks reset the accumulator every 512 columns.
        c512 = 512 // KC
        accs = [[acc_init] * NF_W for _ in range_constexpr(MF_W)]
        totals = [[acc_init] * NF_W for _ in range_constexpr(MF_W)]

        for j in range_constexpr(CHUNKS):
            stage = j % ST
            younger = min(CHUNKS, j + ST) - 1 - j

            min_per_w = (A_INSTS // NW_TOTAL) + (B_INSTS // NW_TOTAL)
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({younger * min_per_w})",
                "",
                has_side_effects=True,
            )
            if const_expr(NW_TOTAL > 1):
                gpu.barrier()
            else:
                rocdl.sched_barrier(0)
            if const_expr(STEPS * (MF_W + NF_W) <= 12):
                frags = []
                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_frag(stage, wm_row0 + ln + mf * 16, s)
                        for mf in range_constexpr(MF_W)
                    ]
                    b_fr = [
                        read_frag(stage, TA + wn_row0 + ln + nf * 16, s)
                        for nf in range_constexpr(NF_W)
                    ]
                    frags.append((a_fr, b_fr))
                if const_expr(j + ST < CHUNKS):
                    llvm.InlineAsmOp(
                        None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                    )
                    if const_expr(NW_TOTAL > 1):
                        gpu.barrier()
                    issue_chunk(j + ST)
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr, b_fr = frags[s]
                    for mf in range_constexpr(MF_W):
                        for nf in range_constexpr(NF_W):
                            accs[mf][nf] = mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                rocdl.sched_barrier(0)
            else:
                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_frag(stage, wm_row0 + ln + mf * 16, s)
                        for mf in range_constexpr(MF_W)
                    ]
                    b_fr = [
                        read_frag(stage, TA + wn_row0 + ln + nf * 16, s)
                        for nf in range_constexpr(NF_W)
                    ]
                    if const_expr(s == STEPS - 1 and j + ST < CHUNKS):
                        llvm.InlineAsmOp(
                            None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                        )
                        if const_expr(NW_TOTAL > 1):
                            gpu.barrier()
                        issue_chunk(j + ST)
                    rocdl.sched_barrier(0)
                    for mf in range_constexpr(MF_W):
                        for nf in range_constexpr(NF_W):
                            accs[mf][nf] = mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                rocdl.sched_barrier(0)

            if const_expr((j + 1) % c512 == 0):
                for mf in range_constexpr(MF_W):
                    for nf in range_constexpr(NF_W):
                        new_tot = fx.Vector(totals[mf][nf]) + fx.Vector(accs[mf][nf])
                        totals[mf][nf] = fx.as_ir_value(
                            is_f2.select(new_tot, fx.Vector(totals[mf][nf]))
                        )
                        accs[mf][nf] = fx.as_ir_value(
                            is_f2.select(fx.Vector(acc_init), fx.Vector(accs[mf][nf]))
                        )

        for mf in range_constexpr(MF_W):
            for nf in range_constexpr(NF_W):
                final_v = is_f2.select(
                    fx.Vector(totals[mf][nf]), fx.Vector(accs[mf][nf])
                )
                out_v = final_v.to(fx.BFloat16)
                row = fx.Int32(wm_row0 + mf * 16 + ln)
                col = n0_i32 + fx.Int32(wn_row0 + nf * 16 + lg * 4)
                c_off = row * cur_n + col
                buffer_ops.buffer_store(out_v, c_rsrc, c_off, mask=(col < cur_n))

    @flyc.jit
    def launch(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel._func.__name__ = KERNEL_NAME
        kernel(C1, A, B1, C2, B2, m).launch(
            grid=(TOTAL_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


@functools.lru_cache(maxsize=64)
def compile_sk_lsu4_wide_gemm(
    n: int,
    k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    du: int,
    n_dp: int,
    fused_n2: int = 0,
):
    """Exact Stream-K + LSU=4 in-WG BF16 GEMM."""
    assert block_m % 16 == 0 and block_n % 16 == 0 and n % block_n == 0
    assert k % du == 0 and (du // 4) % block_k == 0
    assert block_k % MFMA_K == 0 and WAVE_SIZE % (block_k // DMA_VEC) == 0

    TA, TN, KC = block_m, block_n, block_k
    K_WAVES = 4
    BLOCK_THREADS = K_WAVES * WAVE_SIZE
    MF = TA // 16
    NF = TN // 16
    N_BLOCKS = n // TN
    N_BLOCKS2 = (fused_n2 + TN - 1) // TN
    TOTAL_BLOCKS = N_BLOCKS + N_BLOCKS2

    NUM_DU = k // du
    # Both solutions assign n_dp additional workgroups to Stream-K.
    per_group, rem = divmod((N_BLOCKS - n_dp) * NUM_DU, n_dp)
    assert per_group >= NUM_DU
    first = rem * (per_group + 1)
    su_mask = (1 << (NUM_DU.bit_length() - 1)) - 1
    STEP_W = du // 4  # K elements per wave per DU (256 for M=16, 128 for M=48)
    CHUNKS_PER_DU = STEP_W // KC
    CHUNKS = NUM_DU * CHUNKS_PER_DU

    CPR = KC // DMA_VEC
    ROWS_PER_INST = WAVE_SIZE // CPR
    assert TA % ROWS_PER_INST == 0 and TN % ROWS_PER_INST == 0
    A_INSTS = TA // ROWS_PER_INST
    R = TA + TN
    IPC = R // ROWS_PER_INST
    STEPS = KC // MFMA_K
    STAGE_ELEMS = R * KC

    # wave 0..3 can NOT directly do 6 shards in parallel, so for is_f2 blocks:

    # To be 100.000% BIT-EXACT to wvSplitKrc:

    #   Wave 0: p0 = shard 0 (0..511),    p1 = shard 4 (2048..2559)
    #   Wave 1: p0 = shard 1 (512..1023), p1 = shard 5 (2560..3071)
    #   Wave 2: p0 = shard 2 (1024..1535),p1 = 0
    #   Wave 3: p0 = shard 3 (1536..2047),p1 = 0

    assert fused_n2 == 96
    assert k == 3072 and 512 % KC == 0

    max_lds_st = max(1, (163840 // 2) // (K_WAVES * STAGE_ELEMS))
    max_vmcnt_st = max(1, 63 // max(1, IPC) + 1)
    ST = min(stages, CHUNKS, max_lds_st, max_vmcnt_st)

    # LDS needs room for either mainloop ring (K_WAVES * ST * STAGE_ELEMS bf16s)
    # OR epilogue reduction (2 slots * K_WAVES * MF * NF * 64 * 4 f32s)
    RED_SLOT_F32 = MF * NF * WAVE_SIZE * 4
    RED_TOTAL_BF16 = 2 * K_WAVES * RED_SLOT_F32 * 2
    RING_TOTAL_BF16 = K_WAVES * ST * STAGE_ELEMS
    LDS_ELEMS = max(RING_TOTAL_BF16, RED_TOTAL_BF16)
    assert LDS_ELEMS * 2 <= 163840, f"LDS overflow: {LDS_ELEMS * 2} B"

    WAVE_RING_ELEMS = ST * STAGE_ELEMS
    EPI_SLOTS = MF * (TN // 4) * 16
    ROW_GROUP = max(1, 16 // CPR)
    XCD = (
        GFX950_NUM_XCDS
        if (N_BLOCKS >= GFX950_NUM_XCDS and N_BLOCKS % GFX950_NUM_XCDS == 0)
        else 0
    )

    def swz(r, c):
        return c ^ ((r // ROW_GROUP) % CPR)

    @fx.struct
    class SkLsu4Smem:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    KERNEL_NAME = f"exact_sklsu4_n{n}_f{fused_n2}_k{k}_du{du}_t{TA}x{TN}x{KC}x{ST}"

    def mfma(b_fr, a_fr, acc):
        return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [b_fr, a_fr, acc, 0, 0, 0])

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
    ):
        acc_init = fx.Vector.filled(4, 0.0, fx.Float32)

        lds = fx.SharedAllocator().allocate(SkLsu4Smem).peek()
        buf_ptr = lds.buf.ptr
        red_ptr = fx.recast_iter(fx.Float32, buf_ptr)

        tid = fx.Index(fx.thread_idx.x)
        wid = tid // WAVE_SIZE
        wid_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(wid).ir_value()))
        lane = tid % WAVE_SIZE
        ln = lane % 16
        lg = lane // 16

        bid = fx.Index(fx.block_idx.x)
        bid_i32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(bid).ir_value()))

        is_f2 = bid_i32 >= fx.Int32(N_BLOCKS)
        if const_expr(XCD > 0):
            tile_n = (bid_i32 % fx.Int32(XCD)) * fx.Int32(
                N_BLOCKS // XCD
            ) + bid_i32 // fx.Int32(XCD)
        else:
            tile_n = bid_i32
        tile_n_safe = fx.Int32(
            rocdl.readfirstlane(T.i32, is_f2.select(fx.Int32(0), tile_n).ir_value())
        )
        n0_1 = tile_n_safe * fx.Int32(TN)
        n0_2 = (bid_i32 - fx.Int32(N_BLOCKS)) * fx.Int32(TN)
        n0_i32 = fx.Int32(
            rocdl.readfirstlane(T.i32, is_f2.select(n0_2, n0_1).ir_value())
        )
        cur_n = fx.Int32(
            rocdl.readfirstlane(
                T.i32, is_f2.select(fx.Int32(fused_n2), fx.Int32(n)).ir_value()
            )
        )
        rn2 = fx.Int32(fused_n2) - n0_2
        rn2 = (rn2 < fx.Int32(0)).select(fx.Int32(0), rn2)
        rn2 = (rn2 > fx.Int32(TN)).select(fx.Int32(TN), rn2)
        rem_n = fx.Int32(
            rocdl.readfirstlane(T.i32, is_f2.select(rn2, fx.Int32(TN)).ir_value())
        )
        b_base = fx.Int64(
            rocdl.readfirstlane(
                T.i64,
                is_f2.select(fx.Int64(ptrtoint(B2)), fx.Int64(ptrtoint(B1))).ir_value(),
            )
        )
        c_base = fx.Int64(
            rocdl.readfirstlane(
                T.i64,
                is_f2.select(fx.Int64(ptrtoint(C2)), fx.Int64(ptrtoint(C1))).ir_value(),
            )
        )

        # Find the first workgroup boundary strictly after this tile starts.
        # Only a boundary inside the tile splits its K accumulation.
        start = (tile_n_safe - fx.Int32(n_dp)) * fx.Int32(NUM_DU)
        long_cut = fx.Int32(per_group + 1) - start % fx.Int32(per_group + 1)
        short_cut = fx.Int32(per_group) - (start - fx.Int32(first)) % fx.Int32(
            per_group
        )
        cut_val = (start < fx.Int32(first)).select(long_cut, short_cut)
        is_split = (start >= fx.Int32(0)) & (cut_val < fx.Int32(NUM_DU))
        stag_val = tile_n_safe & fx.Int32(su_mask)

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(A)), num_records_bytes=fx.Int64(m) * (k * 2)
        )
        b_rsrc = buffer_ops.create_buffer_resource_from_addr(
            b_base + fx.Int64(n0_i32) * (k * 2),
            num_records_bytes=fx.Int64(rem_n) * (k * 2),
        )
        c_rsrc = buffer_ops.create_buffer_resource_from_addr(
            c_base, num_records_bytes=fx.Int64(m) * fx.Int64(cur_n) * 2
        )

        buf_i64 = fx.Int64(fx.ptrtoint(buf_ptr))
        wave_off = rocdl.readfirstlane(
            T.i64, fx.Int64(wid * (WAVE_RING_ELEMS * 2)).ir_value()
        )
        wave_lds = buffer_ops.get_element_ptr(
            create_llvm_ptr(buf_i64, fx.AddressSpace.Shared), wave_off
        )

        def chunk0_offset_base(i):
            p = lane + i * WAVE_SIZE
            r = p // CPR
            c = swz(r, p % CPR)
            if const_expr(i < A_INSTS):
                g = (r * k + c * DMA_VEC) * 2
            else:
                g = ((r - TA) * k + c * DMA_VEC) * 2
            return fx.Int32(g)

        vofs = [chunk0_offset_base(i) for i in range_constexpr(IPC)]

        def read_frag(stage, row, s):
            c = s * 4 + lg
            slot = row * CPR + swz(row, c)
            return fx.ptr_load(
                buf_ptr
                + fx.Int64(
                    wid * WAVE_RING_ELEMS + stage * STAGE_ELEMS + slot * DMA_VEC
                ),
                result_type=fx.Vector.make_type(DMA_VEC, fx.BFloat16),
            )

        def run_dma(stage, soff_i32):
            for i in range_constexpr(IPC):
                lds_p = buffer_ops.get_element_ptr(
                    wave_lds,
                    static_byte_offset=stage * STAGE_ELEMS * 2 + i * WAVE_SIZE * 16,
                )
                rsrc = a_rsrc if const_expr(i < A_INSTS) else b_rsrc
                cpol = "" if const_expr(i < A_INSTS) else " nt"
                llvm.InlineAsmOp(
                    None,
                    [lds_p, vofs[i].ir_value(), rsrc, soff_i32.ir_value()],
                    "s_mov_b32 m0, $0\n\t"
                    "buffer_load_dwordx4 $1, $2, $3 off"
                    "en" + cpol + " lds",
                    "s,v,s,s",
                    has_side_effects=True,
                )

        def run_hot_sk():
            # Hot path: wqkv_gate exact Stream-K + LSU=4

            chunk_soff = []
            for d_i in range_constexpr(NUM_DU):
                du_unsplit = (stag_val + fx.Int32(d_i)) % fx.Int32(NUM_DU)
                du_idx = is_split.select(fx.Int32(d_i), du_unsplit)
                for c_i in range_constexpr(CHUNKS_PER_DU):
                    soff = (
                        du_idx * fx.Int32(du)
                        + wid_i32 * fx.Int32(STEP_W)
                        + fx.Int32(c_i * KC)
                    ) * fx.Int32(2)
                    chunk_soff.append(
                        fx.Int32(rocdl.readfirstlane(T.i32, soff.ir_value()))
                    )

            for j in range_constexpr(ST):
                run_dma(j % ST, chunk_soff[j])
            rocdl.sched_barrier(0)

            accs = [[acc_init] * NF for _ in range_constexpr(MF)]
            p0 = [[acc_init] * NF for _ in range_constexpr(MF)]

            for j in range_constexpr(CHUNKS):
                stg = j % ST
                yng = min(CHUNKS, j + ST) - 1 - j
                llvm.InlineAsmOp(
                    None, [], f"s_waitcnt vmcnt({yng * IPC})", "", has_side_effects=True
                )
                rocdl.sched_barrier(0)
                if const_expr(STEPS <= 2):
                    frags = []
                    for s in range_constexpr(STEPS):
                        a_fr = [
                            read_frag(stg, ln + mf * 16, s)
                            for mf in range_constexpr(MF)
                        ]
                        b_fr = [
                            read_frag(stg, ln + (TA + nf * 16), s)
                            for nf in range_constexpr(NF)
                        ]
                        frags.append((a_fr, b_fr))
                    if const_expr(j + ST < CHUNKS):
                        llvm.InlineAsmOp(
                            None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                        )
                        run_dma(stg, chunk_soff[j + ST])
                    rocdl.sched_barrier(0)
                    for s in range_constexpr(STEPS):
                        a_fr, b_fr = frags[s]
                        for mf in range_constexpr(MF):
                            for nf in range_constexpr(NF):
                                accs[mf][nf] = mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                else:
                    for s in range_constexpr(STEPS):
                        a_fr = [
                            read_frag(stg, ln + mf * 16, s)
                            for mf in range_constexpr(MF)
                        ]
                        b_fr = [
                            read_frag(stg, ln + (TA + nf * 16), s)
                            for nf in range_constexpr(NF)
                        ]
                        if const_expr(s == STEPS - 1 and j + ST < CHUNKS):
                            llvm.InlineAsmOp(
                                None,
                                [],
                                "s_waitcnt lgkmcnt(0)",
                                "",
                                has_side_effects=True,
                            )
                            run_dma(stg, chunk_soff[j + ST])
                        rocdl.sched_barrier(0)
                        for mf in range_constexpr(MF):
                            for nf in range_constexpr(NF):
                                accs[mf][nf] = mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                rocdl.sched_barrier(0)

                if const_expr((j + 1) % CHUNKS_PER_DU == 0 and (j + 1) < CHUNKS):
                    du_done = (j + 1) // CHUNKS_PER_DU
                    do_cut = is_split & (cut_val == fx.Int32(du_done))
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            p0[mf][nf] = fx.as_ir_value(
                                do_cut.select(
                                    fx.Vector(accs[mf][nf]), fx.Vector(p0[mf][nf])
                                )
                            )
                            accs[mf][nf] = fx.as_ir_value(
                                do_cut.select(
                                    fx.Vector(acc_init), fx.Vector(accs[mf][nf])
                                )
                            )

            # Wait before overwriting LDS with fp32 partials
            gpu.barrier()
            for mf in range_constexpr(MF):
                for nf in range_constexpr(NF):
                    # If split: p0 holds first shard, accs holds second shard (p1).

                    out_p0 = is_split.select(
                        fx.Vector(p0[mf][nf]), fx.Vector(accs[mf][nf])
                    )
                    fx.ptr_store(
                        fx.as_ir_value(out_p0),
                        red_ptr
                        + fx.Int64(
                            wid * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
                    fx.ptr_store(
                        accs[mf][nf],
                        red_ptr
                        + fx.Int64(
                            (4 + wid) * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
            gpu.barrier()

            for base in range_constexpr(0, EPI_SLOTS, BLOCK_THREADS):
                sl = tid + base
                mf_s = sl // ((TN // 4) * 16)
                rem = sl % ((TN // 4) * 16)
                cg = rem // 16
                rr = rem % 16

                def red_sk(mf_s, cg, rr):
                    src = (mf_s * NF + cg // 4) * 256 + ((cg % 4) * 16 + rr) * 4
                    s0 = fx.Vector.filled(4, 0.0, fx.Float32)
                    s1 = fx.Vector.filled(4, 0.0, fx.Float32)
                    for w in range_constexpr(4):
                        v0 = fx.ptr_load(
                            red_ptr + fx.Int64(w * RED_SLOT_F32 + src),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                        v1 = fx.ptr_load(
                            red_ptr + fx.Int64((4 + w) * RED_SLOT_F32 + src),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                        s0 = v0 if const_expr(w == 0) else s0 + v0
                        s1 = v1 if const_expr(w == 0) else s1 + v1
                    tot = is_split.select(s0 + s1, s0)
                    out_v = tot.to(fx.BFloat16)
                    col = n0_i32 + fx.Int32(cg * 4)
                    c_off = fx.Int32(mf_s * 16 + rr) * cur_n + col
                    buffer_ops.buffer_store(out_v, c_rsrc, c_off)

                if const_expr(base + BLOCK_THREADS <= EPI_SLOTS):
                    red_sk(mf_s, cg, rr)
                else:
                    if sl < EPI_SLOTS:
                        red_sk(mf_s, cg, rr)

        if is_f2:
            # Exact wvSplitKrc 6x512 for w_decay_beta:
            c512 = 512 // KC
            st2 = min(ST, c512)
            p0_f2 = [[acc_init] * NF for _ in range_constexpr(MF)]
            p1_f2 = [[acc_init] * NF for _ in range_constexpr(MF)]
            soffs1 = [
                fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        (
                            (wid_i32 * fx.Int32(512) + fx.Int32(j * KC)) * fx.Int32(2)
                        ).ir_value(),
                    )
                )
                for j in range_constexpr(c512)
            ]
            for j in range_constexpr(st2):
                run_dma(j % st2, soffs1[j])
            rocdl.sched_barrier(0)
            for j in range_constexpr(c512):
                stg = j % st2
                yng = min(c512, j + st2) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({yng * IPC})",
                    "",
                    has_side_effects=True,
                )
                rocdl.sched_barrier(0)
                frags = []
                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_frag(stg, ln + mf * 16, s) for mf in range_constexpr(MF)
                    ]
                    b_fr = [
                        read_frag(stg, ln + (TA + nf * 16), s)
                        for nf in range_constexpr(NF)
                    ]
                    frags.append((a_fr, b_fr))
                if const_expr(j + st2 < c512):
                    llvm.InlineAsmOp(
                        None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                    )
                    run_dma(stg, soffs1[j + st2])
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr, b_fr = frags[s]
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            p0_f2[mf][nf] = mfma(b_fr[nf], a_fr[mf], p0_f2[mf][nf])
                rocdl.sched_barrier(0)
            sh2 = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    (
                        (wid_i32 < fx.Int32(2)).select(
                            wid_i32 + fx.Int32(4), fx.Int32(4)
                        )
                    ).ir_value(),
                )
            )
            soffs2 = [
                fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        (
                            (sh2 * fx.Int32(512) + fx.Int32(j * KC)) * fx.Int32(2)
                        ).ir_value(),
                    )
                )
                for j in range_constexpr(c512)
            ]
            for j in range_constexpr(st2):
                run_dma(j % st2, soffs2[j])
            rocdl.sched_barrier(0)
            for j in range_constexpr(c512):
                stg = j % st2
                yng = min(c512, j + st2) - 1 - j
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({yng * IPC})",
                    "",
                    has_side_effects=True,
                )
                rocdl.sched_barrier(0)
                frags = []
                for s in range_constexpr(STEPS):
                    a_fr = [
                        read_frag(stg, ln + mf * 16, s) for mf in range_constexpr(MF)
                    ]
                    b_fr = [
                        read_frag(stg, ln + (TA + nf * 16), s)
                        for nf in range_constexpr(NF)
                    ]
                    frags.append((a_fr, b_fr))
                if const_expr(j + st2 < c512):
                    llvm.InlineAsmOp(
                        None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
                    )
                    run_dma(stg, soffs2[j + st2])
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS):
                    a_fr, b_fr = frags[s]
                    for mf in range_constexpr(MF):
                        for nf in range_constexpr(NF):
                            p1_f2[mf][nf] = mfma(b_fr[nf], a_fr[mf], p1_f2[mf][nf])
                rocdl.sched_barrier(0)
            gpu.barrier()
            for mf in range_constexpr(MF):
                for nf in range_constexpr(NF):
                    fx.ptr_store(
                        p0_f2[mf][nf],
                        red_ptr
                        + fx.Int64(
                            wid * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
                    fx.ptr_store(
                        p1_f2[mf][nf],
                        red_ptr
                        + fx.Int64(
                            (4 + wid) * RED_SLOT_F32 + (mf * NF + nf) * 256 + lane * 4
                        ),
                    )
            gpu.barrier()
            for base in range_constexpr(0, EPI_SLOTS, BLOCK_THREADS):
                sl = tid + base
                mf_s = sl // ((TN // 4) * 16)
                rem = sl % ((TN // 4) * 16)
                cg = rem // 16
                rr = rem % 16

                def red6(mf_s, cg, rr):
                    src = (mf_s * NF + cg // 4) * 256 + ((cg % 4) * 16 + rr) * 4
                    tot = fx.Vector.filled(4, 0.0, fx.Float32)
                    for sw in range_constexpr(6):
                        v = fx.ptr_load(
                            red_ptr + fx.Int64(sw * RED_SLOT_F32 + src),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                        tot = v if const_expr(sw == 0) else tot + v
                    out_v = tot.to(fx.BFloat16)
                    col = n0_i32 + fx.Int32(cg * 4)
                    c_off = fx.Int32(mf_s * 16 + rr) * cur_n + col
                    buffer_ops.buffer_store(out_v, c_rsrc, c_off, mask=(col < cur_n))

                if const_expr(base + BLOCK_THREADS <= EPI_SLOTS):
                    red6(mf_s, cg, rr)
                else:
                    if sl < EPI_SLOTS:
                        red6(mf_s, cg, rr)
        else:
            run_hot_sk()

    @flyc.jit
    def launch(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel._func.__name__ = KERNEL_NAME
        kernel(C1, A, B1, C2, B2, m).launch(
            grid=(TOTAL_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


@functools.lru_cache(maxsize=128)
def compile_exact_wvsplitk_gemm(
    m_static: int,
    n1: int,
    k: int,
    ytile: int = 2,
    n_waves: int = 4,
    fused_n2: int = 0,
    use_xcd: bool = True,
):
    """Compile bit-exact DOT2C + DPP BF16 GEMM matching wvSplitK on gfx950."""
    assert 1 <= m_static <= 4
    assert k % A_CHUNK == 0
    assert ytile >= 1 and n_waves >= 1
    TN = ytile * n_waves
    N_BLOCKS1 = (n1 + TN - 1) // TN
    N_BLOCKS2 = (fused_n2 + TN - 1) // TN if fused_n2 > 0 else 0
    TOTAL_BLOCKS = N_BLOCKS1 + N_BLOCKS2
    BLOCK_THREADS = n_waves * WAVE_SIZE
    K_ITERS = (k + K_STEP - 1) // K_STEP
    XCD = (
        GFX950_NUM_XCDS
        if (
            use_xcd
            and N_BLOCKS1 >= GFX950_NUM_XCDS
            and N_BLOCKS1 % GFX950_NUM_XCDS == 0
        )
        else 0
    )

    KERNEL_NAME = f"exact_wvsk_m{m_static}_n{n1}_f{fused_n2}_k{k}_yt{ytile}_w{n_waves}"

    def dot2_bf16(acc_f32, a_i32, b_i32):
        return llvm.InlineAsmOp(
            T.f32,
            [a_i32, b_i32, acc_f32],
            "v_dot2_f32_bf16 $0, $1, $2, $3",
            "=v,v,v,0",
            has_side_effects=False,
        ).result

    def dpp_reduce64(val_f32):
        # Exact 6-step DPP reduction matching wvSplitK_hf_sml_
        # bound_ctrl:1 zeros out-of-bounds lanes; s_nop 1 avoids VALU->DPP hazard.
        return llvm.InlineAsmOp(
            T.f32,
            [val_f32],
            (
                "v_mov_b32 $0, $1\n\t"
                "s_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:8 "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
                "s_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:4 "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
                "s_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:2 "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
                "s_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_shr:1 "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
                "s_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_bcast:15 "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
                "s_nop 1\n\t"
                "v_add_f32_dpp $0, $0, $0 row_bcast:31 "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1"
            ),
            "=&v,v",
            has_side_effects=True,
        ).result

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
    ):
        tid = fx.Index(fx.thread_idx.x)
        wid = fx.Int32(
            rocdl.readfirstlane(T.i32, fx.Int32(tid // WAVE_SIZE).ir_value())
        )
        lane = fx.Int32(tid % WAVE_SIZE)
        bid = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fx.block_idx.x).ir_value()))

        if const_expr(fused_n2 > 0):
            is_f2 = bid >= fx.Int32(N_BLOCKS1)
            if const_expr(XCD > 0):
                b1_swz = (bid % fx.Int32(XCD)) * fx.Int32(
                    N_BLOCKS1 // XCD
                ) + bid // fx.Int32(XCD)
            else:
                b1_swz = bid
            n0_1 = (b1_swz * fx.Int32(n_waves) + wid) * fx.Int32(ytile)
            n0_2 = ((bid - fx.Int32(N_BLOCKS1)) * fx.Int32(n_waves) + wid) * fx.Int32(
                ytile
            )
            col0 = fx.Int32(
                rocdl.readfirstlane(T.i32, is_f2.select(n0_2, n0_1).ir_value())
            )
            cur_n = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, is_f2.select(fx.Int32(fused_n2), fx.Int32(n1)).ir_value()
                )
            )
            b_base = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    is_f2.select(
                        fx.Int64(ptrtoint(B2)), fx.Int64(ptrtoint(B1))
                    ).ir_value(),
                )
            )
            c_base = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    is_f2.select(
                        fx.Int64(ptrtoint(C2)), fx.Int64(ptrtoint(C1))
                    ).ir_value(),
                )
            )
        else:
            if const_expr(XCD > 0):
                b1_swz = (bid % fx.Int32(XCD)) * fx.Int32(
                    N_BLOCKS1 // XCD
                ) + bid // fx.Int32(XCD)
            else:
                b1_swz = bid
            col0 = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    ((b1_swz * fx.Int32(n_waves) + wid) * fx.Int32(ytile)).ir_value(),
                )
            )
            cur_n = fx.Int32(n1)
            b_base = fx.Int64(ptrtoint(B1))
            c_base = fx.Int64(ptrtoint(C1))

        a_rsrcs = [
            buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(A)) + fx.Int64(r * k * 2),
                num_records_bytes=fx.Int64(k * 2),
            )
            for r in range_constexpr(m_static)
        ]

        b_rsrcs = []
        for y in range_constexpr(ytile):
            c_y = col0 + fx.Int32(y)
            valid = c_y < cur_n
            c_safe = fx.Int32(
                rocdl.readfirstlane(T.i32, valid.select(c_y, fx.Int32(0)).ir_value())
            )
            nbytes = fx.Int64(
                rocdl.readfirstlane(
                    T.i64, valid.select(fx.Int64(k * 2), fx.Int64(0)).ir_value()
                )
            )
            b_rsrcs.append(
                buffer_ops.create_buffer_resource_from_addr(
                    b_base + fx.Int64(c_safe) * (k * 2),
                    num_records_bytes=nbytes,
                )
            )

        c_rsrc = buffer_ops.create_buffer_resource_from_addr(
            c_base,
            num_records_bytes=fx.Int64(m_static) * fx.Int64(cur_n) * 2,
        )

        # Accumulators: acc[r][y] in fp32
        zero_f = fx.Float32(0.0).ir_value()
        accs = [[zero_f] * ytile for _ in range_constexpr(m_static)]

        # Prefetch and stream K_ITERS chunks of 512 (8 bf16 = 4 x i32 per lane)

        lane_off = lane * fx.Int32(4)

        def load_b_step(ki):
            return [
                buffer_ops.buffer_load(
                    b_rsrcs[y],
                    lane_off,
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=2,
                    soffset_bytes=ki * K_STEP * 2,
                )
                for y in range_constexpr(ytile)
            ]

        def load_a_step(ki):
            return [
                buffer_ops.buffer_load(
                    a_rsrcs[r],
                    lane_off,
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=0,
                    soffset_bytes=ki * K_STEP * 2,
                )
                for r in range_constexpr(m_static)
            ]

        b_cur = load_b_step(0)
        a_cur = load_a_step(0)
        for ki in range_constexpr(K_ITERS):
            if const_expr(ki + 1 < K_ITERS):
                b_nxt = load_b_step(ki + 1)
                a_nxt = load_a_step(ki + 1)
            for r in range_constexpr(m_static):
                av = fx.Vector(a_cur[r])
                for y in range_constexpr(ytile):
                    bv = fx.Vector(b_cur[y])
                    for p in range_constexpr(4):
                        accs[r][y] = dot2_bf16(
                            accs[r][y], fx.as_ir_value(av[p]), fx.as_ir_value(bv[p])
                        )
            if const_expr(ki + 1 < K_ITERS):
                b_cur = b_nxt
                a_cur = a_nxt

        rocdl.sched_barrier(0)
        for r in range_constexpr(m_static):
            for y in range_constexpr(ytile):
                accs[r][y] = dpp_reduce64(accs[r][y])
        rocdl.sched_barrier(0)

        if lane == fx.Int32(WAVE_SIZE - 1):
            for r in range_constexpr(m_static):
                for y in range_constexpr(ytile):
                    c_y = col0 + fx.Int32(y)
                    val_bf16 = fx.Float32(accs[r][y]).to(fx.BFloat16)
                    c_off = fx.Int32(r) * cur_n + c_y
                    buffer_ops.buffer_store(val_bf16, c_rsrc, c_off, mask=(c_y < cur_n))

    @flyc.jit
    def launch(
        C1: fx.Pointer,
        A: fx.Pointer,
        B1: fx.Pointer,
        C2: fx.Pointer,
        B2: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel._func.__name__ = KERNEL_NAME
        kernel(C1, A, B1, C2, B2).launch(
            grid=(TOTAL_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch


def _valid(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.device == w.device
        and x.dtype == w.dtype == torch.bfloat16
        and x.ndim == w.ndim == 2
        and x.shape[1] == w.shape[1]
        and x.is_contiguous()
        and w.is_contiguous()
    )


def _project(exe, x, w, decay=None):
    m = x.shape[0]
    out = x.new_empty((m, w.shape[0]))
    gate = x.new_empty((m, decay.shape[0])) if decay is not None else out
    args = () if m == 4 else (m,)
    _run_compiled(
        exe,
        ptr_arg(out),
        ptr_arg(x),
        ptr_arg(w),
        ptr_arg(gate),
        ptr_arg(decay if decay is not None else w),
        *args,
        fx.Stream(torch.cuda.current_stream(x.device)),
    )
    return out, gate


def try_gdp(x: torch.Tensor, w: torch.Tensor, decay: torch.Tensor):
    if not (_valid(x, w) and _valid(x, decay)):
        return None
    m, k = x.shape
    n, d = w.shape[0], decay.shape[0]
    if k != 3072 or (n, d) not in ((18432, 96), (9216, 48)):
        return None
    if m == 4:
        exe = compile_exact_wvsplitk_gemm(m, n, k, 8 if d == 96 else 4, 2, d)
    elif d != 96:
        return None
    elif m == 16:  # hipBLASLt 18675
        exe = compile_sk_lsu4_wide_gemm(n, k, 16, 16, 128, 2, 1024, 461, d)
    elif m in (24, 32):  # 18653
        exe = compile_coop_wide_gemm(
            n, k, 32, 96, 128, 3, 2, 2, "staggeru", 96, 256, 7, d
        )
    elif m == 48:  # 18689
        exe = compile_sk_lsu4_wide_gemm(n, k, 48, 32, 64, 2, 512, 230, d)
    elif m == 64:  # 20872
        exe = compile_coop_wide_gemm(n, k, 64, 96, 128, 3, 2, 2, "seq", fused_n2=d)
    else:
        return None
    return _project(exe, x, w, decay)


def try_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    if not _valid(x, w):
        return None
    m = x.shape[0]
    n, k = w.shape
    if m == 4:
        if (n, k) == (768, 3072):
            exe = compile_exact_wvsplitk_gemm(m, n, k, 1, 4)
        elif n == 3072 and k in (768, 1536):
            exe = compile_exact_wvsplitk_gemm(m, n, k, 2, 2)
        else:
            return None
        return _project(exe, x, w)[0]
    if m not in (12, 16, 24, 32, 48, 64):
        return None
    if n == 132 and k == 3072:
        # hipBLASLt 18675 rotates by N tile, 19305 by M tile.
        cfg = (16, 16, 128, 2, 4, "lsu4_n" if m <= 16 else "lsu4_m", False)
    elif n == 768 and k == 3072:
        cfg = (
            (16, 16, 128, 3, 6, "wvsplitkrc")
            if m <= 32
            else (16, 16, 128, 2, 4, "lsu4_m")
        )
    elif n == 3072 and k in (768, 1536):
        if m >= 48:
            cfg = (32, 32, 128, 4, 1, "seq")
        elif k == 768:
            cfg = (16, 16, 128, 4, 1, "wvsplitkrc")
        elif m == 16:
            cfg = (16, 16, 128, 3, 3, "wvsplitkrc")
        else:
            return None
    else:
        return None
    exe = compile_exact_small_gemm(n, k, *cfg)
    out = x.new_empty((m, n))
    _run_compiled(
        exe,
        ptr_arg(out),
        ptr_arg(x),
        ptr_arg(w),
        m,
        (m + cfg[0] - 1) // cfg[0],
        fx.Stream(torch.cuda.current_stream(x.device)),
    )
    return out
