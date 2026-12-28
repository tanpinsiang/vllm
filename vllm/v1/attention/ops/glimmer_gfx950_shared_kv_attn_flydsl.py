# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL Wave64 Shared-KV Verify Attention for MI355X (gfx950).

Targets CDNA4 (`gfx950`, 256 CUs / 8 XCDs, Wave64, `v_mfma_f32_16x16x32_bf16`,
`ds_read_b64_tr_b16`) for Glimmer 1.5 BF16 attention (`GQA = 16`, `D = 128`,
`page_size in {16, 32, 64}`, Full + SWA `window = 2048`, optional FP32/BF16
`sinks` and `logits_soft_cap`, Chain + Tree `paths [16, 17]` / `tree_rows
[16, 2]`, uniform and ragged batched verify `B in 1..128, R in 1..16`, FULL
HIP graph capture safe including padded dummy rows with `seq_len < req_m` or
`seq_len == 0`):

  * **Stage 1 (`glimmer_gfx950_shared_kv_s1`):**
    - 1 Wave64 = 1 verify row (`W in {1, 4, 8, 16}` waves/WG).
    - Cooperatively loads each 32-key paged K & V tile ONCE from HBM3E into
      double-buffered 64-bank conflict-free XOR-swizzled LDS (32 KB = 2 slots
      x 16 KB, <= 1/5 of gfx950's 160 KB/CU LDS):
        * `K_lds`: `t * 256 + (b ^ (t & 15)) * 16` -> 0 bank conflicts on both
          `ds_write_b128` (32-bank write) and `ds_read_b128` (64-bank read).
        * `V_lds`: `t * 256 + (b ^ ((t & 7) << 1)) * 16` -> 0 bank conflicts on
          both `ds_write_b128` and CDNA4 HW-transpose `ds_read_b64_tr_b16`.
    - Keeps all `D = 128` query dims permanently in 16 VGPRs per wave (zero Q
      reloads inside the KV loop), evaluates QK and Hi+Lo BF16 PV via native
      `v_mfma_f32_16x16x32_bf16`, and reduces online softmax across lane groups
      with register-only `v_permlane32_swap_b32` + `v_permlane16_swap_b32`.
    - Fixed-modulo chunked split-KV (`CHUNK_KEYS = 128`, divisible by
      `page_size in {16, 32, 64}`) with `num_splits` depending ONLY on
      `(num_reqs, kv_heads, has_window)` — never on `seq_len`, `R`, or
      `tree_mode` — guaranteeing static HIP-graph shapes and bit-exact
      `AR == Chain == Tree` (`diff_bytes == 0`).
    - Fast single-split bypass (`direct_out=True` when `num_splits == 1`, e.g.,
      `c64`/`c128` batched verify) writes final BF16 directly to `Out` with
      inline `sinks`, completely eliminating Stage 2 combine launches and
      intermediate `O_part` HBM traffic.
  * **Stage 2 (`glimmer_gfx950_shared_kv_combine`):**
    - 1 Wave64 per `(row, q_head)`, 0 bytes LDS, 0 barriers, 0 bank conflicts,
      skipping empty (`l_s <= 0`) splits in ascending split order with optional
      FP32/BF16 `sinks`.
  * Honors `VLLM_ROCM_GLIMMER_KARG_PRELOAD=1` (`kernarg_preload_length > 0`).
"""

from functools import cache
from types import SimpleNamespace

import torch

from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as karg_preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    preload_kernargs,
)

_GQA = 16
_HD = 128
_KV_TILE = 32
_CHUNK_TILES = 4
_CHUNK_KEYS = _KV_TILE * _CHUNK_TILES  # 128 (divisible by page_size 16/32/64)
_LOG2E = 1.4426950408889634

# Double-buffered LDS layout (2 slots x 16,384 B = 32,768 B <= 160 KB/CU):
#   Slot 0: [0 .. 8,192)     K_lds (32 x 256 B, XOR swizzle b ^ (t & 15))
#           [8,192 .. 16,384) V_lds (32 x 256 B, XOR swizzle b ^ ((t & 7) << 1))
#   Slot 1: [16,384 .. 32,768) identical layout for overlapped double buffering.
# Tree suffix path reuses the same 32,768 B buffer as:
#   [0 .. 16,384)       wave_v_lds  (W <= 16 waves x 1,024 B = 32 keys x 16 bf16)
#   [16,384 .. 18,432)  wave_pg_lds (W <= 16 waves x 128 B = 32 int32 page IDs)
#   [18,432 .. 20,480)  wave_sl_lds (W <= 16 waves x 128 B = 32 int32 slot IDs)
_K_SLOT_BYTES = 8192
_V_SLOT_BYTES = 8192
_SLOT_BYTES = _K_SLOT_BYTES + _V_SLOT_BYTES  # 16,384 B
_TOTAL_LDS_BYTES = 2 * _SLOT_BYTES  # 32,768 B

# Per-(device, cap_rows, num_q_heads, cap_splits) reusable split-KV scratch.
_SCRATCH_CACHE: dict[
    tuple[torch.device, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def default_num_splits(num_reqs: int, kv_heads: int, has_window: bool) -> int:
    """Fixed split count per `(num_reqs, kv_heads, has_window)` on MI355X (256 CUs).

    Independent of `seq_len`, `max_query_len` (`R`), and `tree_mode`, ensuring:
      - Static HIP-graph capture/replay geometry (`seq_len=1` -> `128K`).
      - Strict bit-exact `AR (R=1) == Chain (R=16) == Tree (R=16)`.
      - High split-KV (`128` Full / `16` SWA) at `B=1` for 100% CU fill on
        `32K/64K/128K` decode.
      - Fast single-split bypass (`num_splits == 1`, zero Stage 2 combine!) at
        `B >= 64` Full and `B >= 33` SWA (`c64`/`c128` batched verify).
    """
    groups = max(1, int(num_reqs) * int(kv_heads))
    if has_window:
        if groups >= 66:
            return 1
        if groups >= 34:
            return 2
        if groups >= 10:
            return 4
        if groups >= 4:
            return 8
        return 16
    if groups >= 128:
        return 1
    splits = 1
    while splits < 128 and groups * (splits * 2) <= 256:
        splits *= 2
    return splits


def _waves_for_rows(max_rows: int) -> int:
    if max_rows <= 1:
        return 1
    if max_rows <= 4:
        return 4
    if max_rows <= 8:
        return 8
    return 16


def _get_scratch(
    device: torch.device, total_rows: int, num_q_heads: int, num_splits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cap_rows = max(16, total_rows)
    cap_splits = max(16, num_splits)
    key = (device, cap_rows, num_q_heads, cap_splits)
    bufs = _SCRATCH_CACHE.get(key)
    if bufs is None:
        o_part = torch.zeros(
            (cap_rows, cap_splits, num_q_heads, _HD),
            dtype=torch.float32,
            device=device,
        )
        m_part = torch.zeros(
            (cap_rows, num_q_heads, cap_splits),
            dtype=torch.float32,
            device=device,
        )
        l_part = torch.zeros(
            (cap_rows, num_q_heads, cap_splits),
            dtype=torch.float32,
            device=device,
        )
        bufs = (o_part, m_part, l_part)
        _SCRATCH_CACHE[key] = bufs
    return bufs


@cache
def _fly() -> SimpleNamespace:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, gpu, llvm, rocdl, scf
    from flydsl._mlir.ir import IndexType, InsertionPoint, Type
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    def call(ty, name, *args):
        return llvm.call_intrinsic(ty, name, [fx.as_ir_value(a) for a in args], [], [])

    def uniform(v):
        return fx.Int32(call(T.i32, "llvm.amdgcn.readfirstlane.i32", fx.Int32(v)))

    def lds_ptr(base, byte_off, ty, align=4):
        ptr = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, align)
        p = fx.add_offset(fx.inttoptr(ptr, fx.Int32(base)), fx.Int32(byte_off))
        return fx.recast_iter(fx.PointerType.get(ty, fx.AddressSpace.Shared, align), p)

    def lds_barrier():
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    def wave_lds_wait():
        fx.rocdl.sched_barrier(0)
        fx.rocdl.s_waitcnt(lgkmcnt=0)

    def allreduce_groups_f32(x, use_max: bool):
        """Reduce f32 across lanes l, l^16, l^32, l^48 (4 lane groups) in registers."""
        pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
        v = fx.as_ir_value(fx.Float32(x))
        for op_name in ("permlane32_swap", "permlane16_swap"):
            bits = arith.bitcast(T.i32, v)
            sw = getattr(rocdl, op_name)(pair, bits, bits, False, True)
            fa = arith.bitcast(T.f32, llvm.extractvalue(T.i32, sw, [0]))
            fb = arith.bitcast(T.f32, llvm.extractvalue(T.i32, sw, [1]))
            if use_max:
                v = call(T.f32, "llvm.maxnum.f32", fx.Float32(fa), fx.Float32(fb))
            else:
                v = fx.as_ir_value(fx.Float32(fa) + fx.Float32(fb))
        return fx.Float32(v)

    def bf16_word(v0, v1):
        b0 = llvm.fptrunc(T.bf16, fx.as_ir_value(fx.Float32(v0)))
        b1 = llvm.fptrunc(T.bf16, fx.as_ir_value(fx.Float32(v1)))
        i16_ty = ir.IntegerType.get_signless(16)
        lo = fx.Int32(llvm.zext(T.i32, llvm.bitcast(i16_ty, b0)))
        hi = fx.Int32(llvm.zext(T.i32, llvm.bitcast(i16_ty, b1)))
        return lo | (hi << fx.Int32(16))

    def cttz_i32(v):
        return fx.Int32(llvm.intr_cttz(fx.as_ir_value(fx.Int32(v)), False))

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        ir=ir,
        arith=arith,
        gpu=gpu,
        llvm=llvm,
        rocdl=rocdl,
        scf=scf,
        IndexType=IndexType,
        InsertionPoint=InsertionPoint,
        Type=Type,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        T=T,
        Vec=Vec,
        call=call,
        uniform=uniform,
        lds_ptr=lds_ptr,
        lds_barrier=lds_barrier,
        wave_lds_wait=wave_lds_wait,
        allreduce_groups_f32=allreduce_groups_f32,
        bf16_word=bf16_word,
        cttz_i32=cttz_i32,
    )


@cache
def build_gfx950_shared_kv_stage1(
    waves: int,
    page_size: int,
    has_window: bool,
    has_softcap: bool,
    tree_mode: int,
    direct_out: bool,
    has_sinks: bool = False,
    sinks_bf16: bool = False,
    preload: bool = False,
    inject_race: int = 0,
):
    """Build Stage 1 CDNA4 Wave64 Shared-KV FlyDSL kernel for `gfx950`.

    Args:
        waves: Wave64 waves per workgroup in `{1, 4, 8, 16}` (1 wave = 1 verify row).
        page_size: Paged KV cache block size in `{16, 32, 64}`.
        has_window: True for SWA (`window_left >= 0`), False for Full attention.
        has_softcap: True to apply `softcap * tanh(score / softcap)`.
        tree_mode: `0`=Chain/AR, `1`=Tree `paths [16, 17]`, `2`=Tree mask `[16, 2]`.
        direct_out: True if `num_splits == 1` (bypass Stage 2, write BF16 Out).
        has_sinks: Apply sinks in Stage 1 epilogue (only active when `direct_out=True`).
        sinks_bf16: True if `sinks` tensor is BF16 instead of FP32.
        preload: Enable `amdgpu-kernarg-preload` into user SGPRs on `gfx950`.
        inject_race: Positive-control (`0`=clean, `1`=strip pre-compute LDS barrier).

    """
    f = _fly()
    fx, llvm, scf, arith, rocdl = f.fx, f.llvm, f.scf, f.arith, f.rocdl
    T, Vec = f.T, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    if not direct_out:
        has_sinks = False
        sinks_bf16 = False

    threads = waves * 64
    pipeline_prefetch = waves >= 4  # W=16: 1 load, W=8: 2 loads, W=4: 4 loads

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, _TOTAL_LDS_BYTES, 16]

    suffix = f"_race{inject_race}" if inject_race else ""
    name = (
        f"glimmer_gfx950_shared_kv_s1_w{waves}_p{page_size}"
        f"_win{int(has_window)}_sc{int(has_softcap)}_tm{tree_mode}"
        f"_dir{int(direct_out)}_sk{int(has_sinks)}{int(sinks_bf16)}{suffix}"
    )

    # First 14 dwords ordered for KARG_PRELOAD=1 (hot pointers + rows/splits).
    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        p_len: fx.Int64,
        p_qstarts: fx.Int64,
        p_pages: fx.Int64,
        p_q: fx.Int64,
        p_k: fx.Int64,
        p_v: fx.Int64,
        rows_per_req: fx.Int32,
        num_splits: fx.Int32,
        p_tree: fx.Int64,
        p_o_part: fx.Int64,
        p_m_part: fx.Int64,
        p_l_part: fx.Int64,
        p_sinks: fx.Int64,
        p_out: fx.Int64,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        page_table_stride: fx.Int32,
        h_total: fx.Int32,
        qs0: fx.Int32,
        qs1: fx.Int32,
        ks0: fx.Int32,
        ks1: fx.Int32,
        ks2: fx.Int32,
        vs0: fx.Int32,
        vs1: fx.Int32,
        vs2: fx.Int32,
        os0: fx.Int32,
        os1: fx.Int32,
        window_left: fx.Int32,
        scale: fx.Float32,
        softcap: fx.Float32,
    ):
        ptr_g = f.Type.parse("!llvm.ptr<1>")
        i16_ty = f.ir.IntegerType.get_signless(16)
        vec4_i32 = T.vec(4, T.i32)
        vec4_f32 = T.vec(4, T.f32)
        vec4_bf16 = T.vec(4, T.bf16)
        vec8_bf16 = T.vec(8, T.bf16)
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32

        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = f.uniform(tid // i32(64))
        g = lane // i32(16)  # 0..3
        r = lane % i32(16)  # 0..15

        split_id = fx.block_idx.x
        kv_head = fx.block_idx.y
        req = fx.block_idx.z

        def gload_i32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return i32(llvm.LoadOp(T.i32, p, alignment=4).result)

        def gload_i32_if(cond, addr, default_val=0):
            op = scf.IfOp(fx.as_ir_value(cond), [T.i32], has_else=True)
            with f.InsertionPoint(op.then_block):
                scf.YieldOp([fx.as_ir_value(gload_i32(addr))])
            with f.InsertionPoint(op.else_block):
                scf.YieldOp([fx.as_ir_value(i32(default_val))])
            return i32(op.results[0])

        def gload_f32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return f32(llvm.LoadOp(T.f32, p, alignment=4).result)

        def gload_bf16_as_f32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            bits = i32(fx.Int16(llvm.LoadOp(T.i16, p, alignment=2).result).to(i32))
            return (bits << i32(16)).bitcast(f32)

        def gload_v4(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return llvm.LoadOp(vec4_i32, p, alignment=4).result

        def gload_v4_if(cond, addr):
            op = scf.IfOp(fx.as_ir_value(cond), [vec4_i32], has_else=True)
            with f.InsertionPoint(op.then_block):
                scf.YieldOp([gload_v4(addr)])
            with f.InsertionPoint(op.else_block):
                scf.YieldOp([llvm.mlir_zero(vec4_i32)])
            return op.results[0]

        def gstore_f32(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(f32(val)), p, alignment=4)

        def gstore_v4f(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=16)

        def gstore_v2i32(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=4)

        def lds_store_v4(val, base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 16))
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=16)

        def lds_load_v4(base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 16))
            return llvm.LoadOp(vec4_i32, p, alignment=16).result

        def lds_store_i32(val, base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 4))
            llvm.StoreOp(fx.as_ir_value(i32(val)), p, alignment=4)

        def lds_load_i32(base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 4))
            return i32(llvm.LoadOp(T.i32, p, alignment=4).result)

        def lds_read_tr16(base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i8, 8))
            return Vec(rocdl.ds_read_tr16_b64(vec4_bf16, p).result, (4,), fx.BFloat16)

        def exp2_f32(x):
            return f32(fx.rocdl.exp2(T.f32, fx.as_ir_value(f32(x))))

        def max_f32(a, b):
            return f32(f.call(T.f32, "llvm.maxnum.f32", a, b))

        def min_f32(a, b):
            return f32(f.call(T.f32, "llvm.minnum.f32", a, b))

        def mfma_bf16(a_op, b_op, c_acc):
            return fx.rocdl.mfma_f32_16x16x32_bf16(
                vec4_f32, [a_op, b_op, c_acc, 0, 0, 0]
            )

        def scale_v4f(vec4, s_f32):
            v = Vec(vec4)
            out = llvm.mlir_undef(vec4_f32)
            for e in range_constexpr(4):
                out = llvm.insertelement(
                    out, fx.as_ir_value(f32(v[e]) * s_f32), fx.as_ir_value(i32(e))
                )
            return out

        def pack_probs_hi_lo(p0_list, p1_list):
            """Pack 8 FP32 probs ([p0[0..3], p1[0..3]]) -> (p_hi, p_lo) v8bf16."""
            all_p = [
                p0_list[0],
                p0_list[1],
                p0_list[2],
                p0_list[3],
                p1_list[0],
                p1_list[1],
                p1_list[2],
                p1_list[3],
            ]
            v4_hi = llvm.mlir_undef(vec4_i32)
            v4_lo = llvm.mlir_undef(vec4_i32)
            for j in range_constexpr(4):
                a = all_p[2 * j]
                b = all_p[2 * j + 1]
                ah_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(a))
                bh_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(b))
                ah_f = f32(llvm.fpext(T.f32, ah_bf))
                bh_f = f32(llvm.fpext(T.f32, bh_bf))
                al_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(a - ah_f))
                bl_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(b - bh_f))
                hi_w = i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, ah_bf))) | (
                    i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, bh_bf))) << i32(16)
                )
                lo_w = i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, al_bf))) | (
                    i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, bl_bf))) << i32(16)
                )
                v4_hi = llvm.insertelement(
                    v4_hi, fx.as_ir_value(hi_w), fx.as_ir_value(i32(j))
                )
                v4_lo = llvm.insertelement(
                    v4_lo, fx.as_ir_value(lo_w), fx.as_ir_value(i32(j))
                )
            return llvm.bitcast(vec8_bf16, v4_hi), llvm.bitcast(vec8_bf16, v4_lo)

        # ------------------------------------------------------------------
        # 1. Resolve request geometry & fixed-modulo split chunks (WG-uniform).
        # ------------------------------------------------------------------
        req_op = scf.IfOp(
            fx.as_ir_value(rows_per_req > i32(0)),
            [T.i32, T.i32],
            has_else=True,
        )
        with f.InsertionPoint(req_op.then_block):
            scf.YieldOp(
                [fx.as_ir_value(req * rows_per_req), fx.as_ir_value(rows_per_req)]
            )
        with f.InsertionPoint(req_op.else_block):
            r0 = f.uniform(gload_i32(p_qstarts + i64(req) * i64(4)))
            r1 = f.uniform(gload_i32(p_qstarts + i64(req + i32(1)) * i64(4)))
            scf.YieldOp([fx.as_ir_value(r0), fx.as_ir_value(r1 - r0)])
        req_row0 = f.uniform(i32(req_op.results[0]))
        req_m = f.uniform(i32(req_op.results[1]))

        seq_len = f.uniform(gload_i32(p_len + i64(req) * i64(4)))
        prefix = seq_len - req_m
        pages_req = p_pages + i64(req) * i64(page_table_stride) * i64(4)

        row_active = wave < req_m
        row_idx = req_row0 + row_active.select(wave, i32(0))
        q_head = kv_head * i32(_GQA) + r

        # Per-row logical depth & optional tree bitmask (wave-uniform SGPRs,
        # guarded by row_active so padded req_m==0 never reads p_tree OOB!).
        if const_expr(tree_mode == 1):
            depth = f.uniform(
                gload_i32_if(row_active, p_tree + i64(row_idx * i32(17)) * i64(4), 0)
            )
            anc_mask = i32(0)
        elif const_expr(tree_mode == 2):
            anc_mask = f.uniform(
                gload_i32_if(row_active, p_tree + i64(row_idx * i32(2)) * i64(4), 1)
            )
            depth = f.uniform(
                gload_i32_if(
                    row_active,
                    p_tree + i64(row_idx * i32(2) + i32(1)) * i64(4),
                    0,
                )
            )
        else:
            depth = f.uniform(row_active.select(wave, i32(0)))
            anc_mask = i32(0)

        own_stop = prefix + depth + i32(1)
        if const_expr(has_window):
            cand_own = own_stop - window_left - i32(1)
            own_start = (cand_own > i32(0)).select(cand_own, i32(0))
            cand_wg = prefix + i32(1) - window_left - i32(1)
            wg_start = (cand_wg > i32(0)).select(cand_wg, i32(0))
        else:
            own_start = i32(0)
            wg_start = i32(0)
        wg_stop = seq_len

        c_begin = wg_start // i32(_CHUNK_KEYS)
        c_end = (wg_stop > i32(0)).select(
            (wg_stop + i32(_CHUNK_KEYS - 1)) // i32(_CHUNK_KEYS), i32(0)
        )
        if const_expr(direct_out):
            first_chunk = c_begin
        else:
            rem = c_begin % num_splits
            delta = (split_id >= rem).select(
                split_id - rem, split_id + num_splits - rem
            )
            first_chunk = c_begin + delta

        ninf = f32(float("-inf"))
        # Guard padded FULL HIP graph capture rows (e.g. seq_len == 0 or
        # seq_len == 1 < req_m == 16): never read invalid prefix/suffix pages!
        has_work = (first_chunk < c_end) & (req_m > i32(0)) & (seq_len >= req_m)

        # ------------------------------------------------------------------
        # 2. Fast exit for empty splits / padded graph capture rows.
        # ------------------------------------------------------------------
        work_op = scf.IfOp(fx.as_ir_value(has_work), [], has_else=True)
        with f.InsertionPoint(work_op.else_block):
            if const_expr(direct_out):
                zero_op = scf.IfOp(fx.as_ir_value(row_active), [], has_else=False)
                with f.InsertionPoint(zero_op.then_block):
                    z2 = fx.as_ir_value(Vec.from_elements([i32(0), i32(0)], i32))
                    out_row_base = p_out + (
                        i64(row_idx) * i64(os0)
                        + i64(q_head) * i64(os1)
                        + i64(g * i32(4))
                    ) * i64(2)
                    for d16 in range_constexpr(8):
                        gstore_v2i32(z2, out_row_base + i64(d16 * 16) * i64(2))
                    scf.YieldOp([])
            else:
                if row_active & (g == i32(0)):
                    ml_idx = (i64(row_idx) * i64(h_total) + i64(q_head)) * i64(
                        ml_split_stride
                    ) + i64(split_id)
                    gstore_f32(ninf, p_m_part + ml_idx * i64(4))
                    gstore_f32(f32(0.0), p_l_part + ml_idx * i64(4))
            scf.YieldOp([])

        with f.InsertionPoint(work_op.then_block):
            # Permanently hold Q[row_idx, q_head, 0..127] in 16 VGPRs/wave!
            q_base = p_q + (
                i64(row_idx) * i64(qs0) + i64(q_head) * i64(qs1) + i64(g * i32(8))
            ) * i64(2)
            q_regs = [
                llvm.bitcast(
                    vec8_bf16,
                    gload_v4_if(row_active, q_base + i64(d32 * 32) * i64(2)),
                )
                for d32 in range_constexpr(4)
            ]

            raw_lds = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            lds_base = i32(fx.ptrtoint(raw_lds))

            # Fold kv_head offset into K/V base pointers once to save SGPRs!
            p_k_h = p_k + i64(kv_head * ks2) * i64(2)
            p_v_h = p_v + i64(kv_head * vs2) * i64(2)
            log2e = f32(_LOG2E)

            # Precomputed per-lane 0-conflict LDS offsets for K_lds & V_lds.
            k_row_lds_off = r * i32(256)
            t_lo_v = g * i32(4) + (r // i32(4))  # 0..15
            sub4_v = r % i32(4)  # 0..3
            v_row_lds_off = i32(_K_SLOT_BYTES) + t_lo_v * i32(256)
            v_swz_c8 = (t_lo_v & i32(7)) << i32(2)

            def resolve_tile_pages(tile_base):
                pg0_ok = tile_base < wg_stop
                pg0_idx = pg0_ok.select(tile_base // i32(page_size), i32(0))
                page0 = f.uniform(gload_i32(pages_req + i64(pg0_idx) * i64(4)))
                if const_expr(page_size == 16):
                    tb1 = tile_base + i32(16)
                    pg1_ok = tb1 < wg_stop
                    pg1_idx = pg1_ok.select(tb1 // i32(16), i32(0))
                    page1 = f.uniform(gload_i32(pages_req + i64(pg1_idx) * i64(4)))
                    return page0, page1, i32(0)
                return page0, page0, tile_base % i32(page_size)

            def kv_addrs_for_idx(tile_base, page0, page1, slot0, idx):
                t_k = idx // i32(16)  # 0..31
                b_c = idx % i32(16)  # 0..15
                ok = (tile_base + t_k) < wg_stop
                if const_expr(page_size == 16):
                    is_hi = t_k >= i32(16)
                    pg = is_hi.select(page1, page0)
                    sl = t_k & i32(15)
                else:
                    pg = page0
                    sl = slot0 + t_k
                ak = p_k_h + (i64(pg) * i64(ks0) + i64(sl * ks1 + b_c * i32(8))) * i64(
                    2
                )
                av = p_v_h + (i64(pg) * i64(vs0) + i64(sl * vs1 + b_c * i32(8))) * i64(
                    2
                )
                return ok, t_k, b_c, ak, av

            def load_prefix_tile_regs(tile_base):
                """Cooperatively issue global loads for 32-key aligned prefix tile."""
                page0, page1, slot0 = resolve_tile_pages(tile_base)
                if const_expr(waves == 16):
                    # 1024 threads: 0..511 load K, 512..1023 load V (1 load/thread!).
                    is_v = tid >= i32(512)
                    idx = is_v.select(tid - i32(512), tid)
                    ok, _, _, ak, av = kv_addrs_for_idx(
                        tile_base, page0, page1, slot0, idx
                    )
                    ld_op = scf.IfOp(fx.as_ir_value(is_v), [vec4_i32], has_else=True)
                    with f.InsertionPoint(ld_op.then_block):
                        scf.YieldOp([gload_v4_if(ok, av)])
                    with f.InsertionPoint(ld_op.else_block):
                        scf.YieldOp([gload_v4_if(ok, ak)])
                    return [ld_op.results[0]]
                elif const_expr(waves == 8):
                    # 512 threads: 1 K + 1 V per thread (2 loads/thread).
                    ok, _, _, ak, av = kv_addrs_for_idx(
                        tile_base, page0, page1, slot0, tid
                    )
                    return [gload_v4_if(ok, ak), gload_v4_if(ok, av)]
                else:
                    # waves == 4 (256 threads): 2 K + 2 V per thread (4 loads/thread).
                    regs = []
                    for it in range_constexpr(2):
                        idx = tid + i32(it * 256)
                        ok, _, _, ak, av = kv_addrs_for_idx(
                            tile_base, page0, page1, slot0, idx
                        )
                        regs.append(gload_v4_if(ok, ak))
                        regs.append(gload_v4_if(ok, av))
                    return regs

            def store_prefix_tile_lds(regs, slot_base):
                """Store loaded K/V registers into 64-bank conflict-free LDS."""
                if const_expr(waves == 16):
                    is_v = tid >= i32(512)
                    idx = is_v.select(tid - i32(512), tid)
                    t_k = idx // i32(16)
                    b_c = idx % i32(16)
                    st_op = scf.IfOp(fx.as_ir_value(is_v), [], has_else=True)
                    with f.InsertionPoint(st_op.then_block):
                        v_off = (
                            i32(_K_SLOT_BYTES)
                            + t_k * i32(256)
                            + ((b_c ^ ((t_k & i32(7)) << i32(1))) * i32(16))
                        )
                        lds_store_v4(regs[0], slot_base, v_off)
                        scf.YieldOp([])
                    with f.InsertionPoint(st_op.else_block):
                        k_off = t_k * i32(256) + ((b_c ^ (t_k & i32(15))) * i32(16))
                        lds_store_v4(regs[0], slot_base, k_off)
                        scf.YieldOp([])
                elif const_expr(waves == 8):
                    t_k = tid // i32(16)
                    b_c = tid % i32(16)
                    k_off = t_k * i32(256) + ((b_c ^ (t_k & i32(15))) * i32(16))
                    v_off = (
                        i32(_K_SLOT_BYTES)
                        + t_k * i32(256)
                        + ((b_c ^ ((t_k & i32(7)) << i32(1))) * i32(16))
                    )
                    lds_store_v4(regs[0], slot_base, k_off)
                    lds_store_v4(regs[1], slot_base, v_off)
                else:
                    for it in range_constexpr(2):
                        idx = tid + i32(it * 256)
                        t_k = idx // i32(16)
                        b_c = idx % i32(16)
                        k_off = t_k * i32(256) + ((b_c ^ (t_k & i32(15))) * i32(16))
                        v_off = (
                            i32(_K_SLOT_BYTES)
                            + t_k * i32(256)
                            + ((b_c ^ ((t_k & i32(7)) << i32(1))) * i32(16))
                        )
                        lds_store_v4(regs[2 * it], slot_base, k_off)
                        lds_store_v4(regs[2 * it + 1], slot_base, v_off)

            def stream_prefix_tile_to_lds(tile_base, slot_base):
                """Streaming load+store for W=1 (64 threads, minimal temp VGPRs)."""
                page0, page1, slot0 = resolve_tile_pages(tile_base)
                c0_i = arith.ConstantOp(f.IndexType.get(), 0).result
                c1_i = arith.ConstantOp(f.IndexType.get(), 1).result
                cu_i = arith.ConstantOp(f.IndexType.get(), 512 // threads).result
                ld_lp = scf.ForOp(c0_i, cu_i, c1_i, [])
                with f.InsertionPoint(ld_lp.body):
                    it_v = i32(
                        arith.IndexCastOp(T.i32, ld_lp.induction_variable).result
                    )
                    idx = tid + it_v * i32(threads)
                    ok, t_k, b_c, ak, av = kv_addrs_for_idx(
                        tile_base, page0, page1, slot0, idx
                    )
                    rk = gload_v4_if(ok, ak)
                    rv = gload_v4_if(ok, av)
                    k_off = t_k * i32(256) + ((b_c ^ (t_k & i32(15))) * i32(16))
                    v_off = (
                        i32(_K_SLOT_BYTES)
                        + t_k * i32(256)
                        + ((b_c ^ ((t_k & i32(7)) << i32(1))) * i32(16))
                    )
                    lds_store_v4(rk, slot_base, k_off)
                    lds_store_v4(rv, slot_base, v_off)
                    fx.rocdl.sched_barrier(0)
                    scf.YieldOp([])

            def apply_softmax_and_pack(s0_vec, s1_vec, tile_base, cur_max, cur_den):
                """Scale, softcap, mask, online softmax, and Hi+Lo v8bf16 P."""
                s0_v = Vec(s0_vec)
                s1_v = Vec(s1_vec)
                inv_sc = f32(2.0) / softcap if const_expr(has_softcap) else f32(0.0)
                sc0 = []
                sc1 = []
                for e in range_constexpr(4):
                    k0 = tile_base + g * i32(4) + i32(e)
                    k1 = k0 + i32(16)
                    v0 = f32(s0_v[e]) * scale
                    v1 = f32(s1_v[e]) * scale
                    if const_expr(has_softcap):
                        z0 = max_f32(f32(-40.0), min_f32(f32(40.0), v0 * inv_sc))
                        v0 = softcap * (
                            f32(2.0) / (f32(1.0) + exp2_f32(-z0 * log2e)) - f32(1.0)
                        )
                        z1 = max_f32(f32(-40.0), min_f32(f32(40.0), v1 * inv_sc))
                        v1 = softcap * (
                            f32(2.0) / (f32(1.0) + exp2_f32(-z1 * log2e)) - f32(1.0)
                        )
                    ok0 = (k0 >= own_start) & (k0 < own_stop)
                    ok1 = (k1 >= own_start) & (k1 < own_stop)
                    sc0.append(ok0.select(v0, ninf))
                    sc1.append(ok1.select(v1, ninf))

                local_max = max_f32(
                    max_f32(max_f32(sc0[0], sc0[1]), max_f32(sc0[2], sc0[3])),
                    max_f32(max_f32(sc1[0], sc1[1]), max_f32(sc1[2], sc1[3])),
                )
                tile_max = f.allreduce_groups_f32(local_max, use_max=True)
                next_max = max_f32(cur_max, tile_max)
                safe_max = (next_max == ninf).select(f32(0.0), next_max)
                decay = exp2_f32((cur_max - safe_max) * log2e)

                p0 = [exp2_f32((sc0[e] - safe_max) * log2e) for e in range_constexpr(4)]
                p1 = [exp2_f32((sc1[e] - safe_max) * log2e) for e in range_constexpr(4)]
                local_sum = (
                    (p0[0] + p0[1])
                    + (p0[2] + p0[3])
                    + (p1[0] + p1[1])
                    + (p1[2] + p1[3])
                )
                tile_den = f.allreduce_groups_f32(local_sum, use_max=False)
                next_den = cur_den * decay + tile_den

                p_hi, p_lo = pack_probs_hi_lo(p0, p1)
                return next_max, next_den, decay, p_hi, p_lo

            def compute_prefix_tile(slot_base, tile_base, cur_max, cur_den, acc_list):
                """Run QK MFMA + online softmax + Hi/Lo PV MFMA from shared LDS."""
                tile_active = (
                    row_active
                    & ((tile_base + i32(_KV_TILE)) > own_start)
                    & (tile_base < own_stop)
                )
                act_op = scf.IfOp(
                    fx.as_ir_value(tile_active),
                    [T.f32, T.f32, *[vec4_f32 for _ in range(8)]],
                    has_else=True,
                )
                with f.InsertionPoint(act_op.then_block):
                    s0 = llvm.mlir_zero(vec4_f32)
                    s1 = llvm.mlir_zero(vec4_f32)
                    k_base0 = slot_base + k_row_lds_off
                    k_base1 = k_base0 + i32(4096)
                    for d32 in range_constexpr(4):
                        b_off = ((i32(d32 * 4) + g) ^ r) * i32(16)
                        k0_op = llvm.bitcast(vec8_bf16, lds_load_v4(k_base0, b_off))
                        k1_op = llvm.bitcast(vec8_bf16, lds_load_v4(k_base1, b_off))
                        s0 = mfma_bf16(k0_op, q_regs[d32], s0)
                        s1 = mfma_bf16(k1_op, q_regs[d32], s1)

                    next_max, next_den, decay, p_hi, p_lo = apply_softmax_and_pack(
                        s0, s1, tile_base, cur_max, cur_den
                    )

                    v_base0 = slot_base + v_row_lds_off
                    v_base1 = v_base0 + i32(4096)
                    next_acc = []
                    for d16 in range_constexpr(8):
                        phys_c8 = (i32(d16 * 4) + sub4_v) ^ v_swz_c8
                        c8_off = phys_c8 * i32(8)
                        lo_ = lds_read_tr16(v_base0, c8_off)
                        hi_ = lds_read_tr16(v_base1, c8_off)
                        v_op = fx.as_ir_value(
                            lo_.shuffle(hi_, [0, 1, 2, 3, 4, 5, 6, 7])
                        )
                        scaled = scale_v4f(acc_list[d16], decay)
                        mid = mfma_bf16(v_op, p_hi, scaled)
                        next_acc.append(mfma_bf16(v_op, p_lo, mid))

                    scf.YieldOp(
                        [fx.as_ir_value(next_max), fx.as_ir_value(next_den), *next_acc]
                    )
                with f.InsertionPoint(act_op.else_block):
                    scf.YieldOp(
                        [fx.as_ir_value(cur_max), fx.as_ir_value(cur_den), *acc_list]
                    )
                return (
                    f32(act_op.results[0]),
                    f32(act_op.results[1]),
                    [act_op.results[2 + j] for j in range(8)],
                )

            def lookup_tree_ancestor(suffix_pos):
                """Physical draft row (0..15) for logical suffix offset `suffix_pos`."""
                if const_expr(tree_mode == 1):
                    addr = p_tree + i64(row_idx * i32(17) + i32(1) + suffix_pos) * i64(
                        4
                    )
                    return gload_i32(addr)
                m_tmp = anc_mask
                for step in range_constexpr(16):
                    m_tmp = (i32(step) < suffix_pos).select(
                        m_tmp & (m_tmp - i32(1)), m_tmp
                    )
                safe_m = (m_tmp == i32(0)).select(i32(1), m_tmp)
                return f.cttz_i32(safe_m)

            def process_tree_suffix_tile(tile_base, cur_max, cur_den, acc_list):
                """Zero-bank-conflict Tree suffix tile (<=2 tiles/req), bit-exact."""
                f.lds_barrier()

                tile_active = (
                    row_active
                    & ((tile_base + i32(_KV_TILE)) > own_start)
                    & (tile_base < own_stop)
                )
                act_op = scf.IfOp(
                    fx.as_ir_value(tile_active),
                    [T.f32, T.f32, *[vec4_f32 for _ in range(8)]],
                    has_else=True,
                )
                with f.InsertionPoint(act_op.then_block):
                    wave_v_lds = lds_base + wave * i32(1024)
                    wave_pg_lds = lds_base + i32(16384) + wave * i32(128)
                    wave_sl_lds = lds_base + i32(18432) + wave * i32(128)

                    # Lanes 0..31 compute logical->(page, slot) map once into
                    # wave-private LDS (0 bank conflicts!).
                    map_op = scf.IfOp(
                        fx.as_ir_value(lane < i32(32)), [], has_else=False
                    )
                    with f.InsertionPoint(map_op.then_block):
                        tok_l = tile_base + lane
                        in_pre = tok_l < prefix
                        in_suf = (~in_pre) & (tok_l < own_stop)
                        ok_l = in_pre | in_suf
                        anc_l = in_suf.select(
                            lookup_tree_ancestor(in_suf.select(tok_l - prefix, i32(0))),
                            i32(0),
                        )
                        phys_l = in_pre.select(tok_l, prefix + anc_l)
                        pg_idx_l = ok_l.select(phys_l // i32(page_size), i32(0))
                        pg_l = gload_i32_if(
                            ok_l, pages_req + i64(pg_idx_l) * i64(4), -1
                        )
                        sl_l = ok_l.select(phys_l % i32(page_size), i32(0))
                        lds_store_i32(pg_l, wave_pg_lds, lane * i32(4))
                        lds_store_i32(sl_l, wave_sl_lds, lane * i32(4))
                        scf.YieldOp([])
                    f.wave_lds_wait()

                    # QK MFMA directly from L1-cached suffix K rows (kt=0 then kt=1
                    # sequentially to keep SGPR/VGPR live range minimal: 0 spills!).
                    s0 = llvm.mlir_zero(vec4_f32)
                    pg_k0 = lds_load_i32(wave_pg_lds, r * i32(4))
                    sl_k0 = lds_load_i32(wave_sl_lds, r * i32(4))
                    ok_k0 = pg_k0 >= i32(0)
                    k_ptr0 = p_k_h + (
                        i64(ok_k0.select(pg_k0, i32(0))) * i64(ks0)
                        + i64(sl_k0 * ks1 + g * i32(8))
                    ) * i64(2)
                    for d32 in range_constexpr(4):
                        k0_op = llvm.bitcast(
                            vec8_bf16,
                            gload_v4_if(ok_k0, k_ptr0 + i64(d32 * 32) * i64(2)),
                        )
                        s0 = mfma_bf16(k0_op, q_regs[d32], s0)

                    s1 = llvm.mlir_zero(vec4_f32)
                    pg_k1 = lds_load_i32(wave_pg_lds, (r + i32(16)) * i32(4))
                    sl_k1 = lds_load_i32(wave_sl_lds, (r + i32(16)) * i32(4))
                    ok_k1 = pg_k1 >= i32(0)
                    k_ptr1 = p_k_h + (
                        i64(ok_k1.select(pg_k1, i32(0))) * i64(ks0)
                        + i64(sl_k1 * ks1 + g * i32(8))
                    ) * i64(2)
                    for d32 in range_constexpr(4):
                        k1_op = llvm.bitcast(
                            vec8_bf16,
                            gload_v4_if(ok_k1, k_ptr1 + i64(d32 * 32) * i64(2)),
                        )
                        s1 = mfma_bf16(k1_op, q_regs[d32], s1)

                    next_max, next_den, decay, p_hi, p_lo = apply_softmax_and_pack(
                        s0, s1, tile_base, cur_max, cur_den
                    )

                    # PV MFMA via 0-bank-conflict wave-private 1,024 B V transpose!
                    t_w = lane // i32(2)  # 0..31
                    h_w = lane % i32(2)  # 0..1
                    pg_v = lds_load_i32(wave_pg_lds, t_w * i32(4))
                    sl_v = lds_load_i32(wave_sl_lds, t_w * i32(4))
                    ok_v = pg_v >= i32(0)
                    v_ptr = p_v_h + (
                        i64(ok_v.select(pg_v, i32(0))) * i64(vs0)
                        + i64(sl_v * vs1 + h_w * i32(8))
                    ) * i64(2)
                    tr_off_lo = t_lo_v * i32(32) + sub4_v * i32(8)

                    next_acc = []
                    for d16 in range_constexpr(8):
                        v_raw = gload_v4_if(ok_v, v_ptr + i64(d16 * 16) * i64(2))
                        lds_store_v4(v_raw, wave_v_lds, lane * i32(16))
                        f.wave_lds_wait()
                        lo_ = lds_read_tr16(wave_v_lds, tr_off_lo)
                        hi_ = lds_read_tr16(wave_v_lds, tr_off_lo + i32(512))
                        v_op = fx.as_ir_value(
                            lo_.shuffle(hi_, [0, 1, 2, 3, 4, 5, 6, 7])
                        )
                        scaled = scale_v4f(acc_list[d16], decay)
                        mid = mfma_bf16(v_op, p_hi, scaled)
                        next_acc.append(mfma_bf16(v_op, p_lo, mid))
                        f.wave_lds_wait()

                    scf.YieldOp(
                        [fx.as_ir_value(next_max), fx.as_ir_value(next_den), *next_acc]
                    )
                with f.InsertionPoint(act_op.else_block):
                    scf.YieldOp(
                        [fx.as_ir_value(cur_max), fx.as_ir_value(cur_den), *acc_list]
                    )
                f.lds_barrier()
                return (
                    f32(act_op.results[0]),
                    f32(act_op.results[1]),
                    [act_op.results[2 + j] for j in range(8)],
                )

            # --------------------------------------------------------------
            # 4. Main fixed-modulo chunk loop: c = first_chunk, +num_splits, ...
            # --------------------------------------------------------------
            if const_expr(direct_out):
                n_chunks = c_end - first_chunk
            else:
                n_chunks = (c_end - first_chunk + num_splits - i32(1)) // num_splits
            idx_ty = f.IndexType.get()
            c0 = arith.ConstantOp(idx_ty, 0).result
            c1 = arith.ConstantOp(idx_ty, 1).result
            c_upper = arith.IndexCastOp(idx_ty, fx.as_ir_value(n_chunks)).result

            init_state = [
                fx.as_ir_value(ninf),
                fx.as_ir_value(f32(0.0)),
                *[llvm.mlir_zero(vec4_f32) for _ in range(8)],
            ]
            chunk_loop = scf.ForOp(c0, c_upper, c1, init_state)
            with f.InsertionPoint(chunk_loop.body):
                ci = i32(arith.IndexCastOp(T.i32, chunk_loop.induction_variable).result)
                c_id = first_chunk + (ci if const_expr(direct_out) else ci * num_splits)
                chunk_start = c_id * i32(_CHUNK_KEYS)
                chunk_end_cand = chunk_start + i32(_CHUNK_KEYS)
                chunk_end = (chunk_end_cand < wg_stop).select(chunk_end_cand, wg_stop)
                if const_expr(tree_mode == 0):
                    fast_end = chunk_end
                else:
                    fast_end = (chunk_end < prefix).select(chunk_end, prefix)
                fast_span = fast_end - chunk_start
                if const_expr(tree_mode == 0):
                    n_fast_tiles = (fast_span > i32(0)).select(
                        (fast_span + i32(_KV_TILE - 1)) // i32(_KV_TILE), i32(0)
                    )
                else:
                    n_fast_tiles = (fast_span > i32(0)).select(
                        fast_span // i32(_KV_TILE), i32(0)
                    )
                total_tiles = (chunk_end - chunk_start + i32(_KV_TILE - 1)) // i32(
                    _KV_TILE
                )

                c_max = f32(chunk_loop.inner_iter_args[0])
                c_den = f32(chunk_loop.inner_iter_args[1])
                c_acc = [chunk_loop.inner_iter_args[2 + j] for j in range(8)]

                # 4a. Fast double-buffered 0-conflict shared-KV tile loop.
                fast_op = scf.IfOp(
                    fx.as_ir_value(n_fast_tiles > i32(0)),
                    [T.f32, T.f32, *[vec4_f32 for _ in range(8)]],
                    has_else=True,
                )
                with f.InsertionPoint(fast_op.then_block):
                    t_upper = arith.IndexCastOp(
                        idx_ty, fx.as_ir_value(n_fast_tiles)
                    ).result
                    if const_expr(pipeline_prefetch):
                        r0_regs = load_prefix_tile_regs(chunk_start)
                        f.lds_barrier()
                        store_prefix_tile_lds(r0_regs, lds_base)
                        if const_expr(inject_race != 1):
                            f.lds_barrier()

                        t_loop = scf.ForOp(
                            c0,
                            t_upper,
                            c1,
                            [fx.as_ir_value(c_max), fx.as_ir_value(c_den), *c_acc],
                        )
                        with f.InsertionPoint(t_loop.body):
                            ti = i32(
                                arith.IndexCastOp(
                                    T.i32, t_loop.induction_variable
                                ).result
                            )
                            t_max = f32(t_loop.inner_iter_args[0])
                            t_den = f32(t_loop.inner_iter_args[1])
                            t_acc = [t_loop.inner_iter_args[2 + j] for j in range(8)]

                            cur_slot = ti & i32(1)
                            nxt_slot = i32(1) - cur_slot
                            cur_lds = lds_base + cur_slot * i32(_SLOT_BYTES)
                            nxt_lds = lds_base + nxt_slot * i32(_SLOT_BYTES)
                            t_base = chunk_start + ti * i32(_KV_TILE)
                            has_next = (ti + i32(1)) < n_fast_tiles

                            n_pf = 1 if waves == 16 else (2 if waves == 8 else 4)
                            pf_op = scf.IfOp(
                                fx.as_ir_value(has_next),
                                [vec4_i32 for _ in range(n_pf)],
                                has_else=True,
                            )
                            with f.InsertionPoint(pf_op.then_block):
                                scf.YieldOp(
                                    load_prefix_tile_regs(t_base + i32(_KV_TILE))
                                )
                            with f.InsertionPoint(pf_op.else_block):
                                scf.YieldOp(
                                    [llvm.mlir_zero(vec4_i32) for _ in range(n_pf)]
                                )
                            pf_regs = list(pf_op.results)

                            n_max, n_den, n_acc = compute_prefix_tile(
                                cur_lds, t_base, t_max, t_den, t_acc
                            )

                            st_nxt = scf.IfOp(
                                fx.as_ir_value(has_next), [], has_else=False
                            )
                            with f.InsertionPoint(st_nxt.then_block):
                                store_prefix_tile_lds(pf_regs, nxt_lds)
                                scf.YieldOp([])

                            f.lds_barrier()
                            scf.YieldOp(
                                [fx.as_ir_value(n_max), fx.as_ir_value(n_den), *n_acc]
                            )
                        scf.YieldOp(list(t_loop.results))
                    else:
                        t_loop = scf.ForOp(
                            c0,
                            t_upper,
                            c1,
                            [fx.as_ir_value(c_max), fx.as_ir_value(c_den), *c_acc],
                        )
                        with f.InsertionPoint(t_loop.body):
                            ti = i32(
                                arith.IndexCastOp(
                                    T.i32, t_loop.induction_variable
                                ).result
                            )
                            t_max = f32(t_loop.inner_iter_args[0])
                            t_den = f32(t_loop.inner_iter_args[1])
                            t_acc = [t_loop.inner_iter_args[2 + j] for j in range(8)]

                            t_base = chunk_start + ti * i32(_KV_TILE)
                            cur_lds = lds_base + (ti & i32(1)) * i32(_SLOT_BYTES)
                            stream_prefix_tile_to_lds(t_base, cur_lds)
                            if const_expr(inject_race != 1):
                                f.lds_barrier()
                            n_max, n_den, n_acc = compute_prefix_tile(
                                cur_lds, t_base, t_max, t_den, t_acc
                            )
                            f.lds_barrier()
                            scf.YieldOp(
                                [fx.as_ir_value(n_max), fx.as_ir_value(n_den), *n_acc]
                            )
                        scf.YieldOp(list(t_loop.results))
                with f.InsertionPoint(fast_op.else_block):
                    scf.YieldOp([fx.as_ir_value(c_max), fx.as_ir_value(c_den), *c_acc])

                mid_max = f32(fast_op.results[0])
                mid_den = f32(fast_op.results[1])
                mid_acc = [fast_op.results[2 + j] for j in range(8)]

                # 4b. Tree suffix tiles (<= 2 tiles total at end of sequence).
                if const_expr(tree_mode != 0):
                    suf_start = arith.IndexCastOp(
                        idx_ty, fx.as_ir_value(n_fast_tiles)
                    ).result
                    suf_end = arith.IndexCastOp(
                        idx_ty, fx.as_ir_value(total_tiles)
                    ).result
                    s_loop = scf.ForOp(
                        suf_start,
                        suf_end,
                        c1,
                        [fx.as_ir_value(mid_max), fx.as_ir_value(mid_den), *mid_acc],
                    )
                    with f.InsertionPoint(s_loop.body):
                        si = i32(
                            arith.IndexCastOp(T.i32, s_loop.induction_variable).result
                        )
                        s_max = f32(s_loop.inner_iter_args[0])
                        s_den = f32(s_loop.inner_iter_args[1])
                        s_acc = [s_loop.inner_iter_args[2 + j] for j in range(8)]
                        t_base = chunk_start + si * i32(_KV_TILE)
                        nm, nd, na = process_tree_suffix_tile(
                            t_base, s_max, s_den, s_acc
                        )
                        scf.YieldOp([fx.as_ir_value(nm), fx.as_ir_value(nd), *na])
                    scf.YieldOp(list(s_loop.results))
                else:
                    scf.YieldOp(
                        [fx.as_ir_value(mid_max), fx.as_ir_value(mid_den), *mid_acc]
                    )

            fin_max = f32(chunk_loop.results[0])
            fin_den = f32(chunk_loop.results[1])
            fin_acc = [chunk_loop.results[2 + j] for j in range(8)]

            # --------------------------------------------------------------
            # 5. Epilogue: 0-LDS direct BF16 write (num_splits==1) OR 0-LDS
            #    coalesced FP32 O_part/M_part/L_part write (num_splits>1).
            # --------------------------------------------------------------
            ep_op = scf.IfOp(fx.as_ir_value(row_active), [], has_else=False)
            with f.InsertionPoint(ep_op.then_block):
                if const_expr(direct_out):
                    if const_expr(has_sinks):
                        if const_expr(sinks_bf16):
                            sink_val = gload_bf16_as_f32(p_sinks + i64(q_head) * i64(2))
                        else:
                            sink_val = gload_f32(p_sinks + i64(q_head) * i64(4))
                        kv_act = fin_den > f32(0.0)
                        m_all = kv_act.select(max_f32(fin_max, sink_val), sink_val)
                        safe_m = (m_all == ninf).select(f32(0.0), m_all)
                        w_kv = kv_act.select(
                            exp2_f32((fin_max - safe_m) * log2e), f32(0.0)
                        )
                        w_sk = exp2_f32((sink_val - safe_m) * log2e)
                        den_tot = w_kv * fin_den + w_sk
                    else:
                        w_kv = f32(1.0)
                        den_tot = fin_den
                    has_mass = den_tot > f32(0.0)
                    safe_den = has_mass.select(den_tot, f32(1.0))

                    out_row_base = p_out + (
                        i64(row_idx) * i64(os0)
                        + i64(q_head) * i64(os1)
                        + i64(g * i32(4))
                    ) * i64(2)
                    for d16 in range_constexpr(8):
                        acc_v = Vec(fin_acc[d16])
                        y = [
                            has_mass.select((f32(acc_v[e]) * w_kv) / safe_den, f32(0.0))
                            for e in range_constexpr(4)
                        ]
                        w_lo = f.bf16_word(y[0], y[1])
                        w_hi = f.bf16_word(y[2], y[3])
                        out_vec = fx.as_ir_value(Vec.from_elements([w_lo, w_hi], i32))
                        gstore_v2i32(out_vec, out_row_base + i64(d16 * 16) * i64(2))
                else:
                    if g == i32(0):
                        ml_idx = (i64(row_idx) * i64(h_total) + i64(q_head)) * i64(
                            ml_split_stride
                        ) + i64(split_id)
                        gstore_f32(fin_max, p_m_part + ml_idx * i64(4))
                        gstore_f32(fin_den, p_l_part + ml_idx * i64(4))

                    vote = i64(rocdl.ballot(T.i64, fx.as_ir_value(fin_den > f32(0.0))))
                    wr_op = scf.IfOp(fx.as_ir_value(vote != i64(0)), [], has_else=False)
                    with f.InsertionPoint(wr_op.then_block):
                        o_base = p_o_part + (
                            (
                                (i64(row_idx) * i64(o_split_stride) + i64(split_id))
                                * i64(h_total)
                                + i64(q_head)
                            )
                            * i64(_HD)
                            + i64(g * i32(4))
                        ) * i64(4)
                        for d16 in range_constexpr(8):
                            gstore_v4f(fin_acc[d16], o_base + i64(d16 * 16) * i64(4))
                        scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])

    @f.flyc.jit
    def launch(
        p_len: fx.Int64,
        p_qstarts: fx.Int64,
        p_pages: fx.Int64,
        p_q: fx.Int64,
        p_k: fx.Int64,
        p_v: fx.Int64,
        rows_per_req: fx.Int32,
        num_splits: fx.Int32,
        p_tree: fx.Int64,
        p_o_part: fx.Int64,
        p_m_part: fx.Int64,
        p_l_part: fx.Int64,
        p_sinks: fx.Int64,
        p_out: fx.Int64,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        page_table_stride: fx.Int32,
        h_total: fx.Int32,
        qs0: fx.Int32,
        qs1: fx.Int32,
        ks0: fx.Int32,
        ks1: fx.Int32,
        ks2: fx.Int32,
        vs0: fx.Int32,
        vs1: fx.Int32,
        vs2: fx.Int32,
        os0: fx.Int32,
        os1: fx.Int32,
        window_left: fx.Int32,
        scale: fx.Float32,
        softcap: fx.Float32,
        grid_splits: fx.Int32,
        grid_kvh: fx.Int32,
        grid_reqs: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_len,
            p_qstarts,
            p_pages,
            p_q,
            p_k,
            p_v,
            rows_per_req,
            num_splits,
            p_tree,
            p_o_part,
            p_m_part,
            p_l_part,
            p_sinks,
            p_out,
            o_split_stride,
            ml_split_stride,
            page_table_stride,
            h_total,
            qs0,
            qs1,
            ks0,
            ks1,
            ks2,
            vs0,
            vs1,
            vs2,
            os0,
            os1,
            window_left,
            scale,
            softcap,
        ).launch(
            grid=(grid_splits, grid_kvh, grid_reqs),
            block=(threads, 1, 1),
            stream=stream,
        )

    return preload_kernargs(launch, force=preload)


@cache
def build_gfx950_shared_kv_combine(
    has_sinks: bool,
    sinks_bf16: bool = False,
    preload: bool = False,
):
    """Single-launch FlyDSL Wave64 split-KV combine (0 LDS, 0 barriers).

    Grid = `(total_rows, num_q_heads, 1)`, Block = `(64, 1, 1)`.
    Each lane owns 2 contiguous head dims (`d = lane*2, lane*2+1`), yielding
    512B coalesced reads from `O_part` and 256B coalesced BF16 stores to `Out`.
    Skips empty (`l_s <= 0`) splits in ascending split order so `AR == Chain ==
    Tree` is strictly bit-exact (`diff_bytes == 0`), including SWA + sinks.
    """
    f = _fly()
    fx, llvm, scf, arith = f.fx, f.llvm, f.scf, f.arith
    T, Vec = f.T, f.Vec
    const_expr = f.const_expr

    name = f"glimmer_gfx950_shared_kv_combine_sk{int(has_sinks)}{int(sinks_bf16)}"

    # First 14 dwords ordered for KARG_PRELOAD=1.
    @f.flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        p_m_part: fx.Int64,
        p_l_part: fx.Int64,
        p_o_part: fx.Int64,
        p_out: fx.Int64,
        p_sinks: fx.Int64,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        h_total: fx.Int32,
        os0: fx.Int64,
        os1: fx.Int64,
    ):
        ptr_g = f.Type.parse("!llvm.ptr<1>")
        vec2_f32 = T.vec(2, T.f32)
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32

        lane = fx.thread_idx.x % i32(64)
        row = fx.block_idx.x
        q_head = fx.block_idx.y

        def gload_f32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return f32(llvm.LoadOp(T.f32, p, alignment=4).result)

        def gload_bf16_as_f32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            bits = i32(fx.Int16(llvm.LoadOp(T.i16, p, alignment=2).result).to(i32))
            return (bits << i32(16)).bitcast(f32)

        def gload_v2f(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return llvm.LoadOp(vec2_f32, p, alignment=8).result

        def gstore_i32(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(i32(val)), p, alignment=4)

        def exp2_f32(x):
            return f32(fx.rocdl.exp2(T.f32, fx.as_ir_value(f32(x))))

        def max_f32(a, b):
            return f32(f.call(T.f32, "llvm.maxnum.f32", a, b))

        ninf = f32(float("-inf"))
        log2e = f32(_LOG2E)
        ml_base = (i64(row) * i64(h_total) + i64(q_head)) * i64(ml_split_stride)
        p_m = p_m_part + ml_base * i64(4)
        p_l = p_l_part + ml_base * i64(4)

        if const_expr(has_sinks):
            if const_expr(sinks_bf16):
                sink_val = gload_bf16_as_f32(p_sinks + i64(q_head) * i64(2))
            else:
                sink_val = gload_f32(p_sinks + i64(q_head) * i64(4))
            init_m = sink_val
        else:
            sink_val = ninf
            init_m = ninf

        idx_ty = f.IndexType.get()
        c0 = arith.ConstantOp(idx_ty, 0).result
        c1 = arith.ConstantOp(idx_ty, 1).result
        s_upper = arith.IndexCastOp(idx_ty, fx.as_ir_value(num_splits)).result

        m_loop = scf.ForOp(c0, s_upper, c1, [fx.as_ir_value(init_m)])
        with f.InsertionPoint(m_loop.body):
            si = i32(arith.IndexCastOp(T.i32, m_loop.induction_variable).result)
            cur_m = f32(m_loop.inner_iter_args[0])
            ls = gload_f32(p_l + i64(si) * i64(4))
            ms = gload_f32(p_m + i64(si) * i64(4))
            nm = (ls > f32(0.0)).select(max_f32(cur_m, ms), cur_m)
            scf.YieldOp([fx.as_ir_value(nm)])
        m_all = f32(m_loop.results[0])
        safe_m = (m_all == ninf).select(f32(0.0), m_all)

        o_row_base = p_o_part + (
            (i64(row) * i64(o_split_stride) * i64(h_total) + i64(q_head)) * i64(_HD)
            + i64(lane * i32(2))
        ) * i64(4)
        o_step_bytes = i64(h_total) * i64(_HD * 4)

        init_den = (
            exp2_f32((sink_val - safe_m) * log2e) if const_expr(has_sinks) else f32(0.0)
        )
        zero_v2 = llvm.mlir_zero(vec2_f32)

        acc_loop = scf.ForOp(
            c0,
            s_upper,
            c1,
            [fx.as_ir_value(init_den), zero_v2],
        )
        with f.InsertionPoint(acc_loop.body):
            si = i32(arith.IndexCastOp(T.i32, acc_loop.induction_variable).result)
            cur_den = f32(acc_loop.inner_iter_args[0])
            cur_o = acc_loop.inner_iter_args[1]
            ls = gload_f32(p_l + i64(si) * i64(4))
            act = ls > f32(0.0)
            if_op = scf.IfOp(fx.as_ir_value(act), [T.f32, vec2_f32], has_else=True)
            with f.InsertionPoint(if_op.then_block):
                ms = gload_f32(p_m + i64(si) * i64(4))
                w = exp2_f32((ms - safe_m) * log2e)
                os_v = Vec(gload_v2f(o_row_base + i64(si) * o_step_bytes))
                co_v = Vec(cur_o)
                new_o = fx.as_ir_value(co_v + os_v * Vec.filled(2, w, f32))
                scf.YieldOp([fx.as_ir_value(cur_den + w * ls), new_o])
            with f.InsertionPoint(if_op.else_block):
                scf.YieldOp([fx.as_ir_value(cur_den), cur_o])
            scf.YieldOp(list(if_op.results))

        den_tot = f32(acc_loop.results[0])
        o_tot = Vec(acc_loop.results[1])

        has_mass = den_tot > f32(0.0)
        safe_den = has_mass.select(den_tot, f32(1.0))
        y0 = has_mass.select(f32(o_tot[0]) / safe_den, f32(0.0))
        y1 = has_mass.select(f32(o_tot[1]) / safe_den, f32(0.0))
        out_w = f.bf16_word(y0, y1)
        out_addr = p_out + (
            i64(row) * os0 + i64(q_head) * os1 + i64(lane * i32(2))
        ) * i64(2)
        gstore_i32(out_w, out_addr)

    @f.flyc.jit
    def launch(
        p_m_part: fx.Int64,
        p_l_part: fx.Int64,
        p_o_part: fx.Int64,
        p_out: fx.Int64,
        p_sinks: fx.Int64,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        h_total: fx.Int32,
        os0: fx.Int64,
        os1: fx.Int64,
        grid_rows: fx.Int32,
        grid_heads: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_m_part,
            p_l_part,
            p_o_part,
            p_out,
            p_sinks,
            num_splits,
            o_split_stride,
            ml_split_stride,
            h_total,
            os0,
            os1,
        ).launch(grid=(grid_rows, grid_heads, 1), block=(64, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def _run(launcher, *args) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    _run_compiled(launcher, *args, torch.cuda.current_stream())


def supports_gfx950_shared_kv_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    *,
    max_query_len: int | None = None,
) -> bool:
    """Return True if shapes/dtypes/strides qualify for gfx950 FlyDSL shared-KV."""
    if (
        query.dtype != torch.bfloat16
        or key_cache.dtype != torch.bfloat16
        or value_cache.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
    ):
        return False
    if (
        query.ndim != 3
        or key_cache.ndim != 4
        or value_cache.ndim != 4
        or output.ndim != 3
    ):
        return False
    rows, heads, dim = query.shape
    page_size = key_cache.shape[1]
    kv_heads = key_cache.shape[2]
    if max_query_len is not None and not (1 <= max_query_len <= 16):
        return False
    return (
        rows > 0
        and dim == _HD
        and kv_heads > 0
        and heads == kv_heads * _GQA
        and page_size in (16, 32, 64)
        and key_cache.shape[3] == _HD
        and value_cache.shape == key_cache.shape
        and output.shape == query.shape
        and query.stride(-1) == 1
        and key_cache.stride(-1) == 1
        and value_cache.stride(-1) == 1
        and output.stride(-1) == 1
        and query.data_ptr() % 4 == 0
        and key_cache.data_ptr() % 4 == 0
        and value_cache.data_ptr() % 4 == 0
        and output.data_ptr() % 4 == 0
        and max(
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            output.stride(0),
            output.stride(1),
        )
        < (1 << 30)
    )


def gfx950_shared_kv_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    seq_lengths: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    scale: float,
    window: int = -1,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    paths: torch.Tensor | None = None,
    *,
    tree_rows: torch.Tensor | None = None,
    query_starts: torch.Tensor | None = None,
    max_query_len: int | None = None,
    num_splits: int | None = None,
    inject_race: int = 0,
) -> None:
    """Run native CDNA4 Wave64 FlyDSL shared-KV attention on MI355X (`gfx950`)."""
    rows, heads, dim = query.shape
    page_size = key_cache.shape[1]
    kv_heads = key_cache.shape[2]
    num_reqs = seq_lengths.numel()
    if dim != _HD or heads != kv_heads * _GQA or page_size not in (16, 32, 64):
        raise ValueError(
            f"Unsupported gfx950 shared-KV shape: q={tuple(query.shape)}, "
            f"k={tuple(key_cache.shape)}"
        )

    if query_starts is None:
        rows_per_req = rows // num_reqs
        req_max_m = rows_per_req
    else:
        rows_per_req = 0
        req_max_m = max_query_len if max_query_len is not None else min(16, rows)
    if not (1 <= req_max_m <= 16):
        raise ValueError(f"Expected 1 <= max_query_len <= 16, got {req_max_m}")

    if paths is not None:
        tree_mode = 1
        tree_tensor = paths
    elif tree_rows is not None:
        tree_mode = 2
        tree_tensor = tree_rows
    else:
        tree_mode = 0
        tree_tensor = seq_lengths

    has_window = window >= 0
    has_softcap = softcap > 0.0
    has_sinks = sinks is not None
    sinks_bf16 = has_sinks and sinks.dtype == torch.bfloat16
    waves = _waves_for_rows(req_max_m)
    splits = (
        int(num_splits)
        if num_splits is not None
        else default_num_splits(num_reqs, kv_heads, has_window)
    )
    direct_out = splits == 1
    preload = karg_preload_enabled()

    if direct_out:
        o_ptr = output.data_ptr()
        m_ptr = query.data_ptr()
        l_ptr = query.data_ptr()
        o_split_stride = 1
        ml_split_stride = 1
    else:
        o_part, m_part, l_part = _get_scratch(query.device, rows, heads, splits)
        o_ptr = o_part.data_ptr()
        m_ptr = m_part.data_ptr()
        l_ptr = l_part.data_ptr()
        o_split_stride = o_part.shape[1]
        ml_split_stride = m_part.shape[2]

    s1 = build_gfx950_shared_kv_stage1(
        waves=waves,
        page_size=page_size,
        has_window=has_window,
        has_softcap=has_softcap,
        tree_mode=tree_mode,
        direct_out=direct_out,
        has_sinks=has_sinks if direct_out else False,
        sinks_bf16=sinks_bf16 if direct_out else False,
        preload=preload,
        inject_race=inject_race,
    )
    _run(
        s1,
        seq_lengths.data_ptr(),
        query_starts.data_ptr() if query_starts is not None else seq_lengths.data_ptr(),
        block_table.data_ptr(),
        query.data_ptr(),
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        rows_per_req,
        splits,
        tree_tensor.data_ptr(),
        o_ptr,
        m_ptr,
        l_ptr,
        sinks.data_ptr() if sinks is not None else query.data_ptr(),
        output.data_ptr(),
        o_split_stride,
        ml_split_stride,
        block_table.stride(0),
        heads,
        query.stride(0),
        query.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        output.stride(0),
        output.stride(1),
        int(window),
        float(scale),
        float(softcap),
        splits,
        kv_heads,
        num_reqs,
    )

    if not direct_out:
        comb = build_gfx950_shared_kv_combine(
            has_sinks=has_sinks,
            sinks_bf16=sinks_bf16,
            preload=preload,
        )
        _run(
            comb,
            m_ptr,
            l_ptr,
            o_ptr,
            output.data_ptr(),
            sinks.data_ptr() if sinks is not None else query.data_ptr(),
            splits,
            o_split_stride,
            ml_split_stride,
            heads,
            output.stride(0),
            output.stride(1),
            rows,
            heads,
        )


def warm_up_gfx950_shared_kv_attention(
    device: torch.device,
    *,
    num_q_heads: int = 32,
    num_kv_heads: int = 2,
    page_sizes: tuple[int, ...] = (16,),
    windows: tuple[int, ...] = (-1, 2047),
    softcaps: tuple[float, ...] = (0.0,),
    sinks_dtypes: tuple[torch.dtype | None, ...] = (None,),
    m_list: tuple[int, ...] = (1, 4, 8, 16),
    tree_modes: tuple[int, ...] = (0, 1, 2),
    include_direct: bool = True,
    all_m_tree_mode1: bool = False,
) -> None:
    """Pre-compile Stage 1 (split + direct) & Stage 2 FlyDSL kernels (0 late JIT)."""
    max_page = max(page_sizes)
    kv_buf = torch.zeros(
        (2, num_kv_heads, max_page, 2 * _HD), dtype=torch.bfloat16, device="cpu"
    ).to(device)
    bt = torch.zeros((1, 2), dtype=torch.int32, device="cpu").to(device)
    seq_lens = torch.tensor([16], dtype=torch.int32, device="cpu").to(device)
    rows_cpu = torch.arange(16, dtype=torch.int32)
    chain_paths = torch.cat((rows_cpu[:, None], rows_cpu.expand(16, 16)), dim=1).to(
        device
    )
    chain_tree = torch.stack(((1 << (rows_cpu + 1)) - 1, rows_cpu), dim=1).to(device)

    split_modes = (2, 1) if include_direct else (2,)
    for page_size in page_sizes:
        kv_view = kv_buf[:, :, :page_size, :].transpose(1, 2)
        k_view, v_view = kv_view.split(_HD, dim=-1)
        for win in windows:
            for sc in softcaps:
                for sk_dt in sinks_dtypes:
                    sinks = (
                        torch.zeros((num_q_heads,), dtype=sk_dt, device="cpu").to(
                            device
                        )
                        if sk_dt is not None
                        else None
                    )
                    for m in m_list:
                        q = torch.zeros(
                            (m, num_q_heads, _HD), dtype=torch.bfloat16, device="cpu"
                        ).to(device)
                        out = torch.empty_like(q)
                        for tm in tree_modes:
                            if (
                                tm != 0
                                and m != 16
                                and not (all_m_tree_mode1 and tm == 1)
                            ):
                                continue
                            for ns in split_modes:
                                if tm != 0 and ns == 1:
                                    continue
                                gfx950_shared_kv_attention(
                                    q,
                                    k_view,
                                    v_view,
                                    seq_lens,
                                    bt,
                                    out,
                                    scale=_HD**-0.5,
                                    window=win,
                                    softcap=sc,
                                    sinks=sinks,
                                    paths=chain_paths if tm == 1 else None,
                                    tree_rows=chain_tree if tm == 2 else None,
                                    num_splits=ns,
                                )
