# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL 0.5.5 3-Arch (`gfx1201`/`gfx1100`/`gfx1151`) & TP1+TP2
16-Row Shared-KV Tree/Chain Verify & Split-K Paged Full-Attention v2.

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2=1` (default OFF) and
`VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ=4096`.

Key architectural upgrades over v1 (`glimmer_rdna_shared_kv_attn_flydsl.py`):
  1. **Eliminates v1's 26%-BW serialization bottleneck:**
     - v1 loaded Q from global memory inside the inner KV loop (`load_q_op`),
       which shared the in-order VMEM `loadcnt`/`vmcnt` FIFO with prefetched
       K/V tiles and forced `s_wait_loadcnt 0x0` / `vmcnt(0)` on EVERY 16-key
       tile (draining the HBM pipeline 4,096-8,192 times per call!).
     - v2 pins Q in 32 VGPRs per wave across ALL 3 archs (direct `v8i16` on
       `gfx1201`; half-wave `v4i32` + zero-LDS `ds_bpermute_b32` on `gfx1100`/
       `gfx1151`) -> ZERO global Q loads inside the KV loop!
  2. **True flat 2-deep K/V global prefetch + 0-conflict LDS ping-pong:**
     - Flattens all fast prefix tiles across fixed-modulo chunks (`CHUNK_KEYS
       = 128`, divisible by `page_size in {16, 32, 64}`) into ONE continuous
       2-deep pipelined loop (never drains across chunk boundaries!).
     - Compact zero-bank-conflict `VT_lds` (`4,352 B` vs `6,400 B` in v1;
       total LDS `17,408 B` <= `17 KiB`), `0` K-loop `s_wait_loadcnt 0x0` /
       `vmcnt(0)` (`klc0 == 0`), `0` `v_permlanex16` (`plx == 0`), `0` `b256`
       (`b256 == 0`), `0` `llvm.inline_asm`, `0` register spills (`priv == 0`).
  3. **Full TP1 (`32Q/2KV`) & TP2 (`16Q/1KV`) 3-arch CU saturation:**
     - `gfx1201` (64 CUs): TP1 `32` splits (64 WGs), TP2 `64` splits (64 WGs).
     - `gfx1100` (96 CUs): TP1 `48` splits (96 WGs), TP2 `96` splits (96 WGs —
       fixes v1's 64-split cap that left 33% of 7900 XTX CUs idle on TP2!).
     - `gfx1151` (40 CUs): TP1 `20` splits (40 WGs), TP2 `40` splits (40 WGs).
  4. **Ultra-lean Wave32 Stage 2 Combine (`<= 32` VGPRs, `16 w/SIMD`):**
     - Scalar `addrspace(4)` loads for wave-uniform `(m_part, l_part)` +
       branchless NaN-safe 2-deep prefetched `O_part` merge (`klc0 == 0`) +
       all-masked row guard -> exact `0.0` (never NaN).
  5. **100% FULL-HIP-graph safe & bit-exact `AR == Chain == Tree`:**
     - Pre-allocated static zero-initialized scratch (`max_splits >= 96`),
       padded graph-capture dummy guard (`seq_len >= req_m`), zero host sync,
       cached `_run_compiled` dispatch (`retraces == 0`).
"""

import functools
import os
from types import SimpleNamespace

import torch

_GQA = 16
_HD = 128
_KV_TILE = 16
_CHUNK_TILES = 8
_CHUNK_KEYS = _KV_TILE * _CHUNK_TILES  # 128 (divisible by page_size 16/32/64)
_LOG2E = 1.4426950408889634

# Double-buffered LDS layout (2 slots x 8,448 B = 16,896 B):
#   K_lds  : 4,096 B (16 keys x 128 bf16, XOR-swizzled 16B chunks, 0 conflicts)
#   VT_lds : 4,352 B (16 blocks of 8 dims x 272 B, half-XOR swizzled, 0 conflicts)
# Reused in Tree suffix path as Slot 0 (8,192 B) + Slot 1 (8,192 B) + wave map
# (16 waves x 64 B = 1,024 B) = 17,408 B total, and in Stage 1 epilogue as
# W x 1,024 B wave-private O_part staging (<= 16,384 B <= 17,408 B).
_K_SLOT_BYTES = 4096
_VT_SLOT_BYTES = 4352
_SLOT_BYTES = _K_SLOT_BYTES + _VT_SLOT_BYTES  # 8,448 B
_TOTAL_LDS_BYTES = 17408  # max(2 * 8448 = 16896, 16384 + 1024 = 17408)
_MIN_SCRATCH_SPLITS = 96

# Per-(device, cap_rows, num_q_heads, cap_splits) reusable static scratch.
_SCRATCH_CACHE: dict[
    tuple[torch.device, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def detect_rdna_arch(device: torch.device | None = None) -> str:
    """Return canonical RDNA target arch (`gfx1201`, `gfx1100`, `gfx1151`)."""
    env_arch = os.environ.get("FLYDSL_GPU_ARCH")
    if env_arch:
        return env_arch.split(":")[0]
    if torch.cuda.is_available():
        idx = device.index if (device is not None and device.index is not None) else 0
        gcn = getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "")
        if gcn:
            return gcn.split(":")[0]
    return "gfx1201"


def default_num_splits_v2(arch: str, kv_heads: int, has_window: bool) -> int:
    """CU-saturating static split count per (arch, kv_heads, has_window).

    Independent of `seq_len` and `M` so FULL HIP graphs use static scratch and
    `AR (M=1) == Chain (M=4/8/16) == Tree (M=16)` is strictly bit-exact.
    """
    if has_window:
        return 16 if kv_heads == 1 else 8
    if arch.startswith("gfx1151"):
        cus = 40
    elif arch.startswith("gfx1100"):
        cus = 96
    else:
        cus = 64  # gfx1201
    # 1 WG/CU across all KV heads (e.g. TP1 2 KV -> cus//2, TP2 1 KV -> cus).
    target = max(1, cus // max(1, kv_heads))
    return min(96, target)


def _waves_for_rows(max_rows: int) -> int:
    if max_rows <= 1:
        return 1
    if max_rows <= 4:
        return 4
    if max_rows <= 8:
        return 8
    return 16


def _get_scratch_v2(
    device: torch.device, total_rows: int, num_q_heads: int, num_splits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static zero-initialized split-K scratch (zero alloc during graph replay)."""
    cap_rows = max(16, total_rows)
    cap_splits = max(_MIN_SCRATCH_SPLITS, num_splits)
    key = (device, cap_rows, num_q_heads, cap_splits)
    bufs = _SCRATCH_CACHE.get(key)
    if bufs is None:
        # Zero-init uses hipMemsetAsync (0 ATen kernels) and guarantees NaN-free
        # reads on branchless Stage 2 prefetch; Stage 1 writes m_part/l_part for
        # every split before Stage 2 reads them.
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


def mask_u16_to_tree_rows(mask_u16: torch.Tensor) -> torch.Tensor:
    """Convert raw 16-bit ancestor bitmask `[M]` to `tree_rows [M, 2]` int32."""
    m = mask_u16.to(torch.int32).reshape(-1)
    # depth = popcount(mask) - 1 (clamped >= 0)
    bits = ((m[:, None] >> torch.arange(16, device=m.device, dtype=torch.int32)) & 1)
    depth = (bits.sum(dim=1) - 1).clamp_min(0).to(torch.int32)
    return torch.stack((m, depth), dim=1).contiguous()


@functools.cache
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

    def wave_lds_wait(is_gfx12: bool):
        fx.rocdl.sched_barrier(0)
        if is_gfx12:
            rocdl.s_wait_dscnt(0)
        else:
            fx.rocdl.s_waitcnt(lgkmcnt=0)

    def xhalf_i32(x, peer_byte_addr):
        """Swap i32 between lane `l` and `l ^ 16` via `ds_bpermute_b32`."""
        return fx.Int32(
            call(T.i32, "llvm.amdgcn.ds.bpermute", peer_byte_addr, fx.Int32(x))
        )

    def xhalf_f32(x, peer_byte_addr):
        bits = arith.bitcast(T.i32, fx.as_ir_value(fx.Float32(x)))
        sw = xhalf_i32(fx.Int32(bits), peer_byte_addr)
        return fx.Float32(arith.bitcast(T.f32, fx.as_ir_value(sw)))

    def bf16_word(v0, v1):
        b0 = llvm.fptrunc(T.bf16, fx.as_ir_value(fx.Float32(v0)))
        b1 = llvm.fptrunc(T.bf16, fx.as_ir_value(fx.Float32(v1)))
        i16_ty = ir.IntegerType.get_signless(16)
        lo = fx.Int32(llvm.zext(T.i32, llvm.bitcast(i16_ty, b0)))
        hi = fx.Int32(llvm.zext(T.i32, llvm.bitcast(i16_ty, b1)))
        return lo | (hi << fx.Int32(16))

    def cttz_i32(v):
        return fx.Int32(llvm.intr_cttz(fx.as_ir_value(fx.Int32(v)), False))

    def ctpop_i32(v):
        return fx.Int32(call(T.i32, "llvm.ctpop.i32", fx.Int32(v)))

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
        xhalf_i32=xhalf_i32,
        xhalf_f32=xhalf_f32,
        bf16_word=bf16_word,
        cttz_i32=cttz_i32,
        ctpop_i32=ctpop_i32,
    )


@functools.cache
def build_shared_kv_v2_stage1(
    arch: str,
    waves: int,
    page_size: int,
    has_window: bool,
    has_softcap: bool,
    tree_mode: int,
    *,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Build Stage 1 Wave32 Shared-KV v2 FlyDSL kernel (0 inline_asm, 0 plx, 0 klc0)."""
    f = _fly()
    fx, llvm, scf, arith = f.fx, f.llvm, f.scf, f.arith
    T, Vec = f.T, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    is_gfx12 = arch.startswith("gfx12")
    threads = waves * 32
    pipeline_prefetch = waves >= 8

    mut_tag = ""
    if _strip_barrier:
        mut_tag += "_noracebar"
    if _mutant:
        mut_tag += f"_mut_{_mutant}"
    name = (
        f"glimmer_shared_kv_v2_s1_{arch}_w{waves}_p{page_size}"
        f"_win{int(has_window)}_sc{int(has_softcap)}_tm{tree_mode}{mut_tag}"
    )

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        p_q: fx.Int64,
        p_k: fx.Int64,
        rows_per_req: fx.Int32,
        p_v: fx.Int64,
        p_len: fx.Int64,
        num_splits: fx.Int32,
        p_qstarts: fx.Int64,
        p_pages: fx.Int64,
        o_split_stride: fx.Int32,
        p_tree: fx.Int64,
        p_o_part: fx.Int64,
        ml_split_stride: fx.Int32,
        p_m_part: fx.Int64,
        p_l_part: fx.Int64,
        page_table_stride: fx.Int32,
        qs0: fx.Int64,
        qs1: fx.Int64,
        h_total: fx.Int32,
        ks0: fx.Int64,
        ks1: fx.Int64,
        window_left: fx.Int32,
        ks2: fx.Int64,
        vs0: fx.Int64,
        scale: fx.Float32,
        vs1: fx.Int64,
        vs2: fx.Int64,
        softcap: fx.Float32,
    ):
        ptr_g = f.Type.parse("!llvm.ptr<1>")
        ptr_c = f.Type.parse("!llvm.ptr<4>")
        i16_ty = f.ir.IntegerType.get_signless(16)
        vec4_i32 = T.vec(4, T.i32)
        vec4_f32 = T.vec(4, T.f32)
        vec8_i32 = T.vec(8, T.i32)
        vec8_f32 = T.vec(8, T.f32)
        vec8_i16 = f.ir.VectorType.get([8], i16_ty)
        vec16_i16 = f.ir.VectorType.get([16], i16_ty)
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32

        tid = fx.thread_idx.x
        lane = tid % i32(32)
        wave = f.uniform(tid // i32(32))
        col = lane % i32(16)
        half = lane // i32(16)
        peer_byte_addr = (lane ^ i32(16)) * i32(4)

        split_id = f.uniform(fx.block_idx.x)
        kv_head = f.uniform(fx.block_idx.y)
        req = f.uniform(fx.block_idx.z)

        def sload_i32(addr):
            p = llvm.IntToPtrOp(ptr_c, fx.as_ir_value(addr)).result
            return f.uniform(i32(llvm.LoadOp(T.i32, p, alignment=4).result))

        def gload_i32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return i32(llvm.LoadOp(T.i32, p, alignment=4).result)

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

        def lds_store_v4(val, base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 16))
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=16)

        def lds_load_v4(base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 16))
            return llvm.LoadOp(vec4_i32, p, alignment=16).result

        def lds_load_v4f(base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.f32, 16))
            return llvm.LoadOp(vec4_f32, p, alignment=16).result

        def lds_store_i16(val_i16, base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, i16_ty, 2))
            llvm.StoreOp(val_i16, p, alignment=2)

        def lds_load_i16(base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, i16_ty, 2))
            return llvm.LoadOp(i16_ty, p, alignment=2).result

        def lds_store_f32(val, base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.f32, 4))
            llvm.StoreOp(fx.as_ir_value(f32(val)), p, alignment=4)

        def lds_store_i32(val, base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 4))
            llvm.StoreOp(fx.as_ir_value(i32(val)), p, alignment=4)

        def lds_load_i32(base, byte_off):
            p = fx.to_llvm_ptr(f.lds_ptr(base, byte_off, T.i32, 4))
            return i32(llvm.LoadOp(T.i32, p, alignment=4).result)

        def maybe_barrier():
            if const_expr(not _strip_barrier):
                f.lds_barrier()

        def exp2_f32(x):
            return f32(fx.rocdl.exp2(T.f32, fx.as_ir_value(f32(x))))

        def max_f32(a, b):
            return f32(f.call(T.f32, "llvm.maxnum.f32", a, b))

        def min_f32(a, b):
            return f32(f.call(T.f32, "llvm.minnum.f32", a, b))

        def wmma_bf16(a_op, b_op, c_acc):
            if const_expr(is_gfx12):
                return llvm.call_intrinsic(
                    vec8_f32,
                    "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16",
                    [a_op, b_op, c_acc],
                    [],
                    [],
                )
            return llvm.call_intrinsic(
                vec8_f32,
                "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16",
                [a_op, b_op, c_acc],
                [],
                [],
            )

        def scale_v8f(vec8, s_f32):
            v = Vec(vec8)
            out = llvm.mlir_undef(vec8_f32)
            for e in range_constexpr(8):
                out = llvm.insertelement(
                    out, fx.as_ir_value(f32(v[e]) * s_f32), fx.as_ir_value(i32(e))
                )
            return out

        def pack_v4_to_v8i16(v4):
            return llvm.bitcast(vec8_i16, v4)

        def pack_two_v4_to_v16i16(v4_lo, v4_hi):
            v8 = llvm.mlir_undef(vec8_i32)
            for j in range_constexpr(4):
                el_lo = llvm.extractelement(v4_lo, fx.as_ir_value(i32(j)))
                el_hi = llvm.extractelement(v4_hi, fx.as_ir_value(i32(j)))
                v8 = llvm.insertelement(v8, el_lo, fx.as_ir_value(i32(j)))
                v8 = llvm.insertelement(v8, el_hi, fx.as_ir_value(i32(4 + j)))
            return llvm.bitcast(vec16_i16, v8)

        def build_gfx11_op_from_half(own_v4):
            """Reconstruct full 16-elem gfx11 WMMA operand via ds_bpermute (0 plx!)."""
            is_h0 = half == i32(0)
            v8 = llvm.mlir_undef(vec8_i32)
            for j in range_constexpr(4):
                own_w = i32(llvm.extractelement(own_v4, fx.as_ir_value(i32(j))))
                oth_w = f.xhalf_i32(own_w, peer_byte_addr)
                lo_w = is_h0.select(own_w, oth_w)
                hi_w = is_h0.select(oth_w, own_w)
                v8 = llvm.insertelement(
                    v8, fx.as_ir_value(lo_w), fx.as_ir_value(i32(j))
                )
                v8 = llvm.insertelement(
                    v8, fx.as_ir_value(hi_w), fx.as_ir_value(i32(4 + j))
                )
            return llvm.bitcast(vec16_i16, v8)

        def pack_probs_own_v4(probs):
            """Pack 8 FP32 probabilities into half-wave `(v4_hi, v4_lo)` dwords."""
            v4_hi = llvm.mlir_undef(vec4_i32)
            v4_lo = llvm.mlir_undef(vec4_i32)
            for j in range_constexpr(4):
                p0 = probs[2 * j]
                p1 = probs[2 * j + 1]
                h0_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p0))
                h1_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p1))
                h0_f32 = f32(llvm.fpext(T.f32, h0_bf))
                h1_f32 = f32(llvm.fpext(T.f32, h1_bf))
                l0_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p0 - h0_f32))
                l1_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p1 - h1_f32))
                hi_w = i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, h0_bf))) | (
                    i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, h1_bf))) << i32(16)
                )
                lo_w = i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, l0_bf))) | (
                    i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, l1_bf))) << i32(16)
                )
                v4_hi = llvm.insertelement(
                    v4_hi, fx.as_ir_value(hi_w), fx.as_ir_value(i32(j))
                )
                v4_lo = llvm.insertelement(
                    v4_lo, fx.as_ir_value(lo_w), fx.as_ir_value(i32(j))
                )
            return v4_hi, v4_lo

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
            r0 = sload_i32(p_qstarts + i64(req) * i64(4))
            r1 = sload_i32(p_qstarts + i64(req + i32(1)) * i64(4))
            scf.YieldOp([fx.as_ir_value(r0), fx.as_ir_value(r1 - r0)])
        req_row0 = f.uniform(i32(req_op.results[0]))
        req_m = f.uniform(i32(req_op.results[1]))

        seq_len = sload_i32(p_len + i64(req) * i64(4))
        prefix = seq_len - req_m
        pages_req = p_pages + i64(req) * i64(page_table_stride) * i64(4)

        row_active = wave < req_m
        row_idx = req_row0 + row_active.select(wave, i32(0))
        q_head = kv_head * i32(_GQA) + col

        if const_expr(tree_mode == 1):
            depth_raw = sload_i32(p_tree + i64(row_idx * i32(17)) * i64(4))
            depth = f.uniform(row_active.select(depth_raw, i32(0)))
            anc_mask = i32(0)
        elif const_expr(tree_mode == 2):
            anc_raw = sload_i32(p_tree + i64(row_idx * i32(2)) * i64(4))
            depth_raw = sload_i32(
                p_tree + i64(row_idx * i32(2) + i32(1)) * i64(4)
            )
            if const_expr(_mutant == "drop_tree_bit"):
                anc_mask = f.uniform(row_active.select(anc_raw & i32(1), i32(1)))
            else:
                anc_mask = f.uniform(row_active.select(anc_raw, i32(1)))
            depth = f.uniform(row_active.select(depth_raw, i32(0)))
        elif const_expr(tree_mode == 3):
            anc_raw = sload_i32(p_tree + i64(row_idx) * i64(4))
            if const_expr(_mutant == "drop_tree_bit"):
                anc_mask = f.uniform(row_active.select(anc_raw & i32(1), i32(1)))
            else:
                anc_mask = f.uniform(row_active.select(anc_raw, i32(1)))
            pop_raw = f.ctpop_i32(anc_mask) - i32(1)
            depth_clamped = (pop_raw > i32(0)).select(pop_raw, i32(0))
            depth = f.uniform(row_active.select(depth_clamped, i32(0)))
        else:
            depth = f.uniform(row_active.select(wave, i32(0)))
            anc_mask = i32(0)

        own_stop = prefix + depth + i32(1)
        if const_expr(has_window):
            w_eff = (
                window_left // i32(2)
                if const_expr(_mutant == "bad_window")
                else window_left
            )
            cand_own = own_stop - w_eff - i32(1)
            own_start = (cand_own > i32(0)).select(cand_own, i32(0))
            cand_wg = prefix + i32(1) - w_eff - i32(1)
            wg_start = (cand_wg > i32(0)).select(cand_wg, i32(0))
        else:
            own_start = i32(0)
            wg_start = i32(0)
        wg_stop = seq_len

        c_begin = wg_start // i32(_CHUNK_KEYS)
        c_end = (wg_stop > i32(0)).select(
            (wg_stop + i32(_CHUNK_KEYS - 1)) // i32(_CHUNK_KEYS), i32(0)
        )
        rem = c_begin % num_splits
        delta = (split_id >= rem).select(split_id - rem, split_id + num_splits - rem)
        first_chunk = c_begin + delta

        ninf = f32(float("-inf"))
        # 0002 FULL-HIP-graph dummy-capture guard: skip padded requests where
        # seq_len < req_m (no valid KV suffix exists).
        has_work = (first_chunk < c_end) & (req_m > i32(0)) & (seq_len >= req_m)

        # ------------------------------------------------------------------
        # 2. Fast exit for empty splits (write M=-inf, L=0; zero O_part writes).
        # ------------------------------------------------------------------
        work_op = scf.IfOp(fx.as_ir_value(has_work), [], has_else=True)
        with f.InsertionPoint(work_op.else_block):
            if row_active & (half == i32(0)):
                ml_idx = (i64(row_idx) * i64(h_total) + i64(q_head)) * i64(
                    ml_split_stride
                ) + i64(split_id)
                gstore_f32(ninf, p_m_part + ml_idx * i64(4))
                gstore_f32(f32(0.0), p_l_part + ml_idx * i64(4))
            scf.YieldOp([])

        with f.InsertionPoint(work_op.then_block):
            # Pin Q[row_idx, q_head, 0..127] ONCE into 32 VGPRs (8 x v4i32)
            # before entering the KV loop -> ZERO global Q loads in KV loop!
            q_base = p_q + (
                i64(row_idx) * qs0 + i64(q_head) * qs1 + i64(half * i32(8))
            ) * i64(2)
            q_regs = [
                gload_v4(q_base + i64(d16 * 32)) for d16 in range_constexpr(8)
            ]

            raw_lds = (
                fx.SharedAllocator()
                .allocate(fx.Array[fx.Uint8, _TOTAL_LDS_BYTES, 16])
                .peek()
                .ptr
            )
            lds_base = i32(fx.ptrtoint(raw_lds))

            k_head_off = i64(kv_head) * ks2
            v_head_off = i64(kv_head) * vs2
            eff_scale = (
                scale * f32(0.5) if const_expr(_mutant == "bad_scale") else scale
            )
            inv_softcap = f32(2.0) / softcap if const_expr(has_softcap) else f32(0.0)
            log2e = f32(_LOG2E)

            col_lo = col & i32(7)
            k_row_off = col * i32(256)
            vt_swiz = (col >> i32(2)) & i32(1)
            vt_col_base = (
                i32(_K_SLOT_BYTES)
                + (col >> i32(3)) * i32(272)
                + (col & i32(7)) * i32(32)
            )
            if const_expr(is_gfx12):
                vt_read_base = vt_col_base + (half ^ vt_swiz) * i32(16)
            else:
                vt_read_even = vt_col_base + vt_swiz * i32(16)
                vt_read_odd = vt_col_base + (i32(1) ^ vt_swiz) * i32(16)

            def k_read_off(b_idx):
                return k_row_off + ((b_idx ^ col_lo) * i32(16))

            def store_v_chunk_to_vt(v_vec4, slot_base, t_key, b_chunk):
                """Scatter 8 BF16 dims of (t_key, b_chunk) into 0-conflict VT_lds."""
                v_i16 = llvm.bitcast(vec8_i16, v_vec4)
                if const_expr(is_gfx12):
                    t_half = t_key >> i32(3)
                    t_in = t_key & i32(7)
                else:
                    t_half = t_key & i32(1)
                    t_in = t_key >> i32(1)
                blk_base = (
                    slot_base
                    + i32(_K_SLOT_BYTES)
                    + b_chunk * i32(272)
                    + t_in * i32(2)
                )
                off_lo4 = blk_base + t_half * i32(16)
                off_hi4 = blk_base + (t_half ^ i32(1)) * i32(16)
                for j in range_constexpr(4):
                    el0 = llvm.extractelement(v_i16, fx.as_ir_value(i32(j)))
                    lds_store_i16(el0, off_lo4, i32(j * 32))
                for j in range_constexpr(4):
                    el1 = llvm.extractelement(v_i16, fx.as_ir_value(i32(4 + j)))
                    lds_store_i16(el1, off_hi4, i32((4 + j) * 32))

            def load_prefix_tile_regs(tile_base):
                """Cooperatively issue global loads for 16-key aligned prefix tile."""
                pg_idx = tile_base // i32(page_size)
                page = sload_i32(pages_req + i64(pg_idx) * i64(4))
                slot0 = tile_base % i32(page_size)
                k_pg_base = p_k + (i64(page) * ks0 + k_head_off) * i64(2)
                v_pg_base = p_v + (i64(page) * vs0 + v_head_off) * i64(2)

                if const_expr(waves == 16):
                    is_v = tid >= i32(256)
                    idx = is_v.select(tid - i32(256), tid)
                    t_k = idx // i32(16)
                    b_c = idx % i32(16)
                    ok = (tile_base + t_k) < wg_stop
                    sl = slot0 + t_k
                    ld_op = scf.IfOp(fx.as_ir_value(is_v), [vec4_i32], has_else=True)
                    with f.InsertionPoint(ld_op.then_block):
                        v_off = i64(sl) * vs1 + i64(b_c * i32(8))
                        addr_v = v_pg_base + v_off * i64(2)
                        scf.YieldOp([gload_v4_if(ok, addr_v)])
                    with f.InsertionPoint(ld_op.else_block):
                        k_off = i64(sl) * ks1 + i64(b_c * i32(8))
                        addr_k = k_pg_base + k_off * i64(2)
                        scf.YieldOp([gload_v4_if(ok, addr_k)])
                    return [ld_op.results[0]]
                else:
                    t_k = tid // i32(16)
                    b_c = tid % i32(16)
                    ok = (tile_base + t_k) < wg_stop
                    sl = slot0 + t_k
                    addr_k = k_pg_base + (i64(sl) * ks1 + i64(b_c * i32(8))) * i64(2)
                    addr_v = v_pg_base + (i64(sl) * vs1 + i64(b_c * i32(8))) * i64(2)
                    return [gload_v4_if(ok, addr_k), gload_v4_if(ok, addr_v)]

            def store_prefix_tile_lds(regs, slot_base):
                """Store loaded K/V regs into swizzled K_lds & 0-conflict VT_lds."""
                if const_expr(waves == 16):
                    is_v = tid >= i32(256)
                    idx = is_v.select(tid - i32(256), tid)
                    t_k = idx // i32(16)
                    b_c = idx % i32(16)
                    st_op = scf.IfOp(fx.as_ir_value(is_v), [], has_else=True)
                    with f.InsertionPoint(st_op.then_block):
                        store_v_chunk_to_vt(regs[0], slot_base, t_k, b_c)
                        scf.YieldOp([])
                    with f.InsertionPoint(st_op.else_block):
                        k_off = t_k * i32(256) + ((b_c ^ (t_k & i32(7))) * i32(16))
                        lds_store_v4(regs[0], slot_base, k_off)
                        scf.YieldOp([])
                else:
                    t_k = tid // i32(16)
                    b_c = tid % i32(16)
                    k_off = t_k * i32(256) + ((b_c ^ (t_k & i32(7))) * i32(16))
                    lds_store_v4(regs[0], slot_base, k_off)
                    store_v_chunk_to_vt(regs[1], slot_base, t_k, b_c)

            def stream_prefix_tile_to_lds(tile_base, slot_base):
                """Pipelined 2-deep streaming load+store for W in {1, 4}."""
                pg_idx = tile_base // i32(page_size)
                page = sload_i32(pages_req + i64(pg_idx) * i64(4))
                slot0 = tile_base % i32(page_size)
                k_pg_base = p_k + (i64(page) * ks0 + k_head_off) * i64(2)
                v_pg_base = p_v + (i64(page) * vs0 + v_head_off) * i64(2)
                iters = 256 // threads

                def load_kv_iter(it_val):
                    idx = tid + it_val * i32(threads)
                    t_k = idx // i32(16)
                    b_c = idx % i32(16)
                    ok = (tile_base + t_k) < wg_stop
                    sl = slot0 + t_k
                    ak = k_pg_base + (i64(sl) * ks1 + i64(b_c * i32(8))) * i64(2)
                    av = v_pg_base + (i64(sl) * vs1 + i64(b_c * i32(8))) * i64(2)
                    return gload_v4_if(ok, ak), gload_v4_if(ok, av)

                rk0, rv0 = load_kv_iter(i32(0))
                idx_ty_s = f.IndexType.get()
                c0_i = arith.ConstantOp(idx_ty_s, 0).result
                c1_i = arith.ConstantOp(idx_ty_s, 1).result
                cu_i = arith.ConstantOp(idx_ty_s, iters).result
                ld_lp = scf.ForOp(c0_i, cu_i, c1_i, [rk0, rv0])
                with f.InsertionPoint(ld_lp.body):
                    it_v = i32(
                        arith.IndexCastOp(T.i32, ld_lp.induction_variable).result
                    )
                    rk_cur = ld_lp.inner_iter_args[0]
                    rv_cur = ld_lp.inner_iter_args[1]
                    nxt_it = ((it_v + i32(1)) < i32(iters)).select(
                        it_v + i32(1), i32(iters - 1)
                    )
                    rk_nxt, rv_nxt = load_kv_iter(nxt_it)
                    idx = tid + it_v * i32(threads)
                    t_k = idx // i32(16)
                    b_c = idx % i32(16)
                    k_off = t_k * i32(256) + ((b_c ^ (t_k & i32(7))) * i32(16))
                    lds_store_v4(rk_cur, slot_base, k_off)
                    store_v_chunk_to_vt(rv_cur, slot_base, t_k, b_c)
                    fx.rocdl.sched_barrier(0)
                    scf.YieldOp([rk_nxt, rv_nxt])

            def apply_softmax_and_pack(s_vec8, tile_base, cur_max, cur_den):
                """Scale, softcap, mask, online softmax, and half-wave (hi, lo)."""
                s_v = Vec(s_vec8)
                scores = []
                local_max = ninf
                for e in range_constexpr(8):
                    if const_expr(is_gfx12):
                        k_pos = tile_base + half * i32(8) + i32(e)
                    else:
                        k_pos = tile_base + i32(2 * e) + half
                    sc = f32(s_v[e]) * eff_scale
                    if const_expr(has_softcap):
                        z = sc * inv_softcap
                        z = max_f32(f32(-40.0), min_f32(f32(40.0), z))
                        sc = softcap * (
                            f32(2.0) / (f32(1.0) + exp2_f32(-z * log2e)) - f32(1.0)
                        )
                    valid = (k_pos >= own_start) & (k_pos < own_stop)
                    sc_m = valid.select(sc, ninf)
                    scores.append(sc_m)
                    local_max = max_f32(local_max, sc_m)

                tile_max = max_f32(local_max, f.xhalf_f32(local_max, peer_byte_addr))
                next_max = max_f32(cur_max, tile_max)
                safe_max = (next_max == ninf).select(f32(0.0), next_max)
                decay = exp2_f32((cur_max - safe_max) * log2e)
                fx.rocdl.sched_barrier(0)

                # Pack hi/lo BF16 probabilities pair-by-pair to avoid keeping
                # all 8 FP32 probabilities live simultaneously (~8 VGPRs saved).
                local_sum = f32(0.0)
                v4_hi = llvm.mlir_undef(vec4_i32)
                v4_lo = llvm.mlir_undef(vec4_i32)
                for j in range_constexpr(4):
                    p0 = exp2_f32((scores[2 * j] - safe_max) * log2e)
                    p1 = exp2_f32((scores[2 * j + 1] - safe_max) * log2e)
                    local_sum = local_sum + p0 + p1
                    h0_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p0))
                    h1_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p1))
                    h0_f32 = f32(llvm.fpext(T.f32, h0_bf))
                    h1_f32 = f32(llvm.fpext(T.f32, h1_bf))
                    l0_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p0 - h0_f32))
                    l1_bf = llvm.fptrunc(T.bf16, fx.as_ir_value(p1 - h1_f32))
                    hi_w = i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, h0_bf))) | (
                        i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, h1_bf))) << i32(16)
                    )
                    lo_w = i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, l0_bf))) | (
                        i32(llvm.zext(T.i32, llvm.bitcast(i16_ty, l1_bf))) << i32(16)
                    )
                    v4_hi = llvm.insertelement(
                        v4_hi, fx.as_ir_value(hi_w), fx.as_ir_value(i32(j))
                    )
                    v4_lo = llvm.insertelement(
                        v4_lo, fx.as_ir_value(lo_w), fx.as_ir_value(i32(j))
                    )
                tile_den = local_sum + f.xhalf_f32(local_sum, peer_byte_addr)
                next_den = cur_den * decay + tile_den
                fx.rocdl.sched_barrier(0)
                return next_max, next_den, decay, v4_hi, v4_lo

            def compute_prefix_tile(slot_base, tile_base, cur_max, cur_den, acc_list):
                """Run QK WMMA (pinned Q regs) + softmax + hi/lo PV WMMA (0 gloads!)."""
                tile_active = (
                    row_active
                    & ((tile_base + i32(_KV_TILE)) > own_start)
                    & (tile_base < own_stop)
                )
                act_op = scf.IfOp(
                    fx.as_ir_value(tile_active),
                    [T.f32, T.f32, *[vec8_f32 for _ in range(8)]],
                    has_else=True,
                )
                with f.InsertionPoint(act_op.then_block):
                    s_acc = llvm.mlir_zero(vec8_f32)
                    for d16 in range_constexpr(8):
                        if const_expr(is_gfx12):
                            k_op = pack_v4_to_v8i16(
                                lds_load_v4(
                                    slot_base, k_read_off(i32(d16 * 2) + half)
                                )
                            )
                            q_op = pack_v4_to_v8i16(q_regs[d16])
                        else:
                            k0 = lds_load_v4(slot_base, k_read_off(i32(d16 * 2)))
                            k1 = lds_load_v4(slot_base, k_read_off(i32(d16 * 2 + 1)))
                            k_op = pack_two_v4_to_v16i16(k0, k1)
                            q_op = build_gfx11_op_from_half(q_regs[d16])
                        s_acc = wmma_bf16(k_op, q_op, s_acc)
                        fx.rocdl.sched_barrier(0)

                    next_max, next_den, decay, v4_hi, v4_lo = apply_softmax_and_pack(
                        s_acc, tile_base, cur_max, cur_den
                    )
                    if const_expr(is_gfx12):
                        p_hi = pack_v4_to_v8i16(v4_hi)
                        p_lo = pack_v4_to_v8i16(v4_lo)
                        next_acc = []
                        for d16 in range_constexpr(8):
                            v_op = pack_v4_to_v8i16(
                                lds_load_v4(slot_base, vt_read_base + i32(d16 * 544))
                            )
                            scaled = scale_v8f(acc_list[d16], decay)
                            out_a = wmma_bf16(v_op, p_hi, scaled)
                            out_a = wmma_bf16(v_op, p_lo, out_a)
                            next_acc.append(out_a)
                            fx.rocdl.sched_barrier(0)
                    else:
                        p_hi = build_gfx11_op_from_half(v4_hi)
                        p_lo = build_gfx11_op_from_half(v4_lo)
                        fx.rocdl.sched_barrier(0)
                        next_acc = []
                        for d16 in range_constexpr(8):
                            v0 = lds_load_v4(slot_base, vt_read_even + i32(d16 * 544))
                            v1 = lds_load_v4(slot_base, vt_read_odd + i32(d16 * 544))
                            v_op = pack_two_v4_to_v16i16(v0, v1)
                            scaled = scale_v8f(acc_list[d16], decay)
                            out_a = wmma_bf16(v_op, p_hi, scaled)
                            out_a = wmma_bf16(v_op, p_lo, out_a)
                            next_acc.append(out_a)
                            fx.rocdl.sched_barrier(0)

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
                """Return physical draft row (0..15) for suffix offset `suffix_pos`."""
                if const_expr(tree_mode == 1):
                    p_off = row_idx * i32(17) + i32(1) + suffix_pos
                    addr = p_tree + i64(p_off) * i64(4)
                    return gload_i32(addr)
                m_tmp = anc_mask
                for step in range_constexpr(16):
                    m_tmp = (i32(step) < suffix_pos).select(
                        m_tmp & (m_tmp - i32(1)), m_tmp
                    )
                safe_m = (m_tmp == i32(0)).select(i32(1), m_tmp)
                return f.cttz_i32(safe_m)

            def process_tree_suffix_tile(tile_base, cur_max, cur_den, acc_list):
                """Shared-KV suffix tile for Tree modes (<= 2 tiles/req), bit-exact."""
                maybe_barrier()

                pg0_ok = tile_base < prefix
                pg0_idx = pg0_ok.select(tile_base // i32(page_size), i32(0))
                page0 = sload_i32(pages_req + i64(pg0_idx) * i64(4))
                slot0 = tile_base % i32(page_size)
                k_pg0 = p_k + (i64(page0) * ks0 + k_head_off) * i64(2)
                v_pg0 = p_v + (i64(page0) * vs0 + v_head_off) * i64(2)

                iters_all = 512 // threads
                c0_i = arith.ConstantOp(f.IndexType.get(), 0).result
                c1_i = arith.ConstantOp(f.IndexType.get(), 1).result
                cu_i = arith.ConstantOp(f.IndexType.get(), iters_all).result
                suf_ld = scf.ForOp(c0_i, cu_i, c1_i, [])
                with f.InsertionPoint(suf_ld.body):
                    it_v = i32(
                        arith.IndexCastOp(T.i32, suf_ld.induction_variable).result
                    )
                    idx = tid + it_v * i32(threads)
                    is_s1 = idx >= i32(256)
                    sub = is_s1.select(idx - i32(256), idx)
                    t_k = sub // i32(16)
                    b_c = sub % i32(16)
                    lin_off = t_k * i32(256) + b_c * i32(16)

                    s1_op = scf.IfOp(fx.as_ir_value(is_s1), [], has_else=True)
                    with f.InsertionPoint(s1_op.then_block):
                        ok1 = t_k < req_m
                        phys1 = prefix + t_k
                        pg1_i = ok1.select(phys1 // i32(page_size), i32(0))
                        pg1 = gload_i32(pages_req + i64(pg1_i) * i64(4))
                        sl1 = ok1.select(phys1 % i32(page_size), i32(0))
                        ak1 = p_k + (
                            i64(pg1) * ks0
                            + i64(sl1) * ks1
                            + k_head_off
                            + i64(b_c * i32(8))
                        ) * i64(2)
                        av1 = p_v + (
                            i64(pg1) * vs0
                            + i64(sl1) * vs1
                            + v_head_off
                            + i64(b_c * i32(8))
                        ) * i64(2)
                        lds_store_v4(
                            gload_v4_if(ok1, ak1), lds_base + i32(8192), lin_off
                        )
                        lds_store_v4(
                            gload_v4_if(ok1, av1), lds_base + i32(12288), lin_off
                        )
                        scf.YieldOp([])
                    with f.InsertionPoint(s1_op.else_block):
                        tok0 = tile_base + t_k
                        ok0 = tok0 < prefix
                        sl0 = slot0 + t_k
                        ak0 = k_pg0 + (i64(sl0) * ks1 + i64(b_c * i32(8))) * i64(2)
                        av0 = v_pg0 + (i64(sl0) * vs1 + i64(b_c * i32(8))) * i64(2)
                        lds_store_v4(gload_v4_if(ok0, ak0), lds_base, lin_off)
                        lds_store_v4(
                            gload_v4_if(ok0, av0), lds_base + i32(4096), lin_off
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])

                maybe_barrier()

                tile_active = (
                    row_active
                    & ((tile_base + i32(_KV_TILE)) > own_start)
                    & (tile_base < own_stop)
                )
                act_op = scf.IfOp(
                    fx.as_ir_value(tile_active),
                    [T.f32, T.f32, *[vec8_f32 for _ in range(8)]],
                    has_else=True,
                )
                with f.InsertionPoint(act_op.then_block):
                    wave_map_lds = lds_base + i32(16384) + wave * i32(64)
                    tok_c = tile_base + col
                    in_pre_c = tok_c < prefix
                    in_suf_c = (~in_pre_c) & (tok_c < own_stop)
                    anc_c = in_suf_c.select(
                        lookup_tree_ancestor(in_suf_c.select(tok_c - prefix, i32(0))),
                        i32(0),
                    )
                    k_row_lds = in_pre_c.select(
                        lds_base + col * i32(256),
                        lds_base + i32(8192) + anc_c * i32(256),
                    )
                    k_valid_c = in_pre_c | in_suf_c
                    v_map_val = k_valid_c.select(k_row_lds + i32(4096), i32(-1))
                    if half == i32(0):
                        lds_store_i32(v_map_val, wave_map_lds, col * i32(4))
                    f.wave_lds_wait(is_gfx12)

                    s_acc = llvm.mlir_zero(vec8_f32)
                    for d16 in range_constexpr(8):
                        if const_expr(is_gfx12):
                            k_raw = lds_load_v4(
                                k_row_lds, i32(d16 * 32) + half * i32(16)
                            )
                            k_raw = k_valid_c.select(Vec(k_raw), Vec.filled(4, 0, i32))
                            k_op = pack_v4_to_v8i16(fx.as_ir_value(k_raw))
                            q_op = pack_v4_to_v8i16(q_regs[d16])
                        else:
                            k0_r = lds_load_v4(k_row_lds, i32(d16 * 32))
                            k1_r = lds_load_v4(k_row_lds, i32(d16 * 32 + 16))
                            k0_v = k_valid_c.select(Vec(k0_r), Vec.filled(4, 0, i32))
                            k1_v = k_valid_c.select(Vec(k1_r), Vec.filled(4, 0, i32))
                            k_op = pack_two_v4_to_v16i16(
                                fx.as_ir_value(k0_v), fx.as_ir_value(k1_v)
                            )
                            q_op = build_gfx11_op_from_half(q_regs[d16])
                        s_acc = wmma_bf16(k_op, q_op, s_acc)
                        fx.rocdl.sched_barrier(0)

                    next_max, next_den, decay, v4_hi, v4_lo = apply_softmax_and_pack(
                        s_acc, tile_base, cur_max, cur_den
                    )
                    zero_i16 = arith.ConstantOp(i16_ty, 0).result

                    def load_tree_v_op(d16):
                        dim_byte = (i32(d16 * 16) + col) * i32(2)
                        if const_expr(is_gfx12):
                            v_vec = llvm.mlir_undef(vec8_i16)
                            for e in range_constexpr(8):
                                jk = half * i32(8) + i32(e)
                                v_row = lds_load_i32(wave_map_lds, jk * i32(4))
                                vo = v_row >= i32(0)
                                safe_row = vo.select(v_row, lds_base)
                                el_raw = lds_load_i16(safe_row, dim_byte)
                                el = arith.SelectOp(
                                    fx.as_ir_value(vo), el_raw, zero_i16
                                ).result
                                v_vec = llvm.insertelement(
                                    v_vec, el, fx.as_ir_value(i32(e))
                                )
                                if const_expr(e == 3):
                                    fx.rocdl.sched_barrier(0)
                            return v_vec
                        v_vec = llvm.mlir_undef(vec16_i16)
                        for e in range_constexpr(16):
                            jk = 2 * e if e < 8 else 2 * (e - 8) + 1
                            v_row = f.uniform(lds_load_i32(wave_map_lds, i32(jk * 4)))
                            vo = v_row >= i32(0)
                            safe_row = vo.select(v_row, lds_base)
                            el_raw = lds_load_i16(safe_row, dim_byte)
                            el = arith.SelectOp(
                                fx.as_ir_value(vo), el_raw, zero_i16
                            ).result
                            v_vec = llvm.insertelement(
                                v_vec, el, fx.as_ir_value(i32(e))
                            )
                            if const_expr(e % 4 == 3):
                                fx.rocdl.sched_barrier(0)
                        return v_vec

                    if const_expr(is_gfx12):
                        p_hi = pack_v4_to_v8i16(v4_hi)
                        p_lo = pack_v4_to_v8i16(v4_lo)
                    else:
                        p_hi = build_gfx11_op_from_half(v4_hi)
                        p_lo = build_gfx11_op_from_half(v4_lo)
                    fx.rocdl.sched_barrier(0)
                    next_acc = []
                    for d16 in range_constexpr(8):
                        v_op = load_tree_v_op(d16)
                        scaled = scale_v8f(acc_list[d16], decay)
                        out_a = wmma_bf16(v_op, p_hi, scaled)
                        out_a = wmma_bf16(v_op, p_lo, out_a)
                        next_acc.append(out_a)
                        fx.rocdl.sched_barrier(0)

                    scf.YieldOp(
                        [fx.as_ir_value(next_max), fx.as_ir_value(next_den), *next_acc]
                    )
                with f.InsertionPoint(act_op.else_block):
                    scf.YieldOp(
                        [fx.as_ir_value(cur_max), fx.as_ir_value(cur_den), *acc_list]
                    )
                maybe_barrier()
                return (
                    f32(act_op.results[0]),
                    f32(act_op.results[1]),
                    [act_op.results[2 + j] for j in range(8)],
                )

            # --------------------------------------------------------------
            # 4. Flat 2-deep shared-KV fast tile loop (zero chunk-edge drain!).
            # --------------------------------------------------------------
            fast_stop = wg_stop if const_expr(tree_mode == 0) else prefix
            c_last_full = (fast_stop > i32(0)).select(
                fast_stop // i32(_CHUNK_KEYS), i32(0)
            )
            n_full_chunks = (c_last_full > first_chunk).select(
                (c_last_full - first_chunk + num_splits - i32(1)) // num_splits,
                i32(0),
            )
            has_partial_chunk = (
                (c_last_full >= first_chunk)
                & (((c_last_full - first_chunk) % num_splits) == i32(0))
                & (fast_stop > i32(0))
            )
            rem_keys = fast_stop - c_last_full * i32(_CHUNK_KEYS)
            if const_expr(tree_mode == 0):
                rem_tiles_raw = (rem_keys + i32(_KV_TILE - 1)) // i32(_KV_TILE)
            else:
                rem_tiles_raw = rem_keys // i32(_KV_TILE)
            rem_fast_tiles = has_partial_chunk.select(rem_tiles_raw, i32(0))
            total_fast_tiles = n_full_chunks * i32(_CHUNK_TILES) + rem_fast_tiles

            def flat_tile_base(fi):
                c_id = first_chunk + (fi // i32(_CHUNK_TILES)) * num_splits
                t_in_c = (fi % i32(_CHUNK_TILES)) * i32(_KV_TILE)
                return c_id * i32(_CHUNK_KEYS) + t_in_c

            init_state = [
                fx.as_ir_value(ninf),
                fx.as_ir_value(f32(0.0)),
                *[llvm.mlir_zero(vec8_f32) for _ in range(8)],
            ]
            idx_ty = f.IndexType.get()
            c0 = arith.ConstantOp(idx_ty, 0).result
            c1 = arith.ConstantOp(idx_ty, 1).result

            fast_op = scf.IfOp(
                fx.as_ir_value(total_fast_tiles > i32(0)),
                [T.f32, T.f32, *[vec8_f32 for _ in range(8)]],
                has_else=True,
            )
            with f.InsertionPoint(fast_op.then_block):
                t_upper = arith.IndexCastOp(
                    idx_ty, fx.as_ir_value(total_fast_tiles)
                ).result
                last_fi = total_fast_tiles - i32(1)
                if const_expr(pipeline_prefetch):
                    # 2-deep flat global prefetch: load tile 0 & tile 1 up front,
                    # commit tile 0 (waits loadcnt(1)), then every loop iter issues
                    # tile fi+2 before committing fi+1 -> ZERO K-loop loadcnt(0)!
                    r0 = load_prefix_tile_regs(flat_tile_base(i32(0)))
                    fi1 = (total_fast_tiles > i32(1)).select(i32(1), i32(0))
                    r1 = load_prefix_tile_regs(flat_tile_base(fi1))
                    store_prefix_tile_lds(r0, lds_base)
                    maybe_barrier()

                    t_loop = scf.ForOp(
                        c0,
                        t_upper,
                        c1,
                        [*init_state, *r1],
                    )
                    with f.InsertionPoint(t_loop.body):
                        fi = i32(
                            arith.IndexCastOp(T.i32, t_loop.induction_variable).result
                        )
                        t_max = f32(t_loop.inner_iter_args[0])
                        t_den = f32(t_loop.inner_iter_args[1])
                        t_acc = [t_loop.inner_iter_args[2 + j] for j in range(8)]
                        n_pf = 1 if waves == 16 else 2
                        r_cur = [t_loop.inner_iter_args[10 + j] for j in range(n_pf)]

                        cur_slot = fi & i32(1)
                        nxt_slot = i32(1) - cur_slot
                        cur_lds = lds_base + cur_slot * i32(_SLOT_BYTES)
                        nxt_lds = lds_base + nxt_slot * i32(_SLOT_BYTES)
                        t_base = flat_tile_base(fi)
                        fi_p2 = ((fi + i32(2)) < total_fast_tiles).select(
                            fi + i32(2), last_fi
                        )
                        # Unconditional clamped prefetch keeps loadcnt >= 1 always!
                        r_nxt = load_prefix_tile_regs(flat_tile_base(fi_p2))

                        n_max, n_den, n_acc = compute_prefix_tile(
                            cur_lds, t_base, t_max, t_den, t_acc
                        )
                        store_prefix_tile_lds(r_cur, nxt_lds)
                        maybe_barrier()
                        scf.YieldOp(
                            [
                                fx.as_ir_value(n_max),
                                fx.as_ir_value(n_den),
                                *n_acc,
                                *r_nxt,
                            ]
                        )
                    scf.YieldOp(list(t_loop.results)[:10])
                else:
                    t_loop = scf.ForOp(c0, t_upper, c1, init_state)
                    with f.InsertionPoint(t_loop.body):
                        fi = i32(
                            arith.IndexCastOp(T.i32, t_loop.induction_variable).result
                        )
                        t_max = f32(t_loop.inner_iter_args[0])
                        t_den = f32(t_loop.inner_iter_args[1])
                        t_acc = [t_loop.inner_iter_args[2 + j] for j in range(8)]
                        t_base = flat_tile_base(fi)
                        cur_lds = lds_base + (fi & i32(1)) * i32(_SLOT_BYTES)
                        stream_prefix_tile_to_lds(t_base, cur_lds)
                        maybe_barrier()
                        n_max, n_den, n_acc = compute_prefix_tile(
                            cur_lds, t_base, t_max, t_den, t_acc
                        )
                        maybe_barrier()
                        scf.YieldOp(
                            [fx.as_ir_value(n_max), fx.as_ir_value(n_den), *n_acc]
                        )
                    scf.YieldOp(list(t_loop.results))
            with f.InsertionPoint(fast_op.else_block):
                scf.YieldOp(init_state)

            mid_max = f32(fast_op.results[0])
            mid_den = f32(fast_op.results[1])
            mid_acc = [fast_op.results[2 + j] for j in range(8)]

            # 4b. Tree suffix tiles (at most 2 tiles at the end of sequence).
            if const_expr(tree_mode != 0):
                suf_t0 = (prefix // i32(_KV_TILE)) * i32(_KV_TILE)
                cur_m, cur_d, cur_a = mid_max, mid_den, mid_acc
                for s_off in range_constexpr(2):
                    tb_s = suf_t0 + i32(s_off * _KV_TILE)
                    do_s = (
                        (tb_s < wg_stop)
                        & ((tb_s + i32(_KV_TILE)) > wg_start)
                        & (((tb_s // i32(_CHUNK_KEYS)) % num_splits) == split_id)
                    )
                    s_if = scf.IfOp(
                        fx.as_ir_value(do_s),
                        [T.f32, T.f32, *[vec8_f32 for _ in range(8)]],
                        has_else=True,
                    )
                    with f.InsertionPoint(s_if.then_block):
                        nm, nd, na = process_tree_suffix_tile(tb_s, cur_m, cur_d, cur_a)
                        scf.YieldOp([fx.as_ir_value(nm), fx.as_ir_value(nd), *na])
                    with f.InsertionPoint(s_if.else_block):
                        scf.YieldOp(
                            [fx.as_ir_value(cur_m), fx.as_ir_value(cur_d), *cur_a]
                        )
                    cur_m = f32(s_if.results[0])
                    cur_d = f32(s_if.results[1])
                    cur_a = [s_if.results[2 + j] for j in range(8)]
                fin_max, fin_den, fin_acc = cur_m, cur_d, cur_a
            else:
                fin_max, fin_den, fin_acc = mid_max, mid_den, mid_acc

            # --------------------------------------------------------------
            # 5. Epilogue: write M_part, L_part, and 64B-coalesced O_part.
            # --------------------------------------------------------------
            maybe_barrier()

            ep_op = scf.IfOp(fx.as_ir_value(row_active), [], has_else=False)
            with f.InsertionPoint(ep_op.then_block):
                if half == i32(0):
                    ml_idx = (i64(row_idx) * i64(h_total) + i64(q_head)) * i64(
                        ml_split_stride
                    ) + i64(split_id)
                    gstore_f32(fin_max, p_m_part + ml_idx * i64(4))
                    gstore_f32(fin_den, p_l_part + ml_idx * i64(4))

                has_mass = f.uniform(
                    i32(arith.ExtUIOp(T.i32, fx.as_ir_value(fin_den > f32(0.0))).result)
                ) != i32(0)
                wr_op = scf.IfOp(fx.as_ir_value(has_mass), [], has_else=False)
                with f.InsertionPoint(wr_op.then_block):
                    lds_wave = lds_base + wave * i32(1024)
                    o_base = p_o_part + (
                        (i64(row_idx) * i64(o_split_stride) + i64(split_id))
                        * i64(h_total)
                        + i64(kv_head * i32(_GQA))
                    ) * i64(_HD * 4)
                    h_lane = lane // i32(4)
                    d4_lane = lane % i32(4)

                    for d16 in range_constexpr(8):
                        acc_v = Vec(fin_acc[d16])
                        if const_expr(is_gfx12):
                            v4_0 = fx.as_ir_value(
                                Vec.from_elements(
                                    [f32(acc_v[e]) for e in range_constexpr(4)], f32
                                )
                            )
                            v4_1 = fx.as_ir_value(
                                Vec.from_elements(
                                    [f32(acc_v[4 + e]) for e in range_constexpr(4)], f32
                                )
                            )
                            off_w = col * i32(64) + half * i32(32)
                            lds_store_v4(llvm.bitcast(vec4_i32, v4_0), lds_wave, off_w)
                            lds_store_v4(
                                llvm.bitcast(vec4_i32, v4_1), lds_wave, off_w + i32(16)
                            )
                        else:
                            for e in range_constexpr(8):
                                d_in = i32(2 * e) + half
                                lds_store_f32(
                                    acc_v[e], lds_wave, col * i32(64) + d_in * i32(4)
                                )
                        f.wave_lds_wait(is_gfx12)

                        for h_grp in range_constexpr(2):
                            h_loc = i32(h_grp * 8) + h_lane
                            val4 = lds_load_v4f(
                                lds_wave, h_loc * i32(64) + d4_lane * i32(16)
                            )
                            dst = o_base + (
                                i64(h_loc) * i64(_HD)
                                + i64(d16 * 16)
                                + i64(d4_lane * i32(4))
                            ) * i64(4)
                            gstore_v4f(val4, dst)

                        f.wave_lds_wait(is_gfx12)
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])

    @f.flyc.jit
    def launch(
        p_q: fx.Int64,
        p_k: fx.Int64,
        p_v: fx.Int64,
        p_len: fx.Int64,
        p_qstarts: fx.Int64,
        p_pages: fx.Int64,
        p_tree: fx.Int64,
        p_o_part: fx.Int64,
        p_m_part: fx.Int64,
        p_l_part: fx.Int64,
        rows_per_req: fx.Int32,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        page_table_stride: fx.Int32,
        h_total: fx.Int32,
        qs0: fx.Int64,
        qs1: fx.Int64,
        ks0: fx.Int64,
        ks1: fx.Int64,
        ks2: fx.Int64,
        vs0: fx.Int64,
        vs1: fx.Int64,
        vs2: fx.Int64,
        window_left: fx.Int32,
        scale: fx.Float32,
        softcap: fx.Float32,
        grid_splits: fx.Int32,
        grid_kvh: fx.Int32,
        grid_reqs: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_q,
            p_k,
            rows_per_req,
            p_v,
            p_len,
            num_splits,
            p_qstarts,
            p_pages,
            o_split_stride,
            p_tree,
            p_o_part,
            ml_split_stride,
            p_m_part,
            p_l_part,
            page_table_stride,
            qs0,
            qs1,
            h_total,
            ks0,
            ks1,
            window_left,
            ks2,
            vs0,
            scale,
            vs1,
            vs2,
            softcap,
        ).launch(
            grid=(grid_splits, grid_kvh, grid_reqs),
            block=(threads, 1, 1),
            stream=stream,
        )

    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    return functools.partial(_run_compiled, launch)


@functools.cache
def build_shared_kv_v2_combine(
    arch: str,
    has_sinks: bool,
    sinks_bf16: bool = False,
    *,
    _mutant: str = "",
):
    """Ultra-lean Wave32 Stage 2 split-K merge (`<= 32` VGPRs, `16 w/SIMD`).

    - Scalar `addrspace(4)` loads for wave-uniform `(m_part, l_part)` (0 VMEM
      pressure in Pass 1!).
    - Branchless NaN-safe 2-deep prefetched `O_part` reduction (`klc0 == 0`).
    - All-masked row (`den_tot == 0.0`) produces exact `0.0` (never NaN).
    """
    f = _fly()
    fx, llvm, scf, arith = f.fx, f.llvm, f.scf, f.arith
    T, Vec = f.T, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    name = (
        f"glimmer_shared_kv_v2_combine_{arch}_sk{int(has_sinks)}_{int(sinks_bf16)}{mut_tag}"
    )

    @f.flyc.kernel(name=name, known_block_size=[32, 1, 1])
    def kernel(
        p_o_part: fx.Int64,
        p_m_part: fx.Int64,
        num_splits: fx.Int32,
        p_l_part: fx.Int64,
        p_sinks: fx.Int64,
        o_split_stride: fx.Int32,
        p_out: fx.Int64,
        os0: fx.Int64,
        ml_split_stride: fx.Int32,
        os1: fx.Int64,
        h_total: fx.Int32,
    ):
        ptr_g = f.Type.parse("!llvm.ptr<1>")
        vec4_f32 = T.vec(4, T.f32)
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32

        lane = fx.thread_idx.x % i32(32)
        row = f.uniform(fx.block_idx.x)
        q_head = f.uniform(fx.block_idx.y)

        def gload_f32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return f32(llvm.LoadOp(T.f32, p, alignment=4).result)

        def gload_bf16_as_f32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            bits = i32(fx.Int16(llvm.LoadOp(T.i16, p, alignment=2).result).to(i32))
            return (bits << i32(16)).bitcast(f32)

        def gload_v4f(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return llvm.LoadOp(vec4_f32, p, alignment=16).result

        def gstore_v2i32(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=4)

        def exp2_f32(x):
            return f32(fx.rocdl.exp2(T.f32, fx.as_ir_value(f32(x))))

        def max_f32(a, b):
            return f32(f.call(T.f32, "llvm.maxnum.f32", a, b))

        ninf = f32(float("-inf"))
        log2e = f32(_LOG2E)
        ml_base = (i64(row) * i64(h_total) + i64(q_head)) * i64(ml_split_stride)
        p_m = p_m_part + ml_base * i64(4)
        p_l = p_l_part + ml_base * i64(4)

        if const_expr(has_sinks and _mutant != "drop_sink"):
            if const_expr(sinks_bf16):
                sink_val = gload_bf16_as_f32(p_sinks + i64(q_head) * i64(2))
            else:
                sink_val = gload_f32(p_sinks + i64(q_head) * i64(4))
            init_m = sink_val
        else:
            sink_val = ninf
            init_m = ninf

        eff_splits = (
            (num_splits > i32(1)).select(num_splits - i32(1), num_splits)
            if const_expr(_mutant == "drop_split")
            else num_splits
        )
        last_s = (eff_splits > i32(0)).select(eff_splits - i32(1), i32(0))
        idx_ty = f.IndexType.get()
        c0 = arith.ConstantOp(idx_ty, 0).result
        c1 = arith.ConstantOp(idx_ty, 1).result
        s_upper = arith.IndexCastOp(idx_ty, fx.as_ir_value(eff_splits)).result

        l0 = gload_f32(p_l)
        m0 = gload_f32(p_m)
        m_loop = scf.ForOp(
            c0,
            s_upper,
            c1,
            [fx.as_ir_value(init_m), fx.as_ir_value(l0), fx.as_ir_value(m0)],
        )
        with f.InsertionPoint(m_loop.body):
            si = i32(arith.IndexCastOp(T.i32, m_loop.induction_variable).result)
            cur_m = f32(m_loop.inner_iter_args[0])
            ls = f32(m_loop.inner_iter_args[1])
            ms = f32(m_loop.inner_iter_args[2])
            nxt_s = ((si + i32(1)) < eff_splits).select(si + i32(1), last_s)
            l_nxt = gload_f32(p_l + i64(nxt_s) * i64(4))
            m_nxt = gload_f32(p_m + i64(nxt_s) * i64(4))
            nm = (ls > f32(0.0)).select(max_f32(cur_m, ms), cur_m)
            scf.YieldOp(
                [fx.as_ir_value(nm), fx.as_ir_value(l_nxt), fx.as_ir_value(m_nxt)]
            )
        m_all = f32(m_loop.results[0])
        safe_m = (m_all == ninf).select(f32(0.0), m_all)

        o_row_base = p_o_part + (
            (i64(row) * i64(o_split_stride) * i64(h_total) + i64(q_head)) * i64(_HD)
            + i64(lane * i32(4))
        ) * i64(4)
        o_step_bytes = i64(h_total) * i64(_HD * 4)

        init_den = (
            exp2_f32((sink_val - safe_m) * log2e)
            if const_expr(has_sinks and _mutant != "drop_sink")
            else f32(0.0)
        )
        zero_v4 = llvm.mlir_zero(vec4_f32)
        l0_a = gload_f32(p_l)
        m0_a = gload_f32(p_m)
        o0 = gload_v4f(o_row_base)

        acc_loop = scf.ForOp(
            c0,
            s_upper,
            c1,
            [
                fx.as_ir_value(init_den),
                zero_v4,
                fx.as_ir_value(l0_a),
                fx.as_ir_value(m0_a),
                o0,
            ],
        )
        with f.InsertionPoint(acc_loop.body):
            si = i32(arith.IndexCastOp(T.i32, acc_loop.induction_variable).result)
            cur_den = f32(acc_loop.inner_iter_args[0])
            cur_o = acc_loop.inner_iter_args[1]
            ls = f32(acc_loop.inner_iter_args[2])
            ms = f32(acc_loop.inner_iter_args[3])
            o_cur = acc_loop.inner_iter_args[4]

            nxt_s = ((si + i32(1)) < eff_splits).select(si + i32(1), last_s)
            l_nxt = gload_f32(p_l + i64(nxt_s) * i64(4))
            m_nxt = gload_f32(p_m + i64(nxt_s) * i64(4))
            o_nxt = gload_v4f(o_row_base + i64(nxt_s) * o_step_bytes)

            act = ls > f32(0.0)
            w = act.select(exp2_f32((ms - safe_m) * log2e), f32(0.0))
            os_v = Vec(o_cur)
            co_v = Vec(cur_o)
            cand_o = co_v + os_v * Vec.filled(4, w, f32)
            # NaN-proof per-element select when split is inactive (`act == False`).
            next_o = llvm.mlir_undef(vec4_f32)
            for e in range_constexpr(4):
                el = act.select(f32(cand_o[e]), f32(co_v[e]))
                next_o = llvm.insertelement(
                    next_o, fx.as_ir_value(el), fx.as_ir_value(i32(e))
                )
            next_den = act.select(cur_den + w * ls, cur_den)
            scf.YieldOp(
                [
                    fx.as_ir_value(next_den),
                    next_o,
                    fx.as_ir_value(l_nxt),
                    fx.as_ir_value(m_nxt),
                    o_nxt,
                ]
            )

        den_tot = f32(acc_loop.results[0])
        o_tot = Vec(acc_loop.results[1])

        has_mass = den_tot > f32(0.0)
        safe_den = has_mass.select(den_tot, f32(1.0))
        y = [
            has_mass.select(f32(o_tot[e]) / safe_den, f32(0.0))
            for e in range_constexpr(4)
        ]
        w_lo = f.bf16_word(y[0], y[1])
        w_hi = f.bf16_word(y[2], y[3])
        out_vec = fx.as_ir_value(Vec.from_elements([w_lo, w_hi], i32))
        out_addr = p_out + (
            i64(row) * os0 + i64(q_head) * os1 + i64(lane * i32(4))
        ) * i64(2)
        gstore_v2i32(out_vec, out_addr)

    @f.flyc.jit
    def launch(
        p_o_part: fx.Int64,
        p_m_part: fx.Int64,
        p_l_part: fx.Int64,
        p_sinks: fx.Int64,
        p_out: fx.Int64,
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
            p_o_part,
            p_m_part,
            num_splits,
            p_l_part,
            p_sinks,
            o_split_stride,
            p_out,
            os0,
            ml_split_stride,
            os1,
            h_total,
        ).launch(grid=(grid_rows, grid_heads, 1), block=(32, 1, 1), stream=stream)

    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    return functools.partial(_run_compiled, launch)


def supports_shared_kv_v2(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    *,
    max_query_len: int | None = None,
) -> bool:
    """Return True if shapes/dtypes/strides qualify for RDNA Shared-KV v2."""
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
    )


def shared_kv_rdna_v2_attention(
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
    mask_u16: torch.Tensor | None = None,
    query_starts: torch.Tensor | None = None,
    max_query_len: int | None = None,
    num_splits: int | None = None,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant_s1: str = "",
    _mutant_s2: str = "",
) -> None:
    """Run 2-stage Wave32 FlyDSL Shared-KV v2 attention on RDNA3/3.5/4."""
    rows, heads, dim = query.shape
    page_size = key_cache.shape[1]
    kv_heads = key_cache.shape[2]
    num_reqs = seq_lengths.numel()
    if dim != _HD or heads != kv_heads * _GQA or page_size not in (16, 32, 64):
        raise ValueError(
            f"Unsupported RDNA Shared-KV v2 shape: q={tuple(query.shape)}, "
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
    elif mask_u16 is not None:
        if mask_u16.dtype == torch.int32:
            tree_mode = 3
            tree_tensor = mask_u16
        else:
            tree_mode = 2
            tree_tensor = mask_u16_to_tree_rows(mask_u16)
    else:
        tree_mode = 0
        tree_tensor = seq_lengths

    target_arch = arch or detect_rdna_arch(query.device)
    has_window = window >= 0
    has_softcap = softcap > 0.0
    has_sinks = sinks is not None
    sinks_bf16 = has_sinks and sinks.dtype == torch.bfloat16
    waves = _waves_for_rows(req_max_m)
    splits = (
        int(num_splits)
        if num_splits is not None
        else default_num_splits_v2(target_arch, kv_heads, has_window)
    )

    o_part, m_part, l_part = _get_scratch_v2(query.device, rows, heads, splits)
    o_split_stride = o_part.shape[1]
    ml_split_stride = m_part.shape[2]
    stream = torch.cuda.current_stream()

    s1_runner = build_shared_kv_v2_stage1(
        arch=target_arch,
        waves=waves,
        page_size=page_size,
        has_window=has_window,
        has_softcap=has_softcap,
        tree_mode=tree_mode,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant_s1,
    )
    s1_runner(
        query.data_ptr(),
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        seq_lengths.data_ptr(),
        query_starts.data_ptr() if query_starts is not None else seq_lengths.data_ptr(),
        block_table.data_ptr(),
        tree_tensor.data_ptr(),
        o_part.data_ptr(),
        m_part.data_ptr(),
        l_part.data_ptr(),
        rows_per_req,
        splits,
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
        int(window),
        float(scale),
        float(softcap),
        splits,
        kv_heads,
        num_reqs,
        stream,
    )

    comb_runner = build_shared_kv_v2_combine(
        arch=target_arch,
        has_sinks=has_sinks,
        sinks_bf16=sinks_bf16,
        _mutant=_mutant_s2,
    )
    comb_runner(
        o_part.data_ptr(),
        m_part.data_ptr(),
        l_part.data_ptr(),
        sinks.data_ptr() if sinks is not None else query.data_ptr(),
        output.data_ptr(),
        splits,
        o_split_stride,
        ml_split_stride,
        heads,
        output.stride(0),
        output.stride(1),
        rows,
        heads,
        stream,
    )


def warm_up_shared_kv_rdna_v2(
    device: torch.device,
    *,
    num_q_heads: int = 32,
    num_kv_heads: int = 2,
    page_sizes: tuple[int, ...] = (16,),
    windows: tuple[int, ...] = (-1,),
    softcaps: tuple[float, ...] = (0.0,),
    sinks_dtypes: tuple[torch.dtype | None, ...] = (None,),
    m_list: tuple[int, ...] = (1, 4, 8, 16),
    tree_modes: tuple[int, ...] = (0, 1, 2),
    all_m_tree_mode1: bool = False,
    arch: str | None = None,
) -> None:
    """Pre-compile Stage 1 + Stage 2 v2 FlyDSL kernels for 0 late JIT."""
    target_arch = arch or detect_rdna_arch(device)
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
                            if (tm in (2, 3) and m != 16) or (
                                tm == 1 and m != 16 and not all_m_tree_mode1
                            ):
                                continue
                            shared_kv_rdna_v2_attention(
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
                                arch=target_arch,
                            )
