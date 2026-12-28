# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) Exact Full-Vocabulary 2-Stage
Sharded Top-16 Kernel for Small Rows (`M = 1..32`, `V = 202,048`).

Replaces PyTorch's 7-launch 3-pass `mbtopk` + `bitonicSort` (`85–90 us/round`
at `M = 28` FP4 `c4` and `~75 us/round` at `M = 15` `c1`) with a 2-stage
1-pass streaming FlyDSL kernel (`~12–20 us/round`, `0` host sync, CUDA-graph
safe, `_run_compiled` zero-retrace):

  - Keeps the ENTIRE `202,048` BF16 vocabulary (zero vocab pruning!).
  - **100% Bit-Exact Tie-Breaking** (`(value desc, index asc)` — lower index
    strictly wins EVERY tie, including `-0.0 == +0.0`, subnormals, `±inf`, and
    `NaN > +inf`, preserving exact original BF16 bit patterns!).
  - **Stage 1:** `S` shards per row (`64` default -> `1,792` WGs at `M=28`,
    `960` WGs at `M=15`; also sweepable `s64_w8` and `s128_w4` variants with
    1 `buffer_load_dwordx4` per thread!). Vectorized 16-byte loads, pure
    32-bit unsigned packed keys `(key16 << 16) | (65535 - local_idx)`,
    branchless Wave64 DPP+permlane exact Top-16 extraction, `1` `s_barrier`,
    256–512 B LDS merge -> `M x (S * 16)` L2-resident scratch.
  - **Stage 2:** `1` WG/row (`4` waves = 256 threads) deterministic merge of
    `S * 16 -> 16` sorted candidates using exact shard-monotonic 32-bit keys
    `(key16 << 16) | (N_cand - 1 - pos)`. Writes `out_vals` (`bfloat16`) and
    `out_ids` (`int64` directly, eliminating PyTorch's `i32 -> i64` cast
    launch in `LogitsProcessor.get_top_k_tokens`!).

Strictly gated OFF by default behind `VLLM_ROCM_GLIMMER_MI355X_EXACT_TOPK16`.
"""

import functools
import math
from types import SimpleNamespace

import torch

from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

# CDNA4 (gfx950) buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
_OOB_SENTINEL = 0x70000000
_TOP_K = 16

# Named sweepable architectures:
#   variant -> (num_shards, stage1_waves, max_vecs_per_thread)
# All 3 cover V <= 262,144 (V % 8 == 0), including Glimmer's V = 202,048!
TOPK16_VARIANTS: dict[str, tuple[int, int, int]] = {
    "s64_w4": (64, 4, 2),  # 64 shards, 4 waves (256 thr, <=16 elems/thr), 1024->16 S2
    "s64_w8": (64, 8, 1),  # 64 shards, 8 waves (512 thr, <=8 elems/thr = 1 load!), 1024->16 S2
    "s128_w4": (128, 4, 1),  # 128 shards, 4 waves (256 thr, <=8 elems/thr = 1 load!), 2048->16 S2
}
DEFAULT_VARIANT = "s64_w4"


def _run(launcher, *args, device: torch.device) -> None:
    _run_compiled(launcher, *args, torch.cuda.current_stream(device))


@functools.cache
def _fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, rocdl, scf
    from flydsl._mlir.ir import Type
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    def uniform_i32(v):
        return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(v))))

    def uniform_i64(v):
        v64 = fx.Int64(v)
        lo = uniform_i32(v64.to(fx.Int32))
        hi = uniform_i32((v64 >> fx.Int64(32)).to(fx.Int32))
        return (hi.to(fx.Int64) << fx.Int64(32)) | (
            lo.to(fx.Int64) & fx.Int64(0xFFFFFFFF)
        )

    def make_rsrc(addr_i64, num_records_i32):
        u_addr = uniform_i64(addr_i64)
        u_nrec = uniform_i32(num_records_i32)
        base_ptr = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr"), fx.as_ir_value(u_addr)
        ).result
        stride = arith.ConstantOp(T.i16, 0).result
        flags = arith.ConstantOp(T.i32, _CDNA_BUF_FLAGS).result
        return rocdl.MakeBufferRsrcOp(
            Type.parse("!llvm.ptr<8>"),
            base_ptr,
            stride,
            fx.as_ir_value(u_nrec),
            flags,
        ).result

    def lds_ptr(base_i32, off_i32=None):
        addr = (
            fx.Int32(base_i32)
            if off_i32 is None
            else (fx.Int32(base_i32) + fx.Int32(off_i32))
        )
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def buf_load_v4i32(rsrc, voff_bytes, soff_bytes=0, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_i32(rsrc, voff_bytes, soff_bytes=0, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return fx.Int32(
            rocdl.RawPtrBufferLoadOp(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_store_i32(val_i32, rsrc, voff_bytes, soff_bytes=0):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(fx.Int32(val_i32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def buf_store_v2i32(val_v2, rsrc, voff_bytes, soff_bytes=0):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(val_v2),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def lds_store_i32(val_i32, base_i32, off_i32=None):
        llvm.StoreOp(
            fx.as_ir_value(fx.Int32(val_i32)), lds_ptr(base_i32, off_i32), alignment=4
        )

    def lds_load_i32(base_i32, off_i32=None):
        return fx.Int32(
            llvm.LoadOp(T.i32, lds_ptr(base_i32, off_i32), alignment=4).result
        )

    def max_u32(a_i32, b_i32):
        return fx.Int32(
            arith.MaxUIOp(
                fx.as_ir_value(fx.Int32(a_i32)), fx.as_ir_value(fx.Int32(b_i32))
            ).result
        )

    def dpp_i32(val_i32, dpp_ctrl: int):
        vi = fx.Int32(val_i32)
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32,
                "llvm.amdgcn.update.dpp.i32",
                [
                    fx.as_ir_value(vi),
                    fx.as_ir_value(vi),
                    fx.as_ir_value(fx.Int32(dpp_ctrl)),
                    fx.as_ir_value(fx.Int32(0xF)),
                    fx.as_ir_value(fx.Int32(0xF)),
                    fx.as_ir_value(fx.Boolean(True)),
                ],
                [],
                [],
            )
        )

    def dpp_quad_i32(val_i32, ctrl: int):
        return dpp_i32(val_i32, ctrl)

    def permlane16_swap_i32(val_i32, is_hi16):
        vi = fx.Int32(val_i32)
        sw = llvm.call_intrinsic(
            Type.parse("!llvm.struct<(i32, i32)>"),
            "llvm.amdgcn.permlane16.swap",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Boolean(False)),
                fx.as_ir_value(fx.Boolean(False)),
            ],
            [],
            [],
        )
        s0 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [0]).result)
        s1 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [1]).result)
        return is_hi16.select(s0, s1)

    def permlane32_swap_i32(val_i32, is_upper32):
        vi = fx.Int32(val_i32)
        sw = llvm.call_intrinsic(
            Type.parse("!llvm.struct<(i32, i32)>"),
            "llvm.amdgcn.permlane32.swap",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Boolean(False)),
                fx.as_ir_value(fx.Boolean(False)),
            ],
            [],
            [],
        )
        s0 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [0]).result)
        s1 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [1]).result)
        return is_upper32.select(s0, s1)

    def wave64_max_u32(val_i32, is_u16, is_u32):
        """6-instruction Wave64 exact unsigned max (all 64 lanes get result)."""
        m = max_u32(val_i32, dpp_i32(val_i32, 0xB1))
        m = max_u32(m, dpp_i32(m, 0x4E))
        m = max_u32(m, dpp_i32(m, 0x141))
        m = max_u32(m, dpp_i32(m, 0x128))
        m = max_u32(m, permlane16_swap_i32(m, is_u16))
        m = max_u32(m, permlane32_swap_i32(m, is_u32))
        return m

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        T=T,
        Vec=Vec,
        arith=arith,
        llvm=llvm,
        rocdl=rocdl,
        scf=scf,
        InsertionPoint=ir.InsertionPoint,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_i32=buf_load_i32,
        buf_store_i32=buf_store_i32,
        buf_store_v2i32=buf_store_v2i32,
        lds_store_i32=lds_store_i32,
        lds_load_i32=lds_load_i32,
        max_u32=max_u32,
        dpp_quad_i32=dpp_quad_i32,
        wave64_max_u32=wave64_max_u32,
    )


def _tree_max_u32(f, vals):
    """Balanced binary tree unsigned max over a list of `i32` VGPRs."""
    cur = list(vals)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(f.max_u32(cur[i], cur[i + 1]))
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def _bf16_u16_to_sort_key16(fx, u16):
    """Map raw 16-bit BF16 bits to strictly monotonic unsigned 16-bit sort key:
      - Sentinel empty slot: 0x0000 (strictly below -inf!)
      - -inf (0xFF80):       0x007F
      - -subnorm (0x8001):   0x7FFE
      - -0.0 / +0.0:         0x8000 (exact IEEE equality -> lower index wins!)
      - +subnorm (0x0001):   0x8001
      - +inf (0x7F80):       0xFF80
      - any +-NaN:           0xFFFF (strictly above +inf, matches torch.topk!)
    """
    i32 = fx.Int32
    abs16 = u16 & i32(0x7FFF)
    sign_mask = ((u16 & i32(0x8000)) != i32(0)).select(i32(0xFFFF), i32(0x8000))
    raw_k = u16 ^ sign_mask
    k16 = (abs16 == i32(0)).select(i32(0x8000), raw_k)
    return (abs16 > i32(0x7F80)).select(i32(0xFFFF), k16)


def build_exact_topk16_stage1(
    variant: str = DEFAULT_VARIANT,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_tie_idx: bool = False,
):
    """Build Stage 1: per-row `num_shards`-sharded exact Top-16 kernel."""
    return _build_exact_topk16_stage1_cached(
        variant, bool(preload), bool(inject_race), bool(drop_tie_idx)
    )


@functools.cache
def _build_exact_topk16_stage1_cached(
    variant: str,
    preload: bool,
    inject_race: bool,
    drop_tie_idx: bool,
):
    num_shards, waves, vecs_per_thread = TOPK16_VARIANTS[variant]
    assert waves in (4, 8)
    assert (num_shards & (num_shards - 1)) == 0
    log2_s = int(math.log2(num_shards))
    threads = waves * 64
    smem_bytes = waves * _TOP_K * 4  # 256 B (4w) or 512 B (8w)

    f = _fly()
    fx, Vec, scf = f.fx, f.Vec, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    mut = ("_race" if inject_race else "") + ("_badTie" if drop_tie_idx else "")
    name = f"glimmer_mi355x_exact_topk16_s1_{variant}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_logits",
        "p_scr_vk",
        "p_scr_idx",
        "m_rows",
        "v_cols",
        "row_stride_elems",
        force=preload,
    )
    def kernel(
        p_logits: fx.Int64,
        p_scr_vk: fx.Int64,
        p_scr_idx: fx.Int64,
        m_rows: fx.Int32,
        v_cols: fx.Int32,
        row_stride_elems: fx.Int32,
    ):
        i32, i64 = fx.Int32, fx.Int64
        tid = fx.thread_idx.x
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        is_u16 = (lane & i32(16)) != i32(0)
        is_u32 = lane >= i32(32)

        shard = f.uniform_i32(fx.block_idx.x)
        row = f.uniform_i32(fx.block_idx.y)

        # Shard covers a 16-byte-aligned slice of [0, v_cols // 8) vectors.
        total_vecs = f.uniform_i32(v_cols.shrui(i32(3)))
        vec_start = f.uniform_i32((shard * total_vecs).shrui(i32(log2_s)))
        vec_end = f.uniform_i32(((shard + i32(1)) * total_vecs).shrui(i32(log2_s)))
        shard_vecs = f.uniform_i32(vec_end - vec_start)
        shard_elem_start = f.uniform_i32(vec_start << i32(3))

        row_ptr = f.uniform_i64(p_logits + i64(row) * i64(row_stride_elems) * i64(2))
        shard_ptr = f.uniform_i64(row_ptr + i64(vec_start) * i64(16))
        in_buf = f.make_rsrc(shard_ptr, f.uniform_i32(shard_vecs << i32(4)))

        scr_bytes = f.uniform_i32(m_rows * i32(num_shards * _TOP_K * 4))
        scr_vk_buf = f.make_rsrc(p_scr_vk, scr_bytes)
        scr_idx_buf = f.make_rsrc(p_scr_idx, scr_bytes)

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        # Issue all coalesced 16-byte (8x BF16) loads back-to-back!
        v4_loads = []
        v_indices = []
        v_valids = []
        for p in range_constexpr(vecs_per_thread):
            v_idx = i32(p * threads) + tid
            valid = v_idx < shard_vecs
            voff = valid.select(v_idx << i32(4), oob)
            v4_loads.append(f.buf_load_v4i32(in_buf, voff, 0, 0))
            v_indices.append(v_idx)
            v_valids.append(valid)

        # Unpack 8*vecs_per_thread BF16 elements into exact 32-bit unsigned keys.
        keys = []
        for p in range_constexpr(vecs_per_thread):
            vv = Vec(v4_loads[p])
            valid = v_valids[p]
            base_loc = v_indices[p] << i32(3)
            for d in range_constexpr(4):
                w = i32(vv[d])
                u0 = w & i32(0xFFFF)
                u1 = w.shrui(i32(16))
                k0 = _bf16_u16_to_sort_key16(fx, u0)
                k1 = _bf16_u16_to_sort_key16(fx, u1)
                loc0 = base_loc + i32(2 * d)
                loc1 = base_loc + i32(2 * d + 1)
                inv0 = loc0 if const_expr(drop_tie_idx) else (i32(0xFFFF) - loc0)
                inv1 = loc1 if const_expr(drop_tie_idx) else (i32(0xFFFF) - loc1)
                keys.append(valid.select((k0 << i32(16)) | inv0, i32(0)))
                keys.append(valid.select((k1 << i32(16)) | inv1, i32(0)))

        # Wave-local exact Top-16 extraction (0 barriers, 0 LDS, branchless!).
        cur_max = _tree_max_u32(f, keys)
        my_win = i32(0)
        for r in range_constexpr(_TOP_K):
            wmax = f.wave64_max_u32(cur_max, is_u16, is_u32)
            my_win = (lane == i32(r)).select(wmax, my_win)
            if const_expr(r + 1 < _TOP_K):
                for j in range_constexpr(len(keys)):
                    keys[j] = (keys[j] == wmax).select(i32(0), keys[j])
                cur_max = _tree_max_u32(f, keys)

        # Write each wave's 16 sorted winners to LDS (256 B or 512 B) + 1 barrier!
        if_w = scf.IfOp(fx.as_ir_value(lane < i32(_TOP_K)), [], has_else=False)
        with f.InsertionPoint(if_w.then_block):
            f.lds_store_i32(my_win, smem, (wave * i32(_TOP_K) + lane) * i32(4))
            scf.YieldOp([])

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        # Wave 0 (all 64 lanes active) merges waves*16 candidates -> exact Top-16!
        if_w0 = scf.IfOp(fx.as_ir_value(wave == i32(0)), [], has_else=False)
        with f.InsertionPoint(if_w0.then_block):
            if const_expr(waves == 4):
                c0 = f.lds_load_i32(smem, lane << i32(2))
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                final_win = i32(0)
                for r in range_constexpr(_TOP_K):
                    wmax = f.wave64_max_u32(c0, is_u16, is_u32)
                    final_win = (lane == i32(r)).select(wmax, final_win)
                    if const_expr(r + 1 < _TOP_K):
                        c0 = (c0 == wmax).select(i32(0), c0)
            else:
                c0 = f.lds_load_i32(smem, lane << i32(2))
                c1 = f.lds_load_i32(smem, (lane + i32(64)) << i32(2))
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                cur_c = f.max_u32(c0, c1)
                final_win = i32(0)
                for r in range_constexpr(_TOP_K):
                    wmax = f.wave64_max_u32(cur_c, is_u16, is_u32)
                    final_win = (lane == i32(r)).select(wmax, final_win)
                    if const_expr(r + 1 < _TOP_K):
                        c0 = (c0 == wmax).select(i32(0), c0)
                        c1 = (c1 == wmax).select(i32(0), c1)
                        cur_c = f.max_u32(c0, c1)

            # Lanes 0..15 recover exact original BF16 bits (L1 hit!) & store scratch.
            is_top16 = lane < i32(_TOP_K)
            has_val = is_top16 & (final_win != i32(0))
            inv_loc = final_win & i32(0xFFFF)
            local_idx = (
                inv_loc if const_expr(drop_tie_idx) else (i32(0xFFFF) - inv_loc)
            )
            word_voff = has_val.select((local_idx.shrui(i32(1))) << i32(2), oob)
            word32 = f.buf_load_i32(in_buf, word_voff, 0, 0)
            orig_u16 = ((local_idx & i32(1)) != i32(0)).select(
                word32.shrui(i32(16)), word32 & i32(0xFFFF)
            )
            vk_out = has_val.select((final_win & i32(-65536)) | orig_u16, i32(0))
            g_idx = has_val.select(shard_elem_start + local_idx, i32(0))
            out_base = f.uniform_i32(
                row * i32(num_shards * _TOP_K) + shard * i32(_TOP_K)
            )
            out_voff = is_top16.select((out_base + lane) << i32(2), oob)
            f.buf_store_i32(vk_out, scr_vk_buf, out_voff)
            f.buf_store_i32(g_idx, scr_idx_buf, out_voff)
            scf.YieldOp([])

    @f.flyc.jit
    def launch(
        p_logits: fx.Int64,
        p_scr_vk: fx.Int64,
        p_scr_idx: fx.Int64,
        m_rows: fx.Int32,
        v_cols: fx.Int32,
        row_stride_elems: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_logits=p_logits,
            p_scr_vk=p_scr_vk,
            p_scr_idx=p_scr_idx,
            m_rows=m_rows,
            v_cols=v_cols,
            row_stride_elems=row_stride_elems,
        ).launch(grid=(num_shards, m_rows, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def build_exact_topk16_stage2(
    num_shards: int = 64,
    *,
    preload: bool = False,
    inject_race: bool = False,
):
    """Build Stage 2: 1 WG/row deterministic merge of `num_shards * 16 -> 16`."""
    return _build_exact_topk16_stage2_cached(
        int(num_shards), bool(preload), bool(inject_race)
    )


@functools.cache
def _build_exact_topk16_stage2_cached(
    num_shards: int,
    preload: bool,
    inject_race: bool,
):
    assert num_shards in (64, 128)
    n_cand = num_shards * _TOP_K  # 1024 or 2048
    waves = 4
    threads = waves * 64  # 256
    vecs_per_thread = n_cand // (threads * 4)  # 1 (1024) or 2 (2048)
    smem_bytes = waves * _TOP_K * 4  # 256 B

    f = _fly()
    fx, Vec, scf = f.fx, f.Vec, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    mut = "_race" if inject_race else ""
    name = f"glimmer_mi355x_exact_topk16_s2_sh{num_shards}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_scr_vk",
        "p_scr_idx",
        "p_out_vals",
        "p_out_ids",
        "m_rows",
        force=preload,
    )
    def kernel(
        p_scr_vk: fx.Int64,
        p_scr_idx: fx.Int64,
        p_out_vals: fx.Int64,
        p_out_ids: fx.Int64,
        m_rows: fx.Int32,
    ):
        i32, i64 = fx.Int32, fx.Int64
        tid = fx.thread_idx.x
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        is_u16 = (lane & i32(16)) != i32(0)
        is_u32 = lane >= i32(32)
        row = f.uniform_i32(fx.block_idx.x)

        row_scr_off = i64(row) * i64(n_cand * 4)
        scr_vk_row = f.make_rsrc(p_scr_vk + row_scr_off, i32(n_cand * 4))
        scr_idx_row = f.make_rsrc(p_scr_idx + row_scr_off, i32(n_cand * 4))
        out_vals_row = f.make_rsrc(p_out_vals + i64(row) * i64(_TOP_K * 2), i32(_TOP_K * 2))
        out_ids_row = f.make_rsrc(p_out_ids + i64(row) * i64(_TOP_K * 8), i32(_TOP_K * 8))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        # Load all 1024 (or 2048) vk candidates with 1 (or 2) dwordx4 loads/thread!
        v4_loads = [
            f.buf_load_v4i32(scr_vk_row, (i32(p * threads) + tid) << i32(4), 0, 0)
            for p in range_constexpr(vecs_per_thread)
        ]

        # Build exact 32-bit tie-preserving keys:
        # Since Stage 1 shards are disjoint/ordered and sorted by (val desc, idx asc),
        # smaller position `pos` in [0..n_cand-1] strictly implies smaller `global_idx`
        # among tied values!
        keys = []
        for p in range_constexpr(vecs_per_thread):
            vv = Vec(v4_loads[p])
            pos_base = (i32(p * threads) + tid) << i32(2)
            for j in range_constexpr(4):
                vk = i32(vv[j])
                k16 = vk.shrui(i32(16))
                pos = pos_base + i32(j)
                inv_pos = i32(n_cand - 1) - pos
                keys.append((k16 != i32(0)).select((k16 << i32(16)) | inv_pos, i32(0)))

        # Wave-local Top-16 extraction (4 or 8 elems/thread, 0 barriers, 0 LDS!).
        cur_max = _tree_max_u32(f, keys)
        my_win = i32(0)
        for r in range_constexpr(_TOP_K):
            wmax = f.wave64_max_u32(cur_max, is_u16, is_u32)
            my_win = (lane == i32(r)).select(wmax, my_win)
            if const_expr(r + 1 < _TOP_K):
                for j in range_constexpr(len(keys)):
                    keys[j] = (keys[j] == wmax).select(i32(0), keys[j])
                cur_max = _tree_max_u32(f, keys)

        if_w = scf.IfOp(fx.as_ir_value(lane < i32(_TOP_K)), [], has_else=False)
        with f.InsertionPoint(if_w.then_block):
            f.lds_store_i32(my_win, smem, (wave * i32(_TOP_K) + lane) * i32(4))
            scf.YieldOp([])

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        # Wave 0 (all 64 lanes active) merges 64 -> 16 sorted winners & stores!
        if_w0 = scf.IfOp(fx.as_ir_value(wave == i32(0)), [], has_else=False)
        with f.InsertionPoint(if_w0.then_block):
            c0 = f.lds_load_i32(smem, lane << i32(2))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            final_win = i32(0)
            for r in range_constexpr(_TOP_K):
                wmax = f.wave64_max_u32(c0, is_u16, is_u32)
                final_win = (lane == i32(r)).select(wmax, final_win)
                if const_expr(r + 1 < _TOP_K):
                    c0 = (c0 == wmax).select(i32(0), c0)

            is_top16 = lane < i32(_TOP_K)
            pos_win = i32(n_cand - 1) - (final_win & i32(0xFFFF))
            ld_voff = is_top16.select(pos_win << i32(2), oob)
            vk_win = f.buf_load_i32(scr_vk_row, ld_voff, 0, 0)
            idx_win = f.buf_load_i32(scr_idx_row, ld_voff, 0, 0)
            orig_u16 = vk_win & i32(0xFFFF)

            # Pair adjacent lanes' BF16 values at full 64-lane EXEC -> 8 dword stores!
            peer_u16 = f.dpp_quad_i32(orig_u16, 0xB1)
            pk_bf16 = (peer_u16 << i32(16)) | orig_u16
            even_top16 = is_top16 & ((lane & i32(1)) == i32(0))
            val_voff = even_top16.select((lane.shrui(i32(1))) << i32(2), oob)
            f.buf_store_i32(pk_bf16, out_vals_row, val_voff)

            # Store 16 int64 IDs directly (128 B = 1 coalesced cache line!).
            id_v2 = Vec.from_elements([idx_win, i32(0)], i32)
            id_voff = is_top16.select(lane << i32(3), oob)
            f.buf_store_v2i32(id_v2, out_ids_row, id_voff)
            scf.YieldOp([])

    @f.flyc.jit
    def launch(
        p_scr_vk: fx.Int64,
        p_scr_idx: fx.Int64,
        p_out_vals: fx.Int64,
        p_out_ids: fx.Int64,
        m_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_scr_vk=p_scr_vk,
            p_scr_idx=p_scr_idx,
            p_out_vals=p_out_vals,
            p_out_ids=p_out_ids,
            m_rows=m_rows,
        ).launch(grid=(m_rows, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def supports_mi355x_exact_topk16(logits: torch.Tensor, k: int) -> bool:
    """Return True if `logits` is eligible for the exact FlyDSL Top-16 kernel."""
    if (
        k != _TOP_K
        or logits.ndim != 2
        or not logits.is_cuda
        or logits.dtype != torch.bfloat16
    ):
        return False
    m, v = logits.shape
    return 1 <= m <= 32 and 16 <= v <= 262144 and v % 8 == 0


def mi355x_exact_topk16(
    logits: torch.Tensor,
    k: int = _TOP_K,
    *,
    variant: str = DEFAULT_VARIANT,
    preload: bool | None = None,
    inject_race_s1: bool = False,
    inject_race_s2: bool = False,
    drop_tie_idx: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact full-vocab Top-16 on MI355X (`gfx950`), returning `(values_bf16, ids_int64)`.

    100% bit-exact tie-breaking (`lower index wins ties`), zero host sync,
    CUDA-graph capture & replay safe.
    """
    if not supports_mi355x_exact_topk16(logits, k):
        return torch.topk(logits, k, dim=-1, largest=True, sorted=True)

    m, v = logits.shape
    if (
        logits.stride(-1) != 1
        or logits.data_ptr() % 16 != 0
        or (logits.stride(0) * 2) % 16 != 0
    ):
        logits = logits.contiguous()
        if logits.data_ptr() % 16 != 0:
            logits = logits.clone()
    row_stride_elems = logits.stride(0)

    num_shards, _, _ = TOPK16_VARIANTS[variant]
    use_pre = preload_enabled() if preload is None else preload

    scr_vk = logits.new_empty((m, num_shards * _TOP_K), dtype=torch.int32)
    scr_idx = logits.new_empty((m, num_shards * _TOP_K), dtype=torch.int32)
    out_vals = logits.new_empty((m, _TOP_K), dtype=torch.bfloat16)
    out_ids = logits.new_empty((m, _TOP_K), dtype=torch.int64)

    s1 = build_exact_topk16_stage1(
        variant,
        preload=use_pre,
        inject_race=inject_race_s1,
        drop_tie_idx=drop_tie_idx,
    )
    s2 = build_exact_topk16_stage2(
        num_shards,
        preload=use_pre,
        inject_race=inject_race_s2,
    )
    _run(
        s1,
        logits.data_ptr(),
        scr_vk.data_ptr(),
        scr_idx.data_ptr(),
        m,
        v,
        row_stride_elems,
        device=logits.device,
    )
    _run(
        s2,
        scr_vk.data_ptr(),
        scr_idx.data_ptr(),
        out_vals.data_ptr(),
        out_ids.data_ptr(),
        m,
        device=logits.device,
    )
    return out_vals, out_ids


def warm_up_mi355x_exact_topk16(
    device: torch.device | str = "cuda",
    *,
    variant: str = DEFAULT_VARIANT,
) -> int:
    """Precompile Stage 1 + Stage 2 once (0 late JIT across all M=1..32)."""
    dummy = torch.zeros((2, 1024), dtype=torch.bfloat16, device=device)
    mi355x_exact_topk16(dummy, _TOP_K, variant=variant)
    return 2
