# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""1-launch batched FlyDSL tree KV + hidden-state compaction for gfx950.

Collapses the 58 per-layer Triton `_compact` launches (52 target KV caches +
1 hidden_states + 5 DFlash2 aux_hidden_states) into a single HIP-graph-safe
FlyDSL dispatch (`glimmer_batched_tree_compact`).

Each thread owns 8 contiguous 16-bit elements (16 bytes = 1 `global_load_b128`
/ `global_store_b128`) across all accepted rows of one tensor (`blockIdx.y`),
loading every active row into VGPRs BEFORE issuing any store. Lanes 0..15
compute all 16 `(src_base, dst_base)` pointers in parallel into a 256-byte
wave-broadcast LDS table (0 bank conflicts, 0 spills), making the kernel
100% bit-exact even for arbitrary overlapping, non-monotonic, or cyclic slot
permutations.
"""

from collections import OrderedDict
from collections.abc import Sequence
from functools import cache

import torch

from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

_MAX_ROWS = 16
_THREADS = 256  # 4 waves = 2048 bf16/fp16 elements (4096 bytes) per WG
_ELEMS_PER_THREAD = 8
_TILE_COLS = _THREADS * _ELEMS_PER_THREAD  # 2048 elements/WG -> (4, 58) = 232 WGs
_DESC_CACHE_MAX = 16
_descriptor_cache: OrderedDict[tuple, tuple[torch.Tensor, int]] = OrderedDict()


@cache
def _fly():
    from types import SimpleNamespace

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir.dialects import llvm, scf
    from flydsl._mlir.ir import InsertionPoint, Type
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    def call(ty, name, *args):
        return llvm.call_intrinsic(ty, name, [fx.as_ir_value(a) for a in args], [], [])

    def uniform_i32(v):
        return fx.Int32(call(T.i32, "llvm.amdgcn.readfirstlane.i32", fx.Int32(v)))

    def ctpop_i32(v):
        return fx.Int32(call(T.i32, "llvm.ctpop.i32", fx.Int32(v)))

    def cttz_i32(v):
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32,
                "llvm.cttz.i32",
                [fx.as_ir_value(fx.Int32(v)), fx.as_ir_value(fx.Boolean(False))],
                [],
                [],
            )
        )

    def uniform_i64(v):
        v64 = fx.Int64(v)
        lo = uniform_i32(v64.to(fx.Int32))
        hi = uniform_i32(v64.shrui(fx.Int64(32)).to(fx.Int32))
        return (hi.to(fx.Int64) << fx.Int64(32)) | (
            lo.to(fx.Int64) & fx.Int64(0xFFFFFFFF)
        )

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        llvm=llvm,
        scf=scf,
        InsertionPoint=InsertionPoint,
        Type=Type,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        T=T,
        Vec=Vec,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        ctpop_i32=ctpop_i32,
        cttz_i32=cttz_i32,
    )


@cache
def build_batched_tree_compact(
    rows_i64: bool = True,
    explicit_slots: bool = False,
    preload: bool = False,
):
    """Build the 1-launch batched FlyDSL tree compaction kernel for gfx950.

    Descriptor row `tensor_idx = blockIdx.y` (8 x int64):
      0: data_ptr        (byte address of tensor storage)
      1: slots_ptr       (byte address of int64 slot mapping, or 0 for 2D tensor)
      2: page_stride     (elements per page, or 0 for 2D tensor)
      3: row_stride      (elements per token row within a page / 2D row stride)
      4: head_stride     (elements per KV head, or 0 for 2D tensor)
      5: head_width      (elements per KV head, or total_cols for 2D tensor)
      6: total_cols      (total 16-bit elements per token row)
      7: block_size      (tokens per page > 0 for paged KV, or 0 for 2D tensor)
    """
    f = _fly()
    fx, llvm, scf, T, Vec = f.fx, f.llvm, f.scf, f.T, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    kind = "slots" if explicit_slots else ("i64" if rows_i64 else "i32")
    name = f"glimmer_batched_tree_compact_{kind}"

    @fx.struct
    class Smem:
        # 16 x src_base (int64) + 16 x dst_base (int64) = 256 B wave-broadcast table
        bases: fx.Array[fx.Int64, 2 * _MAX_ROWS, 16]

    @f.flyc.kernel(name=name, known_block_size=[_THREADS, 1, 1])
    @kernargs_first(
        "p_table",
        "p_rows_or_src",
        "p_dst_or_count",
        "num_accepted_arg",
        force=preload,
    )
    def kernel(
        p_table: fx.Int64,
        p_rows_or_src: fx.Int64,
        p_dst_or_count: fx.Int64,
        num_accepted_arg: fx.Int32,
    ):
        ptr_g = f.Type.parse("!llvm.ptr<1>")
        ptr_s = f.Type.parse("!llvm.ptr<3>")
        vec4 = T.vec(4, T.i32)
        i32, i64 = fx.Int32, fx.Int64
        tid = fx.thread_idx.x
        tile = fx.block_idx.x
        layer = fx.block_idx.y

        def gload_i64(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return i64(llvm.LoadOp(T.i64, p, alignment=8).result)

        def sload_i64(addr):
            p = llvm.IntToPtrOp(ptr_s, fx.as_ir_value(addr)).result
            return i64(llvm.LoadOp(T.i64, p, alignment=8).result)

        def sstore_i64(val, addr):
            p = llvm.IntToPtrOp(ptr_s, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=8)

        def gload_i32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return i32(llvm.LoadOp(T.i32, p, alignment=4).result)

        def gload_i16(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return fx.Int16(llvm.LoadOp(T.i16, p, alignment=2).result)

        def gstore_i16(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=2)

        def gload_v4(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return llvm.LoadOp(vec4, p, alignment=4).result

        def gstore_v4(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=4)

        def if_v4(cond, addr):
            op = scf.IfOp(fx.as_ir_value(cond), [vec4], has_else=True)
            with f.InsertionPoint(op.then_block):
                scf.YieldOp([gload_v4(addr)])
            with f.InsertionPoint(op.else_block):
                scf.YieldOp([fx.as_ir_value(Vec.filled(4, 0, i32))])
            return op.results[0]

        def if_i64(cond, then_fn, else_val):
            op = scf.IfOp(fx.as_ir_value(cond), [T.i64], has_else=True)
            with f.InsertionPoint(op.then_block):
                scf.YieldOp([fx.as_ir_value(then_fn())])
            with f.InsertionPoint(op.else_block):
                scf.YieldOp([fx.as_ir_value(else_val)])
            return i64(op.results[0])

        # Load wave-uniform descriptor for this layer / tensor.
        desc_base = p_table + i64(layer) * i64(64)
        total_cols = f.uniform_i32(gload_i64(desc_base + i64(48)).to(i32))
        tile_col0 = tile * i32(_TILE_COLS)
        if tile_col0 < total_cols:
            # Determine number of rows to inspect (0..16), wave-uniform.
            n_raw = num_accepted_arg
            if const_expr(not explicit_slots):  # noqa: SIM102
                if p_dst_or_count != i64(0):
                    n_raw = f.uniform_i32(gload_i32(p_dst_or_count))
            n_rows = (n_raw < i32(0)).select(i32(0), n_raw)
            n_rows = (n_rows > i32(_MAX_ROWS)).select(i32(_MAX_ROWS), n_rows)

            if n_rows > i32(0):
                data_ptr = f.uniform_i64(gload_i64(desc_base))
                slots_ptr = f.uniform_i64(gload_i64(desc_base + i64(8)))
                page_stride = f.uniform_i64(gload_i64(desc_base + i64(16)))
                row_stride = f.uniform_i64(gload_i64(desc_base + i64(24)))
                head_stride = f.uniform_i64(gload_i64(desc_base + i64(32)))
                head_width = f.uniform_i32(gload_i64(desc_base + i64(40)).to(i32))
                block_size = f.uniform_i32(gload_i64(desc_base + i64(56)).to(i32))
                is_paged = block_size > i32(0)
                bs_safe = (is_paged).select(block_size, i32(1))
                is_pow2 = (bs_safe & (bs_safe - i32(1))) == i32(0)
                bs_shift = f.uniform_i32(f.cttz_i32(bs_safe))
                bs_mask = bs_safe - i32(1)

                # Lanes 0..15 compute all 16 (src_base, dst_base) pointers in
                # parallel ONCE into a 256-byte LDS broadcast table (0 bank
                # conflicts, 0 SGPR spills, tiny I-cache footprint).
                smem_ptr = fx.SharedAllocator().allocate(Smem).peek().bases.ptr
                lds_base = i32(fx.ptrtoint(smem_ptr))
                if tid < i32(_MAX_ROWS):
                    in_range = tid < n_rows
                    r_safe = in_range.select(tid, i32(0))
                    s_slot = i64(-1)
                    d_slot = i64(-1)
                    if const_expr(explicit_slots):
                        s_slot = gload_i64(p_rows_or_src + i64(r_safe) * i64(8))
                        d_slot = gload_i64(p_dst_or_count + i64(r_safe) * i64(8))
                    else:
                        if const_expr(rows_i64):
                            picked = gload_i64(p_rows_or_src + i64(r_safe) * i64(8))
                        else:
                            picked = gload_i32(p_rows_or_src + i64(r_safe) * i64(4)).to(
                                i64
                            )
                        if is_paged:
                            p_ok = in_range & (picked >= i64(0))
                            p_safe = p_ok.select(picked, i64(0))
                            s_slot = p_ok.select(
                                gload_i64(slots_ptr + p_safe * i64(8)),
                                i64(-1),
                            )
                            d_slot = gload_i64(slots_ptr + i64(r_safe) * i64(8))
                        else:
                            s_slot = picked
                            d_slot = i64(tid)
                    valid = (
                        in_range
                        & (s_slot >= i64(0))
                        & (d_slot >= i64(0))
                        & (s_slot != d_slot)
                    )
                    s_off = i64(0)
                    d_off = i64(0)
                    if is_paged:
                        s32 = (s_slot.to(i32) >= i32(0)).select(s_slot.to(i32), i32(0))
                        d32 = (d_slot.to(i32) >= i32(0)).select(d_slot.to(i32), i32(0))
                        s_pg = is_pow2.select(s32.shrui(bs_shift), s32 // bs_safe)
                        s_rm = is_pow2.select(s32 & bs_mask, s32 % bs_safe)
                        d_pg = is_pow2.select(d32.shrui(bs_shift), d32 // bs_safe)
                        d_rm = is_pow2.select(d32 & bs_mask, d32 % bs_safe)
                        s_off = i64(s_pg) * page_stride + i64(s_rm) * row_stride
                        d_off = i64(d_pg) * page_stride + i64(d_rm) * row_stride
                    else:
                        s_off = s_slot * row_stride
                        d_off = d_slot * row_stride
                    s_ptr = valid.select(data_ptr + s_off * i64(2), i64(0))
                    d_ptr = valid.select(data_ptr + d_off * i64(2), i64(0))
                    sstore_i64(s_ptr, lds_base + tid * i32(8))
                    sstore_i64(d_ptr, lds_base + (i32(_MAX_ROWS) + tid) * i32(8))
                fx.gpu.barrier()

                col = tile_col0 + tid * i32(_ELEMS_PER_THREAD)
                if col < total_cols:
                    within = col % head_width
                    vec_ok = ((col + i32(_ELEMS_PER_THREAD)) <= total_cols) & (
                        (within + i32(_ELEMS_PER_THREAD)) <= head_width
                    )
                    if vec_ok:
                        head_idx = col // head_width
                        col_byte = (i64(head_idx) * head_stride + i64(within)) * i64(2)
                        # Phase 1: load ALL active source rows before ANY store.
                        loaded = []
                        for r in range_constexpr(_MAX_ROWS):
                            sb = f.uniform_i64(sload_i64(lds_base + i32(r * 8)))
                            loaded.append(if_v4(sb != i64(0), sb + col_byte))
                        fx.rocdl.sched_barrier(0)
                        # Phase 2: store ALL active destination rows.
                        for r in range_constexpr(_MAX_ROWS):
                            db = f.uniform_i64(
                                sload_i64(lds_base + i32((_MAX_ROWS + r) * 8))
                            )
                            if db != i64(0):
                                gstore_v4(loaded[r], db + col_byte)
                    else:
                        # Runtime loop for scalar tail keeps code size minimal.
                        for e in range(_ELEMS_PER_THREAD):
                            ce = col + e
                            if ce < total_cols:
                                hi_e = ce // head_width
                                wi_e = ce % head_width
                                cb_e = (i64(hi_e) * head_stride + i64(wi_e)) * i64(2)
                                vals_e = []
                                for r in range_constexpr(_MAX_ROWS):
                                    sb = f.uniform_i64(sload_i64(lds_base + i32(r * 8)))
                                    op = scf.IfOp(
                                        fx.as_ir_value(sb != i64(0)),
                                        [T.i16],
                                        has_else=True,
                                    )
                                    with f.InsertionPoint(op.then_block):
                                        scf.YieldOp(
                                            [fx.as_ir_value(gload_i16(sb + cb_e))]
                                        )
                                    with f.InsertionPoint(op.else_block):
                                        scf.YieldOp([fx.as_ir_value(fx.Int16(0))])
                                    vals_e.append(fx.Int16(op.results[0]))
                                fx.rocdl.sched_barrier(0)
                                for r in range_constexpr(_MAX_ROWS):
                                    db = f.uniform_i64(
                                        sload_i64(lds_base + i32((_MAX_ROWS + r) * 8))
                                    )
                                    if db != i64(0):
                                        gstore_i16(vals_e[r], db + cb_e)

    @f.flyc.jit
    def launch(
        p_table: fx.Int64,
        p_rows_or_src: fx.Int64,
        p_dst_or_count: fx.Int64,
        num_accepted_arg: fx.Int32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_table=p_table,
            p_rows_or_src=p_rows_or_src,
            p_dst_or_count=p_dst_or_count,
            num_accepted_arg=num_accepted_arg,
        ).launch(grid=(grid_x, grid_y, 1), block=(_THREADS, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def _run(launch, *args) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    _run_compiled(launch, *args, torch.cuda.current_stream())


def build_descriptor_table(
    caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    hidden_states: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Build or retrieve a cached `[num_tensors, 8]` int64 device descriptor."""
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    for pages, slots in caches:
        page_stride, row_stride, head_stride, _ = pages.stride()
        head_width = pages.size(-1)
        total_cols = pages.size(2) * head_width
        rows.append(
            (
                pages.data_ptr(),
                slots.data_ptr() if slots is not None else 0,
                page_stride,
                row_stride,
                head_stride,
                head_width,
                total_cols,
                pages.size(1),
            )
        )
    for hidden in hidden_states:
        width = hidden.size(1)
        rows.append(
            (
                hidden.data_ptr(),
                0,
                0,
                hidden.stride(0),
                0,
                width,
                width,
                0,
            )
        )
    if not rows:
        return torch.empty((0, 8), dtype=torch.int64, device=device), 0
    key = (device, tuple(rows))
    cached = _descriptor_cache.get(key)
    if cached is not None:
        _descriptor_cache.move_to_end(key)
        return cached
    max_cols = max(r[6] for r in rows)
    host = torch.tensor(rows, dtype=torch.int64, device="cpu")
    table = host.to(device, non_blocking=False)
    res = (table, max_cols)
    _descriptor_cache[key] = res
    if len(_descriptor_cache) > _DESC_CACHE_MAX:
        _descriptor_cache.popitem(last=False)
    return res


def launch_table_compact(
    table: torch.Tensor,
    max_cols: int,
    accepted: torch.Tensor,
    count: torch.Tensor | None = None,
    *,
    num_rows: int = _MAX_ROWS,
) -> None:
    """Launch 1 batched FlyDSL compaction over a prebuilt descriptor table."""
    num_tensors = table.size(0)
    if num_tensors == 0 or max_cols == 0:
        return
    rows_i64 = accepted.dtype == torch.int64
    if not rows_i64 and accepted.dtype != torch.int32:
        accepted = accepted.to(torch.int32)
    grid_x = (max_cols + _TILE_COLS - 1) // _TILE_COLS
    _run(
        build_batched_tree_compact(
            rows_i64=rows_i64,
            explicit_slots=False,
            preload=preload_enabled(),
        ),
        table.data_ptr(),
        accepted.data_ptr(),
        count.data_ptr() if count is not None else 0,
        num_rows,
        grid_x,
        num_tensors,
    )


def batched_compact_tree(
    caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    hidden_states: torch.Tensor | None,
    aux_hidden_states: Sequence[torch.Tensor] | None,
    rows: torch.Tensor,
    count: torch.Tensor | None = None,
) -> bool:
    """Compact all KV caches + hidden + aux hidden states in 1 FlyDSL launch."""
    hiddens = [t for t in (hidden_states, *(aux_hidden_states or ())) if t is not None]
    if any(
        p.ndim != 4 or p.stride(-1) != 1 or p.element_size() != 2 for p, _ in caches
    ):
        return False
    if any(t.ndim != 2 or t.stride(-1) != 1 or t.element_size() != 2 for t in hiddens):
        return False
    if not caches and not hiddens:
        return True
    device = caches[0][0].device if caches else hiddens[0].device
    table, max_cols = build_descriptor_table(caches, hiddens, device)
    launch_table_compact(table, max_cols, rows, count, num_rows=rows.numel())
    return True


def batched_kv_compact_slots(
    table: torch.Tensor,
    max_cols: int,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    num_accepted: int,
) -> None:
    """Compact paged KV tensors with explicit int64 `(src_slots, dst_slots)`."""
    num_tensors = table.size(0)
    if num_tensors == 0 or max_cols == 0 or num_accepted <= 0:
        return
    grid_x = (max_cols + _TILE_COLS - 1) // _TILE_COLS
    _run(
        build_batched_tree_compact(
            rows_i64=True,
            explicit_slots=True,
            preload=preload_enabled(),
        ),
        table.data_ptr(),
        src_slots.data_ptr(),
        dst_slots.data_ptr(),
        num_accepted,
        grid_x,
        num_tensors,
    )


_STAGE_SCRATCH: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _stage_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    bufs = _STAGE_SCRATCH.get(device)
    if bufs is None:
        bufs = (
            torch.empty(_MAX_ROWS, dtype=torch.int64, device=device),
            torch.empty(_MAX_ROWS, dtype=torch.int32, device=device),
        )
        _STAGE_SCRATCH[device] = bufs
    return bufs


@cache
def build_tree_stage_restore(
    restore: bool = False,
    stage_ids: bool = False,
    preload: bool = False,
):
    """1-wave FlyDSL kernel replacing eager `rowwise_paths()` + stage/restore.

    Collapses the 19 eager PyTorch launches (`arange`, `lshift`, `bitwise_and`,
    `bitonicSortKVInPlace`, `cat`, `clone`, `copy_`) around FULL-graph tree
    replay into 1 stage launch before replay and 1 restore launch after replay.
    Writes all 16x17 int32 `paths` entries bit-identically to
    `DeviceDraftTree.rowwise_paths()` / `rowwise_graph_paths()`.
    """
    f = _fly()
    fx, llvm, T = f.fx, f.llvm, f.T
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    tag = f"{'restore' if restore else 'stage'}{'_ids' if stage_ids else ''}"
    name = f"glimmer_tree_{tag}"

    @f.flyc.kernel(name=name, known_block_size=[64, 1, 1])
    @kernargs_first(
        "p_tokens",
        "p_depths",
        "p_ancestors",
        "p_positions",
        "p_ids",
        "p_paths",
        "p_saved_pos",
        "p_saved_ids",
        force=preload,
    )
    def kernel(
        p_tokens: fx.Int64,
        p_depths: fx.Int64,
        p_ancestors: fx.Int64,
        p_positions: fx.Int64,
        p_ids: fx.Int64,
        p_paths: fx.Int64,
        p_saved_pos: fx.Int64,
        p_saved_ids: fx.Int64,
    ):
        ptr_g = f.Type.parse("!llvm.ptr<1>")
        i32, i64 = fx.Int32, fx.Int64
        tid = fx.thread_idx.x

        def gload_i64(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return i64(llvm.LoadOp(T.i64, p, alignment=8).result)

        def gstore_i64(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=8)

        def gload_i32(addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            return i32(llvm.LoadOp(T.i32, p, alignment=4).result)

        def gstore_i32(val, addr):
            p = llvm.IntToPtrOp(ptr_g, fx.as_ir_value(addr)).result
            llvm.StoreOp(fx.as_ir_value(val), p, alignment=4)

        if const_expr(restore):
            if tid < i32(_MAX_ROWS):
                gstore_i64(
                    gload_i64(p_saved_pos + i64(tid) * i64(8)),
                    p_positions + i64(tid) * i64(8),
                )
                if const_expr(stage_ids):
                    gstore_i32(
                        gload_i32(p_saved_ids + i64(tid) * i64(4)),
                        p_ids + i64(tid) * i64(4),
                    )
                row_base = p_paths + i64(tid) * i64(17 * 4)
                gstore_i32(tid, row_base)
                for j in range_constexpr(_MAX_ROWS):
                    gstore_i32(i32(j), row_base + i64((j + 1) * 4))
        else:
            # Load anchor base position BEFORE any lane updates positions.
            base_pos = f.uniform_i64(gload_i64(p_positions))
            if tid < i32(_MAX_ROWS):
                orig_pos = gload_i64(p_positions + i64(tid) * i64(8))
                depth_r = gload_i64(p_depths + i64(tid) * i64(8))
                anc_r = gload_i64(p_ancestors + i64(tid) * i64(8)).to(i32)
                orig_id = i32(0)
                tok_r = i32(0)
                if const_expr(stage_ids):
                    orig_id = gload_i32(p_ids + i64(tid) * i64(4))
                    tok_r = gload_i64(p_tokens + i64(tid) * i64(8)).to(i32)
                fx.rocdl.sched_barrier(0)
                gstore_i64(orig_pos, p_saved_pos + i64(tid) * i64(8))
                gstore_i64(base_pos + depth_r, p_positions + i64(tid) * i64(8))
                if const_expr(stage_ids):
                    gstore_i32(orig_id, p_saved_ids + i64(tid) * i64(4))
                    gstore_i32(tok_r, p_ids + i64(tid) * i64(4))
                row_base = p_paths + i64(tid) * i64(17 * 4)
                gstore_i32(depth_r.to(i32), row_base)
                total_vis = f.ctpop_i32(anc_r & i32(0xFFFF))
                for c in range_constexpr(_MAX_ROWS):
                    if (anc_r.shrui(i32(c)) & i32(1)) != i32(0):
                        rank_c = (
                            i32(0)
                            if const_expr(c == 0)
                            else f.ctpop_i32(anc_r & i32((1 << c) - 1))
                        )
                        gstore_i32(i32(c), row_base + i64(rank_c + i32(1)) * i64(4))
                for j in range_constexpr(_MAX_ROWS):
                    if i32(j) >= total_vis:
                        gstore_i32(i32(_MAX_ROWS), row_base + i64((j + 1) * 4))

    @f.flyc.jit
    def launch(
        p_tokens: fx.Int64,
        p_depths: fx.Int64,
        p_ancestors: fx.Int64,
        p_positions: fx.Int64,
        p_ids: fx.Int64,
        p_paths: fx.Int64,
        p_saved_pos: fx.Int64,
        p_saved_ids: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            p_tokens=p_tokens,
            p_depths=p_depths,
            p_ancestors=p_ancestors,
            p_positions=p_positions,
            p_ids=p_ids,
            p_paths=p_paths,
            p_saved_pos=p_saved_pos,
            p_saved_ids=p_saved_ids,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def stage_tree_graph_inputs(
    tree,
    positions: torch.Tensor,
    ids: torch.Tensor | None,
    paths: torch.Tensor,
    *,
    restore: bool = False,
    stage_ids: bool = False,
) -> bool:
    """Stage or restore FULL-graph tree positions/ids/paths in 1 FlyDSL launch."""
    if (
        positions.dtype != torch.int64
        or not positions.is_contiguous()
        or positions.numel() < _MAX_ROWS
        or paths.dtype != torch.int32
        or not paths.is_contiguous()
        or paths.numel() < _MAX_ROWS * 17
    ):
        return False
    if stage_ids and (
        ids is None
        or ids.dtype != torch.int32
        or not ids.is_contiguous()
        or ids.numel() < _MAX_ROWS
    ):
        return False
    if not restore and (
        tree.tokens.dtype != torch.int64
        or tree.depths.dtype != torch.int64
        or tree.ancestors.dtype != torch.int64
    ):
        return False
    saved_pos, saved_ids = _stage_scratch(positions.device)
    _run(
        build_tree_stage_restore(
            restore=restore,
            stage_ids=stage_ids,
            preload=preload_enabled(),
        ),
        tree.tokens.data_ptr(),
        tree.depths.data_ptr(),
        tree.ancestors.data_ptr(),
        positions.data_ptr(),
        ids.data_ptr() if (stage_ids and ids is not None) else 0,
        paths.data_ptr(),
        saved_pos.data_ptr(),
        saved_ids.data_ptr(),
    )
    return True


def warm_up_batched_compact(device: torch.device) -> None:
    """Precompile all batched-compact & tree stage/restore specializations."""
    pages = torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16, device=device)
    slots = torch.arange(16, dtype=torch.int64, device=device)
    hidden = torch.zeros((16, 6656), dtype=torch.bfloat16, device=device)
    count = torch.ones((1,), dtype=torch.int32, device=device)
    table, max_cols = build_descriptor_table([(pages, slots)], [hidden], device)
    for dtype in (torch.int64, torch.int32):
        rows = torch.arange(16, dtype=dtype, device=device)
        launch_table_compact(table, max_cols, rows, count)
    batched_kv_compact_slots(table, max_cols, slots, slots, 1)

    from types import SimpleNamespace

    dummy_tree = SimpleNamespace(
        tokens=torch.zeros(_MAX_ROWS, dtype=torch.int64, device=device),
        depths=torch.arange(_MAX_ROWS, dtype=torch.int64, device=device),
        ancestors=(1 << (torch.arange(_MAX_ROWS, dtype=torch.int64, device=device) + 1))
        - 1,
    )
    pos = torch.arange(_MAX_ROWS, dtype=torch.int64, device=device)
    ids = torch.arange(_MAX_ROWS, dtype=torch.int32, device=device)
    paths = torch.zeros((_MAX_ROWS, 17), dtype=torch.int32, device=device)
    for stage_ids in (False, True):
        stage_tree_graph_inputs(
            dummy_tree, pos, ids, paths, restore=False, stage_ids=stage_ids
        )
        stage_tree_graph_inputs(
            dummy_tree, pos, ids, paths, restore=True, stage_ids=stage_ids
        )
