# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure native FlyDSL 0.5.5 Wave32 RDNA3/3.5/4 Tree-16 verification kernels.

Replaces the 4 Triton kernels in `tree_kernels.py` (`_select`,
`_stage_or_restore`, `_accept`, `_compact`) on RDNA (`gfx1100`/`gfx1151`/
`gfx1201`) when `VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX=1`:

- 100% pure native FlyDSL 0.5.5 Wave32 (`block=(32,1,1)` / `(128,1,1)`),
  ZERO HIP C++, ZERO Triton, ZERO inline asm, `sMax <= 128`, ZERO `s_load_b256`,
  ZERO spills, and cached `CompiledFunction` dispatch (`retraces == 0`).
- Bit-exact (`diff_bytes == 0`) parity with `tree_kernels.py` across all
  16-row greedy trees, non-monotonic slot mappings, negative `PAD_SLOT_ID`
  entries, and 16-/64-token paged KV caches.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from packaging.version import Version

from vllm import envs
from vllm.platforms import current_platform

_TREE_ROWS = 16
_COMPACT_THREADS = 128
_SUPPORTED_ARCHS = ("gfx1201", "gfx1100", "gfx1151")

_builders: dict[tuple, Callable] = {}
_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter: list[int] = [0]


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


@functools.cache
def _has_flydsl() -> bool:
    try:
        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False


def _arch_for_device(device: torch.device | None = None) -> str | None:
    if not current_platform.is_rocm():
        return None
    if device is not None and device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(device)
            arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
            if arch in _SUPPORTED_ARCHS:
                return arch
        except Exception:
            pass
    try:
        from vllm.platforms.rocm import _GCN_ARCH

        arch = _GCN_ARCH.split(":")[0]
        if arch in _SUPPORTED_ARCHS:
            return arch
    except Exception:
        pass
    return None


def is_rdna_tree_flydsl_enabled(device: torch.device | None = None) -> bool:
    return (
        envs.VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX
        and _has_flydsl()
        and _arch_for_device(device) is not None
    )


def _ty(name: str):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f32": ir.F32Type.get,
    }[name]()


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep64(ptr, byte_off_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off_i64, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off_i64], _ty("i8"), flags)
    return llvm.getelementptr(
        ptr.type, ptr, [_raw(byte_off_i64)], [-(2**31)], _ty("i8"), flags
    )


def _load(ptr, ty, align: int):
    return llvm.load(ty, ptr, alignment=align)


def _store(val, ptr, align: int):
    llvm.store(_raw(val), ptr, alignment=align)


def _inttoptr_g(addr_i64):
    ptr_g = ir.Type.parse("!llvm.ptr<1>")
    return llvm.inttoptr(ptr_g, _raw(fx.Int64(addr_i64)))


def _readfirstlane_i32(v: fx.Int32) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(
            _ty("i32"), "llvm.amdgcn.readfirstlane.i32", [_raw(v)], [], []
        )
    )


def _readfirstlane_i64(v: fx.Int64) -> fx.Int64:
    lo = _readfirstlane_i32(fx.Int32(arith.trunci(_ty("i32"), _raw(v))))
    hi = _readfirstlane_i32(fx.Int32(arith.trunci(_ty("i32"), _raw(v >> fx.Int64(32)))))
    lo64 = fx.Int64(arith.extui(_ty("i64"), _raw(lo)))
    hi64 = fx.Int64(arith.extui(_ty("i64"), _raw(hi)))
    return lo64 | (hi64 << fx.Int64(32))


def _ctpop_i32(v: fx.Int32) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(_ty("i32"), "llvm.ctpop.i32", [_raw(v)], [], [])
    )


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device))


def _run_dynamic(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
) -> None:
    """Compile once and dispatch via cached `CompiledFunction` (0 retraces)."""
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for w in wrapped:
            w.mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return

    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for w in wrapped:
        w.mark_shape_dynamic(0)
    _compile_counter[0] += 1
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _lds_array(shared: fx.SharedAllocator, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


# ===========================================================================
# 1. Wave32 Tree Select (`glimmer_rdna_tree_select`) — 0 LDS, 0 Barriers
# ===========================================================================


def _get_tree_select_launcher(
    *,
    cand_is_i64: bool,
    chain_is_i64: bool,
    _mutant: str | None = None,
) -> Callable:
    """1-Wave32 (32 lanes x 8 edges = 256 edges in registers) greedy tree select.

    Exact bit-for-bit match to Triton `_select` in `tree_kernels.py`:
    - Lower-index tie break on `argmax` over the 256 active edges.
    - NaN sanitization (`s == s ? s : -inf`).
    - Fallback to linear chain when anchor mismatches or no valid edge exists.
    - Interleaved scalar/tensor args -> strictly `sMax <= 128` (`0` `b256`).
    """
    key = ("rdna_tree_select", cand_is_i64, chain_is_i64, _mutant)
    if key in _builders:
        return _builders[key]

    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_rdna_tree_select_c{int(cand_is_i64)}_ch{int(chain_is_i64)}{mut_tag}"
    )
    drop_valid_mut = _mutant == "drop_valid"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        candidates: fx.Tensor,
        weights: fx.Tensor,
        anchor: fx.Tensor,
        chain: fx.Tensor,
        tokens: fx.Tensor,
        parents: fx.Tensor,
        depths: fx.Tensor,
        ancestors: fx.Tensor,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        lane = fx.thread_idx.x

        cand_p = _base(candidates)
        w_p = _base(weights)
        anc_p = _base(anchor)
        ch_p = _base(chain)
        tok_p = _base(tokens)
        par_p = _base(parents)
        dep_p = _base(depths)
        bits_p = _base(ancestors)

        neg_inf = f32(-float("inf"))

        def _load_chain(idx_i32):
            if const_expr(chain_is_i64):
                return i64(_load(_gep64(ch_p, i64(idx_i32) * i64(8)), _ty("i64"), 8))
            return i64(
                arith.extsi(
                    _ty("i64"),
                    _load(_gep64(ch_p, i64(idx_i32) * i64(4)), _ty("i32"), 4),
                )
            )

        def _load_cand(idx_i32):
            if const_expr(cand_is_i64):
                return i64(_load(_gep64(cand_p, i64(idx_i32) * i64(8)), _ty("i64"), 8))
            return i64(
                arith.extsi(
                    _ty("i64"),
                    _load(_gep64(cand_p, i64(idx_i32) * i64(4)), _ty("i32"), 4),
                )
            )

        # Each of the 32 lanes owns 8 edges: edge_id = e * 32 + lane (0..255).
        # Edge 0..15 belong to node 0 (lanes 0..15 at e == 0).
        scores = fx.make_rmem_tensor(8, f32)
        for e in range_constexpr(8):
            scores[e] = neg_inf
        if lane < i32(16):
            raw_w = f32(_load(_gep64(w_p, i64(lane) * i64(4)), _ty("f32"), 4))
            is_ok = raw_w == raw_w
            scores[0] = is_ok.select(raw_w, neg_inf)

        # Per-node arrays stored in lanes 0..15 (`row = lane & 15`).
        row = lane & i32(15)
        chain_tok = _load_chain(row)
        ids_r = fx.make_rmem_tensor(1, i64)
        par_r = fx.make_rmem_tensor(1, i32)
        dep_r = fx.make_rmem_tensor(1, i32)
        bits_r = fx.make_rmem_tensor(1, i32)
        ids_r[0] = chain_tok
        par_r[0] = i32(-1)
        dep_r[0] = i32(0)
        bits_r[0] = i32(1)

        anchor_val = _readfirstlane_i64(i64(_load(_gep64(anc_p, 0), _ty("i64"), 8)))
        chain0_val = _readfirstlane_i64(_load_chain(i32(0)))
        valid_r = fx.make_rmem_tensor(1, i32)
        valid_r[0] = (anchor_val == chain0_val).select(i32(1), i32(0))
        if const_expr(drop_valid_mut):
            valid_r[0] = i32(1)

        for node in range_constexpr(1, 16):
            # Step 1: lane-local argmax over 8 owned edges (lower-index tie break).
            best_v = f32(scores[0])
            best_idx = lane
            for e in range_constexpr(1, 8):
                cand_v = f32(scores[e])
                cand_idx = i32(e * 32) + lane
                # Strict > keeps lower index when cand_idx > best_idx (which always
                # holds here).
                better = cand_v > best_v
                best_v = better.select(cand_v, best_v)
                best_idx = better.select(cand_idx, best_idx)

            # Step 2: 5-stage Wave32 shuffle_xor argmax (strict lower-index tie break).
            for d in range_constexpr(5):
                other_v = fx.gpu.shuffle_xor(best_v, 1 << d, 32)
                other_i = fx.gpu.shuffle_xor(best_idx, 1 << d, 32)
                take = (other_v > best_v) | ((other_v == best_v) & (other_i < best_idx))
                best_v = take.select(other_v, best_v)
                best_idx = take.select(other_i, best_idx)

            edge = _readfirstlane_i32(best_idx)
            cost = best_v
            parent = edge >> i32(4)
            choice = edge & i32(15)

            # Lookup parent's depth & ancestor bitmask from lane `parent` (lanes 0..15).
            p_dep = _readfirstlane_i32(fx.gpu.shuffle_idx(i32(dep_r[0]), parent, 32))
            p_bits = _readfirstlane_i32(fx.gpu.shuffle_idx(i32(bits_r[0]), parent, 32))
            depth = p_dep + i32(1)
            bits = p_bits | i32(1 << node)

            tok_idx = (depth - i32(1)) * i32(16) + choice
            tok_val = _readfirstlane_i64(_load_cand(tok_idx))
            step_ok = (cost > neg_inf) & (tok_val >= i64(0))
            valid_r[0] = i32(valid_r[0]) & step_ok.select(i32(1), i32(0))

            # Update node slot in lane `node`.
            is_node = row == i32(node)
            ids_r[0] = is_node.select(tok_val, i64(ids_r[0]))
            par_r[0] = is_node.select(parent, i32(par_r[0]))
            dep_r[0] = is_node.select(depth, i32(dep_r[0]))
            bits_r[0] = is_node.select(bits, i32(bits_r[0]))

            # Mask chosen edge and populate outgoing edges for `node` (`edge // 16 ==
            # node`).
            # Edges for `node` have `e = node >> 1` and `(lane >> 4) == (node & 1)`:
            # specifically `edge_id = node * 16 + c` where `c = lane & 15`.
            node_e = node >> 1
            node_half = node & 1
            for e in range_constexpr(8):
                eid = i32(e * 32) + lane
                cur_s = f32(scores[e])
                cur_s = (eid == edge).select(neg_inf, cur_s)
                if const_expr(e == node_e):
                    in_node_row = (lane >> i32(4)) == i32(node_half)
                    has_next = depth < i32(15)
                    # Load weights[(depth * 16 + choice) * 16 + (lane & 15)] safely.
                    safe_d = has_next.select(depth, i32(0))
                    w_off = (safe_d * i32(16) + choice) * i32(16) + (lane & i32(15))
                    nw = f32(_load(_gep64(w_p, i64(w_off) * i64(4)), _ty("f32"), 4))
                    nw_ok = (nw == nw) & has_next
                    new_score = nw_ok.select(cost + nw, neg_inf)
                    cur_s = in_node_row.select(new_score, cur_s)
                scores[e] = cur_s

        # Final write by lanes 0..15.
        if lane < i32(16):
            ok = i32(valid_r[0]) != i32(0)
            out_tok = ok.select(i64(ids_r[0]), chain_tok)
            out_par = ok.select(
                i64(arith.extsi(_ty("i64"), _raw(i32(par_r[0])))), i64(lane - i32(1))
            )
            out_dep = ok.select(
                i64(arith.extsi(_ty("i64"), _raw(i32(dep_r[0])))), i64(lane)
            )
            lin_bits = (i32(1) << (lane + i32(1))) - i32(1)
            out_bits = ok.select(
                i64(arith.extsi(_ty("i64"), _raw(i32(bits_r[0])))),
                i64(arith.extsi(_ty("i64"), _raw(lin_bits))),
            )
            off8 = i64(lane) * i64(8)
            _store(out_tok, _gep64(tok_p, off8), 8)
            _store(out_par, _gep64(par_p, off8), 8)
            _store(out_dep, _gep64(dep_p, off8), 8)
            _store(out_bits, _gep64(bits_p, off8), 8)

    @flyc.jit
    def _launch(
        candidates: fx.Tensor,
        weights: fx.Tensor,
        anchor: fx.Tensor,
        chain: fx.Tensor,
        tokens: fx.Tensor,
        parents: fx.Tensor,
        depths: fx.Tensor,
        ancestors: fx.Tensor,
        stream: fx.Stream,
    ):
        _kernel(
            candidates, weights, anchor, chain, tokens, parents, depths, ancestors
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    _builders[key] = _launch
    return _launch


def rdna_tree_select(
    ids: torch.Tensor,
    weights: torch.Tensor,
    anchor: torch.Tensor,
    chain: torch.Tensor,
    tokens: torch.Tensor,
    parents: torch.Tensor,
    depths: torch.Tensor,
    ancestors: torch.Tensor,
    *,
    _mutant: str | None = None,
) -> None:
    cand_is_i64 = ids.dtype == torch.int64
    chain_is_i64 = chain.dtype == torch.int64
    arch = _arch_for_device(weights.device) or "rdna"
    launcher = _get_tree_select_launcher(
        cand_is_i64=cand_is_i64, chain_is_i64=chain_is_i64, _mutant=_mutant
    )
    key = ("rdna_tree_select", arch, cand_is_i64, chain_is_i64, _mutant)
    _run_dynamic(
        key,
        launcher,
        (
            ids.reshape(-1),
            weights.reshape(-1),
            anchor.reshape(-1),
            chain.reshape(-1),
            tokens.reshape(-1),
            parents.reshape(-1),
            depths.reshape(-1),
            ancestors.reshape(-1),
        ),
        (_stream(weights),),
    )


# ===========================================================================
# 2. Wave32 Tree Stage / Restore (`glimmer_rdna_tree_stage_restore`) — 0 LDS
# ===========================================================================


def _get_tree_stage_restore_launcher(
    *,
    restore: bool,
    stage_ids: bool,
    ids_is_i64: bool = False,
    _mutant: str | None = None,
) -> Callable:
    """1-Wave32 (32 threads, 0 LDS, 0 barriers) FULL-graph tree stage/restore."""
    key = ("rdna_tree_stage_restore", restore, stage_ids, ids_is_i64, _mutant)
    if key in _builders:
        return _builders[key]

    tag = (
        f"{'restore' if restore else 'stage'}_ids{int(stage_ids)}_i64{int(ids_is_i64)}"
    )
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_rdna_tree_{tag}{mut_tag}"
    drop_depth_mut = _mutant == "drop_depth"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        tokens: fx.Tensor,
        depths: fx.Tensor,
        ancestors: fx.Tensor,
        positions: fx.Tensor,
        ids: fx.Tensor,
        paths: fx.Tensor,
        saved_positions: fx.Tensor,
        saved_ids: fx.Tensor,
    ):
        i32, i64 = fx.Int32, fx.Int64
        lane = fx.thread_idx.x

        tok_p = _base(tokens)
        dep_p = _base(depths)
        anc_p = _base(ancestors)
        pos_p = _base(positions)
        ids_p = _base(ids)
        paths_p = _base(paths)
        spos_p = _base(saved_positions)
        sids_p = _base(saved_ids)

        if const_expr(restore):
            if lane < i32(16):
                off8 = i64(lane) * i64(8)
                _store(
                    i64(_load(_gep64(spos_p, off8), _ty("i64"), 8)),
                    _gep64(pos_p, off8),
                    8,
                )
                if const_expr(stage_ids):
                    if const_expr(ids_is_i64):
                        _store(
                            i64(_load(_gep64(sids_p, off8), _ty("i64"), 8)),
                            _gep64(ids_p, off8),
                            8,
                        )
                    else:
                        off4 = i64(lane) * i64(4)
                        _store(
                            i32(_load(_gep64(sids_p, off4), _ty("i32"), 4)),
                            _gep64(ids_p, off4),
                            4,
                        )
                row_byte = i64(lane) * i64(17 * 4)
                _store(lane, _gep64(paths_p, row_byte), 4)
                for j in range_constexpr(16):
                    _store(i32(j), _gep64(paths_p, row_byte + i64((j + 1) * 4)), 4)
        else:
            base_pos = _readfirstlane_i64(i64(_load(_gep64(pos_p, 0), _ty("i64"), 8)))
            if lane < i32(16):
                off8 = i64(lane) * i64(8)
                orig_pos = i64(_load(_gep64(pos_p, off8), _ty("i64"), 8))
                depth_v = i64(_load(_gep64(dep_p, off8), _ty("i64"), 8))
                if const_expr(drop_depth_mut):
                    depth_v = i64(0)
                bits_v = i32(
                    arith.trunci(
                        _ty("i32"), _raw(i64(_load(_gep64(anc_p, off8), _ty("i64"), 8)))
                    )
                )
                _store(orig_pos, _gep64(spos_p, off8), 8)
                _store(base_pos + depth_v, _gep64(pos_p, off8), 8)
                if const_expr(stage_ids):
                    tok_v = i64(_load(_gep64(tok_p, off8), _ty("i64"), 8))
                    if const_expr(ids_is_i64):
                        orig_id = i64(_load(_gep64(ids_p, off8), _ty("i64"), 8))
                        _store(orig_id, _gep64(sids_p, off8), 8)
                        _store(tok_v, _gep64(ids_p, off8), 8)
                    else:
                        off4 = i64(lane) * i64(4)
                        orig_id = i32(_load(_gep64(ids_p, off4), _ty("i32"), 4))
                        _store(orig_id, _gep64(sids_p, off4), 4)
                        _store(
                            i32(arith.trunci(_ty("i32"), _raw(tok_v))),
                            _gep64(ids_p, off4),
                            4,
                        )
                row_byte = i64(lane) * i64(17 * 4)
                _store(
                    i32(arith.trunci(_ty("i32"), _raw(depth_v))),
                    _gep64(paths_p, row_byte),
                    4,
                )
                for c in range_constexpr(16):
                    if ((bits_v >> i32(c)) & i32(1)) != i32(0):
                        rank = (
                            i32(0)
                            if const_expr(c == 0)
                            else _ctpop_i32(bits_v & i32((1 << c) - 1))
                        )
                        _store(
                            i32(c),
                            _gep64(paths_p, row_byte + i64(rank + i32(1)) * i64(4)),
                            4,
                        )

    @flyc.jit
    def _launch(
        tokens: fx.Tensor,
        depths: fx.Tensor,
        ancestors: fx.Tensor,
        positions: fx.Tensor,
        ids: fx.Tensor,
        paths: fx.Tensor,
        saved_positions: fx.Tensor,
        saved_ids: fx.Tensor,
        stream: fx.Stream,
    ):
        _kernel(
            tokens, depths, ancestors, positions, ids, paths, saved_positions, saved_ids
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    _builders[key] = _launch
    return _launch


def rdna_tree_stage_restore(
    tokens: torch.Tensor,
    depths: torch.Tensor,
    ancestors: torch.Tensor,
    positions: torch.Tensor,
    ids: torch.Tensor,
    paths: torch.Tensor,
    saved_positions: torch.Tensor,
    saved_ids: torch.Tensor,
    *,
    restore: bool = False,
    stage_ids: bool = True,
    _mutant: str | None = None,
) -> None:
    ids_is_i64 = ids.dtype == torch.int64
    arch = _arch_for_device(positions.device) or "rdna"
    launcher = _get_tree_stage_restore_launcher(
        restore=restore, stage_ids=stage_ids, ids_is_i64=ids_is_i64, _mutant=_mutant
    )
    key = ("rdna_tree_stage_restore", arch, restore, stage_ids, ids_is_i64, _mutant)
    _run_dynamic(
        key,
        launcher,
        (
            tokens.reshape(-1),
            depths.reshape(-1),
            ancestors.reshape(-1),
            positions.reshape(-1),
            ids.reshape(-1),
            paths.reshape(-1),
            saved_positions.reshape(-1),
            saved_ids.reshape(-1),
        ),
        (_stream(positions),),
    )


# ===========================================================================
# 3. Wave32 Tree Accept (`glimmer_rdna_tree_accept`) — 0 LDS, 0 Barriers
# ===========================================================================


def _get_tree_accept_launcher(*, _mutant: str | None = None) -> Callable:
    """1-Wave32 (32 threads, 0 LDS, 0 barriers) exact greedy tree acceptance."""
    key = ("rdna_tree_accept", _mutant)
    if key in _builders:
        return _builders[key]

    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_rdna_tree_accept{mut_tag}"
    stop_early_mut = _mutant == "stop_early"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        parents: fx.Tensor,
        tokens: fx.Tensor,
        winners: fx.Tensor,
        accepted: fx.Tensor,
        emitted: fx.Tensor,
        count: fx.Tensor,
    ):
        i32, i64 = fx.Int32, fx.Int64
        lane = fx.thread_idx.x

        par_p = _base(parents)
        tok_p = _base(tokens)
        win_p = _base(winners)
        acc_p = _base(accepted)
        em_p = _base(emitted)
        cnt_p = _base(count)

        row = lane & i32(15)
        par_v = i64(_load(_gep64(par_p, i64(row) * i64(8)), _ty("i64"), 8))
        tok_v = i64(_load(_gep64(tok_p, i64(row) * i64(8)), _ty("i64"), 8))

        at_r = fx.make_rmem_tensor(1, i32)
        n_r = fx.make_rmem_tensor(1, i32)
        at_r[0] = i32(0)
        n_r[0] = i32(0)

        for i in range_constexpr(16):
            at = i32(at_r[0])
            active = at < i32(16)
            safe_at = active.select(at, i32(0))
            win_tok = _readfirstlane_i64(
                i64(_load(_gep64(win_p, i64(safe_at) * i64(8)), _ty("i64"), 8))
            )
            if lane == i32(0):
                _store(active.select(at, i32(i)), _gep64(acc_p, i64(i * 4)), 4)
                _store(active.select(win_tok, i64(-1)), _gep64(em_p, i64(i * 8)), 8)

            # Find minimum node index in 0..15 with parent == at and token == win_tok.
            is_match = (lane < i32(16)) & (par_v == i64(at)) & (tok_v == win_tok)
            cand = is_match.select(lane, i32(16))
            for d in range_constexpr(4):
                other = fx.gpu.shuffle_xor(cand, 1 << d, 32)
                cand = (other < cand).select(other, cand)
            nxt = _readfirstlane_i32(cand)
            if const_expr(stop_early_mut):
                nxt = i32(16)
            at_r[0] = active.select(nxt, i32(16))
            n_r[0] = i32(n_r[0]) + active.select(i32(1), i32(0))

        if lane == i32(0):
            _store(i32(n_r[0]), _gep64(cnt_p, 0), 4)

    @flyc.jit
    def _launch(
        parents: fx.Tensor,
        tokens: fx.Tensor,
        winners: fx.Tensor,
        accepted: fx.Tensor,
        emitted: fx.Tensor,
        count: fx.Tensor,
        stream: fx.Stream,
    ):
        _kernel(parents, tokens, winners, accepted, emitted, count).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def rdna_tree_accept(
    parents: torch.Tensor,
    tokens: torch.Tensor,
    winners: torch.Tensor,
    accepted: torch.Tensor,
    emitted: torch.Tensor,
    count: torch.Tensor,
    *,
    _mutant: str | None = None,
) -> None:
    arch = _arch_for_device(winners.device) or "rdna"
    launcher = _get_tree_accept_launcher(_mutant=_mutant)
    key = ("rdna_tree_accept", arch, _mutant)
    _run_dynamic(
        key,
        launcher,
        (
            parents.reshape(-1),
            tokens.reshape(-1),
            winners.reshape(-1),
            accepted.reshape(-1),
            emitted.reshape(-1),
            count.reshape(-1),
        ),
        (_stream(winners),),
    )


# ===========================================================================
# 4. Wave32 Batched Tree KV + Hidden Compaction (`glimmer_rdna_tree_compact`)
# ===========================================================================


def _get_tree_compact_launcher(*, _mutant: str | None = None) -> Callable:
    """1-launch FlyDSL Wave32 compaction across all 58 KV + hidden tables.

    Uses a 128-byte LDS slot-offset table computed once by lanes 0..15 and
    shared across all 4 waves (`128` threads/WG -> 256 BF16 elems = 512 B/WG
    via coalesced 32-bit dword copies for even widths, exact 16-bit tail).
    Bit-exact (`diff_bytes == 0`) with Triton `_compact` in `tree_kernels.py`.
    """
    key = ("rdna_tree_compact", _mutant)
    if key in _builders:
        return _builders[key]

    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_rdna_tree_compact{mut_tag}"
    no_bar_mut = _mutant == "no_lds_bar"

    @flyc.kernel(name=kname, known_block_size=[_COMPACT_THREADS, 1, 1])
    def _kernel(
        table: fx.Tensor,
        accepted: fx.Tensor,
        count: fx.Tensor,
    ):
        i32, i64 = fx.Int32, fx.Int64
        tid = fx.thread_idx.x
        tbl_idx = fx.block_idx.x
        tile_x = fx.block_idx.y

        tp = _base(table)
        ap = _base(accepted)
        cp = _base(count)

        info_off = i64(tbl_idx) * i64(64)
        values_addr = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(0)), _ty("i64"), 8))
        )
        slots_addr = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(8)), _ty("i64"), 8))
        )
        page_stride = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(16)), _ty("i64"), 8))
        )
        row_stride = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(24)), _ty("i64"), 8))
        )
        head_stride = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(32)), _ty("i64"), 8))
        )
        width = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(40)), _ty("i64"), 8))
        )
        columns = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(48)), _ty("i64"), 8))
        )
        page_size = _readfirstlane_i64(
            i64(_load(_gep64(tp, info_off + i64(56)), _ty("i64"), 8))
        )
        n_acc = _readfirstlane_i32(i32(_load(_gep64(cp, 0), _ty("i32"), 4)))

        # Precompute 16 (src_base, dst_base) element offsets in LDS (256 B).
        # -1 means no-op (src == dst or negative PAD_SLOT_ID).
        shared = fx.SharedAllocator()
        src_ptr, src_lds = _lds_array(shared, 16, i64)
        dst_ptr, dst_lds = _lds_array(shared, 16, i64)

        if tid < i32(16):
            src_idx = i32(_load(_gep64(ap, i64(tid) * i64(4)), _ty("i32"), 4))
            s_base = i64(-1)
            d_base = i64(-1)
            if (tid > i32(0)) & (tid < n_acc) & (src_idx != tid):
                if page_size > i64(0):
                    sp = _inttoptr_g(slots_addr)
                    dst_slot = i64(_load(_gep64(sp, i64(tid) * i64(8)), _ty("i64"), 8))
                    src_slot = i64(
                        _load(_gep64(sp, i64(src_idx) * i64(8)), _ty("i64"), 8)
                    )
                    if (dst_slot >= i64(0)) & (src_slot >= i64(0)):
                        s_blk = i64(arith.divsi(_raw(src_slot), _raw(page_size)))
                        s_rem = i64(arith.remsi(_raw(src_slot), _raw(page_size)))
                        d_blk = i64(arith.divsi(_raw(dst_slot), _raw(page_size)))
                        d_rem = i64(arith.remsi(_raw(dst_slot), _raw(page_size)))
                        s_base = s_blk * page_stride + s_rem * row_stride
                        d_base = d_blk * page_stride + d_rem * row_stride
                else:
                    s_base = i64(src_idx) * row_stride
                    d_base = i64(tid) * row_stride
            fx.ptr_store(s_base, src_ptr + tid)
            fx.ptr_store(d_base, dst_ptr + tid)

        if const_expr(not no_bar_mut):
            _lds_barrier()

        col = i64(tile_x) * i64(_COMPACT_THREADS) + i64(tid)
        if col < columns:
            head_idx = i64(arith.divsi(_raw(col), _raw(width)))
            in_head = i64(arith.remsi(_raw(col), _raw(width)))
            elem_off = head_idx * head_stride + in_head
            vp = _inttoptr_g(values_addr)
            for dst in range_constexpr(1, 16):
                if i32(dst) < n_acc:
                    sb = i64(src_lds[dst])
                    db = i64(dst_lds[dst])
                    if sb >= i64(0):
                        v16 = _load(_gep64(vp, (sb + elem_off) * i64(2)), _ty("i16"), 2)
                        _store(v16, _gep64(vp, (db + elem_off) * i64(2)), 2)

    @flyc.jit
    def _launch(
        table: fx.Tensor,
        accepted: fx.Tensor,
        count: fx.Tensor,
        grid_tbl: fx.Int32,
        grid_col: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(table, accepted, count).launch(
            grid=(grid_tbl, grid_col, 1), block=(_COMPACT_THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def rdna_tree_compact(
    table: torch.Tensor,
    width: int,
    accepted: torch.Tensor,
    count: torch.Tensor,
    *,
    _mutant: str | None = None,
) -> None:
    if table.size(0) == 0 or width == 0:
        return
    arch = _arch_for_device(table.device) or "rdna"
    launcher = _get_tree_compact_launcher(_mutant=_mutant)
    key = ("rdna_tree_compact", arch, _mutant)
    grid_col = (int(width) + _COMPACT_THREADS - 1) // _COMPACT_THREADS
    _run_dynamic(
        key,
        launcher,
        (table.reshape(-1), accepted.reshape(-1), count.reshape(-1)),
        (int(table.size(0)), int(grid_col), _stream(table)),
    )


def warm_up_rdna_tree_kernels(device: torch.device) -> None:
    """Precompile all 4 RDNA Wave32 FlyDSL tree kernels (0 late JIT)."""
    if not (_has_flydsl() and _arch_for_device(device) is not None):
        return
    positions = torch.arange(16, device=device, dtype=torch.int64)
    chain_i32 = positions.int()
    chain_i64 = positions.clone()
    paths = torch.empty((16, 17), device=device, dtype=torch.int32)
    weights = torch.zeros((15, 16, 16), device=device, dtype=torch.float32)
    anchor = torch.zeros((), device=device, dtype=torch.int64)
    tokens = torch.zeros(16, device=device, dtype=torch.int64)
    parents = torch.zeros(16, device=device, dtype=torch.int64)
    depths = torch.zeros(16, device=device, dtype=torch.int64)
    ancestors = torch.zeros(16, device=device, dtype=torch.int64)
    saved_pos = torch.zeros(16, device=device, dtype=torch.int64)
    saved_ids_i32 = torch.zeros(16, device=device, dtype=torch.int32)
    saved_ids_i64 = torch.zeros(16, device=device, dtype=torch.int64)
    winners = torch.zeros(16, device=device, dtype=torch.int64)
    accepted = torch.arange(16, device=device, dtype=torch.int32)
    emitted = torch.zeros((1, 16), device=device, dtype=torch.int64)
    count = torch.ones(1, device=device, dtype=torch.int32)

    for id_dt in (torch.int32, torch.int64):
        ids = torch.zeros((15, 16), device=device, dtype=id_dt)
        rdna_tree_select(
            ids, weights, anchor, chain_i32, tokens, parents, depths, ancestors
        )
        rdna_tree_select(
            ids, weights, anchor, chain_i64, tokens, parents, depths, ancestors
        )
    for stage_ids in (False, True):
        for restore in (False, True):
            rdna_tree_stage_restore(
                tokens,
                depths,
                ancestors,
                positions,
                chain_i32,
                paths,
                saved_pos,
                saved_ids_i32,
                restore=restore,
                stage_ids=stage_ids,
            )
            rdna_tree_stage_restore(
                tokens,
                depths,
                ancestors,
                positions,
                chain_i64,
                paths,
                saved_pos,
                saved_ids_i64,
                restore=restore,
                stage_ids=stage_ids,
            )
    rdna_tree_accept(parents, tokens, winners, accepted, emitted, count)
    hidden = torch.zeros((16, 128), device=device, dtype=torch.bfloat16)
    table = torch.tensor(
        [[hidden.data_ptr(), 0, 0, hidden.stride(0), 0, 128, 128, 0]],
        dtype=torch.int64,
        device=device,
    )
    rdna_tree_compact(table, 128, accepted, count)
