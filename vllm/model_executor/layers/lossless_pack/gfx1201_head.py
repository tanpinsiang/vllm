# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1201 lossless bf16x12 compressed target head matching rdna_bf16_wmma.

Packs only the 131072 x 3072 BF16 ParallelLMHead weight on each gfx1201 rank
using the existing lossless bf16x12 format (`dense_escapes=True` so the dense
weight stays intact for prefill, escapes, and in-place reloads without changing
HIP graph buffer addresses). Decodes directly into the incumbent gfx1201 wave32
BF16 WMMA reduction order (`BK=128, STAGGER=24, WAVES_K=1`) for bit-identical
FP32 logits across M=1..4.
"""

import functools
import weakref
from typing import NamedTuple

import torch

from vllm import envs
from vllm.logger import init_logger

from .format import BLOCK, PackedWeight, encode

logger = init_logger(__name__)

_TARGET_HEAD_SHAPE = (131072, 3072)
_TARGET_STAGGER = 24
_VERIFY_ROWS = (1, 2, 3, 4)
# Keep at least 1.5 GiB free after packing so KV cache, HIP graphs, and
# runtime workspaces have headroom on 32 GiB R9700 cards.
_MIN_HEADROOM_BYTES = 1536 * 1024 * 1024

# gfx12 temporal hints:
#   TH_LOAD_NT (1) for aligned 384B (3 x 128B) BK=256 tiles and 768B e preload.
#   TH_LOAD_RT_NT (5) for odd-tile 192B (1.5 x 128B) prologue/epilogue halves
#   so the straddled 128B line stays in L0/L1/L2 without polluting MALL.
_TH_LOAD_NT = 1
_TH_LOAD_RT_NT = 5


class _HeadEntry(NamedTuple):
    owner: weakref.ref
    packed: PackedWeight
    verified: frozenset[int]


_PACKED_HEAD: dict[tuple[int, int, int, int], _HeadEntry] = {}


def _key(w: torch.Tensor) -> tuple[int, int, int, int]:
    return (w.data_ptr(), w.size(0), w.size(1), w.stride(0))


def _register(w: torch.Tensor, pw: PackedWeight, verified: frozenset[int]) -> None:
    key = _key(w)

    def drop(ref: weakref.ref) -> None:
        if key in _PACKED_HEAD and _PACKED_HEAD[key].owner is ref:
            del _PACKED_HEAD[key]

    _PACKED_HEAD[key] = _HeadEntry(weakref.ref(w, drop), pw, verified)


def _lookup(w: torch.Tensor) -> _HeadEntry | None:
    if not _PACKED_HEAD or w.ndim != 2 or w.stride(1) != 1:
        return None
    entry = _PACKED_HEAD.get(_key(w))
    if entry is None:
        return None
    src = entry.owner()
    return entry if src is not None and src.data_ptr() == w.data_ptr() else None


def _has_memory_for_packed_head(
    device: torch.device,
    packed_bytes: int,
    headroom_bytes: int = _MIN_HEADROOM_BYTES,
) -> bool:
    """Check free device memory before allocating the packed duplicate."""
    from vllm.utils.mem_utils import device_memory_info

    required = packed_bytes + headroom_bytes
    available, total = device_memory_info(device)
    allocated = torch.accelerator.memory_allocated(device)
    free_bytes = min(available, total - allocated)
    if free_bytes < required and torch.accelerator.is_available():
        torch.accelerator.empty_cache()
        available, total = device_memory_info(device)
        allocated = torch.accelerator.memory_allocated(device)
        free_bytes = min(available, total - allocated)
    if free_bytes < required:
        logger.warning(
            "Skipping gfx1201 packed target head: need %.3f GiB free "
            "(%.3f GiB packed + %.3f GiB headroom), have %.3f GiB "
            "(available=%.3f GiB, unallocated=%.3f GiB)",
            required / (1 << 30),
            packed_bytes / (1 << 30),
            headroom_bytes / (1 << 30),
            free_bytes / (1 << 30),
            available / (1 << 30),
            (total - allocated) / (1 << 30),
        )
        return False
    return True


def _is_target_head_module(module: torch.nn.Module) -> bool:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    if not isinstance(module, ParallelLMHead):
        return False
    qm = getattr(module, "quant_method", None)
    if not isinstance(qm, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)):
        return False
    if getattr(module, "bias", None) is not None:
        return False
    w = getattr(module, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.ndim == 2
        and w.dtype == torch.bfloat16
        and w.shape == _TARGET_HEAD_SHAPE
        and w.is_contiguous()
    )


@functools.cache
def _build_packed_head_wmma(
    M: int,
    N: int,
    K: int,
    STAGGER: int = _TARGET_STAGGER,
):
    """Build gfx1201 wave32 packed bf16x12 -> FP32 WMMA kernel.

    Preserves the exact K traversal and 16x16x16 WMMA accumulation order of
    `rdna_bf16_wmma.py` (`BK=128, STAGGER=24, WAVES_K=1, HEAD=True`):
      - Preloads the 16 x (K/64) = 768 B block-exponent tile once into LDS via
        coalesced 128B-aligned non-temporal loads (eliminating per-step DRAM
        re-fetches of `e`).
      - Streams aligned BK=256 (384 B = 3 x 128B) packed tiles through 16x100
        dwords of LDS (0 bank conflicts on both ds_store_b128 and LDS reads).
      - Handles odd-staggered tiles via a 128-col prologue and overlapped
        128-col epilogue so every tile executes the exact same 24-step cyclic
        order as incumbent WMMA.
      - Pins escape-load waits inside the cold `if is_esc:` branch so
        non-escaped blocks keep prefetched `w_nxt` loads overlapped across all
        16 WMMAs.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr import const_expr, range_constexpr

    from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import _store
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    from .gemv import _smd_dword

    assert 1 <= M <= 48 and N % 16 == 0 and K % 256 == 0

    MT = (M + 15) // 16
    NTILES = N // 16
    STEPS_128 = K // 128
    STEPS_256 = K // 256
    assert STAGGER >= 1 and (STAGGER == 1 or STEPS_128 >= STAGGER)
    STG_STEP = max(1, STEPS_128 // STAGGER)

    ROW_DW = 100  # 96 packed dwords + 4 bank-padding dwords (16B aligned)
    WAVE_DW = 16 * ROW_DW  # 1600 dwords (6400 B)
    E_TILE_DW = 16 * STEPS_256  # 192 dwords (768 B) for K=3072
    assert E_TILE_DW % 4 == 0
    TOTAL_LDS_DW = WAVE_DW + E_TILE_DW  # 1792 dwords (7168 B -> 9 WGs/WGP)
    assert TOTAL_LDS_DW * 4 <= 65536

    P0_ROW_BYTES = K * 3 // 2
    E_ROW_BYTES = K // BLOCK
    X_ROW_BYTES = K * 2
    E_CHUNKS_16B = E_TILE_DW // 4
    E_PRELOAD_ITERS = (E_CHUNKS_16B + 31) // 32

    def _raw_load_v4i32_s(ptr, voff_bytes, soff_bytes, aux: int = 0):
        rsrc = fx.rocdl.get_buffer_rsrc(ptr)
        i32 = ir.IntegerType.get_signless(32)
        v4i32 = ir.VectorType.get([4], i32)
        res = llvm.call_intrinsic(
            v4i32,
            "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
            [
                rsrc,
                fx.Int32(voff_bytes).ir_value(),
                fx.Int32(soff_bytes).ir_value(),
                fx.Int32(aux).ir_value(),
            ],
            [],
            [],
        )
        return fx.Vector(res, shape=4, dtype=fx.Int32)

    def _wmma_bf16_gfx12(a, b, c):
        ty = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        out = ir.VectorType.get([8], fx.Float32.ir_type)
        left = llvm.bitcast(ty, a.ir_value())
        right = llvm.bitcast(ty, b.ir_value())
        return fx.Vector(
            fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
            shape=8,
            dtype=fx.Float32,
        )

    def _force_wait_i32(val):
        """Force LLVM SIInsertWaitcnts to place s_wait_loadcnt strictly inside
        the cold `if is_esc:` branch instead of at the post-branch merge block,
        so non-escaped blocks keep prefetched `w_nxt` loads 100% in flight."""
        i32 = ir.IntegerType.get_signless(32)
        return fx.Int32(
            llvm.inline_asm(
                i32,
                [fx.Int32(val).ir_value()],
                "v_mov_b32 $0, $1",
                "=v,v",
                has_side_effects=False,
            )
        )

    @flyc.kernel
    def gfx1201_packed_head_wmma(
        x: fx.Tensor,
        p0: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
    ):
        xp, wp, ep, rp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, p0, e, esc, y)
        ]
        shared = fx.SharedAllocator()
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        lane = fx.thread_idx.x
        cc = lane % 16
        half = lane // 16
        tile = fx.block_idx.x

        n = tile * 16 + cc
        e_lds_row = WAVE_DW + cc * STEPS_256
        rd_lds_base = cc * ROW_DW + half * 3

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        x_gmem_rows = [
            (((mt * 16 + cc) % M) * X_ROW_BYTES + half * 16)
            for mt in range_constexpr(MT)
        ]

        tile_p0_soff = tile * (16 * P0_ROW_BYTES)
        e_tile_soff = tile * (16 * E_ROW_BYTES)

        # Preload the entire 16 x (K/64) = 768B tile of block exponents once.
        e_pre0 = []
        for it in range_constexpr(E_PRELOAD_ITERS):
            cid = it * 32 + lane
            cid_c = (cid < E_CHUNKS_16B).select(cid, fx.Int32(0))
            e_pre0.append(_raw_load_v4i32_s(ep, cid_c * 16, e_tile_soff, _TH_LOAD_NT))
        fx.rocdl.sched_barrier(0)
        for it in range_constexpr(E_PRELOAD_ITERS):
            cid = it * 32 + lane
            if cid < E_CHUNKS_16B:
                fx.ptr_store(e_pre0[it], smem_ptr + (WAVE_DW + cid * 4))

        # Period-3 lane offsets for odd BK=128 (8 rows x 12 chunks = 3 x 32).
        ld128_q = []
        st128_q = []
        for q in range_constexpr(3):
            idx = q * 32 + lane
            r = idx // 12
            c = idx % 12
            ld128_q.append(r * P0_ROW_BYTES + c * 16)
            st128_q.append(r * ROW_DW + c * 4)

        # Period-3 lane offsets for aligned BK=256 (4 rows x 24 chunks = 3 x 32).
        ld256_q = []
        st256_q = []
        for q in range_constexpr(3):
            idx = q * 32 + lane
            r = idx // 24
            c = idx % 24
            ld256_q.append(r * P0_ROW_BYTES + c * 16)
            st256_q.append(r * ROW_DW + c * 4)

        if const_expr(STAGGER > 1):
            st0 = ((tile % STAGGER) * STG_STEP) % STEPS_128
        else:
            st0 = fx.Int32(0)
        k_start0 = st0 * 128

        def wrap_k(val):
            return (val >= K).select(val - K, val)

        def issue_w128(k_start):
            k_bytes = (k_start >> 1) * 3
            base_s = tile_p0_soff + k_bytes
            regs = []
            for g in range_constexpr(2):
                soff = base_s + g * (8 * P0_ROW_BYTES)
                for q in range_constexpr(3):
                    regs.append(_raw_load_v4i32_s(wp, ld128_q[q], soff, _TH_LOAD_RT_NT))
            return regs

        def store_lds128(w_regs):
            for g in range_constexpr(2):
                lds_add = g * (8 * ROW_DW)
                for q in range_constexpr(3):
                    fx.ptr_store(w_regs[g * 3 + q], smem_ptr + (st128_q[q] + lds_add))

        def issue_w256(k_start):
            k_bytes = (k_start >> 1) * 3
            base_s = tile_p0_soff + k_bytes
            regs = []
            for g in range_constexpr(4):
                soff = base_s + g * (4 * P0_ROW_BYTES)
                for q in range_constexpr(3):
                    regs.append(_raw_load_v4i32_s(wp, ld256_q[q], soff, _TH_LOAD_NT))
            return regs

        def store_lds256(w_regs):
            for g in range_constexpr(4):
                lds_add = g * (4 * ROW_DW)
                for q in range_constexpr(3):
                    fx.ptr_store(w_regs[g * 3 + q], smem_ptr + (st256_q[q] + lds_add))

        def load_e_lds(k_start):
            return smem[e_lds_row + (k_start >> 8)]

        def load_x_direct(k_col, n_k16):
            k_bytes = k_col * 2
            x_cur = []
            for k16 in range_constexpr(n_k16):
                sub_bytes = k16 * 32
                x_sub = []
                for mt in range_constexpr(MT):
                    x_sub.append(
                        _raw_load_v4i32_s(xp, x_gmem_rows[mt] + sub_bytes, k_bytes, 0)
                    )
                x_cur.append(x_sub)
            return x_cur

        def decode_and_mma(base_word, x_cur, nblks, byte_start):
            for blk in range_constexpr(nblks):
                shift = (byte_start + blk) * 8
                b = (base_word >> shift if const_expr(shift > 0) else base_word) & 255
                e2 = b * 0x00800080
                is_esc = b == 255
                b_blk = fx.make_rmem_tensor(16, fx.Int32)
                if is_esc:
                    esc_idx = smem[rd_lds_base + blk * 24 + 2]
                    esc_base = esc_idx * 128 + half * 16
                    esc_vecs = [
                        _raw_load_v4i32_s(rp, esc_base + jj * 32, 0, 0)
                        for jj in range_constexpr(4)
                    ]
                    for jj in range_constexpr(4):
                        for t in range_constexpr(4):
                            b_blk[jj * 4 + t] = _force_wait_i32(esc_vecs[jj][t])
                else:
                    for jj in range_constexpr(4):
                        lo_off = rd_lds_base + (blk * 4 + jj) * 6
                        v0 = smem[lo_off]
                        v1 = smem[lo_off + 1]
                        v2 = smem[lo_off + 2]
                        b_blk[jj * 4 + 0] = _smd_dword(v0, v2, e2, 0)
                        b_blk[jj * 4 + 1] = _smd_dword(v0, v2, e2, 1)
                        b_blk[jj * 4 + 2] = _smd_dword(v1, v2, e2, 2)
                        b_blk[jj * 4 + 3] = _smd_dword(v1, v2, e2, 3)
                # Reconverged wave (EXEC=full): cross-lane WMMA is safe.
                for jj in range_constexpr(4):
                    k16 = blk * 4 + jj
                    b_vec = fx.Vector.from_elements(
                        [b_blk[jj * 4 + t] for t in range_constexpr(4)], fx.Int32
                    )
                    for mt in range_constexpr(MT):
                        accs[mt].store(
                            _wmma_bf16_gfx12(x_cur[k16][mt], b_vec, accs[mt].load())
                        )

        e_buf = fx.make_rmem_tensor(1, fx.Int32)
        odd = (k_start0 & 255) != 0
        aligned = odd.select(wrap_k(k_start0 + 128), k_start0)
        steps = odd.select(fx.Int32(STEPS_256 - 1), fx.Int32(STEPS_256))

        if odd:
            w_p = issue_w128(k_start0)
            e_p = load_e_lds(k_start0)
            store_lds128(w_p)
            x_p = load_x_direct(k_start0, 8)
            fx.rocdl.sched_barrier(0)
            w_f = issue_w256(aligned)
            e_f = load_e_lds(aligned)
            fx.rocdl.sched_barrier(0)
            decode_and_mma(e_p, x_p, 2, 2)
            fx.rocdl.sched_barrier(0)
            store_lds256(w_f)
            e_buf[0] = e_f
        else:
            w_f = issue_w256(aligned)
            store_lds256(w_f)
            e_buf[0] = load_e_lds(aligned)

        for ii in range(steps - 1):
            cur = wrap_k(aligned + ii * 256)
            nxt = wrap_k(aligned + (ii + 1) * 256)
            x_cur = load_x_direct(cur, 16)
            fx.rocdl.sched_barrier(0)
            w_nxt = issue_w256(nxt)
            e_nxt = load_e_lds(nxt)
            fx.rocdl.sched_barrier(0)
            decode_and_mma(e_buf[0], x_cur, 4, 0)
            fx.rocdl.sched_barrier(0)
            store_lds256(w_nxt)
            e_buf[0] = e_nxt

        k_last256 = wrap_k(aligned + (steps - 1) * 256)
        if odd:
            end = k_start0 - 128
            x_last256 = load_x_direct(k_last256, 16)
            fx.rocdl.sched_barrier(0)
            w_end = issue_w128(end)
            e_end = load_e_lds(end)
            fx.rocdl.sched_barrier(0)
            decode_and_mma(e_buf[0], x_last256, 4, 0)
            fx.rocdl.sched_barrier(0)
            store_lds128(w_end)
            x_end = load_x_direct(end, 8)
            fx.rocdl.sched_barrier(0)
            decode_and_mma(e_end, x_end, 2, 0)
        else:
            x_last256 = load_x_direct(k_last256, 16)
            fx.rocdl.sched_barrier(0)
            decode_and_mma(e_buf[0], x_last256, 4, 0)

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                row_out = mt * 16 + half * 8 + j
                if row_out < M:
                    _store(yp, row_out * N + n, accs[mt][j], fx.Float32)

    @flyc.jit
    def go(
        x: fx.Tensor,
        p0: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        gfx1201_packed_head_wmma(x, p0, e, esc, y).launch(
            grid=(NTILES,), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def packed_head_wmma(
    x: torch.Tensor,
    pw: PackedWeight,
    *,
    stagger: int = _TARGET_STAGGER,
) -> torch.Tensor:
    """Compute FP32 logits from packed bf16x12 weights on gfx1201."""
    n, blocks = pw.e.shape
    k = blocks * BLOCK
    m = x.numel() // k
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32)
    _build_packed_head_wmma(m, n, k, stagger)(
        x.contiguous().view(-1).view(torch.int32),
        pw.p0.view(-1).view(torch.int32),
        pw.e.view(-1).view(torch.int32),
        pw.esc.view(-1).view(torch.int32),
        y.view(-1),
        torch.cuda.current_stream(),
    )
    return y


def _verify_packed_head(
    w: torch.Tensor, pw: PackedWeight, rows: tuple[int, ...] = _VERIFY_ROWS
) -> frozenset[int]:
    """Pre-compile and verify bit-identical FP32 logits vs incumbent WMMA."""
    from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_wmma import bf16_linear

    gen = torch.Generator(device=w.device).manual_seed(42)
    x = torch.randn(
        (max(rows), w.shape[1]), device=w.device, dtype=torch.bfloat16, generator=gen
    )
    verified: set[int] = set()
    for m in rows:
        ref = bf16_linear(x[:m], w, head=True)
        if ref is None:
            raise RuntimeError(f"Incumbent bf16_linear unavailable for {w.shape} M={m}")
        actual = packed_head_wmma(x[:m], pw)
        if not torch.equal(actual.view(torch.int32), ref.view(torch.int32)):
            raise RuntimeError(
                f"gfx1201 packed target head bit mismatch vs bf16_linear at M={m}"
            )
        verified.add(m)
    return frozenset(verified)


@torch.no_grad()
def pack_target_head(model: torch.nn.Module) -> None:
    """Pack or in-place refresh the 131072 x 3072 BF16 target head on gfx1201."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or envs.VLLM_BATCH_INVARIANT:
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return

    todo: dict[tuple[int, int, int, int], torch.Tensor] = {}
    for module in model.modules():
        if not _is_target_head_module(module):
            continue
        w = module.weight
        if (old := _lookup(w)) is not None:
            # In-place re-encode preserves p0, e, and dense esc device addresses
            # so previously captured HIP graphs survive reloads without recapture.
            pw = encode(w.data, dense_escapes=True, out=old.packed)
            _register(w, pw, old.verified)
            logger.info(
                "Refreshed gfx1201 packed target head in place: "
                "shape=%s, escapes=%d, read=%.3f GiB",
                tuple(w.shape),
                pw.n_raw,
                pw.nbytes_read() / (1 << 30),
            )
        else:
            todo[_key(w)] = w

    if not todo:
        return

    from . import _lookup as _lookup_general

    for key, w in todo.items():
        n, k = w.shape
        packed_bytes = n * (k * 3 // 2) + n * (k // BLOCK)
        reused = _lookup_general(w)
        try:
            if reused is not None:
                pw = reused.packed
            else:
                if not _has_memory_for_packed_head(w.device, packed_bytes):
                    continue
                pw = encode(w.data, dense_escapes=True)
            verified = _verify_packed_head(w, pw)
            _register(w, pw, verified)
            logger.info(
                "gfx1201 packed target head active: shape=%s, dense=%.3f GiB, "
                "read=%.3f GiB, extra=%.3f GiB, escapes=%d, verified_M=%s",
                tuple(w.shape),
                w.nbytes / (1 << 30),
                pw.nbytes_read() / (1 << 30),
                0.0 if reused is not None else (pw.p0.nbytes + pw.e.nbytes) / (1 << 30),
                pw.n_raw,
                sorted(verified),
            )
        except Exception:
            _PACKED_HEAD.pop(key, None)
            logger.warning(
                "gfx1201 packed target head unavailable, keeping dense WMMA",
                exc_info=True,
            )


def try_packed_head(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Dispatch M1-4 target head logits through the packed bf16x12 WMMA kernel."""
    if (
        envs.VLLM_BATCH_INVARIANT
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.shape != _TARGET_HEAD_SHAPE
        or not weight.is_contiguous()
        or x.shape[-1] != _TARGET_HEAD_SHAPE[1]
        or not x.numel()
    ):
        return None
    entry = _lookup(weight)
    if entry is None:
        return None
    m = x.numel() // _TARGET_HEAD_SHAPE[1]
    if m not in entry.verified:
        return None
    from vllm.model_executor.kernels.linear.mxfp8.rdna import _use_decode_wmma

    if not _use_decode_wmma(m):
        return None
    return packed_head_wmma(x, entry.packed)
