# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1100 TP1 BF16 tree verification, 16 rows and 16 keys per page.

Reuse the RDNA3 WMMA staging and window masking from the Strix builder.
The split writes FP32 accumulators directly in native even/odd order.
Merge broadcasts split weights and interleaves the final BF16 pairs once.
"""

from __future__ import annotations

import functools

import torch

from vllm.v1.attention.ops import strix_long_decode_attn_v2_flydsl as rdna
from vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl import (
    _bperm_f32,
    _exp2,
    _fma,
    _fmax,
    _gep32,
    _global_ptr,
    _i32,
    _neg_inf_f32,
    _pack_bf16x2_rne,
    _raw,
    _rcp,
    _readlane_i32,
    _ty,
    _vec,
    flyc,
    fx,
    llvm,
    range_constexpr,
)

# Full plans launch 96 or 144 workgroups across the 48 WGPs. A window
# covers up to 66 aligned 32-key tiles, at most three tiles per split.
FULL_PLANS = ("0", "stream", "pinned")
_PLANS = {
    "stream": ("hix2_split_qs", 48, 1),
    "pinned": ("rg2_db_bc32_qpin", 36, 2),
    "window": ("rg2_db_bc32_qpin", 22, 2),
}
_compiled = {}


@functools.cache
def _build_merge(splits: int):
    @flyc.kernel(name=f"glimmer_xtx_dec3_merge_{splits}", known_block_size=[32, 1, 1])
    def _kernel(o: fx.Int64, m: fx.Int64, denoms: fx.Int64, dst: fx.Int64):
        i32, f32 = fx.Int32, fx.Float32
        lane = i32(fx.thread_idx.x)
        rh = i32(fx.block_idx.x)
        start = rh * i32(splits)
        partial = _gep32(_global_ptr(o), (start << i32(9)) + (lane << i32(4)))
        maxima = []
        sums = []
        peak = _neg_inf_f32()
        for group in range_constexpr((splits + 31) // 32):
            si = lane + i32(group * 32)
            valid = si < i32(splits)
            off = (start + valid.select(si, i32(0))) << i32(2)
            ms = f32(llvm.load(_ty("f32"), _gep32(_global_ptr(m), off), alignment=4))
            ls = f32(
                llvm.load(_ty("f32"), _gep32(_global_ptr(denoms), off), alignment=4)
            )
            maxima.append(valid.select(ms, _neg_inf_f32()))
            sums.append(valid.select(ls, f32(0)))
            peak = _fmax(peak, maxima[group])
        for bit in range_constexpr(5):
            peer = (lane ^ i32(1 << bit)) << i32(2)
            peak = _fmax(peak, _bperm_f32(peak, peer))
        peak = (peak == _neg_inf_f32()).select(f32(0), peak)

        weights = []
        den = f32(0)
        for group in range_constexpr((splits + 31) // 32):
            weight = _exp2(maxima[group] - peak)
            weights.append(llvm.bitcast(_ty("i32"), _raw(weight)))
            den = _fma(weight, sums[group], den)
        for bit in range_constexpr(5):
            peer = (lane ^ i32(1 << bit)) << i32(2)
            den = den + _bperm_f32(den, peer)
        inv = (den > f32(0)).select(_rcp(den), f32(0))

        acc = [f32(0) for _ in range_constexpr(4)]
        for s in range_constexpr(splits):
            vals = llvm.load(_vec(4, "f32"), _gep32(partial, s * 512), alignment=16)
            bits = _readlane_i32(weights[s // 32], i32(s % 32))
            w = f32(llvm.bitcast(_ty("f32"), bits))
            for d in range_constexpr(4):
                acc[d] = _fma(f32(llvm.extractelement(vals, _i32(d))), w, acc[d])

        # Each pair of parity lanes has 8 interleaved channels between them.
        odd = (lane & i32(2)) != i32(0)
        peer = (lane ^ i32(2)) << i32(2)
        packed = llvm.mlir_undef(_vec(2, "i32"))
        for d in range_constexpr(2):
            lo = acc[d] * inv
            hi = acc[d + 2] * inv
            other = _bperm_f32(odd.select(lo, hi), peer)
            pair = _pack_bf16x2_rne(odd.select(other, lo), odd.select(hi, other))
            packed = llvm.insertelement(packed, pair, _i32(d))
        col = (
            (lane & i32(28)) + ((lane & i32(1)) << i32(1)) + ((lane >> i32(1)) & i32(1))
        )
        llvm.store(
            packed,
            _gep32(_global_ptr(dst), (rh << i32(8)) + (col << i32(3))),
            alignment=8,
        )

    @flyc.jit
    def launch(
        o: fx.Int64, m: fx.Int64, denoms: fx.Int64, dst: fx.Int64, stream: fx.Stream
    ):
        _kernel(o, m, denoms, dst).launch(
            grid=(512, 1, 1), block=(32, 1, 1), stream=stream
        )

    return launch


def _run(key, launch, args, waves=None):
    compiled = _compiled.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("XTX decode V3 was not warmed before graph capture")
        hints = {"waves_per_eu": waves} if waves else {}
        with rdna.CompilationContext.compile_hints(hints):
            compiled = flyc.compile(launch, *args)
        if compiled is None:
            raise RuntimeError("XTX decode compilation failed")
        _compiled[key] = compiled
    else:
        compiled(*args)


def xtx_decode_attn_v3(
    q: torch.Tensor,
    kv: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    *,
    paths: torch.Tensor | None = None,
    tree_rows: torch.Tensor | None = None,
    plan: str = "stream",
    _strip_barrier: bool = False,
) -> None:
    """Launch the selected split and merge on inputs checked by the backend."""
    variant, splits, groups = _PLANS[plan]
    window = 2048 if plan == "window" else 0
    if paths is not None:
        mode, tree = 1, paths
    elif tree_rows is not None:
        mode, tree = 2, tree_rows
    else:
        mode, tree = 0, lengths
    o, m, denoms = rdna._get_scratch(q.device, 16, 32, splits)
    stream = fx.Stream(torch.cuda.current_stream(q.device).cuda_stream)
    split, waves = rdna._build_strix_decode_s1(
        variant, 2, 16, mode, bool(window), _strip_barrier, xtx_native=True
    )
    ptrs = tuple(
        fx.Int64(t.data_ptr()) for t in (q, kv, table, tree, lengths, o, m, denoms)
    )
    args = (
        *ptrs,
        16,
        splits,
        splits,
        splits,
        window,
        float(scale) * rdna._LOG2E,
        splits,
        2,
        groups,
        stream,
    )
    _run((q.device, plan, mode, _strip_barrier), split, args, waves)
    _run(
        (q.device, splits),
        _build_merge(splits),
        (*ptrs[5:], fx.Int64(out.data_ptr()), stream),
    )


def supports_xtx_decode_v3(q, kv, table, out, lengths, *, paths=None, tree_rows=None):
    if (
        q.shape != (16, 32, 128)
        or out.shape != q.shape
        or kv.ndim != 4
        or kv.shape[1:] != (2, 16, 256)
        or lengths.numel() != 1
        or not table.numel()
    ):
        return False
    if paths is not None and paths.shape != (16, 17):
        return False
    if paths is None and tree_rows is not None and tree_rows.shape != (16, 2):
        return False
    tree = paths if paths is not None else tree_rows
    return all(
        x.device == q.device
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
        and x.data_ptr() % 16 == 0
        for x in (q, kv, out)
    ) and all(
        x.device == q.device and x.is_contiguous() and x.dtype == torch.int32
        for x in (table, lengths, tree)
        if x is not None
    )


def warm_up_xtx_decode_v3(device: torch.device, full: str, swa: bool) -> None:
    from vllm.v1.attention.ops.xtx_long_decode_attn_v2_flydsl import (
        is_xtx_long_decode_attn_v2_supported,
    )

    if not is_xtx_long_decode_attn_v2_supported(device):
        return
    q = torch.zeros((16, 32, 128), device=device, dtype=torch.bfloat16)
    kv = torch.zeros((1, 2, 16, 256), device=device, dtype=q.dtype)
    table = torch.zeros((1, 1), device=device, dtype=torch.int32)
    lengths = torch.tensor([16], device=device, dtype=torch.int32)
    rows = torch.arange(16, dtype=torch.int32)
    paths = torch.cat((rows[:, None], rows.expand(16, 16)), dim=1).to(device)
    masks = torch.stack(((1 << (rows + 1)) - 1, rows), dim=1).to(device)
    out = torch.empty_like(q)
    for plan in (full, "window" if swa else "0"):
        if plan != "0":
            for path, tree in ((None, None), (paths, None), (None, masks)):
                xtx_decode_attn_v3(
                    q,
                    kv,
                    table,
                    out,
                    lengths,
                    128**-0.5,
                    paths=path,
                    tree_rows=tree,
                    plan=plan,
                )
