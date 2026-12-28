# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave32 weightless Glimmer QK norm, query scaling, NeoX and RDNA KV write."""

from __future__ import annotations

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl

from .dflash_qknorm_rope_kv_flydsl import _bf, _get, _index, _ptr, _raw


def _load(t, offset):
    return llvm.load(ir.VectorType.get([4], _bf()), _ptr(t, offset), alignment=8)


def _pack(values):
    out = llvm.mlir_undef(ir.VectorType.get([4], _bf()))
    for i in fx.range_constexpr(4):
        out = llvm.insertelement(
            out, llvm.fptrunc(_bf(), _raw(values[i])), _raw(fx.Int32(i))
        )
    return out


def _peer(value, mask):
    bits = _raw(value.bitcast(fx.Int32))
    return fx.Int32(
        rocdl.update_dpp(
            ir.IntegerType.get_signless(32), bits, bits, 0x160 + mask, 15, 15, True
        )
    ).bitcast(fx.Float32)


@cache
def _build(hq, eps, q_scale, has_rope):
    hk = hq // 16
    name = f"glimmer_target_qkv_h{hq}_rope{int(has_rope)}"

    @flyc.kernel(name=name, known_block_size=[32, 1, 1])
    def kernel(
        x: fx.Tensor,
        pos: fx.Tensor,
        rope: fx.Tensor,
        slots: fx.Tensor,
        kv: fx.Tensor,
        q: fx.Tensor,
        stride: fx.Int32,
        nslots: fx.Int32,
        shift: fx.Int32,
        sb: fx.Int32,
        sh: fx.Int32,
        st: fx.Int32,
    ):
        row = fx.Int32(fx.block_idx.y)
        tid = fx.Int32(fx.thread_idx.x)
        group = fx.Int32(fx.block_idx.x)
        head = group * 2 + tid // 16
        off = (tid % 16) * 8
        start = row * stride + head * 256 + off
        a = _load(x, start)
        b = _load(x, start + 128)
        if fx.const_expr(has_rope):
            trig = _index(pos, row) * 256 + fx.Int64(off)
            c = _load(rope, trig)
            s = _load(rope, trig + 128)
        # Overlap slot and V reads with K normalization. TP2 has one K head.
        slot = fx.Int64(-1)
        vx, vy = a, b
        if (group == hq // 2) & (row < nslots):
            slot = _index(slots, row)
            val = row * stride + (hq + hk + (tid // 16) % hk) * 256 + off
            vx = _load(x, val)
            vy = _load(x, val + 128)
        # Triton reduces four adjacent NeoX pairs per lane, then 16 lanes.
        lo = [_get(a, i) for i in range(4)]
        hi = [_get(b, i) for i in range(4)]
        sq = [lo[i] * lo[i] + hi[i] * hi[i] for i in range(4)]
        total = (sq[0] + sq[1]) + (sq[2] + sq[3])
        for i in fx.range_constexpr(4):
            total = total + _peer(total, 8 >> i)
        arg = total * fx.Float32(1 / 128) + fx.Float32(eps)
        inv = fx.Float32(
            llvm.call_intrinsic(
                ir.F32Type.get(), "llvm.amdgcn.rsq.f32", [_raw(arg)], [], []
            )
        )
        # Keep the BF16 round before scaling Q and again before rotation.
        left = _pack([v * inv for v in lo])
        right = _pack([v * inv for v in hi])
        if group < hq // 2:
            left = _pack([_get(left, i) * fx.Float32(q_scale) for i in range(4)])
            right = _pack([_get(right, i) * fx.Float32(q_scale) for i in range(4)])
        if fx.const_expr(has_rope):
            u = [_get(left, i) for i in range(4)]
            v = [_get(right, i) for i in range(4)]
            left = _pack([u[i] * _get(c, i) - v[i] * _get(s, i) for i in range(4)])
            right = _pack([v[i] * _get(c, i) + u[i] * _get(s, i) for i in range(4)])
        if group < hq // 2:
            dst = (row * hq + head) * 256 + off
            llvm.store(left, _ptr(q, dst), alignment=8)
            llvm.store(right, _ptr(q, dst + 128), alignment=8)
        else:
            if (head < hq + hk) & (slot >= fx.Int64(0)):
                block = slot >> fx.Int64(shift)
                token = slot & ((fx.Int64(1) << fx.Int64(shift)) - 1)
                base = (
                    block * fx.Int64(sb)
                    + fx.Int64(head - hq) * fx.Int64(sh)
                    + token * fx.Int64(st)
                    + fx.Int64(off)
                )
                llvm.store(left, _ptr(kv, base), alignment=8)
                llvm.store(right, _ptr(kv, base + 128), alignment=8)
                llvm.store(vx, _ptr(kv, base + 256), alignment=8)
                llvm.store(vy, _ptr(kv, base + 384), alignment=8)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        pos: fx.Tensor,
        rope: fx.Tensor,
        slots: fx.Tensor,
        kv: fx.Tensor,
        q: fx.Tensor,
        stride: fx.Int32,
        nslots: fx.Int32,
        shift: fx.Int32,
        sb: fx.Int32,
        sh: fx.Int32,
        st: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, pos, rope, slots, kv, q, stride, nslots, shift, sb, sh, st).launch(
            grid=(hq // 2 + 1, rows, 1), block=(32, 1, 1), stream=stream
        )

    return launch


_compiled = {}


def insert(
    x: torch.Tensor,
    pos: torch.Tensor,
    rope: torch.Tensor | None,
    hq: int,
    eps: float,
    q_scale: float,
    slots: torch.Tensor | None,
    kv: torch.Tensor,
) -> torch.Tensor:
    """Read a strided QKV slice of QKVG. Only Q is materialized outside the cache."""
    rows = x.shape[0]
    hk = hq // 16
    if (
        hq not in (16, 32)
        or x.shape != (rows, (hq + 2 * hk) * 128)
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or x.stride(0) % 8
        or x.storage_offset() % 8
        or x.stride(0) < x.size(1)
        or rows * x.stride(0) >= 2**30
    ):
        raise ValueError("Expected aligned BF16 Glimmer target QKV")
    if (
        pos.shape != (rows,)
        or pos.dtype != torch.int64
        or pos.device != x.device
        or not pos.is_contiguous()
    ):
        raise ValueError("Expected contiguous int64 positions")
    if rope is not None and (
        rope.ndim != 2
        or not rope.size(0)
        or rope.size(1) != 128
        or rope.dtype != x.dtype
        or rope.device != x.device
        or not rope.is_contiguous()
        or rope.storage_offset() % 4
    ):
        raise ValueError("Expected aligned BF16 NeoX table")
    q = x.new_empty(rows, hq * 128)
    if not rows:
        return q
    if slots is None or not slots.numel() or not kv.numel():
        # Profile before cache allocation. No slot or KV access is possible.
        slots, kv, nslots = pos, x, 0
        shift, sb, sh, st = 0, 0, 0, 0
    else:
        if (
            slots.ndim != 1
            or slots.dtype != torch.int64
            or slots.device != x.device
            or not slots.is_contiguous()
        ):
            raise ValueError("Expected contiguous int64 slots")
        if (
            kv.ndim != 4
            or kv.dtype != x.dtype
            or kv.device != x.device
            or kv.shape[1] != hk
            or kv.shape[2] not in (16, 32, 64)
            or kv.shape[3] != 256
            or kv.stride(3) != 1
            or kv.storage_offset() % 4
            or any(s % 4 or not 0 < s < 2**30 for s in kv.stride()[:3])
        ):
            raise ValueError("Expected aligned BF16 RDNA KV cache")
        nslots = min(rows, slots.numel())
        shift = kv.shape[2].bit_length() - 1
        sb, sh, st = (s * 2 for s in kv.stride()[:3])
    # Constant descriptors, dynamic row count and byte strides for both HND/NHD.
    tensors = tuple(
        t.as_strided((1,), (1,))
        for t in (x, pos, rope if rope is not None else x, slots, kv, q)
    )
    args = (
        x.stride(0) * 2,
        nslots,
        shift,
        sb,
        sh,
        st,
        rows,
        fx.Stream(torch.cuda.current_stream(x.device)),
    )
    key = (x.device, hq, eps, q_scale, rope is not None)
    if key not in _compiled:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up target QKV before graph capture")
        _compiled[key] = flyc.compile(
            _build(*key[1:]), *(flyc.from_torch_tensor(t) for t in tensors), *args
        )
    else:
        _compiled[key](*tensors, *args)
    return q


def warmup(device: torch.device, hq: int, eps: float, q_scale: float) -> None:
    pos = torch.zeros(1, dtype=torch.int64, device=device)
    x = torch.zeros(1, (hq + hq // 8) * 128, dtype=torch.bfloat16, device=device)
    for rope in (None, x[:, :128]):
        insert(x, pos, rope, hq, eps, q_scale, None, x)
