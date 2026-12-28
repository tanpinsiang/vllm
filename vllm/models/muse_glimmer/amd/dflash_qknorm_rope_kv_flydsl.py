# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 query-side RMSNorm, NeoX RoPE and paged KV insertion on ROCm."""

from __future__ import annotations

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _ptr(t, offset):
    # Byte offsets can exceed 4 GiB for a large KV allocation.
    p = fx.to_llvm_ptr(fx.get_iter(t))
    return llvm.getelementptr(
        p.type,
        p,
        [_raw(fx.Int64(offset))],
        [-(2**31)],
        ir.IntegerType.get_signless(8),
        llvm.GEPNoWrapFlags.none,
    )


def _bf():
    return ir.BF16Type.get()


def _load8(t, offset):
    return llvm.load(ir.VectorType.get([8], _bf()), _ptr(t, offset), alignment=16)


def _get(vec, i):
    return fx.Float32(
        llvm.fpext(ir.F32Type.get(), llvm.extractelement(vec, _raw(fx.Int32(i))))
    )


def _pack(values):
    out = llvm.mlir_undef(ir.VectorType.get([8], _bf()))
    for i in fx.range_constexpr(8):
        out = llvm.insertelement(
            out, llvm.fptrunc(_bf(), _raw(values[i])), _raw(fx.Int32(i))
        )
    return out


def _index(t, row):
    return fx.Int64(
        llvm.load(ir.IntegerType.get_signless(64), _ptr(t, row * 8), alignment=8)
    )


@cache
def _build(hq, hk, eps, wave):
    # Each 16-lane subgroup handles one head, independently of wave size.
    heads = wave // 16
    name = f"glimmer_dflash_qkv_h{hq}_k{hk}_w{wave}"

    @flyc.kernel(name=name, known_block_size=[wave, 1, 1])
    def kernel(
        x: fx.Tensor,
        qw: fx.Tensor,
        kw: fx.Tensor,
        rope: fx.Tensor,
        pos: fx.Tensor,
        slots: fx.Tensor,
        kv: fx.Tensor,
        q: fx.Tensor,
        nslots: fx.Int32,
        shift_bits: fx.Int32,
        sb: fx.Int32,
        sh: fx.Int32,
        st: fx.Int32,
    ):
        row = fx.Int32(fx.block_idx.y)
        tid = fx.Int32(fx.thread_idx.x)
        head = fx.Int32(fx.block_idx.x) * heads + tid // 16
        lane = tid % 16
        off = lane * 16
        start = (row * (hq + 2 * hk) + head) * 256 + off
        data = _load8(x, start)
        wp = llvm.select(_raw(head < hq), _ptr(qw, off), _ptr(kw, off))
        weight = llvm.load(ir.VectorType.get([8], _bf()), wp, alignment=16)
        trig = _index(pos, row) * 256 + fx.Int64(off % 128)
        c = _load8(rope, trig)
        s = _load8(rope, trig + 128)
        # Match the C kernel: 16 groups of eight, reduced in increasing XOR order.
        total = fx.Float32(0.0)
        for i in fx.range_constexpr(8):
            a = _get(data, i)
            total = total + a * a
        for shift in fx.range_constexpr(4):
            total = total + fx.gpu.shuffle_xor(total, 1 << shift, wave)
        arg = total * fx.Float32(1 / 128) + fx.Float32(eps)
        inv = fx.Float32(
            llvm.call_intrinsic(
                ir.F32Type.get(), "llvm.amdgcn.rsq.f32", [_raw(arg)], [], []
            )
        )
        # Round only after weighting. Exchange NeoX halves within each
        # 16-lane row, so no LDS or cross-row permutation is needed.
        norm = _pack([_get(data, i) * inv * _get(weight, i) for i in range(8)])
        sign = fx.Float32(
            llvm.select(_raw(lane < 8), _raw(fx.Float32(-1.0)), _raw(fx.Float32(1.0)))
        )
        rotated = []
        for i in fx.range_constexpr(8):
            me = _get(norm, i)
            other = fx.gpu.shuffle_xor(me, 8, wave)
            rotated.append(me * _get(c, i) + other * sign * _get(s, i))
        result = _pack(rotated)
        if head < hq:
            llvm.store(result, _ptr(q, (row * hq + head) * 256 + off), alignment=16)
        else:
            if row < nslots:
                slot = _index(slots, row)
                if slot >= fx.Int64(0):
                    val = _load8(x, start + hk * 256)
                    block = slot >> fx.Int64(shift_bits)
                    token = slot & ((fx.Int64(1) << fx.Int64(shift_bits)) - 1)
                    base = (
                        block * fx.Int64(sb)
                        + fx.Int64(head - hq) * fx.Int64(sh)
                        + token * fx.Int64(st)
                        + fx.Int64(off)
                    )
                    llvm.store(result, _ptr(kv, base), alignment=16)
                    llvm.store(val, _ptr(kv, base + 256), alignment=16)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        qw: fx.Tensor,
        kw: fx.Tensor,
        rope: fx.Tensor,
        pos: fx.Tensor,
        slots: fx.Tensor,
        kv: fx.Tensor,
        q: fx.Tensor,
        nslots: fx.Int32,
        shift_bits: fx.Int32,
        sb: fx.Int32,
        sh: fx.Int32,
        st: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x, qw, kw, rope, pos, slots, kv, q, nslots, shift_bits, sb, sh, st
        ).launch(grid=((hq + hk) // heads, rows, 1), block=(wave, 1, 1), stream=stream)

    return launch


_compiled = {}


def insert(
    x: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    rope: torch.Tensor,
    pos: torch.Tensor,
    slots: torch.Tensor | None,
    kv: torch.Tensor,
    hq: int,
    eps: float,
) -> torch.Tensor:
    """Write only mapped rows. Pass the logical [block, head, token, K|V] view."""
    rows = x.shape[0]
    hk = hq // 4
    if hq not in (16, 32) or x.shape != (rows, (hq + 2 * hk) * 128):
        raise ValueError("Expected packed Glimmer DFlash2 QKV")
    if (
        qw.shape != (128,)
        or kw.shape != (128,)
        or rope.ndim != 2
        or rope.size(1) != 128
    ):
        raise ValueError("Expected full-width D128 norms and NeoX table")
    if any(
        t.dtype != torch.bfloat16
        or not t.is_contiguous()
        or t.device != x.device
        or t.storage_offset() % 8
        for t in (x, qw, kw, rope)
    ):
        raise ValueError("Expected aligned contiguous BF16 drafter inputs")
    if (
        pos.numel() != rows
        or pos.dtype != torch.int64
        or not pos.is_contiguous()
        or pos.device != x.device
    ):
        raise ValueError("Expected one contiguous int64 position per row")
    q = x.new_empty(rows, hq * 128)
    if not rows:
        return q
    if slots is None or not slots.numel() or not kv.numel():
        # Profiling can run before the cache exists. Keep the same ABI and
        # prevent even a slot load, including on the first warmup invocation.
        slots, kv, nslots = pos, x.view(-1, hk, 1, 256), 0
    else:
        if (
            slots.dtype != torch.int64
            or not slots.is_contiguous()
            or slots.device != x.device
        ):
            raise ValueError("Expected contiguous int64 cache slots")
        nslots = min(rows, slots.numel())
        if (
            kv.ndim != 4
            or kv.dtype != torch.bfloat16
            or kv.device != x.device
            or kv.shape[1] != hk
            or kv.shape[2] not in (16, 32, 64)
            or kv.shape[3] != 256
            or kv.stride(3) != 1
            or kv.storage_offset() % 8
            or any(s % 8 or not 0 < s < 2**30 for s in kv.stride()[:3])
        ):
            raise ValueError("Expected aligned BF16 paged KV cache")
    # Only the pointers are used. Fixed descriptors let a single specialization
    # cover every M, cache extent and HND/NHD stride combination.
    tensors = tuple(
        t.as_strided((1,), (1,)) for t in (x, qw, kw, rope, pos, slots, kv, q)
    )
    args = (
        nslots,
        kv.shape[2].bit_length() - 1,
        *(2 * s for s in kv.stride()[:3]),
        rows,
        fx.Stream(torch.cuda.current_stream(x.device)),
    )
    key = (x.device, hq, eps)
    if key not in _compiled:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DFlash2 QKV must be warmed before graph capture")
        wave = torch.cuda.get_device_properties(x.device).warp_size
        # FlyDSL compile also executes the first call.
        _compiled[key] = flyc.compile(
            _build(hq, hk, eps, wave),
            *(flyc.from_torch_tensor(t) for t in tensors),
            *args,
        )
    else:
        _compiled[key](*tensors, *args)
    return q


def warmup(
    qw: torch.Tensor, kw: torch.Tensor, rope: torch.Tensor, hq: int, eps: float
) -> None:
    """Compile and launch eagerly once per device and TP signature."""
    if (qw.device, hq, eps) not in _compiled:
        pos = torch.zeros(1, dtype=torch.int64, device=qw.device)
        x = qw.new_zeros(1, (hq + hq // 2) * 128)
        insert(x, qw, kw, rope, pos, None, x, hq, eps)
