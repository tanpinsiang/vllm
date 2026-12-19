# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pack the three GDP updates and normalize Q/K for gfx1151 FLA prefill."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr

from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4_prefill import (
    _pack_bf16_pair,
    _raw_load_v4i32,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled


def _store4(ptr, vec4, offset, aux):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            fx.rocdl.get_buffer_rsrc(ptr),
            offset.ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _norm(vec4):
    # Match l2norm_fwd_kernel2 on gfx1151 for K=128. Each half-wave
    # reduces one head, with eight consecutive BF16 values per lane.
    # Preserve the pairwise FP32 tree, then XOR lanes 8, 4, 2, 1.
    vals = []
    for i in range_constexpr(4):
        vals.append((vec4[i] << 16).bitcast(fx.Float32))
        vals.append((vec4[i] & (-65536)).bitcast(fx.Float32))
    squares = [x * x for x in vals]
    total = ((squares[0] + squares[1]) + (squares[2] + squares[3])) + (
        (squares[4] + squares[5]) + (squares[6] + squares[7])
    )
    for i in range_constexpr(4):
        total = total + total.shuffle_xor(8 >> i, 32)
    norm = fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.rsq.f32",
            [(total + fx.Float32(1.0e-6)).ir_value()],
            [],
            [],
        )
    )
    bf = [(x * norm).to(fx.BFloat16) for x in vals]
    return fx.Vector.from_elements(
        [_pack_bf16_pair(bf[2 * i], bf[2 * i + 1]) for i in range_constexpr(4)],
        fx.Int32,
    )


@functools.cache
def _build(SQ: int, SK: int, SV: int):
    # Non-temporal stores keep the expanded QKV from displacing input rows.
    AUX = 6

    @flyc.kernel
    def gdp_pack_l2(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        qo: fx.Tensor,
        ko: fx.Tensor,
        vo: fx.Tensor,
    ):
        qp, kp, vp, oq, ok, ov = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (q, k, v, qo, ko, vo)
        ]
        t = fx.block_idx.x
        lane = fx.thread_idx.x
        h = lane // 16
        c = (lane % 16) * 16
        q0 = _raw_load_v4i32(qp, t * SQ * 2 + lane * 16)
        ks = [
            _raw_load_v4i32(kp, t * SK * 2 + (h * 3 + i) * 256 + c)
            for i in range_constexpr(3)
        ]
        # Only the last update reads out a token. All three K/V pairs
        # contribute to the state. FLA orders updates before heads.
        zeros = fx.Vector.from_elements(
            [fx.Int32(0) for i in range_constexpr(4)], fx.Int32
        )
        _store4(oq, zeros, (t * 72) * 256 + lane * 16, AUX)
        _store4(oq, zeros, (t * 72 + 24) * 256 + lane * 16, AUX)
        _store4(oq, _norm(q0), (t * 72 + 48) * 256 + lane * 16, AUX)
        for i in range_constexpr(3):
            _store4(ok, _norm(ks[i]), (t * 72 + 24 * i) * 256 + lane * 16, AUX)
        if lane < 192:
            for i in range_constexpr(3):
                v0 = _raw_load_v4i32(
                    vp, t * SV * 2 + ((lane // 8) * 3 + i) * 128 + (lane % 8) * 16
                )
                _store4(ov, v0, (t * 72 + 24 * i) * 128 + lane * 16, AUX)

    @flyc.jit
    def go(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        qo: fx.Tensor,
        ko: fx.Tensor,
        vo: fx.Tensor,
        T: fx.Int32,
        stream: fx.Stream,
    ):
        gdp_pack_l2(q, k, v, qo, ko, vo).launch(grid=(T,), block=(384,), stream=stream)

    return functools.partial(_run_compiled, go)


def pack_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM

    tokens = q.shape[0]
    if (
        not tokens
        or USE_DEFAULT_FLA_NORM
        or q.shape[1:] != (24, 128)
        or k.shape[1:] != (24, 3, 128)
        or v.shape[1:] != (24, 3, 64)
    ):
        return None
    # Raw buffers use signed 32-bit byte offsets. Strided views can span
    # more than tensor.nbytes, so use the full token stride for this bound.
    for x in (q, k, v):
        if (
            x.dtype != torch.bfloat16
            or x.stride(0) % 8
            or x.storage_offset() % 8
            or not x[0].is_contiguous()
            or x.stride(0) < x[0].numel()
            or tokens * x.stride(0) * 2 >= 1 << 31
        ):
            return None
    qo = q.new_empty(1, tokens * 3, 24, 128)
    ko = torch.empty_like(qo)
    vo = v.new_empty(1, tokens * 3, 24, 64)
    fn = _build(q.stride(0), k.stride(0), v.stride(0))
    fn(
        *(t.view(torch.int32) for t in (q, k, v, qo, ko, vo)),
        tokens,
        torch.cuda.current_stream(),
    )
    return qo, ko, vo
