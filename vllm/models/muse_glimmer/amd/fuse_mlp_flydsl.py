# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Glimmer normalization and activation quantization on wave32."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from vllm import envs

from .int4_rdna3_kernels import (
    _at,
    _base,
    _f32,
    _gep,
    _lds_barrier,
    _load,
    _raw,
    _run,
    _short,
    _stream,
    _ty,
    _vec,
    llvm,
)


@flyc.kernel
def _fused(
    x,
    residual,
    weight,
    post,
    q,
    scales,
    sums,
    residual_out,
    peaks,
    sigmoid_table,
    width: fx.Constexpr,
    eps: fx.Constexpr,
    post_eps: fx.Constexpr,
    mode: fx.Constexpr,
    weight_fp32: fx.Constexpr,
    post_fp32: fx.Constexpr,
    gate_stride: fx.Constexpr,
    shared_peak: fx.Constexpr,
    fast_norms: fx.Constexpr = False,
):
    # Modes 1 and 6 are SiLU-and-mul with two and one BF16 roundings.
    silu = mode == 1 or mode == 6
    has_norm = not silu and mode != 4
    groups = width // 256
    rounds = (groups + 7) // 8
    row = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    lane, wave = thread % 32, thread // 32
    x_stride = width * (2 if silu else 1)
    col = thread * 8
    values = fx.make_rmem_tensor(rounds * 8, fx.Float32)
    local = fx.make_rmem_tensor(1, fx.Float32)
    local[0] = fx.Float32(0)

    shared = fx.SharedAllocator()
    storage = shared.allocate(fx.Array[fx.Float32, 24, 16]).peek()
    ptr = storage.ptr
    slots = storage.view(fx.make_layout(24, 1))

    def bf16(value):
        return _f32(llvm.fptrunc(_ty("bf16"), _raw(value)))

    def chunk(tensor, pos, fp32=False):
        scalar = "f32" if fp32 else "bf16"
        size = 4 if fp32 else 2
        return _load(_gep(_base(tensor), pos * size), _vec(8, scalar), size)

    def element(vector, e, fp32=False):
        return fx.Float32(_at(vector, e)) if fp32 else _f32(_at(vector, e))

    def reduce(value, slot, peak):
        for shift in fx.range_constexpr(5):
            peer = fx.gpu.shuffle_xor(value, 1 << shift, 32)
            if fx.const_expr(peak):
                value = fx.Float32(llvm.intr_maxnum(_raw(value), _raw(peer)))
            else:
                value = value + peer
        if lane == 0:
            fx.ptr_store(value, ptr + fx.Int32(wave) + slot)
        _lds_barrier()
        result = slots[slot]
        for w in fx.range_constexpr(1, 8):
            part = slots[slot + w]
            if fx.const_expr(peak):
                result = fx.Float32(llvm.intr_maxnum(_raw(result), _raw(part)))
            else:
                result = result + part
        return result

    if fx.const_expr(fast_norms):
        # Single-load-wave path (adapted from citri's muse_norm_scalar.comp,
        # MIT): issue every input, residual, and norm-weight load across all
        # rounds BEFORE the first ALU wait or reduction barrier, keeping
        # register usage zero-spill (priv=0) across all modes and widths.
        hoist_w = has_norm and (
            rounds <= 6 or mode != 3 or (not post_fp32 and not weight_fp32)
        )
        x_raw, u_raw, rv_raw, gv_raw, pw_raw, w_raw = [], [], [], [], [], []
        for step in fx.range_constexpr(rounds):
            if fx.const_expr(step * 8 + 8 <= groups):
                c_safe = col + step * 2048
            else:
                valid = step * 8 + wave < groups
                c_safe = fx.Uint32(
                    llvm.select(
                        _raw(valid), _raw(col + step * 2048), _raw(fx.Uint32(0))
                    )
                )
            x_raw.append(chunk(x, row * x_stride + c_safe))
            if fx.const_expr(silu):
                u_raw.append(chunk(x, row * x_stride + width + c_safe))
            if fx.const_expr(mode == 2 or mode == 3):
                rv_raw.append(chunk(residual, row * width + c_safe))
            if fx.const_expr(mode == 4):
                gv_raw.append(chunk(residual, row * gate_stride + c_safe))
            if fx.const_expr(mode == 3):
                pw_raw.append(chunk(post, c_safe, post_fp32))
            if fx.const_expr(hoist_w):
                w_raw.append(chunk(weight, c_safe, weight_fp32))
        if fx.const_expr(shared_peak):
            peak_a = _load(_gep(_base(peaks), row * 8), _ty("f32"), 4)
            peak_b = _load(_gep(_base(peaks), row * 8 + 4), _ty("f32"), 4)

        if fx.const_expr(mode == 3):
            for step in fx.range_constexpr(rounds):
                def _acc_x2(s):
                    for e in fx.range_constexpr(8):
                        v = element(x_raw[s], e)
                        local[0] = local[0] + v * v

                if fx.const_expr(step * 8 + 8 <= groups):
                    _acc_x2(step)
                else:
                    if step * 8 + wave < groups:
                        _acc_x2(step)

            inv = reduce(local[0], 0, False) / fx.Float32(width) + post_eps
            inv = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv)))

            local[0] = fx.Float32(0)
            for step in fx.range_constexpr(rounds):
                def _post_res(s):
                    c = col + s * 2048
                    out_vec = llvm.mlir_undef(_vec(8, "bf16"))
                    for e in fx.range_constexpr(8):
                        v = element(x_raw[s], e) * inv
                        v = v * (element(pw_raw[s], e, post_fp32) + 1.0) + element(
                            rv_raw[s], e
                        )
                        values[s * 8 + e] = v
                        local[0] = local[0] + v * v
                        out_vec = llvm.insertelement(
                            out_vec,
                            llvm.fptrunc(_ty("bf16"), _raw(v)),
                            _raw(fx.Int32(e)),
                        )
                    llvm.store(
                        out_vec,
                        _gep(_base(residual_out), (row * width + c) * 2),
                        alignment=2,
                    )

                if fx.const_expr(step * 8 + 8 <= groups):
                    _post_res(step)
                else:
                    if step * 8 + wave < groups:
                        _post_res(step)

            inv = reduce(local[0], 8, False) / fx.Float32(width) + eps
            inv = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv)))
        elif fx.const_expr(has_norm):
            for step in fx.range_constexpr(rounds):
                def _prep_norm(s):
                    c = col + s * 2048
                    if fx.const_expr(mode == 2):
                        out_vec = llvm.mlir_undef(_vec(8, "bf16"))
                    for e in fx.range_constexpr(8):
                        v = element(x_raw[s], e)
                        if fx.const_expr(mode == 2):
                            v = v + element(rv_raw[s], e)
                            out_vec = llvm.insertelement(
                                out_vec,
                                llvm.fptrunc(_ty("bf16"), _raw(v)),
                                _raw(fx.Int32(e)),
                            )
                        values[s * 8 + e] = v
                        local[0] = local[0] + v * v
                    if fx.const_expr(mode == 2):
                        llvm.store(
                            out_vec,
                            _gep(_base(residual_out), (row * width + c) * 2),
                            alignment=2,
                        )

                if fx.const_expr(step * 8 + 8 <= groups):
                    _prep_norm(step)
                else:
                    if step * 8 + wave < groups:
                        _prep_norm(step)

            inv = reduce(local[0], 8, False) / fx.Float32(width) + eps
            inv = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv)))
        elif fx.const_expr(mode == 4):
            sg_raw = []
            for step in fx.range_constexpr(rounds):
                row_sg = []
                for e in fx.range_constexpr(8):
                    gate_bits = llvm.bitcast(_short(), _at(gv_raw[step], e))
                    gate_index = fx.Uint32(llvm.zext(_ty("i32"), gate_bits))
                    weight_at = _gep(_base(sigmoid_table), gate_index * 2)
                    row_sg.append(_load(weight_at, _ty("bf16"), 2))
                sg_raw.append(row_sg)
            for step in fx.range_constexpr(rounds):
                def _apply_gate(s):
                    for e in fx.range_constexpr(8):
                        product = element(x_raw[s], e) * _f32(sg_raw[s][e])
                        # Match gfx1201's BF16 multiplication in _apply_gate_kernel.
                        bits = product.bitcast(fx.Int32) & -65536
                        v = bits.bitcast(fx.Float32)
                        values[s * 8 + e] = v
                        if fx.const_expr(not shared_peak):
                            local[0] = fx.Float32(
                                llvm.intr_maxnum(
                                    _raw(local[0]), llvm.intr_fabs(_raw(v))
                                )
                            )

                if fx.const_expr(step * 8 + 8 <= groups):
                    _apply_gate(step)
                else:
                    if step * 8 + wave < groups:
                        _apply_gate(step)
        else:
            for step in fx.range_constexpr(rounds):
                def _apply_silu(s):
                    for e in fx.range_constexpr(8):
                        v = element(x_raw[s], e)
                        exp = fx.Float32(llvm.intr_exp(_raw(-v)))
                        act = v / (fx.Float32(1.0) + exp)
                        if fx.const_expr(mode == 1):
                            act = bf16(act)
                        v = bf16(act * element(u_raw[s], e))
                        values[s * 8 + e] = v
                        if fx.const_expr(not shared_peak):
                            local[0] = fx.Float32(
                                llvm.intr_maxnum(
                                    _raw(local[0]), llvm.intr_fabs(_raw(v))
                                )
                            )

                if fx.const_expr(step * 8 + 8 <= groups):
                    _apply_silu(step)
                else:
                    if step * 8 + wave < groups:
                        _apply_silu(step)

        if fx.const_expr(has_norm):
            local[0] = fx.Float32(0)
            for step in fx.range_constexpr(rounds):
                def _finish_norm(s):
                    w = (
                        w_raw[s]
                        if fx.const_expr(hoist_w)
                        else chunk(weight, col + s * 2048, weight_fp32)
                    )
                    for e in fx.range_constexpr(8):
                        v = values[s * 8 + e]
                        v = bf16(v * inv * (element(w, e, weight_fp32) + 1.0))
                        values[s * 8 + e] = v
                        if fx.const_expr(not shared_peak):
                            local[0] = fx.Float32(
                                llvm.intr_maxnum(
                                    _raw(local[0]), llvm.intr_fabs(_raw(v))
                                )
                            )

                if fx.const_expr(step * 8 + 8 <= groups):
                    _finish_norm(step)
                else:
                    if step * 8 + wave < groups:
                        _finish_norm(step)

        if fx.const_expr(shared_peak):
            peak = fx.Float32(llvm.intr_maxnum(peak_a, peak_b))
        else:
            peak = reduce(local[0], 16, True)
    else:
        for step in fx.range_constexpr(rounds):
            if step * 8 + wave < groups:
                c = col + step * 2048
                xv = chunk(x, row * x_stride + c)
                if fx.const_expr(silu):
                    uv = chunk(x, row * x_stride + width + c)
                if fx.const_expr(mode == 2):
                    rv = chunk(residual, row * width + c)
                if fx.const_expr(mode == 4):
                    gv = chunk(residual, row * gate_stride + c)
                for e in fx.range_constexpr(8):
                    v = element(xv, e)
                    if fx.const_expr(silu):
                        exp = fx.Float32(llvm.intr_exp(_raw(-v)))
                        act = v / (fx.Float32(1.0) + exp)
                        if fx.const_expr(mode == 1):
                            act = bf16(act)
                        v = bf16(act * element(uv, e))
                    if fx.const_expr(mode == 4):
                        gate_bits = llvm.bitcast(_short(), _at(gv, e))
                        gate_index = fx.Uint32(llvm.zext(_ty("i32"), gate_bits))
                        weight_at = _gep(_base(sigmoid_table), gate_index * 2)
                        product = v * _f32(_load(weight_at, _ty("bf16"), 2))
                        # Match gfx1201's BF16 multiplication in _apply_gate_kernel.
                        bits = product.bitcast(fx.Int32) & -65536
                        v = bits.bitcast(fx.Float32)
                    if fx.const_expr(mode == 2):
                        v = v + element(rv, e)
                        llvm.store(
                            llvm.fptrunc(_ty("bf16"), _raw(v)),
                            _gep(_base(residual_out), (row * width + c + e) * 2),
                            alignment=2,
                        )
                    values[step * 8 + e] = v
                    if fx.const_expr(mode == 3):
                        local[0] = local[0] + v * v

        if fx.const_expr(mode == 3):
            inv = reduce(local[0], 0, False) / fx.Float32(width) + post_eps
            inv = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv)))
            for step in fx.range_constexpr(rounds):
                if step * 8 + wave < groups:
                    c = col + step * 2048
                    rv = chunk(residual, row * width + c)
                    pw = chunk(post, c, post_fp32)
                    for e in fx.range_constexpr(8):
                        v = values[step * 8 + e] * inv
                        v = v * (element(pw, e, post_fp32) + 1.0) + element(rv, e)
                        values[step * 8 + e] = v
                        llvm.store(
                            llvm.fptrunc(_ty("bf16"), _raw(v)),
                            _gep(_base(residual_out), (row * width + c + e) * 2),
                            alignment=2,
                        )

        if fx.const_expr(has_norm):
            local[0] = fx.Float32(0)
            for step in fx.range_constexpr(rounds):
                if step * 8 + wave < groups:
                    for e in fx.range_constexpr(8):
                        v = values[step * 8 + e]
                        local[0] = local[0] + v * v
            inv = reduce(local[0], 8, False) / fx.Float32(width) + eps
            inv = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv)))

        local[0] = fx.Float32(0)
        for step in fx.range_constexpr(rounds):
            if step * 8 + wave < groups:
                if fx.const_expr(has_norm):
                    w = chunk(weight, col + step * 2048, weight_fp32)
                for e in fx.range_constexpr(8):
                    v = values[step * 8 + e]
                    if fx.const_expr(has_norm):
                        v = bf16(v * inv * (element(w, e, weight_fp32) + 1.0))
                        values[step * 8 + e] = v
                    if fx.const_expr(not shared_peak):
                        local[0] = fx.Float32(
                            llvm.intr_maxnum(_raw(local[0]), llvm.intr_fabs(_raw(v)))
                        )
        if fx.const_expr(shared_peak):
            a = _load(_gep(_base(peaks), row * 8), _ty("f32"), 4)
            b = _load(_gep(_base(peaks), row * 8 + 4), _ty("f32"), 4)
            peak = fx.Float32(llvm.intr_maxnum(a, b))
        else:
            peak = reduce(local[0], 16, True)
    scale = fx.Float32(llvm.intr_maxnum(_raw(peak / 127.0), _raw(fx.Float32(2.0**-24))))
    scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
    if thread == 0:
        llvm.store(_raw(scale), _gep(_base(scales), row * 4), alignment=4)

    for step in fx.range_constexpr(rounds):
        if step * 8 + wave < groups:
            c = col + step * 2048
            total = fx.Int32(0)
            words = []
            for e in fx.range_constexpr(8):
                v = values[step * 8 + e]
                code = llvm.intr_rint(_raw(v / scale))
                code = llvm.intr_minnum(code, _raw(fx.Float32(127.0)))
                code = llvm.intr_maxnum(code, _raw(fx.Float32(-127.0)))
                qi = llvm.fptosi(_ty("i32"), code)
                total = total + fx.Int32(qi)
                byte = (fx.Uint32(qi) & 255) << (8 * (e % 4))
                if e % 4:
                    words[-1] = words[-1] | byte
                else:
                    words.append(byte)
            packed = llvm.mlir_undef(_vec(2, "i32"))
            for e, word in enumerate(words):
                packed = llvm.insertelement(packed, _raw(word), _raw(fx.Int32(e)))
            llvm.store(packed, _gep(_base(q), row * width + c), alignment=4)
            for shift in fx.range_constexpr(5):
                total += fx.gpu.shuffle_xor(total, 1 << shift, 32)
            if lane == 0:
                at = (row * groups + step * 8 + wave) * 4
                llvm.store(_raw(total), _gep(_base(sums), at), alignment=4)


@flyc.jit
def _launch(
    x,
    residual,
    w,
    post,
    q,
    scale,
    sums,
    r_out,
    peaks,
    sigmoid_table,
    m: fx.Int32,
    width: fx.Constexpr,
    stream: fx.Stream,
    mode: fx.Constexpr,
    eps: fx.Constexpr,
    post_eps: fx.Constexpr,
    weight_fp32: fx.Constexpr,
    post_fp32: fx.Constexpr,
    gate_stride: fx.Constexpr,
    shared_peak: fx.Constexpr,
    fast_norms: fx.Constexpr = False,
):
    _fused(
        x,
        residual,
        w,
        post,
        q,
        scale,
        sums,
        r_out,
        peaks,
        sigmoid_table,
        width,
        eps,
        post_eps,
        mode,
        weight_fp32,
        post_fp32,
        gate_stride,
        shared_peak,
        fast_norms,
    ).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)


def run(
    x,
    residual,
    weight,
    post,
    q,
    scale,
    sums,
    residual_out,
    mode,
    eps,
    post_eps,
    peaks=None,
    sigmoid_table=None,
    fast_norms=None,
):
    if fast_norms is None:
        fast_norms = envs.VLLM_ROCM_GLIMMER_FAST_NORMS
    options = dict(
        mode=mode,
        eps=eps,
        post_eps=post_eps,
        weight_fp32=weight.dtype == torch.float32,
        post_fp32=post.dtype == torch.float32,
        gate_stride=residual.stride(0) if mode == 4 else 0,
        shared_peak=peaks is not None,
        fast_norms=bool(fast_norms),
    )
    tensors = (
        x,
        residual,
        weight,
        post,
        q,
        scale,
        sums,
        residual_out,
        scale if peaks is None else peaks,
        x if sigmoid_table is None else sigmoid_table,
    )
    _run(
        "fused_glimmer_int8",
        _launch,
        tensors,
        (0, 1, 4, 5, 6, 7, 8),
        (x.shape[0], q.shape[1], _stream(x)),
        options,
    )


@flyc.kernel
def _ar_sandwich_quant(
    local_partial,
    rx_ring,
    slot_seq,
    residual,
    weight,
    post,
    q,
    scales,
    sums,
    residual_out,
    width: fx.Constexpr,
    eps: fx.Constexpr,
    post_eps: fx.Constexpr,
    weight_fp32: fx.Constexpr,
    post_fp32: fx.Constexpr,
    ring_mask: fx.Constexpr,
    slot_stride_bytes: fx.Constexpr,
    rank: fx.Constexpr,
):
    """Fused TP2 post-AllReduce partial sum + sandwich RMSNorm + exact INT8 quant.

    Reads BOTH shard partials (`local_partial` + `peer_partial` from either a
    direct buffer or the active P2P RX ring slot), `residual`, `post`, and
    `weight` in a single hoisted load wave BEFORE barrier #1 (20/20
    `global_load_b128`s for BF16 weights at width=6656, 0 loads after barrier
    #1), eliminating the intermediate BF16 hidden-state HBM round-trip while
    preserving bit-exact (`diff_bytes == 0`) parity with separate
    `all_reduce + K4 sandwich_norm`.
    """
    groups = width // 256
    rounds = (groups + 7) // 8
    row = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    lane, wave = thread % 32, thread // 32
    col = thread * 8
    values = fx.make_rmem_tensor(rounds * 8, fx.Float32)
    local = fx.make_rmem_tensor(1, fx.Float32)
    local[0] = fx.Float32(0)

    shared = fx.SharedAllocator()
    storage = shared.allocate(fx.Array[fx.Float32, 24, 16]).peek()
    ptr = storage.ptr
    slots = storage.view(fx.make_layout(24, 1))

    def bf16(value):
        return _f32(llvm.fptrunc(_ty("bf16"), _raw(value)))

    def chunk(tensor, pos, fp32=False):
        scalar = "f32" if fp32 else "bf16"
        size = 4 if fp32 else 2
        return _load(_gep(_base(tensor), pos * size), _vec(8, scalar), size)

    def element(vector, e, fp32=False):
        return fx.Float32(_at(vector, e)) if fp32 else _f32(_at(vector, e))

    def reduce(value, slot, peak):
        for shift in fx.range_constexpr(5):
            peer = fx.gpu.shuffle_xor(value, 1 << shift, 32)
            if fx.const_expr(peak):
                value = fx.Float32(llvm.intr_maxnum(_raw(value), _raw(peer)))
            else:
                value = value + peer
        if lane == 0:
            fx.ptr_store(value, ptr + fx.Int32(wave) + slot)
        _lds_barrier()
        result = slots[slot]
        for w in fx.range_constexpr(1, 8):
            part = slots[slot + w]
            if fx.const_expr(peak):
                result = fx.Float32(llvm.intr_maxnum(_raw(result), _raw(part)))
            else:
                result = result + part
        return result

    if fx.const_expr(ring_mask == 0):
        peer_base = _base(rx_ring)
    else:
        seq_val = fx.Uint32(_load(_base(slot_seq), _ty("i32"), 4))
        ring_slot = seq_val & fx.Uint32(ring_mask)
        peer_base = _gep(_base(rx_ring), ring_slot * fx.Uint32(slot_stride_bytes))

    # Hoist all 5 input tensors across all rounds into one overlapping load
    # wave before barrier #1 (zero global loads after barrier #1).
    loc_raw, peer_raw, rv_raw, pw_raw, w_raw = [], [], [], [], []
    for step in fx.range_constexpr(rounds):
        if fx.const_expr(step * 8 + 8 <= groups):
            c_safe = col + step * 2048
        else:
            valid = step * 8 + wave < groups
            c_safe = fx.Uint32(
                llvm.select(
                    _raw(valid), _raw(col + step * 2048), _raw(fx.Uint32(0))
                )
            )
        off_b = (row * width + c_safe) * 2
        loc_raw.append(_load(_gep(_base(local_partial), off_b), _vec(8, "bf16"), 2))
        peer_raw.append(_load(_gep(peer_base, off_b), _vec(8, "bf16"), 2))
        rv_raw.append(_load(_gep(_base(residual), off_b), _vec(8, "bf16"), 2))
        pw_raw.append(chunk(post, c_safe, post_fp32))
        w_raw.append(chunk(weight, c_safe, weight_fp32))

    # Pass 1: Fixed-rank-order BF16 partial sum (matches rdna_ar sum_bf16) +
    # post-norm sum-of-squares in exact left-associative order matching K4;
    # pack summed BF16 in 16 VGPRs (zero spills).
    sum_raw = []
    for step in fx.range_constexpr(rounds):
        svec = llvm.mlir_undef(_vec(8, "bf16"))
        for e in fx.range_constexpr(8):
            a = element(loc_raw[step], e)
            b = element(peer_raw[step], e)
            s_f32 = (b + a) if fx.const_expr(rank != 0) else (a + b)
            s_bf16 = llvm.fptrunc(_ty("bf16"), _raw(s_f32))
            svec = llvm.insertelement(svec, s_bf16, _raw(fx.Int32(e)))
        sum_raw.append(svec)

        def _acc_sum2(s):
            for e in fx.range_constexpr(8):
                v = element(sum_raw[s], e)
                local[0] = local[0] + v * v

        if fx.const_expr(step * 8 + 8 <= groups):
            _acc_sum2(step)
        else:
            if step * 8 + wave < groups:
                _acc_sum2(step)

    inv = reduce(local[0], 0, False) / fx.Float32(width) + post_eps
    inv = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv)))

    # Pass 2: Post-norm + residual add + vectorized BF16 residual_out store +
    # pre-norm sum-of-squares.
    local[0] = fx.Float32(0)
    for step in fx.range_constexpr(rounds):
        def _post_res(s):
            c = col + s * 2048
            out_vec = llvm.mlir_undef(_vec(8, "bf16"))
            for e in fx.range_constexpr(8):
                v = element(sum_raw[s], e) * inv
                v = v * (element(pw_raw[s], e, post_fp32) + 1.0) + element(
                    rv_raw[s], e
                )
                values[s * 8 + e] = v
                local[0] = local[0] + v * v
                out_vec = llvm.insertelement(
                    out_vec,
                    llvm.fptrunc(_ty("bf16"), _raw(v)),
                    _raw(fx.Int32(e)),
                )
            llvm.store(
                out_vec,
                _gep(_base(residual_out), (row * width + c) * 2),
                alignment=2,
            )

        if fx.const_expr(step * 8 + 8 <= groups):
            _post_res(step)
        else:
            if step * 8 + wave < groups:
                _post_res(step)

    inv = reduce(local[0], 8, False) / fx.Float32(width) + eps
    inv = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv)))

    # Pass 3: Pre-norm + exact row absmax + exact fractional_q4 INT8 quant.
    local[0] = fx.Float32(0)
    for step in fx.range_constexpr(rounds):
        def _finish_norm(s):
            for e in fx.range_constexpr(8):
                v = values[s * 8 + e]
                v = bf16(v * inv * (element(w_raw[s], e, weight_fp32) + 1.0))
                values[s * 8 + e] = v
                local[0] = fx.Float32(
                    llvm.intr_maxnum(_raw(local[0]), llvm.intr_fabs(_raw(v)))
                )

        if fx.const_expr(step * 8 + 8 <= groups):
            _finish_norm(step)
        else:
            if step * 8 + wave < groups:
                _finish_norm(step)

    peak = reduce(local[0], 16, True)
    scale = fx.Float32(
        llvm.intr_maxnum(_raw(peak / 127.0), _raw(fx.Float32(2.0**-24)))
    )
    scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
    if thread == 0:
        llvm.store(_raw(scale), _gep(_base(scales), row * 4), alignment=4)

    for step in fx.range_constexpr(rounds):
        if step * 8 + wave < groups:
            c = col + step * 2048
            total = fx.Int32(0)
            words = []
            for e in fx.range_constexpr(8):
                v = values[step * 8 + e]
                code = llvm.intr_rint(_raw(v / scale))
                code = llvm.intr_minnum(code, _raw(fx.Float32(127.0)))
                code = llvm.intr_maxnum(code, _raw(fx.Float32(-127.0)))
                qi = llvm.fptosi(_ty("i32"), code)
                total = total + fx.Int32(qi)
                byte = (fx.Uint32(qi) & 255) << (8 * (e % 4))
                if e % 4:
                    words[-1] = words[-1] | byte
                else:
                    words.append(byte)
            packed = llvm.mlir_undef(_vec(2, "i32"))
            for e, word in enumerate(words):
                packed = llvm.insertelement(packed, _raw(word), _raw(fx.Int32(e)))
            llvm.store(packed, _gep(_base(q), row * width + c), alignment=4)
            for shift in fx.range_constexpr(5):
                total += fx.gpu.shuffle_xor(total, 1 << shift, 32)
            if lane == 0:
                at = (row * groups + step * 8 + wave) * 4
                llvm.store(_raw(total), _gep(_base(sums), at), alignment=4)


@flyc.jit
def _launch_ar_sandwich_quant(
    local_partial,
    rx_ring,
    slot_seq,
    residual,
    w,
    post,
    q,
    scale,
    sums,
    r_out,
    m: fx.Int32,
    width: fx.Constexpr,
    stream: fx.Stream,
    eps: fx.Constexpr,
    post_eps: fx.Constexpr,
    weight_fp32: fx.Constexpr,
    post_fp32: fx.Constexpr,
    ring_mask: fx.Constexpr,
    slot_stride_bytes: fx.Constexpr,
    rank: fx.Constexpr,
):
    _ar_sandwich_quant(
        local_partial,
        rx_ring,
        slot_seq,
        residual,
        w,
        post,
        q,
        scale,
        sums,
        r_out,
        width,
        eps,
        post_eps,
        weight_fp32,
        post_fp32,
        ring_mask,
        slot_stride_bytes,
        rank,
    ).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)


def run_ar_sandwich_quant(
    local_partial,
    rx_ring,
    residual,
    weight,
    post,
    q,
    scale,
    sums,
    residual_out,
    eps,
    post_eps,
    *,
    slot_seq=None,
    ring_mask=0,
    slot_stride_bytes=0,
    rank=0,
):
    if slot_seq is None:
        slot_seq = sums
    options = dict(
        eps=float(eps),
        post_eps=float(post_eps),
        weight_fp32=weight.dtype == torch.float32,
        post_fp32=post.dtype == torch.float32,
        ring_mask=int(ring_mask),
        slot_stride_bytes=int(slot_stride_bytes),
        rank=int(rank),
    )
    tensors = (
        local_partial,
        rx_ring,
        slot_seq,
        residual,
        weight,
        post,
        q,
        scale,
        sums,
        residual_out,
    )
    dynamic = (0, 1, 3, 6, 7, 8, 9) if ring_mask == 0 else (0, 3, 6, 7, 8, 9)
    _run(
        "ar_sandwich_quant",
        _launch_ar_sandwich_quant,
        tensors,
        dynamic,
        (local_partial.shape[0], q.shape[1], _stream(local_partial)),
        options,
    )


def warm_up_ar_sandwich_quant(
    device,
    width=6656,
    *,
    eps=1e-5,
    post_eps=1e-8,
    weight_dtype=torch.bfloat16,
    post_dtype=torch.bfloat16,
    rank=0,
    slot_stride_bytes=532496,
    mid_slot_stride_bytes=524288,
):
    """Precompile direct and ring-indexed ar_sandwich_quant specializations."""
    m = 2
    loc = torch.zeros((m, width), dtype=torch.bfloat16).to(device)
    res = torch.zeros((m, width), dtype=torch.bfloat16).to(device)
    w = torch.zeros((width,), dtype=weight_dtype).to(device)
    p = torch.zeros((width,), dtype=post_dtype).to(device)
    q = torch.empty((m, width), dtype=torch.int8, device=device)
    sc = torch.empty((m,), dtype=torch.float32, device=device)
    sm = torch.empty((m, width // 256), dtype=torch.int32, device=device)
    ro = torch.empty((m, width), dtype=torch.bfloat16, device=device)
    seq = torch.zeros((1,), dtype=torch.int32).to(device)
    # Direct 2-buffer mode + 2-slot small ring + 4-slot mid ring
    run_ar_sandwich_quant(
        loc, loc, res, w, p, q, sc, sm, ro, eps, post_eps, rank=rank
    )
    small_ring = torch.zeros((2 * slot_stride_bytes,), dtype=torch.uint8).to(device)
    run_ar_sandwich_quant(
        loc,
        small_ring,
        res,
        w,
        p,
        q,
        sc,
        sm,
        ro,
        eps,
        post_eps,
        slot_seq=seq,
        ring_mask=1,
        slot_stride_bytes=slot_stride_bytes,
        rank=rank,
    )
    mid_ring = torch.zeros((4 * mid_slot_stride_bytes,), dtype=torch.uint8).to(device)
    run_ar_sandwich_quant(
        loc,
        mid_ring,
        res,
        w,
        p,
        q,
        sc,
        sm,
        ro,
        eps,
        post_eps,
        slot_seq=seq,
        ring_mask=3,
        slot_stride_bytes=mid_slot_stride_bytes,
        rank=rank,
    )
