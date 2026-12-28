# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL Wave32 DFlash-2 drafter grouped depthwise convolution and
1-load hoisted RMSNorm / fused conv-residual-norm kernels for RDNA 3
(`gfx1100`), RDNA 3.5 (`gfx1151`), and RDNA 4 (`gfx1201`).

Opt-in via `VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FAST_CONV_NORM=1` (default OFF).
All kernels read `block_size` dynamically from a 1-element int32 device tensor
so a single captured HIP graph serves every draft block width with 0 late JIT.
"""

from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

_compiled: dict[tuple, Callable[..., None]] = {}
_builders: dict[tuple, Callable] = {}


def _ty(name: str):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, offset):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(offset, int):
        return llvm.getelementptr(ptr.type, ptr, [], [offset], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(offset))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _load(ptr, kind, align: int):
    return llvm.load(kind, ptr, alignment=align)


def _at(vector, index: int):
    return llvm.extractelement(vector, _raw(fx.Int32(index)))


def _f32(val):
    return fx.Float32(llvm.fpext(_ty("f32"), val))


def _bf16_round_f32(val: fx.Float32) -> fx.Float32:
    return _f32(llvm.fptrunc(_ty("bf16"), _raw(val)))


def _pack_v8_bf16(vals: list[fx.Float32]):
    vec = llvm.mlir_undef(_vec(8, "bf16"))
    for i in fx.range_constexpr(8):
        vec = llvm.insertelement(
            vec, llvm.fptrunc(_ty("bf16"), _raw(vals[i])), _raw(fx.Int32(i))
        )
    return vec


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _stream(tensor: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(tensor.device))


def _run_dynamic(key: tuple, launch: Callable, tensors: tuple, runtime_args: tuple):
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for idx in range(len(tensors)):
            wrapped[idx].mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for idx in range(len(tensors)):
        wrapped[idx].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


def _get_grouped_conv_launcher(
    num_channels: int, group_size: int, taps: int
) -> Callable:
    """Wave32 FlyDSL grouped depthwise causal convolution (`0` LDS, `0` barriers).

    Each thread processes 8 contiguous BF16 channels via 128-bit `global_load_b128`
    and `global_store_b128` (alignment=2 safe for odd BF16 pointers). When
    `group_size % 8 == 0`, all 8 channels share one `delta` element per tap.
    """
    key = ("grouped_conv", num_channels, group_size, taps)
    if key in _builders:
        return _builders[key]

    assert num_channels % 8 == 0
    threads = 128  # 4 Wave32s -> 1024 channels / WG
    vec_width = 8
    shared_grp = group_size % vec_width == 0
    kname = f"glimmer_rdna_dflash2_conv_c{num_channels}_g{group_size}_t{taps}"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        x: fx.Tensor,
        delta: fx.Tensor,
        base: fx.Tensor,
        out: fx.Tensor,
        block_size_t: fx.Tensor,
        x_stride_row: fx.Int32,
        d_stride_row: fx.Int32,
        d_stride_tap: fx.Int32,
        b_stride_tap: fx.Int32,
        o_stride_row: fx.Int32,
    ):
        xp, dp, bp, op = _base(x), _base(delta), _base(base), _base(out)
        bsp = _base(block_size_t)

        row = fx.Uint32(fx.block_idx.y)
        tid = fx.Uint32(fx.thread_idx.x)
        col = (fx.Uint32(fx.block_idx.x) * fx.Uint32(threads) + tid) * fx.Uint32(
            vec_width
        )
        if col < fx.Uint32(num_channels):
            block_size = fx.Uint32(_load(bsp, _ty("i32"), 4))
            pos = row % block_size
            xr_s = fx.Uint32(_raw(x_stride_row))
            dr_s = fx.Uint32(_raw(d_stride_row))
            dt_s = fx.Uint32(_raw(d_stride_tap))
            bt_s = fx.Uint32(_raw(b_stride_tap))
            or_s = fx.Uint32(_raw(o_stride_row))

            d_row_off = row * dr_s
            x0_v = _load(
                _gep(xp, (row * xr_s + col) * fx.Uint32(2)), _vec(8, "bf16"), 2
            )
            b0_v = _load(_gep(bp, col * fx.Uint32(2)), _vec(8, "bf16"), 2)
            if fx.const_expr(shared_grp):
                grp = col // fx.Uint32(group_size)
                d0_s = _f32(
                    _load(_gep(dp, (d_row_off + grp) * fx.Uint32(2)), _ty("bf16"), 2)
                )
                acc = [
                    (_f32(_at(b0_v, e)) + d0_s) * _f32(_at(x0_v, e))
                    for e in range(vec_width)
                ]
            else:
                acc = []
                for e in fx.range_constexpr(vec_width):
                    grp_e = (col + fx.Uint32(e)) // fx.Uint32(group_size)
                    de = _f32(
                        _load(
                            _gep(dp, (d_row_off + grp_e) * fx.Uint32(2)),
                            _ty("bf16"),
                            2,
                        )
                    )
                    acc.append((_f32(_at(b0_v, e)) + de) * _f32(_at(x0_v, e)))

            acc_r = fx.make_rmem_tensor(vec_width, fx.Float32)
            for e in fx.range_constexpr(vec_width):
                acc_r[e] = acc[e]

            for tap in fx.range_constexpr(1, taps):
                if pos >= fx.Uint32(tap):
                    xt_v = _load(
                        _gep(
                            xp,
                            ((row - fx.Uint32(tap)) * xr_s + col) * fx.Uint32(2),
                        ),
                        _vec(8, "bf16"),
                        2,
                    )
                    bt_v = _load(
                        _gep(bp, (fx.Uint32(tap) * bt_s + col) * fx.Uint32(2)),
                        _vec(8, "bf16"),
                        2,
                    )
                    if fx.const_expr(shared_grp):
                        grp = col // fx.Uint32(group_size)
                        dt_val = _f32(
                            _load(
                                _gep(
                                    dp,
                                    (d_row_off + fx.Uint32(tap) * dt_s + grp)
                                    * fx.Uint32(2),
                                ),
                                _ty("bf16"),
                                2,
                            )
                        )
                        for e in fx.range_constexpr(vec_width):
                            coeff = _f32(_at(bt_v, e)) + dt_val
                            acc_r[e] = acc_r[e] + coeff * _f32(_at(xt_v, e))
                    else:
                        for e in fx.range_constexpr(vec_width):
                            grp_e = (col + fx.Uint32(e)) // fx.Uint32(group_size)
                            de = _f32(
                                _load(
                                    _gep(
                                        dp,
                                        (d_row_off + fx.Uint32(tap) * dt_s + grp_e)
                                        * fx.Uint32(2),
                                    ),
                                    _ty("bf16"),
                                    2,
                                )
                            )
                            coeff = _f32(_at(bt_v, e)) + de
                            acc_r[e] = acc_r[e] + coeff * _f32(_at(xt_v, e))

            out_vec = _pack_v8_bf16([acc_r[e] for e in range(vec_width)])
            llvm.store(
                out_vec,
                _gep(op, (row * or_s + col) * fx.Uint32(2)),
                alignment=2,
            )

    @flyc.jit
    def _launch(
        x: fx.Tensor,
        delta: fx.Tensor,
        base: fx.Tensor,
        out: fx.Tensor,
        block_size_t: fx.Tensor,
        x_stride_row: fx.Int32,
        d_stride_row: fx.Int32,
        d_stride_tap: fx.Int32,
        b_stride_tap: fx.Int32,
        o_stride_row: fx.Int32,
        grid_c: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            x,
            delta,
            base,
            out,
            block_size_t,
            x_stride_row,
            d_stride_row,
            d_stride_tap,
            b_stride_tap,
            o_stride_row,
        ).launch(grid=(grid_c, grid_m, 1), block=(threads, 1, 1), stream=stream)

    _builders[key] = _launch
    return _launch


def _get_conv_residual_norm_launcher(
    num_channels: int,
    group_size: int,
    taps: int,
    eps: float,
    weight_fp32: bool,
) -> Callable:
    """1-load hoisted Wave32 FlyDSL fused `conv.finish + residual_add + RMSNorm`.

    Hoists all loads (`x`, `base`, `delta`, `residual`, `weight`) BEFORE the
    single cross-wave variance reduction barrier -> 0 global loads after barrier,
    eliminating one kernel launch and one `[M, hidden]` BF16 HBM round-trip.
    """
    key = ("conv_res_norm", num_channels, group_size, taps, eps, weight_fp32)
    if key in _builders:
        return _builders[key]

    assert num_channels % 8 == 0
    threads = 256  # 8 Wave32s -> 2048 channels/round
    stride_round = threads * 8
    rounds = (num_channels + stride_round - 1) // stride_round
    shared_grp = group_size % 8 == 0
    w_tag = "f32" if weight_fp32 else "bf16"
    kname = (
        f"glimmer_rdna_dflash2_conv_res_norm_c{num_channels}"
        f"_g{group_size}_t{taps}_{w_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        x: fx.Tensor,
        delta: fx.Tensor,
        base: fx.Tensor,
        residual: fx.Tensor,
        weight: fx.Tensor,
        out: fx.Tensor,
        residual_out: fx.Tensor,
        block_size_t: fx.Tensor,
        x_stride_row: fx.Int32,
        d_stride_row: fx.Int32,
        d_stride_tap: fx.Int32,
        b_stride_tap: fx.Int32,
        r_stride_row: fx.Int32,
    ):
        xp, dp, bp = _base(x), _base(delta), _base(base)
        rp, wp = _base(residual), _base(weight)
        op, rop = _base(out), _base(residual_out)
        bsp = _base(block_size_t)

        row = fx.Uint32(fx.block_idx.x)
        tid = fx.Uint32(fx.thread_idx.x)
        lane, wave = tid % fx.Uint32(32), tid // fx.Uint32(32)
        block_size = fx.Uint32(_load(bsp, _ty("i32"), 4))
        pos = row % block_size

        xr_s = fx.Uint32(_raw(x_stride_row))
        dr_s = fx.Uint32(_raw(d_stride_row))
        dt_s = fx.Uint32(_raw(d_stride_tap))
        bt_s = fx.Uint32(_raw(b_stride_tap))
        rr_s = fx.Uint32(_raw(r_stride_row))
        d_row_off = row * dr_s

        res_vals = fx.make_rmem_tensor(rounds * 8, fx.Float32)
        w_vals = fx.make_rmem_tensor(rounds * 8, fx.Float32)
        ss = fx.make_rmem_tensor(1, fx.Float32)
        ss[0] = fx.Float32(0.0)

        w_elem_ty = "f32" if weight_fp32 else "bf16"
        w_elem_bytes = 4 if weight_fp32 else 2

        # Phase 1: Single-pass hoisted load + conv + residual update + sum-sq.
        for step in fx.range_constexpr(rounds):
            col = tid * fx.Uint32(8) + fx.Uint32(step * stride_round)
            if col < fx.Uint32(num_channels):
                x0_v = _load(
                    _gep(xp, (row * xr_s + col) * fx.Uint32(2)), _vec(8, "bf16"), 2
                )
                b0_v = _load(_gep(bp, col * fx.Uint32(2)), _vec(8, "bf16"), 2)
                rv = _load(
                    _gep(rp, (row * rr_s + col) * fx.Uint32(2)), _vec(8, "bf16"), 2
                )
                wv = _load(
                    _gep(wp, col * fx.Uint32(w_elem_bytes)),
                    _vec(8, w_elem_ty),
                    w_elem_bytes,
                )

                acc_r = fx.make_rmem_tensor(8, fx.Float32)
                if fx.const_expr(shared_grp):
                    grp = col // fx.Uint32(group_size)
                    d0_s = _f32(
                        _load(
                            _gep(dp, (d_row_off + grp) * fx.Uint32(2)),
                            _ty("bf16"),
                            2,
                        )
                    )
                    for e in fx.range_constexpr(8):
                        acc_r[e] = (_f32(_at(b0_v, e)) + d0_s) * _f32(_at(x0_v, e))
                else:
                    for e in fx.range_constexpr(8):
                        grp_e = (col + fx.Uint32(e)) // fx.Uint32(group_size)
                        de = _f32(
                            _load(
                                _gep(dp, (d_row_off + grp_e) * fx.Uint32(2)),
                                _ty("bf16"),
                                2,
                            )
                        )
                        acc_r[e] = (_f32(_at(b0_v, e)) + de) * _f32(_at(x0_v, e))

                for tap in fx.range_constexpr(1, taps):
                    if pos >= fx.Uint32(tap):
                        xt_v = _load(
                            _gep(
                                xp,
                                ((row - fx.Uint32(tap)) * xr_s + col) * fx.Uint32(2),
                            ),
                            _vec(8, "bf16"),
                            2,
                        )
                        bt_v = _load(
                            _gep(bp, (fx.Uint32(tap) * bt_s + col) * fx.Uint32(2)),
                            _vec(8, "bf16"),
                            2,
                        )
                        if fx.const_expr(shared_grp):
                            grp = col // fx.Uint32(group_size)
                            dt_val = _f32(
                                _load(
                                    _gep(
                                        dp,
                                        (d_row_off + fx.Uint32(tap) * dt_s + grp)
                                        * fx.Uint32(2),
                                    ),
                                    _ty("bf16"),
                                    2,
                                )
                            )
                            for e in fx.range_constexpr(8):
                                acc_r[e] = acc_r[e] + (
                                    _f32(_at(bt_v, e)) + dt_val
                                ) * _f32(_at(xt_v, e))
                        else:
                            for e in fx.range_constexpr(8):
                                grp_e = (col + fx.Uint32(e)) // fx.Uint32(group_size)
                                de = _f32(
                                    _load(
                                        _gep(
                                            dp,
                                            (d_row_off + fx.Uint32(tap) * dt_s + grp_e)
                                            * fx.Uint32(2),
                                        ),
                                        _ty("bf16"),
                                        2,
                                    )
                                )
                                acc_r[e] = acc_r[e] + (_f32(_at(bt_v, e)) + de) * _f32(
                                    _at(xt_v, e)
                                )

                # Round conv -> BF16, add residual -> BF16 (matching unfused
                # conv.finish + vllm::fused_add_rms_norm_kernel).
                r_out_elems = []
                local_ss = ss[0]
                for e in fx.range_constexpr(8):
                    conv_bf = _bf16_round_f32(acc_r[e])
                    r_new = _bf16_round_f32(conv_bf + _f32(_at(rv, e)))
                    res_vals[step * 8 + e] = r_new
                    r_out_elems.append(r_new)
                    local_ss = local_ss + r_new * r_new
                    if fx.const_expr(weight_fp32):
                        w_vals[step * 8 + e] = fx.Float32(_at(wv, e))
                    else:
                        w_vals[step * 8 + e] = _f32(_at(wv, e))
                ss[0] = local_ss
                llvm.store(
                    _pack_v8_bf16(r_out_elems),
                    _gep(rop, (row * rr_s + col) * fx.Uint32(2)),
                    alignment=2,
                )

        # Phase 2: Wave32 shuffle + 8-slot LDS variance reduction.
        val = ss[0]
        for shift in fx.range_constexpr(5):
            val = val + fx.gpu.shuffle_xor(val, 1 << shift, 32)
        shared = fx.SharedAllocator()
        storage = shared.allocate(fx.Array[fx.Float32, 8, 16]).peek()
        slots = storage.view(fx.make_layout(8, 1))
        if lane == fx.Uint32(0):
            fx.ptr_store(val, storage.ptr + fx.Int32(_raw(wave)))
        _lds_barrier()
        total = slots[0]
        for w_idx in fx.range_constexpr(1, 8):
            total = total + slots[w_idx]
        inv = fx.Float32(1.0) / fx.Float32(
            llvm.intr_sqrt(
                _raw(total / fx.Float32(float(num_channels)) + fx.Float32(eps))
            )
        )

        # Phase 3: Pure-register normalize + vectorized BF16 store (0 global loads!).
        for step in fx.range_constexpr(rounds):
            col = tid * fx.Uint32(8) + fx.Uint32(step * stride_round)
            if col < fx.Uint32(num_channels):
                out_elems = [
                    res_vals[step * 8 + e] * inv * w_vals[step * 8 + e]
                    for e in range(8)
                ]
                llvm.store(
                    _pack_v8_bf16(out_elems),
                    _gep(op, (row * fx.Uint32(num_channels) + col) * fx.Uint32(2)),
                    alignment=2,
                )

    @flyc.jit
    def _launch(
        x: fx.Tensor,
        delta: fx.Tensor,
        base: fx.Tensor,
        residual: fx.Tensor,
        weight: fx.Tensor,
        out: fx.Tensor,
        residual_out: fx.Tensor,
        block_size_t: fx.Tensor,
        x_stride_row: fx.Int32,
        d_stride_row: fx.Int32,
        d_stride_tap: fx.Int32,
        b_stride_tap: fx.Int32,
        r_stride_row: fx.Int32,
        m_i32: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            x,
            delta,
            base,
            residual,
            weight,
            out,
            residual_out,
            block_size_t,
            x_stride_row,
            d_stride_row,
            d_stride_tap,
            b_stride_tap,
            r_stride_row,
        ).launch(grid=(m_i32, 1, 1), block=(threads, 1, 1), stream=stream)

    _builders[key] = _launch
    return _launch


def _get_drafter_rms_norm_launcher(
    width: int, eps: float, has_residual: bool, weight_fp32: bool
) -> Callable:
    """1-load hoisted Wave32 FlyDSL RMSNorm (+ optional fused residual add).

    Standard Qwen3 / DFlash2 RMSNorm: `bf16(x * rsqrt(mean(x^2) + eps) * w)`.
    """
    key = ("drafter_rms_norm", width, eps, has_residual, weight_fp32)
    if key in _builders:
        return _builders[key]

    assert width % 8 == 0
    threads = 256
    stride_round = threads * 8
    rounds = (width + stride_round - 1) // stride_round
    r_tag = "res" if has_residual else "plain"
    w_tag = "f32" if weight_fp32 else "bf16"
    kname = f"glimmer_rdna_drafter_rmsnorm_{r_tag}_w{width}_{w_tag}"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        x: fx.Tensor,
        residual: fx.Tensor,
        weight: fx.Tensor,
        out: fx.Tensor,
        residual_out: fx.Tensor,
        x_stride_row: fx.Int32,
        r_stride_row: fx.Int32,
    ):
        xp, rp, wp = _base(x), _base(residual), _base(weight)
        op, rop = _base(out), _base(residual_out)

        row = fx.Uint32(fx.block_idx.x)
        tid = fx.Uint32(fx.thread_idx.x)
        lane, wave = tid % fx.Uint32(32), tid // fx.Uint32(32)
        xr_s = fx.Uint32(_raw(x_stride_row))
        rr_s = fx.Uint32(_raw(r_stride_row))

        vals = fx.make_rmem_tensor(rounds * 8, fx.Float32)
        w_vals = fx.make_rmem_tensor(rounds * 8, fx.Float32)
        ss = fx.make_rmem_tensor(1, fx.Float32)
        ss[0] = fx.Float32(0.0)

        w_elem_ty = "f32" if weight_fp32 else "bf16"
        w_elem_bytes = 4 if weight_fp32 else 2

        for step in fx.range_constexpr(rounds):
            col = tid * fx.Uint32(8) + fx.Uint32(step * stride_round)
            if col < fx.Uint32(width):
                xv = _load(
                    _gep(xp, (row * xr_s + col) * fx.Uint32(2)), _vec(8, "bf16"), 2
                )
                wv = _load(
                    _gep(wp, col * fx.Uint32(w_elem_bytes)),
                    _vec(8, w_elem_ty),
                    w_elem_bytes,
                )
                if fx.const_expr(has_residual):
                    rv = _load(
                        _gep(rp, (row * rr_s + col) * fx.Uint32(2)),
                        _vec(8, "bf16"),
                        2,
                    )
                local_ss = ss[0]
                r_elems = []
                for e in fx.range_constexpr(8):
                    v = _f32(_at(xv, e))
                    if fx.const_expr(has_residual):
                        v = _bf16_round_f32(v + _f32(_at(rv, e)))
                        r_elems.append(v)
                    vals[step * 8 + e] = v
                    local_ss = local_ss + v * v
                    if fx.const_expr(weight_fp32):
                        w_vals[step * 8 + e] = fx.Float32(_at(wv, e))
                    else:
                        w_vals[step * 8 + e] = _f32(_at(wv, e))
                ss[0] = local_ss
                if fx.const_expr(has_residual):
                    llvm.store(
                        _pack_v8_bf16(r_elems),
                        _gep(rop, (row * rr_s + col) * fx.Uint32(2)),
                        alignment=2,
                    )

        val = ss[0]
        for shift in fx.range_constexpr(5):
            val = val + fx.gpu.shuffle_xor(val, 1 << shift, 32)
        shared = fx.SharedAllocator()
        storage = shared.allocate(fx.Array[fx.Float32, 8, 16]).peek()
        slots = storage.view(fx.make_layout(8, 1))
        if lane == fx.Uint32(0):
            fx.ptr_store(val, storage.ptr + fx.Int32(_raw(wave)))
        _lds_barrier()
        total = slots[0]
        for w_idx in fx.range_constexpr(1, 8):
            total = total + slots[w_idx]
        inv = fx.Float32(1.0) / fx.Float32(
            llvm.intr_sqrt(_raw(total / fx.Float32(float(width)) + fx.Float32(eps)))
        )

        for step in fx.range_constexpr(rounds):
            col = tid * fx.Uint32(8) + fx.Uint32(step * stride_round)
            if col < fx.Uint32(width):
                out_elems = [
                    vals[step * 8 + e] * inv * w_vals[step * 8 + e] for e in range(8)
                ]
                llvm.store(
                    _pack_v8_bf16(out_elems),
                    _gep(op, (row * fx.Uint32(width) + col) * fx.Uint32(2)),
                    alignment=2,
                )

    @flyc.jit
    def _launch(
        x: fx.Tensor,
        residual: fx.Tensor,
        weight: fx.Tensor,
        out: fx.Tensor,
        residual_out: fx.Tensor,
        x_stride_row: fx.Int32,
        r_stride_row: fx.Int32,
        m_i32: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            x, residual, weight, out, residual_out, x_stride_row, r_stride_row
        ).launch(grid=(m_i32, 1, 1), block=(threads, 1, 1), stream=stream)

    _builders[key] = _launch
    return _launch


def is_rdna_flydsl_supported() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.models.muse_glimmer.amd.int4_rdna3 import _has_flydsl
    from vllm.platforms.rocm import on_gfx1100, on_gfx1151, on_gfx1201

    return _has_flydsl() and (on_gfx1100() or on_gfx1151() or on_gfx1201())


def dflash2_grouped_conv_flydsl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Wave32 FlyDSL grouped depthwise conv (exact replacement for Triton)."""
    num_rows, num_channels = x.shape
    out = torch.empty_like(x)
    if num_rows == 0:
        return out
    taps = int(base.shape[0])
    launch = _get_grouped_conv_launcher(num_channels, group_size, taps)
    grid_c = (num_channels + 1024 - 1) // 1024
    # Pass raw 1D views over storage (respecting tensor data_ptr via slice!).
    x_s0 = int(x.stride(0)) if num_rows > 1 else num_channels
    d_s0 = int(delta.stride(0)) if num_rows > 1 else int(delta.stride(1)) * taps
    d_s1 = int(delta.stride(1))
    b_s0 = int(base.stride(0))
    o_s0 = int(out.stride(0)) if num_rows > 1 else num_channels
    if x.stride(-1) != 1:
        x = x.contiguous()
        x_s0 = int(x.stride(0))
    if delta.stride(-1) != 1:
        delta = delta.contiguous()
        d_s0, d_s1 = int(delta.stride(0)), int(delta.stride(1))
    if base.stride(-1) != 1:
        base = base.contiguous()
        b_s0 = int(base.stride(0))
    num_groups = num_channels // group_size
    x_span = (num_rows - 1) * x_s0 + num_channels
    d_span = (num_rows - 1) * d_s0 + (taps - 1) * d_s1 + num_groups
    b_span = (taps - 1) * b_s0 + num_channels
    tensors = (
        x.as_strided((max(1, x_span),), (1,)),
        delta.as_strided((max(1, d_span),), (1,)),
        base.as_strided((max(1, b_span),), (1,)),
        out.view(-1),
        block_size.view(-1),
    )
    ckey = ("grouped_conv", x.device, num_channels, group_size, taps)
    _run_dynamic(
        ckey,
        launch,
        tensors,
        (x_s0, d_s0, d_s1, b_s0, o_s0, grid_c, num_rows, _stream(x)),
    )
    return out


def dflash2_conv_residual_norm_flydsl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    block_size: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Wave32 FlyDSL `conv.finish + residual_add + RMSNorm`."""
    num_rows, num_channels = x.shape
    out = x.new_empty((num_rows, num_channels))
    res_out = residual.new_empty((num_rows, num_channels))
    if num_rows == 0:
        return out, res_out
    taps = int(base.shape[0])
    weight_fp32 = weight.dtype == torch.float32
    launch = _get_conv_residual_norm_launcher(
        num_channels, group_size, taps, float(eps), weight_fp32
    )
    if x.stride(-1) != 1:
        x = x.contiguous()
    if delta.stride(-1) != 1:
        delta = delta.contiguous()
    if base.stride(-1) != 1:
        base = base.contiguous()
    if residual.stride(-1) != 1:
        residual = residual.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    x_s0 = int(x.stride(0)) if num_rows > 1 else num_channels
    d_s0 = int(delta.stride(0)) if num_rows > 1 else int(delta.stride(1)) * taps
    d_s1 = int(delta.stride(1))
    b_s0 = int(base.stride(0))
    r_s0 = int(residual.stride(0)) if num_rows > 1 else num_channels
    if r_s0 != num_channels:
        residual = residual.contiguous()
        r_s0 = num_channels
    num_groups = num_channels // group_size
    x_span = (num_rows - 1) * x_s0 + num_channels
    d_span = (num_rows - 1) * d_s0 + (taps - 1) * d_s1 + num_groups
    b_span = (taps - 1) * b_s0 + num_channels
    r_span = (num_rows - 1) * r_s0 + num_channels
    tensors = (
        x.as_strided((max(1, x_span),), (1,)),
        delta.as_strided((max(1, d_span),), (1,)),
        base.as_strided((max(1, b_span),), (1,)),
        residual.as_strided((max(1, r_span),), (1,)),
        weight.view(-1),
        out.view(-1),
        res_out.view(-1),
        block_size.view(-1),
    )
    ckey = (
        "conv_res_norm",
        x.device,
        num_channels,
        group_size,
        taps,
        float(eps),
        weight_fp32,
    )
    _run_dynamic(
        ckey,
        launch,
        tensors,
        (x_s0, d_s0, d_s1, b_s0, r_s0, num_rows, _stream(x)),
    )
    return out, res_out


def drafter_rms_norm_flydsl(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """1-load hoisted Wave32 FlyDSL RMSNorm (+ optional fused residual add)."""
    orig_shape = x.shape
    width = orig_shape[-1]
    x2 = x.reshape(-1, width)
    num_rows = x2.shape[0]
    has_residual = residual is not None
    out = x2.new_empty((num_rows, width))
    res_out = x2.new_empty((num_rows, width)) if has_residual else None
    if num_rows == 0:
        if has_residual:
            assert res_out is not None
            return out.view(orig_shape), res_out.view(orig_shape)
        return out.view(orig_shape)

    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    x_s0 = int(x2.stride(0)) if num_rows > 1 else width
    x_span = (num_rows - 1) * x_s0 + width
    if has_residual:
        assert residual is not None and res_out is not None
        r2 = residual.reshape(-1, width)
        if r2.stride(-1) != 1 or (num_rows > 1 and r2.stride(0) != width):
            r2 = r2.contiguous()
        r_s0 = width
        r_span = (num_rows - 1) * r_s0 + width
        r_t = r2.as_strided((max(1, r_span),), (1,))
        ro_t = res_out.view(-1)
    else:
        r_s0 = x_s0
        r_t = x2.as_strided((max(1, x_span),), (1,))
        ro_t = out.view(-1)
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    weight_fp32 = weight.dtype == torch.float32
    launch = _get_drafter_rms_norm_launcher(
        width, float(eps), has_residual, weight_fp32
    )
    tensors = (
        x2.as_strided((max(1, x_span),), (1,)),
        r_t,
        weight.view(-1),
        out.view(-1),
        ro_t,
    )
    ckey = ("drafter_rms_norm", x.device, width, float(eps), has_residual, weight_fp32)
    _run_dynamic(ckey, launch, tensors, (x_s0, r_s0, num_rows, _stream(x)))
    if has_residual:
        assert res_out is not None
        return out.view(orig_shape), res_out.view(orig_shape)
    return out.view(orig_shape)


def _conv_res_norm_op(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    block_size: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return dflash2_conv_residual_norm_flydsl(
        x, delta, base, residual, weight, eps, block_size, group_size
    )


def _conv_res_norm_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    block_size: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


def _rms_norm_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if residual is None:
        out = drafter_rms_norm_flydsl(x, weight, eps, None)
        assert isinstance(out, torch.Tensor)
        return out, x.new_empty(0)
    out, res = drafter_rms_norm_flydsl(x, weight, eps, residual)
    return out, res


def _rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), (
        x.new_empty(0) if residual is None else torch.empty_like(residual)
    )


direct_register_custom_op(
    "glimmer_rdna_dflash2_conv_residual_norm",
    _conv_res_norm_op,
    fake_impl=_conv_res_norm_fake,
)
direct_register_custom_op(
    "glimmer_rdna_drafter_rms_norm",
    _rms_norm_op,
    fake_impl=_rms_norm_fake,
)

fused_conv_residual_norm = eager_bypass_custom_op(
    "glimmer_rdna_dflash2_conv_residual_norm", _conv_res_norm_op
)
fast_drafter_rms_norm_op = eager_bypass_custom_op(
    "glimmer_rdna_drafter_rms_norm", _rms_norm_op
)


def warm_up_drafter_conv_norm(
    device: torch.device,
    hidden_size: int,
    taps: int,
    group_size: int,
    eps: float,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Pre-compile all FlyDSL drafter conv & norm variants before serving."""
    m = 16
    x = torch.zeros((m, hidden_size), dtype=torch.bfloat16, device=device)
    r = torch.zeros_like(x)
    w = torch.zeros((hidden_size,), dtype=weight_dtype, device=device)
    base = torch.zeros((taps, hidden_size), dtype=torch.bfloat16, device=device)
    delta = torch.zeros(
        (m, taps, hidden_size // group_size), dtype=torch.bfloat16, device=device
    )
    bs = torch.tensor([16], dtype=torch.int32, device=device)
    dflash2_grouped_conv_flydsl(x, delta, base, bs, group_size)
    dflash2_conv_residual_norm_flydsl(x, delta, base, r, w, eps, bs, group_size)
    drafter_rms_norm_flydsl(x, w, eps, None)
    drafter_rms_norm_flydsl(x, w, eps, r)


def compiled_count() -> int:
    return len(_compiled)


def reset_cache() -> None:
    _compiled.clear()
    _builders.clear()
