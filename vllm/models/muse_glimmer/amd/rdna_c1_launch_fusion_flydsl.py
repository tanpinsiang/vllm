# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL 0.5.5 RDNA 3/3.5/4 (`gfx1100`/`gfx1151`/`gfx1201`) c1 launch-fusion
suite.

Four independent, default-OFF, 100% pure native FlyDSL 0.5.5 Wave32 kernels
(strictly `<= 4`-dword scalar loads `sMax <= 128`, ZERO `s_load_b256`, ZERO
HIP C++, ZERO Triton, ZERO inline assembly, ZERO weight repacking):

1. `(removed in Train 3)=0`
   Fused Weightless QK-RMSNorm + RoPE/NoPE + 64-bit Paged KV-Cache Scatter
   (0 LDS, 0 barriers, `block_size=16` & `64`, HND/LBHNC & NHD, `ROCM_RDNA_ATTN`
   / `TRITON_ATTN` / `AiterFlashAttentionBackend`, deletes 52 `reshape_and_cache`
   launches/step).

2. `VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT=0`
   1-pass Fused Apply-Gate (`a * sigmoid(g)`) + Exact IEEE-754 `fractional_q4`
   Peak-Act-Quant (0 HBM BF16 intermediate, `<= 48` VGPRs, `16 w/SIMD`, TP1
   `K=4096` & TP2 `K=2048`, BOTH `parallel=False` and `fractional_q4_tp_activations`
   `parallel=True`, deletes 52 `_apply_gate` / `_fused` launches/step).

3. `VLLM_ROCM_GLIMMER_RDNA_FUSED_SANDWICH_QUANT_V2=0`
   1-Load Hoisted 13-Wave (`K=6656 = 26x256 -> 2 rounds/thread, 0 tail branches`)
   Fused Sandwich RMSNorm + Residual + Exact IEEE-754 `fractional_q4` Peak-Act-Quant
   v2 (both TP1/reduced-input deleting 103 launches/step AND TP2 zero-copy P2P
   RX-ring `ar_sandwich_quant_v2`, `0` global loads after Barrier #1).

4. `(removed in Train 3)=0`
   Dual-arch (`gfx1201` + `gfx1100`/`gfx1151`) Wave32 BF16 WMMA streaming GEMM
   (`BM=16, BN=16, KW=4`, 0 LDS in K-loop, 0 split-K reduction launch) targeting
   the 10x/step unquantized BF16 `DFlashGroupedConv.kernel_projection`
   (`M<=32, N=1664, K=6656`) and 1x/step `CandidateSelector.hidden_projection`.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from packaging.version import Version

from vllm import envs
from vllm.models.muse_glimmer.amd.fuse_mlp import GlimmerInt8Input
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

GROUP = 256
_NEG_LOG2E = -1.4426950408889634
_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)
_SUPPORTED_ARCHS = ("gfx1201", "gfx1100", "gfx1151")

_compiled: dict[tuple, Callable[..., None]] = {}
_builders: dict[tuple, Callable] = {}
_compile_counter: list[int] = [0]


def get_compile_count() -> int:
    """Number of FlyDSL kernel compilations triggered by this module."""
    return _compile_counter[0]


def reset_compile_count() -> None:
    """Reset the compilation counter (used by zero-late-JIT tests)."""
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


def is_rdna_c1_supported(device: torch.device | None = None) -> bool:
    return _has_flydsl() and _arch_for_device(device) is not None


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 MLIR / LLVM Helpers (sMax <= 128, 0 inline asm)
# ---------------------------------------------------------------------------


def _ty(name: str):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep64(ptr, byte_offset_i64):
    """True 64-bit byte-offset GEP (overflow-proof for > 4 GiB KV pools)."""
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_i64, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_i64], _ty("i8"), flags
        )
    return llvm.getelementptr(
        ptr.type, ptr, [_raw(byte_offset_i64)], [-(2**31)], _ty("i8"), flags
    )


def _gep_u32(ptr, byte_offset_u32):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_u32, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_u32], _ty("i8"), flags
        )
    wide = llvm.zext(_ty("i64"), _raw(byte_offset_u32))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _load(ptr, kind, align: int):
    return llvm.load(kind, ptr, alignment=align)


def _store(val, ptr, align: int):
    llvm.store(_raw(val), ptr, alignment=align)


def _at(vector, index: int):
    return llvm.extractelement(vector, _raw(fx.Int32(index)))


def _f32_from_bf16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _f32_from_f16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _bf16_trunc(val: fx.Float32):
    return llvm.fptrunc(_ty("bf16"), _raw(val))


def _bf16_round_f32(val: fx.Float32) -> fx.Float32:
    return _f32_from_bf16(_bf16_trunc(val))


def _unpack_bf16_dword(word_i32: fx.Int32) -> tuple[fx.Float32, fx.Float32]:
    """Unpack 2 BF16 lanes stored in one i32 -> (lo_f32, hi_f32)."""
    lo = (word_i32 << fx.Int32(16)).bitcast(fx.Float32)
    hi = (word_i32 & fx.Int32(-65536)).bitcast(fx.Float32)
    return lo, hi


def _pack_bf16_dword(a: fx.Float32, b: fx.Float32) -> fx.Int32:
    """Round two FP32 values to BF16 RNE and pack into one i32."""
    b0 = llvm.bitcast(_ty("i16"), _bf16_trunc(a))
    b1 = llvm.bitcast(_ty("i16"), _bf16_trunc(b))
    lo = fx.Int32(llvm.zext(_ty("i32"), b0))
    hi = fx.Int32(llvm.zext(_ty("i32"), b1))
    return lo | (hi << fx.Int32(16))


def _pack_v8_bf16(vals: list[fx.Float32]):
    vec = llvm.mlir_undef(_vec(8, "bf16"))
    for i in range_constexpr(8):
        vec = llvm.insertelement(vec, _bf16_trunc(vals[i]), _raw(fx.Int32(i)))
    return vec


def _maxnum(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_maxnum(_raw(a), _raw(b)))


def _minnum(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_minnum(_raw(a), _raw(b)))


def _fabs(a: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_fabs(_raw(a)))


def _exp2_f32(a: fx.Float32) -> fx.Float32:
    return fx.Float32(fx.rocdl.exp2(_ty("f32"), _raw(a)))


def _strict_add(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    """IEEE-754 FP32 add without FMA contraction (matches Triton `v_add_f32`)."""
    return fx.Float32(llvm.fadd(_raw(a), _raw(b)))


def _strict_sub(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    """IEEE-754 FP32 sub without FMA contraction (matches Triton `v_sub_f32`)."""
    return fx.Float32(llvm.fsub(_raw(a), _raw(b)))


def _strict_mul(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    """IEEE-754 FP32 mul without FMA contraction (matches Triton `v_mul_f32`)."""
    return fx.Float32(llvm.fmul(_raw(a), _raw(b)))


def _hw_rsq_f32(val: fx.Float32) -> fx.Float32:
    """Hardware `v_rsq_f32` matching Triton `tl.rsqrt` bit-for-bit."""
    return fx.Float32(
        llvm.call_intrinsic(_ty("f32"), "llvm.amdgcn.rsq.f32", [_raw(val)], [], [])
    )


def _exact_rsqrt(val: fx.Float32) -> fx.Float32:
    """Exact IEEE-754 `1.0f / sqrt(val)` (<= 0.5-1 ULP vs FP64)."""
    return fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(val)))


def _exact_scale_from_peak(peak: fx.Float32) -> fx.Float32:
    """Exact `fractional_q4` activation scale: `f32(f16(max(peak / 127.0, 2^-24)))`."""
    raw = _maxnum(peak / fx.Float32(127.0), fx.Float32(2.0**-24))
    return _f32_from_f16(llvm.fptrunc(_ty("f16"), _raw(raw)))


def _exact_quantize_code(
    v: fx.Float32,
    scale: fx.Float32,
    inv_scale: fx.Float32 | None = None,
    *,
    use_rcp_mutant: bool = False,
) -> fx.Int32:
    """Exact IEEE-754 division (`v / scale`) + `v_rndne_f32` (`llvm.intr_rint`)."""
    if const_expr(use_rcp_mutant):
        assert inv_scale is not None
        quot = v * inv_scale
    else:
        quot = v / scale
    q_rnd = fx.Float32(llvm.intr_rint(_raw(quot)))
    q_clamped = _maxnum(_minnum(q_rnd, fx.Float32(127.0)), fx.Float32(-127.0))
    return fx.Int32(llvm.fptosi(_ty("i32"), _raw(q_clamped)))


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _lds_array(shared: fx.SharedAllocator, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _sload1(buf_tensor_iter, dword_idx):
    """Wave-uniform 4-byte `s_buffer_load_b32` (1 dword, FlyDSL 0.5.5 native)."""
    u = fx.Int32(
        llvm.call_intrinsic(
            _ty("i32"),
            "llvm.amdgcn.readfirstlane.i32",
            [_raw(fx.Int32(dword_idx))],
            [],
            [],
        )
    )
    return fx.rocdl.s_buffer_load(buf_tensor_iter, u, count=1)


def _permlanex16_i32(val):
    return fx.rocdl.permlanex16(
        _ty("i32"),
        val,
        val,
        _raw(fx.Int32(_PERMLANE_LO)),
        _raw(fx.Int32(_PERMLANE_HI)),
        True,
        False,
    )


def _pack_gfx11_v16i16(mine_v4i32, is_half0):
    """Exchange 4 dwords across Wave32 halves in registers
    -> `v16i16` for GFX11 WMMA.
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(4):
        mine = _at(mine_v4i32, i)
        peer = _permlanex16_i32(mine)
        lo = llvm.select(is_half0, mine, peer)
        hi = llvm.select(is_half0, peer, mine)
        out = llvm.insertelement(out, lo, _raw(fx.Int32(i)))
        out = llvm.insertelement(out, hi, _raw(fx.Int32(4 + i)))
    return llvm.bitcast(_vec(16, "i16"), out)


def _wmma_bf16(a_op, b_op, acc, is_gfx12: bool):
    if is_gfx12:
        return llvm.call_intrinsic(
            _vec(8, "f32"),
            "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16",
            [a_op, b_op, acc],
            [],
            [],
        )
    return fx.rocdl.wmma_f32_16x16x16_bf16_(_vec(8, "f32"), a_op, b_op, acc)


def _zeros_v8_f32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "f32"), ir.FloatAttr.get(_ty("f32"), 0.0)
        )
    )


def _stream(tensor: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(tensor.device))


def _run_dynamic(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
) -> None:
    """Compile once and cache by `key` with dynamic dim-0 tensor descriptors."""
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


# ===========================================================================
# Deliverable 2: 1-Pass Fused Apply-Gate + Exact Fractional-Q4 Peak-Act-Quant
# ===========================================================================


def _get_gate_act_quant_launcher(
    width: int,
    # 0=fused_1pass, 1=peak_only (TP2 stage1), 2=quant_with_peaks (TP2 stage2)
    mode: int,
    *,
    _mutant: str | None = None,
) -> Callable:
    """1-pass Wave32 fused `apply_gate(x, gate) + exact fractional_q4 act_quant`.

    - `mode == 0` (TP1 `K=4096` / TP2 `K=2048` `parallel=False`):
      256 threads (8 Wave32s), `<= 48` VGPRs (`16 w/SIMD`), `32 B` LDS, 1 barrier,
      0 second HBM pass, 0 BF16 intermediate, exact IEEE-754 div + `v_rndne_f32`.
    - `mode == 1` (TP2 `parallel=True` stage 1):
      256 threads, writes `peaks[row] = max_k |apply_gate(x, gate)|` (4 B/row).
    - `mode == 2` (TP2 `parallel=True` stage 2):
      32 threads/WG (1 Wave32 per 256-col group), 0 LDS, 0 barriers, reads
      gathered `peaks[row, 0..1]` via `s_buffer_load(..., count=1)` -> exact
      `(qx, xs, sx)`.
    """
    assert width % GROUP == 0 and mode in (0, 1, 2)
    key = ("gate_act_quant", width, mode, _mutant)
    if key in _builders:
        return _builders[key]

    groups = width // GROUP
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    mode_tag = ("1pass", "peak", "qpeak")[mode]
    kname = f"glimmer_rdna_gate_quant_{mode_tag}_k{width}{mut_tag}"
    use_rcp_mut = _mutant == "rcp_div"
    drop_gate_mut = _mutant == "drop_gate"
    no_bar_mut = _mutant == "no_lds_bar"

    def _compute_gated_pair(xv, gv, p_i: int) -> tuple[fx.Float32, fx.Float32]:
        """Compute `y = bf16(f32(x) * bf16(sigmoid(f32(gate))))` for 2 elements."""
        one = fx.Float32(1.0)
        neg_l2e = fx.Float32(_NEG_LOG2E)
        res = []
        for off in range_constexpr(2):
            e = 2 * p_i + off
            x_val = _f32_from_bf16(_at(xv, e))
            if const_expr(drop_gate_mut):
                res.append(x_val)
            else:
                g_val = _f32_from_bf16(_at(gv, e))
                sig = _bf16_round_f32(one / (one + _exp2_f32(g_val * neg_l2e)))
                res.append(_bf16_round_f32(x_val * sig))
        return res[0], res[1]

    if mode in (0, 1):
        threads = 256
        rounds = (groups + 7) // 8

        @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
        def _kernel(
            x: fx.Tensor,
            gate: fx.Tensor,
            qx: fx.Tensor,
            xs: fx.Tensor,
            sx: fx.Tensor,
            gate_stride: fx.Int32,
        ):
            i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
            xp, gp = _base(x), _base(gate)
            row = fx.block_idx.x
            tid = fx.thread_idx.x
            lane = tid & i32(31)
            wave = tid >> i32(5)
            col0 = tid * i32(8)

            shared = fx.SharedAllocator()
            peak_ptr, peak_lds = _lds_array(shared, 8, f32)

            if const_expr(mode == 0):
                # Pack BF16-rounded gated values in pairs (`rounds * 4` i32s)
                # to keep peak VGPRs <= 48 (`16 w/SIMD`) on both gfx1201 & gfx1100.
                vals_pk = fx.make_rmem_tensor(rounds * 4, i32)

            # Hoist all coalesced 128-bit loads across rounds BEFORE ALU/barrier.
            x_raw, g_raw = [], []
            row_x_off = i64(row) * i64(width)
            row_g_off = i64(row) * i64(gate_stride)
            for step in range_constexpr(rounds):
                if const_expr(step * 8 + 8 <= groups):
                    c_safe = col0 + i32(step * 2048)
                else:
                    valid = (i32(step * 8) + wave) < i32(groups)
                    c_safe = valid.select(col0 + i32(step * 2048), i32(0))
                x_raw.append(
                    _load(
                        _gep64(xp, (row_x_off + i64(c_safe)) * i64(2)),
                        _vec(8, "bf16"),
                        2,
                    )
                )
                g_raw.append(
                    _load(
                        _gep64(gp, (row_g_off + i64(c_safe)) * i64(2)),
                        _vec(8, "bf16"),
                        2,
                    )
                )
            fx.rocdl.sched_barrier(0)

            local_pk = fx.make_rmem_tensor(1, f32)
            local_pk[0] = f32(0.0)
            for step in range_constexpr(rounds):

                def _do_step(s=step):
                    lp = local_pk[0]
                    for p_i in range_constexpr(4):
                        v0, v1 = _compute_gated_pair(x_raw[s], g_raw[s], p_i)
                        lp = _maxnum(lp, _fabs(v0))
                        lp = _maxnum(lp, _fabs(v1))
                        if const_expr(mode == 0):
                            vals_pk[s * 4 + p_i] = _pack_bf16_dword(v0, v1)
                        fx.rocdl.sched_barrier(0)
                    local_pk[0] = lp

                if const_expr(step * 8 + 8 <= groups):
                    _do_step()
                else:
                    if (i32(step * 8) + wave) < i32(groups):
                        _do_step()

            pk = local_pk[0]
            for d in range_constexpr(5):
                pk = _maxnum(pk, fx.gpu.shuffle_xor(pk, 1 << d, 32))
            if lane == i32(0):
                fx.ptr_store(pk, peak_ptr + wave)
            if const_expr(not no_bar_mut):
                _lds_barrier()
            row_peak = f32(peak_lds[0])
            for w in range_constexpr(1, 8):
                row_peak = _maxnum(row_peak, f32(peak_lds[w]))

            if const_expr(mode == 1):
                if tid == i32(0):
                    _store(row_peak, _gep64(_base(xs), i64(row) * i64(4)), 4)
            else:
                scale = _exact_scale_from_peak(row_peak)
                inv_scale = (
                    f32(
                        llvm.call_intrinsic(
                            _ty("f32"),
                            "llvm.amdgcn.rcp.f32",
                            [_raw(scale)],
                            [],
                            [],
                        )
                    )
                    if const_expr(use_rcp_mut)
                    else None
                )
                if tid == i32(0):
                    _store(scale, _gep64(_base(xs), i64(row) * i64(4)), 4)

                qp, sxp = _base(qx), _base(sx)
                row_q_byte = i64(row) * i64(width)
                for step in range_constexpr(rounds):

                    def _emit_step(s=step):
                        c = col0 + i32(s * 2048)
                        total = i32(0)
                        w0 = i32(0)
                        w1 = i32(0)
                        for p_i in range_constexpr(4):
                            v0, v1 = _unpack_bf16_dword(i32(vals_pk[s * 4 + p_i]))
                            q0 = _exact_quantize_code(
                                v0, scale, inv_scale, use_rcp_mutant=use_rcp_mut
                            )
                            q1 = _exact_quantize_code(
                                v1, scale, inv_scale, use_rcp_mutant=use_rcp_mut
                            )
                            total = total + q0 + q1
                            pair16 = (q0 & i32(255)) | ((q1 & i32(255)) << i32(8))
                            if const_expr(p_i == 0):
                                w0 = pair16
                            elif const_expr(p_i == 1):
                                w0 = w0 | (pair16 << i32(16))
                            elif const_expr(p_i == 2):
                                w1 = pair16
                            else:
                                w1 = w1 | (pair16 << i32(16))
                            fx.rocdl.sched_barrier(0)
                        pair = llvm.mlir_undef(_vec(2, "i32"))
                        pair = llvm.insertelement(pair, _raw(w0), _raw(i32(0)))
                        pair = llvm.insertelement(pair, _raw(w1), _raw(i32(1)))
                        _store(pair, _gep64(qp, row_q_byte + i64(c)), 4)
                        for d in range_constexpr(5):
                            total = total + fx.gpu.shuffle_xor(total, 1 << d, 32)
                        if lane == i32(0):
                            grp = i32(s * 8) + wave
                            _store(
                                total,
                                _gep64(
                                    sxp, (i64(row) * i64(groups) + i64(grp)) * i64(4)
                                ),
                                4,
                            )

                    if const_expr(step * 8 + 8 <= groups):
                        _emit_step()
                    else:
                        if (i32(step * 8) + wave) < i32(groups):
                            _emit_step()

        @flyc.jit
        def _launch(
            x: fx.Tensor,
            gate: fx.Tensor,
            qx: fx.Tensor,
            xs: fx.Tensor,
            sx: fx.Tensor,
            gate_stride: fx.Int32,
            m: fx.Int32,
            stream: fx.Stream,
        ):
            _kernel(x, gate, qx, xs, sx, gate_stride).launch(
                grid=(m, 1, 1), block=(threads, 1, 1), stream=stream
            )

        _builders[key] = _launch
        return _launch

    # mode == 2: 0-LDS, 0-barrier multi-WG quantizer reading gathered TP2 peaks [M, 2].
    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel_qpeak(
        x: fx.Tensor,
        gate: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        gate_stride: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        grp = fx.block_idx.x
        row = fx.block_idx.y
        lane = fx.thread_idx.x
        col = grp * i32(GROUP) + lane * i32(8)

        xp, gp = _base(x), _base(gate)
        xv = _load(
            _gep64(xp, (i64(row) * i64(width) + i64(col)) * i64(2)), _vec(8, "bf16"), 2
        )
        gv = _load(
            _gep64(gp, (i64(row) * i64(gate_stride) + i64(col)) * i64(2)),
            _vec(8, "bf16"),
            2,
        )

        # Strictly 1-dword scalar peak loads (FlyDSL 0.5.5 native, 0 LDS, 0 shuffles!).
        pp_iter = fx.get_iter(fx.rocdl.make_buffer_tensor(peaks))
        p0 = _sload1(pp_iter, row * i32(2)).bitcast(f32)
        p1 = _sload1(pp_iter, row * i32(2) + i32(1)).bitcast(f32)
        scale = _exact_scale_from_peak(_maxnum(p0, p1))
        inv_scale = (
            f32(
                llvm.call_intrinsic(
                    _ty("f32"), "llvm.amdgcn.rcp.f32", [_raw(scale)], [], []
                )
            )
            if const_expr(use_rcp_mut)
            else None
        )

        if (grp == i32(0)) & (lane == i32(0)):
            _store(scale, _gep64(_base(xs), i64(row) * i64(4)), 4)

        total = i32(0)
        w0 = i32(0)
        w1 = i32(0)
        for p_i in range_constexpr(4):
            v0, v1 = _compute_gated_pair(xv, gv, p_i)
            q0 = _exact_quantize_code(v0, scale, inv_scale, use_rcp_mutant=use_rcp_mut)
            q1 = _exact_quantize_code(v1, scale, inv_scale, use_rcp_mutant=use_rcp_mut)
            total = total + q0 + q1
            pair16 = (q0 & i32(255)) | ((q1 & i32(255)) << i32(8))
            if const_expr(p_i == 0):
                w0 = pair16
            elif const_expr(p_i == 1):
                w0 = w0 | (pair16 << i32(16))
            elif const_expr(p_i == 2):
                w1 = pair16
            else:
                w1 = w1 | (pair16 << i32(16))
            fx.rocdl.sched_barrier(0)
        pair = llvm.mlir_undef(_vec(2, "i32"))
        pair = llvm.insertelement(pair, _raw(w0), _raw(i32(0)))
        pair = llvm.insertelement(pair, _raw(w1), _raw(i32(1)))
        _store(pair, _gep64(_base(qx), i64(row) * i64(width) + i64(col)), 4)
        for d in range_constexpr(5):
            total = total + fx.gpu.shuffle_xor(total, 1 << d, 32)
        if lane == i32(0):
            _store(
                total,
                _gep64(_base(sx), (i64(row) * i64(groups) + i64(grp)) * i64(4)),
                4,
            )

    @flyc.jit
    def _launch_qpeak(
        x: fx.Tensor,
        gate: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        gate_stride: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel_qpeak(x, gate, peaks, qx, xs, sx, gate_stride).launch(
            grid=(groups, m, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = _launch_qpeak
    return _launch_qpeak


def rdna_fused_gate_act_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    parallel: bool = False,
    peaks: torch.Tensor | None = None,
    _mutant: str | None = None,
) -> GlimmerInt8Input:
    """1-pass FlyDSL `apply_gate(x, gate) + exact fractional_q4 act_quant`.

    - `parallel=False`: 1 launch directly producing `(qx, xs, sx)`.
    - `parallel=True` (`fractional_q4_tp_activations`): computes local row peak
      in 1 pass, all-gathers `[M, 2]` peaks across TP ranks (or consumes caller
      `peaks` in standalone unit tests), then quantizes via 0-LDS/0-barrier
      multi-WG kernel.
    """
    m, width = x.shape
    qx = x.new_empty((m, width), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, width // GROUP), dtype=torch.int32)
    if m == 0:
        return GlimmerInt8Input(qx, xs, sx)

    arch = _arch_for_device(x.device) or "rdna"
    gate_stride = int(gate.stride(0))
    x_flat = x.as_strided((max(1, m),), (1,))
    g_flat = gate.as_strided((max(1, m),), (1,))

    if not parallel and peaks is None:
        launcher = _get_gate_act_quant_launcher(width, 0, _mutant=_mutant)
        _run_dynamic(
            ("gate_act_quant", arch, width, 0, _mutant),
            launcher,
            (x_flat, g_flat, qx.reshape(-1), xs, sx.reshape(-1)),
            (gate_stride, int(m), _stream(x)),
        )
        return GlimmerInt8Input(qx, xs, sx)

    if peaks is None:
        if (
            parallel
            and _mutant is None
            and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR
        ):
            from vllm.models.muse_glimmer.amd.rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_gate_quant,
            )

            fused_res = try_rdna_tp2_p2p_gate_quant(x, gate)
            if fused_res is not None:
                return fused_res
        local_peaks = x.new_empty((m, 1), dtype=torch.float32)
        launcher_pk = _get_gate_act_quant_launcher(width, 1, _mutant=_mutant)
        _run_dynamic(
            ("gate_act_quant", arch, width, 1, _mutant),
            launcher_pk,
            (x_flat, g_flat, qx.reshape(-1), local_peaks.reshape(-1), sx.reshape(-1)),
            (gate_stride, int(m), _stream(x)),
        )
        from vllm.distributed import tensor_model_parallel_all_gather

        peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
    if peaks.shape != (m, 2):
        raise ValueError(
            f"Glimmer TP2 fused gate act quant requires global peaks shape "
            f"{(m, 2)}, got {tuple(peaks.shape)}"
        )

    launcher_q = _get_gate_act_quant_launcher(width, 2, _mutant=_mutant)
    _run_dynamic(
        ("gate_act_quant", arch, width, 2, _mutant),
        launcher_q,
        (
            x_flat,
            g_flat,
            peaks.reshape(-1).view(torch.int32),
            qx.reshape(-1),
            xs,
            sx.reshape(-1),
        ),
        (gate_stride, int(m), _stream(x)),
    )
    return GlimmerInt8Input(qx, xs, sx)


def rdna_fused_gate_act_quant_enabled(
    o_proj: torch.nn.Module, x: torch.Tensor, gate: torch.Tensor
) -> bool:
    if not (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT
        and envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
        and current_platform.is_rocm()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.ndim == 2
        and gate.shape == x.shape
        and x.is_contiguous()
        and gate.stride(-1) == 1
        and x.shape[1] % GROUP == 0
        and getattr(o_proj, "bias", None) is None
        and not getattr(o_proj, "requires_unquantized_input", False)
        and getattr(o_proj, "glimmer_native_int4", False)
    ):
        return False
    tp_size = getattr(o_proj, "tp_size", 1)
    if tp_size != 1 and not envs.VLLM_ROCM_GLIMMER_INT4_TP:
        return False
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4LinearMethod,
    )
    from vllm.models.muse_glimmer.amd.int4 import has_cached_bf16_route

    if (
        isinstance(o_proj, RowParallelLinear)
        and tp_size > 1
        and not o_proj.input_is_parallel
    ):
        return False
    if (
        not isinstance(o_proj.quant_method, FractionalQ4LinearMethod)
        or not o_proj.quant_method.quantize_activations
        or has_cached_bf16_route(o_proj, x.shape[0])
    ):
        return False
    return is_rdna_c1_supported(x.device)


def _rdna_gate_quant_op_impl(
    x: torch.Tensor, gate: torch.Tensor, parallel: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res = rdna_fused_gate_act_quant(x, gate, parallel=parallel)
    return res.codes, res.scale, res.sums


def _rdna_gate_quant_op_fake(
    x: torch.Tensor, gate: torch.Tensor, parallel: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, width = x.shape
    return (
        x.new_empty((m, width), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m, width // GROUP), dtype=torch.int32),
    )


direct_register_custom_op(
    op_name="glimmer_rdna_fused_gate_act_quant",
    op_func=_rdna_gate_quant_op_impl,
    fake_impl=_rdna_gate_quant_op_fake,
)
_produce_rdna_gate_quant = eager_bypass_custom_op(
    "glimmer_rdna_fused_gate_act_quant", _rdna_gate_quant_op_impl
)


def rdna_fused_gate_input(
    x: torch.Tensor, gate: torch.Tensor, *, parallel: bool = False
) -> GlimmerInt8Input:
    return GlimmerInt8Input(*_produce_rdna_gate_quant(x, gate, parallel))


# ===========================================================================
# Deliverable 3: 1-Load Hoisted 13-Wave Sandwich RMSNorm + Residual + Quant v2
# ===========================================================================


def _sandwich_wave_count(width: int) -> int:
    """Pick exact zero-tail Wave32 count (`13` waves for `K=6656 = 26x256`)."""
    groups = width // GROUP
    if groups % 13 == 0:
        return 13
    if groups >= 8:
        return 8
    return max(1, groups)


def _get_sandwich_quant_v2_launcher(
    width: int,
    *,
    weight_fp32: bool,
    post_fp32: bool,
    ar_mode: bool = False,
    ring_mask: int = 0,
    slot_stride_bytes: int = 0,
    rank: int = 0,
    _mutant: str | None = None,
) -> Callable:
    """1-load hoisted Wave32 fused Sandwich RMSNorm + Residual + Exact INT8 Quant v2.

    For `K=6656` (`26` groups of 256):
    - Launches **13 Wave32s (`416` threads/WG)**: every thread owns **EXACTLY 2
      groups** (`g0 = wave`, `g1 = wave + 13`), eliminating ALL tail branches and
      halving VGPR pressure vs 8-wave/4-round (`<= 64-80` VGPRs, `12-16 w/SIMD`,
      `0` spills, `0` global loads after Barrier #1, `sMax <= 128`).
    - Canonical per-group FP32 reduction (`sum_{g=0..G-1} group_ss[g]` in exact
      ascending group order) guarantees 100% row invariance across `M in [1, 2048]`
      and exact `diff_bytes == 0` parity against separate canonical sandwich norm +
      `peak_act_quant` on both `gfx1201` and `gfx1100`.
    - Supports both TP1/reduced input (`ar_mode=False`) AND TP2 zero-copy P2P RX
      ring partial reduction (`ar_mode=True`) with exact rank-0-first `bf16(p0+p1)`.
    """
    assert width % GROUP == 0
    key = (
        "sandwich_quant_v2",
        width,
        weight_fp32,
        post_fp32,
        ar_mode,
        ring_mask,
        slot_stride_bytes,
        rank,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    groups = width // GROUP
    waves = _sandwich_wave_count(width)
    threads = waves * 32
    rounds = (groups + waves - 1) // waves
    exact_div = (groups % waves) == 0
    w_tag = "f32" if weight_fp32 else "bf16"
    p_tag = "f32" if post_fp32 else "bf16"
    ar_tag = f"ar_rm{ring_mask}_r{rank}" if ar_mode else "std"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_rdna_sandwich_quant_v2_{ar_tag}_k{width}_w{waves}"
        f"_{w_tag}_{p_tag}{mut_tag}"
    )

    use_rcp_mut = _mutant == "rcp_div"
    drop_res_mut = _mutant == "drop_residual"
    no_bar_mut = _mutant == "no_lds_bar"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        x: fx.Tensor,
        peer_or_ring: fx.Tensor,
        slot_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid & i32(31)
        wave = tid >> i32(5)

        xp = _base(x)
        rp = _base(residual)
        pwp = _base(post_w)
        wp = _base(pre_w)
        rop = _base(residual_out)

        if const_expr(ar_mode):
            if const_expr(ring_mask == 0):
                peer_base = _base(peer_or_ring)
            else:
                seq_val = i32(_load(_base(slot_seq), _ty("i32"), 4))
                ring_slot = seq_val & i32(ring_mask)
                peer_base = _gep64(
                    _base(peer_or_ring), i64(ring_slot) * i64(slot_stride_bytes)
                )

        # Compact LDS: `groups` floats for ss1, `groups` for ss2, `waves` for peaks.
        lds_ss1_off = 0
        lds_ss2_off = groups
        lds_pk_off = 2 * groups
        lds_total = 2 * groups + waves
        shared = fx.SharedAllocator()
        lds_ptr, lds_arr = _lds_array(shared, lds_total, f32)

        def load_w_chunk(ptr, col_i32, fp32: bool):
            scalar = "f32" if fp32 else "bf16"
            elem_b = 4 if fp32 else 2
            return _load(
                _gep64(ptr, i64(col_i32) * i64(elem_b)), _vec(8, scalar), elem_b
            )

        def w_elem(vec, e: int, fp32: bool) -> fx.Float32:
            return f32(_at(vec, e)) if fp32 else _f32_from_bf16(_at(vec, e))

        # ------------------------------------------------------------------
        # SINGLE HOISTED LOAD WAVE (ZERO global loads after Barrier #1!)
        # ------------------------------------------------------------------
        row_off = i64(row) * i64(width)
        x_raw, peer_raw, rv_raw, pw_raw, w_raw = [], [], [], [], []
        for s in range_constexpr(rounds):
            grp = wave + i32(s * waves)
            if const_expr(exact_div or (s + 1) * waves <= groups):
                col = grp * i32(GROUP) + lane * i32(8)
            else:
                valid = grp < i32(groups)
                col = valid.select(grp * i32(GROUP) + lane * i32(8), i32(0))
            off_b = (row_off + i64(col)) * i64(2)
            x_raw.append(_load(_gep64(xp, off_b), _vec(8, "bf16"), 2))
            if const_expr(ar_mode):
                peer_raw.append(_load(_gep64(peer_base, off_b), _vec(8, "bf16"), 2))
            rv_raw.append(_load(_gep64(rp, off_b), _vec(8, "bf16"), 2))
            pw_raw.append(load_w_chunk(pwp, col, post_fp32))
            w_raw.append(load_w_chunk(wp, col, weight_fp32))

        # ------------------------------------------------------------------
        # Pass 1: Optional TP2 fixed-rank-order bf16(p0 + p1) + post-norm ss1
        # ------------------------------------------------------------------
        if const_expr(ar_mode):
            sum_raw = []
            for s in range_constexpr(rounds):
                svec = llvm.mlir_undef(_vec(8, "bf16"))
                for e in range_constexpr(8):
                    a = _f32_from_bf16(_at(x_raw[s], e))
                    b = _f32_from_bf16(_at(peer_raw[s], e))
                    s_f32 = (b + a) if const_expr(rank != 0) else (a + b)
                    svec = llvm.insertelement(svec, _bf16_trunc(s_f32), _raw(i32(e)))
                sum_raw.append(svec)
            src_raw = sum_raw
        else:
            src_raw = x_raw

        for s in range_constexpr(rounds):
            grp = wave + i32(s * waves)

            def _ss1_step(step=s, g=grp):
                acc = f32(0.0)
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(src_raw[step], e))
                    acc = acc + v * v
                for d in range_constexpr(5):
                    acc = acc + fx.gpu.shuffle_xor(acc, 1 << d, 32)
                if lane == i32(0):
                    fx.ptr_store(acc, lds_ptr + (i32(lds_ss1_off) + g))

            if const_expr(exact_div or (s + 1) * waves <= groups):
                _ss1_step()
            else:
                if grp < i32(groups):
                    _ss1_step()

        if const_expr(not no_bar_mut):
            _lds_barrier()

        ss1 = f32(lds_arr[lds_ss1_off])
        for g in range_constexpr(1, groups):
            ss1 = ss1 + f32(lds_arr[lds_ss1_off + g])
        inv1 = _exact_rsqrt(ss1 / f32(width) + eps_post)

        # ------------------------------------------------------------------
        # Pass 2: Post-norm + Residual add + coalesced BF16 store + pre-norm ss2
        # ------------------------------------------------------------------
        vals = fx.make_rmem_tensor(rounds * 8, f32)
        for s in range_constexpr(rounds):
            grp = wave + i32(s * waves)

            def _post_res_step(step=s, g=grp):
                col = g * i32(GROUP) + lane * i32(8)
                out_vec = llvm.mlir_undef(_vec(8, "bf16"))
                acc = f32(0.0)
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(src_raw[step], e)) * inv1
                    v = v * (w_elem(pw_raw[step], e, post_fp32) + f32(1.0))
                    if const_expr(not drop_res_mut):
                        v = v + _f32_from_bf16(_at(rv_raw[step], e))
                    vals[step * 8 + e] = v
                    acc = acc + v * v
                    out_vec = llvm.insertelement(out_vec, _bf16_trunc(v), _raw(i32(e)))
                _store(out_vec, _gep64(rop, (row_off + i64(col)) * i64(2)), 2)
                for d in range_constexpr(5):
                    acc = acc + fx.gpu.shuffle_xor(acc, 1 << d, 32)
                if lane == i32(0):
                    fx.ptr_store(acc, lds_ptr + (i32(lds_ss2_off) + g))

            if const_expr(exact_div or (s + 1) * waves <= groups):
                _post_res_step()
            else:
                if grp < i32(groups):
                    _post_res_step()

        if const_expr(not no_bar_mut):
            _lds_barrier()

        ss2 = f32(lds_arr[lds_ss2_off])
        for g in range_constexpr(1, groups):
            ss2 = ss2 + f32(lds_arr[lds_ss2_off + g])
        inv2 = _exact_rsqrt(ss2 / f32(width) + eps_pre)

        # ------------------------------------------------------------------
        # Pass 3: Pre-norm (BF16 round) + Row absmax + Exact IEEE-754 INT8 Quant
        # ------------------------------------------------------------------
        local_pk = fx.make_rmem_tensor(1, f32)
        local_pk[0] = f32(0.0)
        for s in range_constexpr(rounds):
            grp = wave + i32(s * waves)

            def _prenorm_step(step=s):
                lp = local_pk[0]
                for e in range_constexpr(8):
                    v = f32(vals[step * 8 + e])
                    v = _bf16_round_f32(
                        v * inv2 * (w_elem(w_raw[step], e, weight_fp32) + f32(1.0))
                    )
                    vals[step * 8 + e] = v
                    lp = _maxnum(lp, _fabs(v))
                local_pk[0] = lp

            if const_expr(exact_div or (s + 1) * waves <= groups):
                _prenorm_step()
            else:
                if grp < i32(groups):
                    _prenorm_step()

        pk = local_pk[0]
        for d in range_constexpr(5):
            pk = _maxnum(pk, fx.gpu.shuffle_xor(pk, 1 << d, 32))
        if lane == i32(0):
            fx.ptr_store(pk, lds_ptr + (i32(lds_pk_off) + wave))
        if const_expr(not no_bar_mut):
            _lds_barrier()

        row_peak = f32(lds_arr[lds_pk_off])
        for w in range_constexpr(1, waves):
            row_peak = _maxnum(row_peak, f32(lds_arr[lds_pk_off + w]))

        scale = _exact_scale_from_peak(row_peak)
        inv_scale = (
            f32(
                llvm.call_intrinsic(
                    _ty("f32"), "llvm.amdgcn.rcp.f32", [_raw(scale)], [], []
                )
            )
            if const_expr(use_rcp_mut)
            else None
        )
        if tid == i32(0):
            _store(scale, _gep64(_base(xs), i64(row) * i64(4)), 4)

        qp, sxp = _base(qx), _base(sx)
        for s in range_constexpr(rounds):
            grp = wave + i32(s * waves)

            def _quant_step(step=s, g=grp):
                col = g * i32(GROUP) + lane * i32(8)
                total = i32(0)
                w0 = i32(0)
                w1 = i32(0)
                for e in range_constexpr(8):
                    qi = _exact_quantize_code(
                        f32(vals[step * 8 + e]),
                        scale,
                        inv_scale,
                        use_rcp_mutant=use_rcp_mut,
                    )
                    total = total + qi
                    b = (qi & i32(255)) << i32(8 * (e % 4))
                    if const_expr(e < 4):
                        w0 = w0 | b
                    else:
                        w1 = w1 | b
                pair = llvm.mlir_undef(_vec(2, "i32"))
                pair = llvm.insertelement(pair, _raw(w0), _raw(i32(0)))
                pair = llvm.insertelement(pair, _raw(w1), _raw(i32(1)))
                _store(pair, _gep64(qp, row_off + i64(col)), 4)
                for d in range_constexpr(5):
                    total = total + fx.gpu.shuffle_xor(total, 1 << d, 32)
                if lane == i32(0):
                    _store(
                        total,
                        _gep64(sxp, (i64(row) * i64(groups) + i64(g)) * i64(4)),
                        4,
                    )

            if const_expr(exact_div or (s + 1) * waves <= groups):
                _quant_step()
            else:
                if grp < i32(groups):
                    _quant_step()

    @flyc.jit
    def _launch(
        x: fx.Tensor,
        peer_or_ring: fx.Tensor,
        slot_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            x,
            peer_or_ring,
            slot_seq,
            residual,
            post_w,
            pre_w,
            qx,
            xs,
            sx,
            residual_out,
            eps_post,
            eps_pre,
        ).launch(grid=(m, 1, 1), block=(threads, 1, 1), stream=stream)

    _builders[key] = _launch
    return _launch


def rdna_fused_sandwich_quant_v2(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    peer_or_ring: torch.Tensor | None = None,
    slot_seq: torch.Tensor | None = None,
    ring_mask: int = 0,
    slot_stride_bytes: int = 0,
    rank: int = 0,
    _mutant: str | None = None,
) -> tuple[GlimmerInt8Input, torch.Tensor]:
    """Run 1-load hoisted 13-wave Sandwich RMSNorm + Residual + Exact INT8 Quant v2."""
    m, width = x.shape
    qx = x.new_empty((m, width), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, width // GROUP), dtype=torch.int32)
    r_out = x.new_empty((m, width), dtype=torch.bfloat16)
    if m == 0:
        return GlimmerInt8Input(qx, xs, sx), r_out

    ar_mode = peer_or_ring is not None
    weight_fp32 = pre_weight.dtype == torch.float32
    post_fp32 = post_weight.dtype == torch.float32
    arch = _arch_for_device(x.device) or "rdna"
    launcher = _get_sandwich_quant_v2_launcher(
        width,
        weight_fp32=weight_fp32,
        post_fp32=post_fp32,
        ar_mode=ar_mode,
        ring_mask=ring_mask if ar_mode else 0,
        slot_stride_bytes=slot_stride_bytes if ar_mode else 0,
        rank=rank if ar_mode else 0,
        _mutant=_mutant,
    )
    key = (
        "sandwich_quant_v2",
        arch,
        width,
        weight_fp32,
        post_fp32,
        ar_mode,
        ring_mask if ar_mode else 0,
        slot_stride_bytes if ar_mode else 0,
        rank if ar_mode else 0,
        _mutant,
    )
    peer_t = (
        peer_or_ring.as_strided((max(1, peer_or_ring.numel()),), (1,))
        if ar_mode
        else x.as_strided((1,), (1,))
    )
    seq_t = (
        slot_seq.reshape(-1) if (ar_mode and slot_seq is not None) else sx.reshape(-1)
    )
    _run_dynamic(
        key,
        launcher,
        (
            x.reshape(-1),
            peer_t,
            seq_t,
            residual.reshape(-1),
            post_weight.reshape(-1),
            pre_weight.reshape(-1),
            qx.reshape(-1),
            xs,
            sx.reshape(-1),
            r_out.reshape(-1),
        ),
        (float(post_eps), float(pre_eps), int(m), _stream(x)),
    )
    return GlimmerInt8Input(qx, xs, sx), r_out


def rdna_sandwich_quant_v2_enabled(
    next_layer: torch.nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor | None,
) -> bool:
    """True when TP1 or post-AR TP2 reduced-input Sandwich+Quant v2 applies."""
    if not (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SANDWICH_QUANT_V2
        and envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
        and current_platform.is_rocm()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and x.shape[1] % GROUP == 0
        and residual is not None
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.shape == x.shape
        and residual.is_contiguous()
        and getattr(next_layer, "glimmer_native_int4", False)
        and getattr(next_layer, "bias", None) is None
        and not getattr(next_layer, "requires_unquantized_input", False)
    ):
        return False
    tp_size = getattr(next_layer, "tp_size", 1)
    if tp_size != 1 and not envs.VLLM_ROCM_GLIMMER_INT4_TP:
        return False
    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4LinearMethod,
    )
    from vllm.models.muse_glimmer.amd.int4 import has_cached_bf16_route

    if (
        not isinstance(next_layer.quant_method, FractionalQ4LinearMethod)
        or not next_layer.quant_method.quantize_activations
        or has_cached_bf16_route(next_layer, x.shape[0])
    ):
        return False
    return is_rdna_c1_supported(x.device)


def rdna_ar_sandwich_quant_v2_enabled(
    row_layer: torch.nn.Module,
    next_layer: torch.nn.Module,
    residual: torch.Tensor | None,
    rows: int,
) -> bool:
    """True when TP2 zero-copy P2P RX-ring AR + Sandwich + Quant v2 applies."""
    if not (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SANDWICH_QUANT_V2
        and envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
        and current_platform.is_rocm()
        and 1 <= rows <= 32
        and residual is not None
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape[1] % GROUP == 0
        and residual.is_contiguous()
        and getattr(next_layer, "glimmer_native_int4", False)
        and getattr(next_layer, "bias", None) is None
        and not getattr(next_layer, "requires_unquantized_input", False)
    ):
        return False
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm
    from vllm.models.muse_glimmer.amd.int4 import has_cached_bf16_route

    if (
        not isinstance(row_layer, RowParallelLinear)
        or row_layer.tp_size != 2
        or not row_layer.reduce_results
        or getattr(row_layer, "bias", None) is not None
        or has_cached_bf16_route(row_layer, rows)
        or has_cached_bf16_route(next_layer, rows)
        or not is_rdna_c1_supported(residual.device)
    ):
        return False
    return _get_active_rdna_comm() is not None


def _rdna_sandwich_v2_op_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_in, r_out = rdna_fused_sandwich_quant_v2(
        x, residual, post_w, pre_w, post_eps, pre_eps
    )
    return q_in.codes, q_in.scale, q_in.sums, r_out


def _rdna_sandwich_v2_op_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, width = x.shape
    return (
        x.new_empty((m, width), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m, width // GROUP), dtype=torch.int32),
        x.new_empty((m, width), dtype=torch.bfloat16),
    )


direct_register_custom_op(
    op_name="glimmer_rdna_sandwich_quant_v2",
    op_func=_rdna_sandwich_v2_op_impl,
    fake_impl=_rdna_sandwich_v2_op_fake,
)
_produce_rdna_sandwich_v2 = eager_bypass_custom_op(
    "glimmer_rdna_sandwich_quant_v2", _rdna_sandwich_v2_op_impl
)


def rdna_sandwich_v2_input(
    x: torch.Tensor,
    pre: torch.nn.Module,
    residual: torch.Tensor,
    post: torch.nn.Module,
) -> tuple[GlimmerInt8Input, torch.Tensor]:
    q, s, sums, r_out = _produce_rdna_sandwich_v2(
        x,
        residual,
        post.weight,
        pre.weight,
        float(post.variance_epsilon),
        float(pre.variance_epsilon),
    )
    return GlimmerInt8Input(q, s, sums), r_out


def _rdna_ar_sandwich_v2_op_impl(
    local_partial: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm

    rdna_comm = _get_active_rdna_comm()
    handle = rdna_comm.push_sync(local_partial) if rdna_comm is not None else None
    if handle is not None:
        rx_ring, slot_seq, ring_mask, slot_stride_bytes, rank = handle
        q_in, r_out = rdna_fused_sandwich_quant_v2(
            local_partial,
            residual,
            post_w,
            pre_w,
            post_eps,
            pre_eps,
            peer_or_ring=rx_ring,
            slot_seq=slot_seq,
            ring_mask=ring_mask,
            slot_stride_bytes=slot_stride_bytes,
            rank=rank,
        )
        return q_in.codes, q_in.scale, q_in.sums, r_out

    reduced = tensor_model_parallel_all_reduce(local_partial)
    q_in, r_out = rdna_fused_sandwich_quant_v2(
        reduced, residual, post_w, pre_w, post_eps, pre_eps
    )
    return q_in.codes, q_in.scale, q_in.sums, r_out


direct_register_custom_op(
    op_name="glimmer_rdna_ar_sandwich_quant_v2",
    op_func=_rdna_ar_sandwich_v2_op_impl,
    fake_impl=_rdna_sandwich_v2_op_fake,
)
_produce_rdna_ar_sandwich_v2 = eager_bypass_custom_op(
    "glimmer_rdna_ar_sandwich_quant_v2", _rdna_ar_sandwich_v2_op_impl
)


def rdna_ar_sandwich_v2_input(
    local_partial: torch.Tensor,
    pre: torch.nn.Module,
    residual: torch.Tensor,
    post: torch.nn.Module,
) -> tuple[GlimmerInt8Input, torch.Tensor]:
    q, s, sums, r_out = _produce_rdna_ar_sandwich_v2(
        local_partial,
        residual,
        post.weight,
        pre.weight,
        float(post.variance_epsilon),
        float(pre.variance_epsilon),
    )
    return GlimmerInt8Input(q, s, sums), r_out


# ===========================================================================
# Startup Warmup (0 Late JIT Guarantee Across All 4 Deliverables!)
# ===========================================================================


def warm_up_rdna_c1_launch_fusion(
    device: torch.device,
    *,
    num_q_heads: int = 32,
    num_kv_heads: int = 2,
    hidden_size: int = 6656,
    tp_size: int = 1,
    page_sizes: tuple[int, ...] = (16, 64),
    cos_sin_dtype: torch.dtype = torch.float32,
    qk_configs: tuple[tuple[float, float, int, bool], ...] = ((1e-6, 1.0, 128, True),),
    post_dtype: torch.dtype = torch.bfloat16,
    pre_dtype: torch.dtype = torch.bfloat16,
    ar_ring_mask: int = 0,
    ar_slot_stride_bytes: int = 0,
    ar_rank: int = 0,
    warm_gate: bool | None = None,
    warm_sandwich: bool | None = None,
) -> None:
    """Pre-compile enabled RDNA c1 launch-fusion kernels (D2/D3) at startup."""
    del num_kv_heads, page_sizes, cos_sin_dtype, qk_configs
    if not is_rdna_c1_supported(device):
        return

    do_gate = (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT
        if warm_gate is None
        else warm_gate
    )
    do_sandwich = (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SANDWICH_QUANT_V2
        if warm_sandwich is None
        else warm_sandwich
    )

    if do_gate:
        gate_width = num_q_heads * 128
        x_g = torch.zeros((2, gate_width), dtype=torch.bfloat16, device=device)
        g_g = torch.zeros((2, gate_width), dtype=torch.bfloat16, device=device)
        rdna_fused_gate_act_quant(x_g, g_g, parallel=False)
        if tp_size > 1:
            pk = torch.ones((2, 2), dtype=torch.float32).to(device)
            launcher_pk = _get_gate_act_quant_launcher(gate_width, 1)
            arch = _arch_for_device(device) or "rdna"
            qx_tmp = torch.empty((2, gate_width), dtype=torch.int8, device=device)
            xs_tmp = torch.empty((2,), dtype=torch.float32, device=device)
            sx_tmp = torch.empty(
                (2, gate_width // GROUP), dtype=torch.int32, device=device
            )
            _run_dynamic(
                ("gate_act_quant", arch, gate_width, 1, None),
                launcher_pk,
                (
                    x_g.as_strided((2,), (1,)),
                    g_g.as_strided((2,), (1,)),
                    qx_tmp.reshape(-1),
                    xs_tmp,
                    sx_tmp.reshape(-1),
                ),
                (gate_width, 2, _stream(x_g)),
            )
            rdna_fused_gate_act_quant(x_g, g_g, parallel=True, peaks=pk)

    if do_sandwich:
        x_s = torch.zeros((2, hidden_size), dtype=torch.bfloat16, device=device)
        r_s = torch.zeros((2, hidden_size), dtype=torch.bfloat16, device=device)
        pw = torch.zeros((hidden_size,), dtype=post_dtype, device=device)
        ww = torch.zeros((hidden_size,), dtype=pre_dtype, device=device)
        rdna_fused_sandwich_quant_v2(x_s, r_s, pw, ww, 1e-6, 1e-6)
        if tp_size == 2:
            rdna_fused_sandwich_quant_v2(
                x_s, r_s, pw, ww, 1e-6, 1e-6, peer_or_ring=x_s, rank=ar_rank
            )
            if ar_ring_mask > 0 and ar_slot_stride_bytes > 0:
                ring_elems = ((ar_ring_mask + 1) * ar_slot_stride_bytes) // 2
                ring_buf = torch.zeros(
                    (ring_elems,), dtype=torch.bfloat16, device=device
                )
                seq_buf = torch.zeros((1,), dtype=torch.int32, device=device)
                rdna_fused_sandwich_quant_v2(
                    x_s,
                    r_s,
                    pw,
                    ww,
                    1e-6,
                    1e-6,
                    peer_or_ring=ring_buf,
                    slot_seq=seq_buf,
                    ring_mask=ar_ring_mask,
                    slot_stride_bytes=ar_slot_stride_bytes,
                    rank=ar_rank,
                )
