# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused convolution and chunked GDP prefill for gfx950."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

try:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
except ImportError:

    def _run_compiled(launcher, *args):
        from flydsl.utils import env

        if env.compile.compile_only:
            flyc.compile(launcher, *args)
            return
        compiled = getattr(launcher, "_cf", None)
        if compiled is not None:
            compiled(*args)
            return
        launcher._cf = flyc.compile(launcher, *args)
        launcher._cf(*args)


# ---------------------------------------------------------------------------
# Constants & workspace chunk packet layout (all offsets 256-byte aligned)
# ---------------------------------------------------------------------------
_BT = 64
_K = 128
_V = 64
_U = 3
_BV = 16
_NV = _V // _BV  # 4
_STATE_LEN = 3
_LOG2E = math.log2(math.e)  # 0x3fb8aa3b
_NEG_LOG2E = -_LOG2E  # 0xbfb8aa3b
_QSCALE = 128.0**-0.5
_HI16_MASK = 0xFFFF0000 - (1 << 32)

# Per-chunk workspace packet (bytes, all offsets 256-byte aligned):
#   W  : [64, 128] bf16  = 16,384 B
#   KT : [128, 64] bf16  = 16,384 B (transposed K for direct Stage-B MFMA loads)
#   U  : [4, 64, 16] bf16 = 8,192 B (split by iv=0..3)
#   Q  : [24, 128] bf16  =  6,144 B (compact <=22 read rows, zero-padded to 24)
#   AO : [24, 64]  bf16  =  3,072 B (compact <=22 read rows, zero-padded to 24)
#   G  : [64]      fp32  =    256 B
_OFF_W = 0
_OFF_KT = 16384
_OFF_U = 32768
_OFF_Q = 40960
_OFF_AO = 47104
_OFF_G = 50176
_PACKET_BYTES = 50432
_PACKET_I32 = _PACKET_BYTES // 4
_Q_ROWS = 24

_DEFAULT_STREAM = fx.Stream(None)
_WS_CACHE: dict[int, torch.Tensor] = {}


def _get_workspace(device: torch.device, total_chunks: int, heads: int) -> torch.Tensor:
    """Return a cached workspace for the chunk packets."""
    needed = total_chunks * heads * _PACKET_I32
    dev_idx = device.index if device.type == "cuda" else -1
    buf = _WS_CACHE.get(dev_idx)
    if buf is None or buf.numel() < needed or buf.device != device:
        buf = torch.empty(max(needed, 1), dtype=torch.int32, device=device)
        _WS_CACHE[dev_idx] = buf
    return buf


# ---------------------------------------------------------------------------
# Low-level gfx950 bit-exact arithmetic & warp primitives
# ---------------------------------------------------------------------------
def _gptr(t, elem_ty):
    return fx.recast_iter(elem_ty, fx.get_iter(t))


def _gptr_i64(t):
    return fx.Int64(ptrtoint(fx.get_iter(t)))


def _zext_i32(val):
    return fx.Int32(arith.extui(T.i32, fx.as_ir_value(val)))


def _f32_intr(name: str, x):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type, name, [fx.Float32(x).ir_value()], [], []
        )
    )


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _ldexp_f32(val, exp_i32):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.ldexp.f32.i32",
            [fx.Float32(val).ir_value(), fx.Int32(exp_i32).ir_value()],
            [],
            [],
        )
    )


def _exp2_mul_triton_add(x, c: float):
    """Exact Triton tl.exp (v_mul + v_add shift path: conv_prep, kkt, wu, chunk_o)."""
    xc = fx.Float32(x) * fx.Float32(c)
    need = xc < fx.Float32(-126.0)
    a = xc + need.select(fx.Float32(64.0), fx.Float32(0.0))
    e = _f32_intr("llvm.amdgcn.exp2.f32", a)
    sh = need.select(fx.Int32(-64), fx.Int32(0))
    return _ldexp_f32(e, sh)


def _exp2_mul_triton_fma(x, c: float):
    """Exact Triton tl.exp (v_fmac shift path: fwd_h_bv16_nw4)."""
    xc = fx.Float32(x) * fx.Float32(c)
    need = xc < fx.Float32(-126.0)
    a = _fma(x, fx.Float32(c), need.select(fx.Float32(64.0), fx.Float32(0.0)))
    e = _f32_intr("llvm.amdgcn.exp2.f32", a)
    sh = need.select(fx.Int32(-64), fx.Int32(0))
    return _ldexp_f32(e, sh)


def _silu_triton(acc):
    """Match the convolution kernel’s SiLU rounding."""
    e = _exp2_mul_triton_add(acc, _NEG_LOG2E)
    return fx.Float32(acc) / (fx.Float32(1.0) + e)


def _rsq_f32(x):
    return _f32_intr("llvm.amdgcn.rsq.f32", x)


def _cvt_pk_bf16_i32(f0, f1):
    """Hardware RTNE pack of (f0, f1) -> i32 holding [lo: bf16(f0), hi: bf16(f1)]."""
    v2bf = rocdl.cvt_pk_bf16_f32(fx.Float32(f0).ir_value(), fx.Float32(f1).ir_value())
    return fx.Int32(llvm.bitcast(T.i32, v2bf))


def _bf16_lo_f32(word_i32):
    return (fx.Int32(word_i32) << fx.Int32(16)).bitcast(fx.Float32)


def _bf16_hi_f32(word_i32):
    return (fx.Int32(word_i32) & fx.Int32(_HI16_MASK)).bitcast(fx.Float32)


def _bpermute_f32(lane_idx, val_f32):
    addr = (fx.Int32(lane_idx) << fx.Int32(2)).ir_value()
    src = fx.Float32(val_f32).bitcast(fx.Int32).ir_value()
    res = llvm.call_intrinsic(T.i32, "llvm.amdgcn.ds.bpermute", [addr, src], [], [])
    return fx.Int32(res).bitcast(fx.Float32)


def _readlane_f32(val_f32, const_lane: int):
    src = fx.Float32(val_f32).bitcast(fx.Int32).ir_value()
    ln = fx.Int32(const_lane).ir_value()
    res = llvm.call_intrinsic(T.i32, "llvm.amdgcn.readlane", [src, ln], [], [])
    return fx.Int32(res).bitcast(fx.Float32)


def _dpp_f32(val_f32, dpp_ctrl: int, row_mask: int = 0xF):
    xi = fx.Float32(val_f32).bitcast(fx.Int32)
    i1_true = arith.constant(ir.IntegerType.get_signless(1), 1)
    di = fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.update.dpp.i32",
            [
                fx.Int32(0).ir_value(),
                xi.ir_value(),
                fx.Int32(dpp_ctrl).ir_value(),
                fx.Int32(row_mask).ir_value(),
                fx.Int32(0xF).ir_value(),
                i1_true,
            ],
            [],
            [],
        )
    )
    return di.bitcast(fx.Float32)


def _l2norm_8ch_dpp_exact(xb_f32_8, eps_f32):
    """Match the packed L2 reduction in the GDP prefill kernel."""
    s = [xb_f32_8[i] * xb_f32_8[i] for i in range_constexpr(8)]
    even = (s[0] + s[2]) + (s[4] + s[6])
    odd = (s[1] + s[3]) + (s[5] + s[7])
    sq = even + odd
    sq = sq + _dpp_f32(sq, 0x128, 0xF)
    sq = sq + _dpp_f32(_dpp_f32(sq, 0x141, 0xF), 0x1B, 0xF)
    sq = sq + _dpp_f32(sq, 0x4E, 0xF)
    sq = sq + _dpp_f32(sq, 0xB1, 0xF)
    rsq = _rsq_f32(sq + eps_f32)
    w0 = _cvt_pk_bf16_i32(xb_f32_8[0] * rsq, xb_f32_8[1] * rsq)
    w1 = _cvt_pk_bf16_i32(xb_f32_8[2] * rsq, xb_f32_8[3] * rsq)
    w2 = _cvt_pk_bf16_i32(xb_f32_8[4] * rsq, xb_f32_8[5] * rsq)
    w3 = _cvt_pk_bf16_i32(xb_f32_8[6] * rsq, xb_f32_8[7] * rsq)
    return _make_v4i32(w0, w1, w2, w3)


def _cumsum64_exact(val_f32, lane):
    """Exact Triton `chunk_local_cumsum_scalar_kernel` Hillis-Steele wave64 scan."""
    v = fx.Float32(val_f32)
    for d in (1, 2, 4, 8, 16, 32):
        ge = lane >= fx.Int32(d)
        src_lane = ge.select(lane - fx.Int32(d), fx.Int32(0))
        prev = _bpermute_f32(src_lane, v)
        v = ge.select(v + prev, v)
    return v


def _mfma_16x16x32_bf16(src_a_v8bf16, src_b_v8bf16, acc_v4f32):
    return rocdl.mfma_f32_16x16x32_bf16(
        T.f32x4,
        [
            fx.as_ir_value(src_a_v8bf16),
            fx.as_ir_value(src_b_v8bf16),
            fx.as_ir_value(acc_v4f32),
            0,
            0,
            0,
        ],
    )


def _mfma_32x32x16_bf16(src_a_v8bf16, src_b_v8bf16, acc_v16f32):
    return rocdl.mfma_f32_32x32x16_bf16(
        T.vec(16, T.f32),
        [
            fx.as_ir_value(src_a_v8bf16),
            fx.as_ir_value(src_b_v8bf16),
            fx.as_ir_value(acc_v16f32),
            0,
            0,
            0,
        ],
    )


def _mfma_16x16x4_f32(src_a_f32, src_b_f32, acc_v4f32):
    z = fx.Int32(0).ir_value()
    return llvm.call_intrinsic(
        T.f32x4,
        "llvm.amdgcn.mfma.f32.16x16x4f32",
        [
            fx.Float32(src_a_f32).ir_value(),
            fx.Float32(src_b_f32).ir_value(),
            fx.as_ir_value(acc_v4f32),
            z,
            z,
            z,
        ],
        [],
        [],
    )


def _v4i32_to_v8bf16(v4i32_ir):
    return llvm.bitcast(T.vec(8, T.bf16), v4i32_ir)


def _make_v4i32(w0, w1, w2, w3):
    return fx.Vector.from_elements(
        [fx.Int32(w0), fx.Int32(w1), fx.Int32(w2), fx.Int32(w3)], fx.Int32
    ).ir_value()


def _load_global_bf16_f32_uncond(base_ptr_u16, idx_i64):
    u16 = fx.ptr_load(base_ptr_u16 + idx_i64, result_type=T.i16)
    return (_zext_i32(u16) << fx.Int32(16)).bitcast(fx.Float32)


def _load_global_bf16_f32(base_ptr_u16, idx_i64, cond):
    safe_idx = cond.select(idx_i64, fx.Int64(0))
    val = _load_global_bf16_f32_uncond(base_ptr_u16, safe_idx)
    return cond.select(val, fx.Float32(0.0))


def _load_global_bf16_u16(base_ptr_u16, idx_i64, cond):
    safe_idx = cond.select(idx_i64, fx.Int64(0))
    u16 = fx.ptr_load(base_ptr_u16 + safe_idx, result_type=T.i16)
    return cond.select(_zext_i32(u16), fx.Int32(0))


def _store_global_u16(base_ptr_u16, idx_i64, u16_in_i32):
    v16 = arith.trunci(T.i16, fx.Int32(u16_in_i32).ir_value())
    fx.ptr_store(v16, base_ptr_u16 + idx_i64)


def _load_lds_v8bf16(lds_bf16_ptr, elem_off_i32):
    return fx.as_ir_value(
        fx.ptr_load(lds_bf16_ptr + fx.Int64(elem_off_i32), result_type=T.vec(8, T.bf16))
    )


def _load_lds_f32(lds_f32_ptr, elem_off_i32):
    return fx.Float32(
        fx.ptr_load(lds_f32_ptr + fx.Int64(elem_off_i32), result_type=T.f32)
    )


def _store_lds_f32(lds_f32_ptr, elem_off_i32, val_f32):
    fx.ptr_store(fx.Float32(val_f32).ir_value(), lds_f32_ptr + fx.Int64(elem_off_i32))


def _store_lds_u16(lds_u16_ptr, elem_off_i32, u16_in_i32):
    v16 = arith.trunci(T.i16, fx.Int32(u16_in_i32).ir_value())
    fx.ptr_store(v16, lds_u16_ptr + fx.Int64(elem_off_i32))


def _store_lds_i32(lds_i32_ptr, i32_off, val_i32):
    fx.ptr_store(fx.Int32(val_i32).ir_value(), lds_i32_ptr + fx.Int64(i32_off))


# ---------------------------------------------------------------------------
# Kernel 1: Stage A — Fused sliding-window conv1d + L2norm + cumsum + KKT
#           + QKT + solve_tril + WY
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def _build_stage_a(H: int):
    Q_DIM = H * _K
    K_DIM = H * _U * _K
    # LDS layout v6: 54,336 B (53.06 KiB) -> 3 WGs/CU in 160 KiB MI355X LDS (+50%
    # occupancy!)
    #   lds_K    : [64, 136] bf16 = 17,408 B  (reused in-place for kb)
    #   lds_QAi  : [64,  72] bf16 =  9,216 B  (Q[24, 136] then Ai_bf16[64, 72])
    #   lds_gb   : [128] f32      =    512 B  (0..63: g_cs, 64..127: beta)
    #   lds_work : 27,200 B contiguous buffer:
    #     - Phase 0 (1a K/Q): per-wave raw-x burst staging (4 * 6,400 B = 25,600 B)
    #     - Phase 0 (1b V) .. Phase 6:
    #         [0 .. 16,896 B)       : lds_A [64, 66] f32 (diagonal overwritten in-place
    # with Ai_11..44;
    #                                 upper triangle stores Ai_21@(0,16), Ai_32@(0,32),
    # Ai_31@(0,48)
    #                                 and per-wave 16x16 scratch @(16,32), (16,48),
    # (32,48))
    #         [16,896 .. 17,984 B)  : lds_tmp1 [16, 17] f32 (1,088 B scratch)
    #         [17,984 .. 27,200 B)  : lds_VT [64, 72] bf16 (9,216 B, transposed V ->
    # vb^T)
    STR_K = 136  # bf16 elems/row
    STR_V = 72  # bf16 elems/row
    STR_A = 66  # f32 elems/row (8-byte aligned, bank-conflict-free)
    STR_T = 17  # f32 elems/row
    _WORK_F32 = (
        64 * STR_A + 16 * STR_T + (64 * STR_V) // 2
    )  # 4224 + 272 + 2304 = 6800 f32 = 27,200 B

    @fx.struct
    class StageASmem:
        lds_K: fx.Array[fx.BFloat16, 64 * STR_K, 16]
        lds_QAi: fx.Array[fx.BFloat16, 64 * STR_V, 16]
        lds_gb: fx.Array[fx.Float32, 128, 16]
        lds_work: fx.Array[fx.Float32, _WORK_F32, 16]

    @flyc.kernel(
        name=f"gdp_prep_fused_gfx950_h{H}",
        known_block_size=[256, 1, 1],
    )
    def stage_a_kernel(
        x_ptr: fx.Tensor,  # bf16 [T, conv_dim] (stride s_xt)
        w_ptr: fx.Tensor,  # bf16 [conv_dim, 4] (strides s_wd, s_ww)
        cs_ptr: fx.Tensor,  # bf16 [slots, conv_dim, >=3]
        g_ptr: fx.Tensor,  # f32  [T, H]
        beta_ptr: fx.Tensor,  # f32  [T, H, 3]
        slots_ptr: fx.Tensor,  # i64  [N] (stride s_idx)
        has_init_ptr: fx.Tensor,  # u8   [N]
        cu_steps_ptr: fx.Tensor,  # i32  [N + 1] (cu_seqlens * 3)
        chunk_idx_ptr: fx.Tensor,  # i32  [NT, 2]
        ws_ptr: fx.Tensor,  # i32  [NT * H * _PACKET_I32]
        s_xt: fx.Int32,
        s_idx: fx.Int32,
        s_wd: fx.Int32,
        s_ww: fx.Int32,
        s_cs_seq: fx.Int32,
        s_cs_dim: fx.Int32,
        s_cs_tok: fx.Int32,
        eps: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        wid = tid >> fx.Int32(6)  # 0..3
        lane = tid & fx.Int32(63)  # 0..63
        i_tg = fx.Int32(fx.block_idx.x)  # 0..NT-1
        i_h = fx.Int32(fx.block_idx.y)  # 0..H-1

        lds = fx.SharedAllocator().allocate(StageASmem).peek()
        p_K_bf16 = lds.lds_K.ptr
        p_K_u16 = fx.recast_iter(fx.Uint16, p_K_bf16)
        p_K_i32 = fx.recast_iter(fx.Int32, p_K_bf16)
        p_QAi_bf16 = lds.lds_QAi.ptr
        p_QAi_u16 = fx.recast_iter(fx.Uint16, p_QAi_bf16)
        p_QAi_i32 = fx.recast_iter(fx.Int32, p_QAi_bf16)
        p_gb_f32 = lds.lds_gb.ptr
        p_A_f32 = lds.lds_work.ptr
        p_tmp_f32 = p_A_f32 + fx.Int64(64 * STR_A)
        p_VT_bf16 = fx.recast_iter(
            fx.BFloat16, p_A_f32 + fx.Int64(64 * STR_A + 16 * STR_T)
        )
        p_VT_u16 = fx.recast_iter(fx.Uint16, p_VT_bf16)
        p_raw_i32 = fx.recast_iter(fx.Int32, p_A_f32)

        x_u16 = _gptr(x_ptr, fx.Uint16)
        x_i32 = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), _gptr_i64(x_ptr)
        )
        w_i32 = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), _gptr_i64(w_ptr)
        )
        cs_u16 = _gptr(cs_ptr, fx.Uint16)
        g_f32 = _gptr(g_ptr, fx.Float32)
        beta_f32 = _gptr(beta_ptr, fx.Float32)
        slots_i64 = _gptr(slots_ptr, fx.Int64)
        hi_u8 = _gptr(has_init_ptr, fx.Uint8)
        cu_i32 = _gptr(cu_steps_ptr, fx.Int32)
        ci_i32 = _gptr(chunk_idx_ptr, fx.Int32)

        # Decode sequence & chunk indices
        i_n = fx.Int32(
            fx.ptr_load(ci_i32 + fx.Int64(i_tg * fx.Int32(2)), result_type=T.i32)
        )
        i_t = fx.Int32(
            fx.ptr_load(
                ci_i32 + fx.Int64(i_tg * fx.Int32(2) + fx.Int32(1)), result_type=T.i32
            )
        )
        bos_s = fx.Int32(fx.ptr_load(cu_i32 + fx.Int64(i_n), result_type=T.i32))
        eos_s = fx.Int32(
            fx.ptr_load(cu_i32 + fx.Int64(i_n + fx.Int32(1)), result_type=T.i32)
        )
        T_steps = eos_s - bos_s
        bos_tok = bos_s // fx.Int32(3)
        c0 = i_t * fx.Int32(64)
        n_rows = T_steps - c0
        n_rows_clamped = (n_rows > fx.Int32(64)).select(fx.Int32(64), n_rows)

        slot_id = fx.Int64(
            fx.ptr_load(slots_i64 + fx.Int64(i_n) * fx.Int64(s_idx), result_type=T.i64)
        )
        hi_val = _zext_i32(fx.ptr_load(hi_u8 + fx.Int64(i_n), result_type=T.i8))
        has_init = hi_val != fx.Int32(0)

        # Workspace base pointer for this (i_tg, i_h) chunk packet
        pkt_idx = fx.Int64(i_tg) * fx.Int64(H) + fx.Int64(i_h)
        ws_byte_base = _gptr_i64(ws_ptr) + pkt_idx * fx.Int64(_PACKET_BYTES)
        ws_w_i32 = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
            ws_byte_base + fx.Int64(_OFF_W),
        )
        ws_kt_i32 = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
            ws_byte_base + fx.Int64(_OFF_KT),
        )
        ws_u_i32 = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
            ws_byte_base + fx.Int64(_OFF_U),
        )
        ws_q_i32 = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
            ws_byte_base + fx.Int64(_OFF_Q),
        )
        ws_ao_i32 = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
            ws_byte_base + fx.Int64(_OFF_AO),
        )
        ws_g_f32 = fx.inttoptr(
            fx.PointerType.get(T.f32, fx.AddressSpace.Global, 16),
            ws_byte_base + fx.Int64(_OFF_G),
        )

        s_xt_i64 = fx.Int64(s_xt)
        s_cs_seq_i64 = fx.Int64(s_cs_seq)
        s_cs_dim_i64 = fx.Int64(s_cs_dim)
        s_cs_tok_i64 = fx.Int64(s_cs_tok)
        cs_slot_base = slot_id * s_cs_seq_i64

        c0_mod3 = c0 - (c0 // fx.Int32(3)) * fx.Int32(3)
        p0_q = fx.Int32(2) - c0_mod3

        # ===================================================================
        # SUB-STAGE 1: 4-Wave Burst-Loaded Vectorized Conv1d + SiLU + L2-norm + Gates
        #   Uses exact incumbent `[4 tok x 16 lanes x 8 ch]` layout (K/Q) and
        #   `[8 tok x 8 lanes x 8 ch]` layout (V):
        #     - 128-bit coalesced `global_load_dwordx4` burst into wave-private LDS
        #       (eliminates all 44 serial scalar HBM stalls!)
        #     - Zero `ds_bpermute`s in L2-norm (exact 4 intra-row DPP ops)
        #     - 128-bit `ds_write_b128` into lds_K / lds_Q
        # ===================================================================
        seqlen_tok = T_steps // fx.Int32(3)
        is_q_wave = wid == fx.Int32(3)
        u_me = is_q_wave.select(fx.Int32(2), wid)
        diff_u = u_me - c0_mod3
        p_start = (diff_u < fx.Int32(0)).select(diff_u + fx.Int32(3), diff_u)
        t_start = (c0 + p_start) // fx.Int32(3)
        is_fast_window = (t_start >= fx.Int32(3)) & (
            (t_start + fx.Int32(21)) < seqlen_tok
        )
        raw_wave_i32 = wid * fx.Int32(1600)  # 25 * 64 i32 = 6,400 B per wave

        def _unpack_v4i32_8f32(v4_ir):
            v = fx.Vector(v4_ir)
            out = []
            for wi in range_constexpr(4):
                w = fx.Int32(v[wi])
                out.append(_bf16_lo_f32(w))
                out.append(_bf16_hi_f32(w))
            return out

        def _load_w_8ch_4taps(ch8_base):
            # conv_weight is contiguous [conv_dim, 4] bf16 -> 8 ch * 4 taps = 4 dwordx4
            # loads!
            w_base_i32 = fx.Int64(ch8_base) * fx.Int64(2)
            # wt[tap][ch] for tap=0..3, ch=0..7
            wt = [[None] * 8 for _ in range(4)]
            for pair in range_constexpr(4):
                wv = fx.Vector(
                    fx.ptr_load(
                        w_i32 + w_base_i32 + fx.Int64(pair * 4),
                        result_type=T.vec(4, T.i32),
                    )
                )
                c0_i = pair * 2
                c1_i = pair * 2 + 1
                w01 = fx.Int32(wv[0])
                w23 = fx.Int32(wv[1])
                w45 = fx.Int32(wv[2])
                w67 = fx.Int32(wv[3])
                wt[0][c0_i] = _bf16_lo_f32(w01)
                wt[1][c0_i] = _bf16_hi_f32(w01)
                wt[2][c0_i] = _bf16_lo_f32(w23)
                wt[3][c0_i] = _bf16_hi_f32(w23)
                wt[0][c1_i] = _bf16_lo_f32(w45)
                wt[1][c1_i] = _bf16_hi_f32(w45)
                wt[2][c1_i] = _bf16_lo_f32(w67)
                wt[3][c1_i] = _bf16_hi_f32(w67)
            return wt

        # 1a. K (waves 0, 1, 2) and Q (wave 3): 128 channels = 16 lanes x 8 ch, 4
        # tokens/iter
        row4 = lane >> fx.Int32(4)  # 0..3
        col16 = lane & fx.Int32(15)  # 0..15
        ch_kq_base = is_q_wave.select(
            i_h * fx.Int32(128),
            fx.Int32(Q_DIM) + (i_h * fx.Int32(3) + wid) * fx.Int32(128),
        )
        ch_kq_lane = ch_kq_base + col16 * fx.Int32(8)
        wt_kq = _load_w_8ch_4taps(ch_kq_lane)

        if is_fast_window:
            # Burst-issue ALL 7 coalesced global_load_dwordx4 back-to-back!
            xb_list = []
            for bi in range_constexpr(7):
                r_tok = fx.Int32(bi * 4) + row4
                r_clamped = (r_tok < fx.Int32(25)).select(r_tok, fx.Int32(24))
                g_i32 = (
                    fx.Int64(bos_tok + t_start - fx.Int32(3) + r_clamped) * s_xt_i64
                    + fx.Int64(ch_kq_lane)
                ) >> fx.Int64(1)
                xb_list.append(
                    fx.as_ir_value(
                        fx.ptr_load(x_i32 + g_i32, result_type=T.vec(4, T.i32))
                    )
                )
            for bi in range_constexpr(7):
                r_tok = fx.Int32(bi * 4) + row4
                if const_expr(bi < 6):
                    fx.ptr_store(
                        xb_list[bi],
                        p_raw_i32
                        + fx.Int64(
                            raw_wave_i32 + r_tok * fx.Int32(64) + col16 * fx.Int32(4)
                        ),
                    )
                else:
                    if row4 == fx.Int32(0):
                        fx.ptr_store(
                            xb_list[bi],
                            p_raw_i32
                            + fx.Int64(
                                raw_wave_i32 + fx.Int32(24 * 64) + col16 * fx.Int32(4)
                            ),
                        )
        else:
            # Boundary chunk (<0.6% of chunks): runtime loop keeps I-cache tiny!
            for bi in range(7):
                r_tok = fx.Int32(bi) * fx.Int32(4) + row4
                if r_tok < fx.Int32(25):
                    t_tap = t_start - fx.Int32(3) + r_tok
                    in_seq = (t_tap >= fx.Int32(0)) & (t_tap < seqlen_tok)
                    use_s = (t_tap < fx.Int32(0)) & has_init
                    st_tok = fx.Int64(fx.Int32(3) + t_tap) * s_cs_tok_i64
                    words = []
                    for pi in range_constexpr(4):
                        c0_ch = ch_kq_lane + fx.Int32(pi * 2)
                        c1_ch = c0_ch + fx.Int32(1)
                        x0 = _load_global_bf16_u16(
                            x_u16,
                            fx.Int64(bos_tok + t_tap) * s_xt_i64 + fx.Int64(c0_ch),
                            in_seq,
                        )
                        x1 = _load_global_bf16_u16(
                            x_u16,
                            fx.Int64(bos_tok + t_tap) * s_xt_i64 + fx.Int64(c1_ch),
                            in_seq,
                        )
                        s0 = _load_global_bf16_u16(
                            cs_u16,
                            cs_slot_base + fx.Int64(c0_ch) * s_cs_dim_i64 + st_tok,
                            use_s,
                        )
                        s1 = _load_global_bf16_u16(
                            cs_u16,
                            cs_slot_base + fx.Int64(c1_ch) * s_cs_dim_i64 + st_tok,
                            use_s,
                        )
                        e0 = in_seq.select(x0, s0)
                        e1 = in_seq.select(x1, s1)
                        words.append(e0 | (e1 << fx.Int32(16)))
                    fx.ptr_store(
                        _make_v4i32(words[0], words[1], words[2], words[3]),
                        p_raw_i32
                        + fx.Int64(
                            raw_wave_i32 + r_tok * fx.Int32(64) + col16 * fx.Int32(4)
                        ),
                    )

        # Compute 22 tokens in ONLY 6 iterations (4 parallel tokens/iter) from wave-
        # private LDS!
        z4_i32 = fx.Vector.filled(4, 0, fx.Int32)
        for bi in range(6):
            tk = fx.Int32(bi) * fx.Int32(4) + row4
            tk_safe = (tk < fx.Int32(22)).select(tk, fx.Int32(21))
            p = p_start + tk * fx.Int32(3)
            in_chunk = (tk < fx.Int32(22)) & (p < fx.Int32(64))
            valid = in_chunk & ((c0 + p) < T_steps)
            r_base = raw_wave_i32 + tk_safe * fx.Int32(64) + col16 * fx.Int32(4)
            acc = [fx.Float32(0.0) for _ in range_constexpr(8)]
            for j in range_constexpr(4):
                tv = _unpack_v4i32_8f32(
                    fx.as_ir_value(
                        fx.ptr_load(
                            p_raw_i32 + fx.Int64(r_base + fx.Int32(j * 64)),
                            result_type=T.vec(4, T.i32),
                        )
                    )
                )
                for pi in range_constexpr(4):
                    c0_i = pi * 2
                    c1_i = pi * 2 + 1
                    pk = _cvt_pk_bf16_i32(
                        tv[c0_i] * wt_kq[j][c0_i], tv[c1_i] * wt_kq[j][c1_i]
                    )
                    acc[c0_i] = acc[c0_i] + _bf16_lo_f32(pk)
                    acc[c1_i] = acc[c1_i] + _bf16_hi_f32(pk)
            xb = []
            for pi in range_constexpr(4):
                c0_i = pi * 2
                c1_i = pi * 2 + 1
                pk_s = _cvt_pk_bf16_i32(
                    _silu_triton(acc[c0_i]), _silu_triton(acc[c1_i])
                )
                xb.append(_bf16_lo_f32(pk_s))
                xb.append(_bf16_hi_f32(pk_s))
            norm_v4 = _l2norm_8ch_dpp_exact(xb, eps)
            out_v4 = valid.select(fx.Vector(norm_v4), z4_i32).ir_value()
            if is_q_wave:
                # Automatically zero-pads tk=22, 23 to 24 rows!
                fx.ptr_store(
                    out_v4,
                    p_QAi_i32
                    + fx.Int64(
                        (tk * fx.Int32(STR_K) + col16 * fx.Int32(8)) >> fx.Int32(1)
                    ),
                )
            else:
                if in_chunk:
                    fx.ptr_store(
                        out_v4,
                        p_K_i32
                        + fx.Int64(
                            (p * fx.Int32(STR_K) + col16 * fx.Int32(8)) >> fx.Int32(1)
                        ),
                    )

        # Sync before 1b writes lds_VT (which overlaps the tail of 1a's raw_x staging)
        gpu.barrier()

        # 1b. V (waves 0, 1, 2: 8 tokens/iter x 8 lanes x 8 ch -> lds_VT[v, t]) & Gates
        # (wave 3)
        # V burst only needs 3 * 25 * 32 i32 = 9,600 B (< 16,896 B lds_A, disjoint from
        # lds_VT!)
        raw_v_wave_i32 = wid * fx.Int32(800)  # 25 * 32 i32 = 3,200 B per wave
        if wid < fx.Int32(3):
            row8 = lane >> fx.Int32(3)  # 0..7
            col8 = lane & fx.Int32(7)  # 0..7
            ch_v_base = fx.Int32(Q_DIM + K_DIM) + (i_h * fx.Int32(3) + wid) * fx.Int32(
                64
            )
            ch_v_lane = ch_v_base + col8 * fx.Int32(8)
            wt_v = _load_w_8ch_4taps(ch_v_lane)
            if is_fast_window:
                vb_list = []
                for bi in range_constexpr(4):
                    r_tok = fx.Int32(bi * 8) + row8
                    r_clamped = (r_tok < fx.Int32(25)).select(r_tok, fx.Int32(24))
                    g_i32 = (
                        fx.Int64(bos_tok + t_start - fx.Int32(3) + r_clamped) * s_xt_i64
                        + fx.Int64(ch_v_lane)
                    ) >> fx.Int64(1)
                    vb_list.append(
                        fx.as_ir_value(
                            fx.ptr_load(x_i32 + g_i32, result_type=T.vec(4, T.i32))
                        )
                    )
                for bi in range_constexpr(4):
                    r_tok = fx.Int32(bi * 8) + row8
                    if const_expr(bi < 3):
                        fx.ptr_store(
                            vb_list[bi],
                            p_raw_i32
                            + fx.Int64(
                                raw_v_wave_i32
                                + r_tok * fx.Int32(32)
                                + col8 * fx.Int32(4)
                            ),
                        )
                    else:
                        if row8 == fx.Int32(0):
                            fx.ptr_store(
                                vb_list[bi],
                                p_raw_i32
                                + fx.Int64(
                                    raw_v_wave_i32
                                    + fx.Int32(24 * 32)
                                    + col8 * fx.Int32(4)
                                ),
                            )
            else:
                for bi in range(4):
                    r_tok = fx.Int32(bi) * fx.Int32(8) + row8
                    if r_tok < fx.Int32(25):
                        t_tap = t_start - fx.Int32(3) + r_tok
                        in_seq = (t_tap >= fx.Int32(0)) & (t_tap < seqlen_tok)
                        use_s = (t_tap < fx.Int32(0)) & has_init
                        st_tok = fx.Int64(fx.Int32(3) + t_tap) * s_cs_tok_i64
                        words = []
                        for pi in range_constexpr(4):
                            c0_ch = ch_v_lane + fx.Int32(pi * 2)
                            c1_ch = c0_ch + fx.Int32(1)
                            x0 = _load_global_bf16_u16(
                                x_u16,
                                fx.Int64(bos_tok + t_tap) * s_xt_i64 + fx.Int64(c0_ch),
                                in_seq,
                            )
                            x1 = _load_global_bf16_u16(
                                x_u16,
                                fx.Int64(bos_tok + t_tap) * s_xt_i64 + fx.Int64(c1_ch),
                                in_seq,
                            )
                            s0 = _load_global_bf16_u16(
                                cs_u16,
                                cs_slot_base + fx.Int64(c0_ch) * s_cs_dim_i64 + st_tok,
                                use_s,
                            )
                            s1 = _load_global_bf16_u16(
                                cs_u16,
                                cs_slot_base + fx.Int64(c1_ch) * s_cs_dim_i64 + st_tok,
                                use_s,
                            )
                            words.append(
                                in_seq.select(x0, s0)
                                | (in_seq.select(x1, s1) << fx.Int32(16))
                            )
                        fx.ptr_store(
                            _make_v4i32(words[0], words[1], words[2], words[3]),
                            p_raw_i32
                            + fx.Int64(
                                raw_v_wave_i32
                                + r_tok * fx.Int32(32)
                                + col8 * fx.Int32(4)
                            ),
                        )
            # Only 3 iterations (8 parallel tokens/iter = 24 >= 22)!
            for bi in range(3):
                tk = fx.Int32(bi) * fx.Int32(8) + row8
                tk_safe = (tk < fx.Int32(22)).select(tk, fx.Int32(21))
                p = p_start + tk * fx.Int32(3)
                in_chunk = (tk < fx.Int32(22)) & (p < fx.Int32(64))
                valid = in_chunk & ((c0 + p) < T_steps)
                r_base = raw_v_wave_i32 + tk_safe * fx.Int32(32) + col8 * fx.Int32(4)
                acc = [fx.Float32(0.0) for _ in range_constexpr(8)]
                for j in range_constexpr(4):
                    tv = _unpack_v4i32_8f32(
                        fx.as_ir_value(
                            fx.ptr_load(
                                p_raw_i32 + fx.Int64(r_base + fx.Int32(j * 32)),
                                result_type=T.vec(4, T.i32),
                            )
                        )
                    )
                    for pi in range_constexpr(4):
                        c0_i = pi * 2
                        c1_i = pi * 2 + 1
                        pk = _cvt_pk_bf16_i32(
                            tv[c0_i] * wt_v[j][c0_i], tv[c1_i] * wt_v[j][c1_i]
                        )
                        acc[c0_i] = acc[c0_i] + _bf16_lo_f32(pk)
                        acc[c1_i] = acc[c1_i] + _bf16_hi_f32(pk)
                if in_chunk:
                    for pi in range_constexpr(4):
                        c0_i = pi * 2
                        c1_i = pi * 2 + 1
                        pk_v = _cvt_pk_bf16_i32(
                            _silu_triton(acc[c0_i]), _silu_triton(acc[c1_i])
                        )
                        u0 = valid.select(pk_v & fx.Int32(0xFFFF), fx.Int32(0))
                        u1 = valid.select(
                            (pk_v >> fx.Int32(16)) & fx.Int32(0xFFFF), fx.Int32(0)
                        )
                        _store_lds_u16(
                            p_VT_u16,
                            (col8 * fx.Int32(8) + fx.Int32(c0_i)) * fx.Int32(STR_V) + p,
                            u0,
                        )
                        _store_lds_u16(
                            p_VT_u16,
                            (col8 * fx.Int32(8) + fx.Int32(c1_i)) * fx.Int32(STR_V) + p,
                            u1,
                        )
        else:
            # Wave 3: compute exact g_cumsum & beta (Q is already zero-padded to 24
            # rows!)
            s_step = c0 + lane
            m_s = s_step < T_steps
            tok_s = s_step // fx.Int32(3)
            u_s = s_step - tok_s * fx.Int32(3)
            g_tok = bos_tok + tok_s
            is_u0 = u_s == fx.Int32(0)
            g_idx = fx.Int64(g_tok) * fx.Int64(H) + fx.Int64(i_h)
            g_raw = (m_s & is_u0).select(
                fx.Float32(
                    fx.ptr_load(
                        g_f32 + (m_s & is_u0).select(g_idx, fx.Int64(0)),
                        result_type=T.f32,
                    )
                ),
                fx.Float32(0.0),
            )
            g_cs = _cumsum64_exact(g_raw, lane)
            g_cs_out = m_s.select(g_cs, fx.Float32(0.0))
            _store_lds_f32(p_gb_f32, lane, g_cs_out)
            fx.ptr_store(g_cs_out.ir_value(), ws_g_f32 + fx.Int64(lane))

            b_idx = (fx.Int64(g_tok) * fx.Int64(H) + fx.Int64(i_h)) * fx.Int64(
                3
            ) + fx.Int64(u_s)
            b_val = m_s.select(
                fx.Float32(
                    fx.ptr_load(
                        beta_f32 + m_s.select(b_idx, fx.Int64(0)), result_type=T.f32
                    )
                ),
                fx.Float32(0.0),
            )
            _store_lds_f32(p_gb_f32, fx.Int32(64) + lane, b_val)

        gpu.barrier()  # BARRIER 1: lds_K, lds_Q, lds_VT, lds_g, lds_beta ready!

        # 1c. Coalesced 128-bit global stores of ws_q [24, 128] & ws_kt [128, 64] from
        # LDS!
        # ws_q: 24 rows * 16 chunks of 8 bf16 = 384 chunks -> <=2 chunks/thread (128-bit
        # stores!)
        for qi in range_constexpr(2):
            c_idx = tid + fx.Int32(qi * 256)
            if const_expr(qi == 0):
                qr = c_idx >> fx.Int32(4)
                qk = (c_idx & fx.Int32(15)) << fx.Int32(3)
                qv = fx.ptr_load(
                    p_QAi_bf16 + fx.Int64(qr * fx.Int32(STR_K) + qk),
                    result_type=T.vec(4, T.i32),
                )
                fx.ptr_store(
                    fx.as_ir_value(qv), ws_q_i32 + fx.Int64(c_idx * fx.Int32(4))
                )
            else:
                if c_idx < fx.Int32(_Q_ROWS * 16):
                    qr = c_idx >> fx.Int32(4)
                    qk = (c_idx & fx.Int32(15)) << fx.Int32(3)
                    qv = fx.ptr_load(
                        p_QAi_bf16 + fx.Int64(qr * fx.Int32(STR_K) + qk),
                        result_type=T.vec(4, T.i32),
                    )
                    fx.ptr_store(
                        fx.as_ir_value(qv), ws_q_i32 + fx.Int64(c_idx * fx.Int32(4))
                    )

        # ws_kt: 128 rows * 8 chunks of 8 bf16 = 1024 chunks -> 4 chunks/thread (128-bit
        # stores!)
        for ki in range_constexpr(4):
            c_idx = tid + fx.Int32(ki * 256)
            kr = c_idx >> fx.Int32(3)  # 0..127 (K index)
            kt0 = (c_idx & fx.Int32(7)) << fx.Int32(3)  # 0, 8, ..., 56 (T index)
            words = []
            for p_i in range_constexpr(4):
                e0 = _zext_i32(
                    fx.ptr_load(
                        p_K_u16
                        + fx.Int64((kt0 + fx.Int32(p_i * 2)) * fx.Int32(STR_K) + kr),
                        result_type=T.i16,
                    )
                )
                e1 = _zext_i32(
                    fx.ptr_load(
                        p_K_u16
                        + fx.Int64(
                            (kt0 + fx.Int32(p_i * 2 + 1)) * fx.Int32(STR_K) + kr
                        ),
                        result_type=T.i16,
                    )
                )
                words.append(e0 | (e1 << fx.Int32(16)))
            kv = _make_v4i32(words[0], words[1], words[2], words[3])
            fx.ptr_store(kv, ws_kt_i32 + fx.Int64(c_idx * fx.Int32(4)))

        # ===================================================================
        # SUB-STAGE 2: K @ K^T (waves 0, 1, 2) + A_o = Q @ K^T (wave 3)
        # Uses exact v_mfma_f32_32x32x16_bf16 (8 chained K=16 steps).
        # ===================================================================
        ln32 = lane & fx.Int32(31)  # 0..31
        lg32 = lane >> fx.Int32(5)  # 0..1

        if wid < fx.Int32(3):
            row_base = (wid == fx.Int32(0)).select(fx.Int32(0), fx.Int32(32))
            col_base = (wid == fx.Int32(2)).select(fx.Int32(32), fx.Int32(0))
            row_i = row_base + ln32
            acc = fx.Vector.filled(16, 0.0, fx.Float32).ir_value()
            for ks in range_constexpr(8):
                k_off = fx.Int32(ks * 16) + lg32 * fx.Int32(8)
                b_fr = _load_lds_v8bf16(p_K_bf16, row_i * fx.Int32(STR_K) + k_off)
                a_fr = _load_lds_v8bf16(
                    p_K_bf16, (col_base + ln32) * fx.Int32(STR_K) + k_off
                )
                acc = _mfma_32x32x16_bf16(a_fr, b_fr, acc)
            acc_vec = fx.Vector(acc)
            g_row = _load_lds_f32(p_gb_f32, row_i)
            beta_row = _load_lds_f32(p_gb_f32, fx.Int32(64) + row_i)
            m_row = row_i < n_rows_clamped
            for g_i in range_constexpr(4):
                for j_i in range_constexpr(4):
                    col_j = (
                        col_base
                        + fx.Int32(g_i * 8)
                        + lg32 * fx.Int32(4)
                        + fx.Int32(j_i)
                    )
                    g_col = _load_lds_f32(p_gb_f32, col_j)
                    val = fx.Float32(acc_vec[g_i * 4 + j_i])
                    val = val * _exp2_mul_triton_add(g_row - g_col, _LOG2E)
                    val = val * beta_row
                    m_ij = (row_i > col_j) & m_row & (col_j < n_rows_clamped)
                    _store_lds_f32(
                        p_A_f32,
                        row_i * fx.Int32(STR_A) + col_j,
                        m_ij.select(val, fx.Float32(0.0)),
                    )
        else:
            # Wave 3: Q @ K^T -> ws_ao [24, 64] (clamp ln32 to 23 so rows 22..31 read
            # exact 0)
            q_r_safe = (ln32 < fx.Int32(_Q_ROWS - 1)).select(
                ln32, fx.Int32(_Q_ROWS - 1)
            )
            p_q_row = p0_q + ln32 * fx.Int32(3)
            m_q_row = (
                (ln32 < fx.Int32(22))
                & (p_q_row < fx.Int32(64))
                & (p_q_row < n_rows_clamped)
            )
            gq_row = _load_lds_f32(p_gb_f32, m_q_row.select(p_q_row, fx.Int32(0)))
            for tile_c in range_constexpr(2):
                col_base = fx.Int32(tile_c * 32)
                acc = fx.Vector.filled(16, 0.0, fx.Float32).ir_value()
                for ks in range_constexpr(8):
                    k_off = fx.Int32(ks * 16) + lg32 * fx.Int32(8)
                    b_fr = _load_lds_v8bf16(
                        p_QAi_bf16, q_r_safe * fx.Int32(STR_K) + k_off
                    )
                    a_fr = _load_lds_v8bf16(
                        p_K_bf16, (col_base + ln32) * fx.Int32(STR_K) + k_off
                    )
                    acc = _mfma_32x32x16_bf16(a_fr, b_fr, acc)
                acc_vec = fx.Vector(acc)
                if ln32 < fx.Int32(_Q_ROWS):
                    for g_i in range_constexpr(4):
                        c_start = col_base + fx.Int32(g_i * 8) + lg32 * fx.Int32(4)
                        vals = []
                        for j_i in range_constexpr(4):
                            col_j = c_start + fx.Int32(j_i)
                            gk_col = _load_lds_f32(p_gb_f32, col_j)
                            v = fx.Float32(
                                acc_vec[g_i * 4 + j_i]
                            ) * _exp2_mul_triton_add(gq_row - gk_col, _LOG2E)
                            m_causal = (
                                (p_q_row >= col_j) & m_q_row & (col_j < n_rows_clamped)
                            )
                            vals.append(m_causal.select(v, fx.Float32(0.0)))
                        pk01 = _cvt_pk_bf16_i32(vals[0], vals[1])
                        pk23 = _cvt_pk_bf16_i32(vals[2], vals[3])
                        ao_off = fx.Int64(
                            ln32 * fx.Int32(32) + (c_start >> fx.Int32(1))
                        )
                        fx.ptr_store(pk01.ir_value(), ws_ao_i32 + ao_off)
                        fx.ptr_store(pk23.ir_value(), ws_ao_i32 + ao_off + fx.Int64(1))

        gpu.barrier()  # BARRIER 2: lds_A ready; lds_QAi is now free for Ai_bf16!

        # ===================================================================
        # SUB-STAGE 3: Exact 64x64 block lower-triangular inverse (solve_tril)
        # ===================================================================
        # Each wave zeroes ONLY its own 16 rows of lds_QAi (16 * STR_V/2 = 576 i32/wave
        # = 9 i32/lane)
        # so there is zero cross-wave race with Step 3a's diagonal stores below!
        qai_wave_i32 = wid * fx.Int32(16 * (STR_V // 2))
        for zi in range_constexpr(9):
            _store_lds_i32(
                p_QAi_i32, qai_wave_i32 + lane + fx.Int32(zi * 64), fx.Int32(0)
            )

        # Step 3a: 4 diagonal 16x16 forward substitutions in parallel (ZERO barriers!)
        r_in_w = lane >> fx.Int32(4)  # 0..3
        col16 = lane & fx.Int32(15)  # 0..15
        blk_off = wid * fx.Int32(16)  # 0, 16, 32, 48

        def _load_neg_diag(r_local):
            rr = blk_off + r_local
            cc = blk_off + col16
            valid = (r_local > col16) & (rr < n_rows_clamped)
            raw = _load_lds_f32(p_A_f32, rr * fx.Int32(STR_A) + cc)
            return valid.select(fx.Float32(0.0) - raw, fx.Float32(0.0))

        row0 = _load_neg_diag(r_in_w)
        row1 = _load_neg_diag(r_in_w + fx.Int32(8))
        row2 = _load_neg_diag(r_in_w + fx.Int32(4))
        row3 = _load_neg_diag(r_in_w + fx.Int32(12))

        for ii in range_constexpr(2, 16):
            rr_i = blk_off + fx.Int32(ii)
            m_i = rr_i < n_rows_clamped
            raw_a = _load_lds_f32(p_A_f32, rr_i * fx.Int32(STR_A) + blk_off + col16)
            ba_col = m_i.select(fx.Float32(0.0) - raw_a, fx.Float32(0.0))
            ba_r0 = _bpermute_f32(r_in_w, ba_col)
            ba_r1 = _bpermute_f32(r_in_w + fx.Int32(8), ba_col)
            ba_r2 = _bpermute_f32(r_in_w + fx.Int32(4), ba_col)
            ba_r3 = _bpermute_f32(r_in_w + fx.Int32(12), ba_col)
            w0 = _fma(ba_r2, row2, ba_r0 * row0)
            w1 = _fma(ba_r3, row3, ba_r1 * row1)
            w0 = w0 + _bpermute_f32(lane ^ fx.Int32(32), w0)
            w1 = w1 + _bpermute_f32(lane ^ fx.Int32(32), w1)
            w0 = w0 + _bpermute_f32(lane ^ fx.Int32(16), w0)
            w1 = w1 + _bpermute_f32(lane ^ fx.Int32(16), w1)
            new_ba = ba_col + (w0 + w1)
            if const_expr(ii < 4):
                row0 = ((r_in_w == fx.Int32(ii)) & m_i).select(new_ba, row0)
            elif const_expr(ii < 8):
                row2 = ((r_in_w == fx.Int32(ii - 4)) & m_i).select(new_ba, row2)
            elif const_expr(ii < 12):
                row1 = ((r_in_w == fx.Int32(ii - 8)) & m_i).select(new_ba, row1)
            else:
                row3 = ((r_in_w == fx.Int32(ii - 12)) & m_i).select(new_ba, row3)

        for r_local, r_val in (
            (r_in_w, row0),
            (r_in_w + fx.Int32(8), row1),
            (r_in_w + fx.Int32(4), row2),
            (r_in_w + fx.Int32(12), row3),
        ):
            rr = blk_off + r_local
            cc = blk_off + col16
            v_id = r_val + (r_local == col16).select(fx.Float32(1.0), fx.Float32(0.0))
            # Overwrite diagonal block of lds_A in-place with Ai_kk!
            _store_lds_f32(p_A_f32, rr * fx.Int32(STR_A) + cc, v_id)
            v_masked = (rr < n_rows_clamped).select(v_id, fx.Float32(0.0))
            pk1 = _cvt_pk_bf16_i32(v_masked, fx.Float32(0.0))
            _store_lds_u16(p_QAi_u16, rr * fx.Int32(STR_V) + cc, pk1 & fx.Int32(0xFFFF))

        gpu.barrier()

        ln16 = lane & fx.Int32(15)
        lg16 = lane >> fx.Int32(4)  # 0..3

        def _mm16(pX, xr0, xc0, strX, pY, yr0, yc0, strY, acc_in=None):
            acc = (
                fx.Vector.filled(4, 0.0, fx.Float32).ir_value()
                if acc_in is None
                else fx.as_ir_value(acc_in)
            )
            for ks in range_constexpr(4):
                k_i = fx.Int32(ks * 4) + lg16
                xb = _load_lds_f32(
                    pX, (fx.Int32(xr0) + ln16) * fx.Int32(strX) + fx.Int32(xc0) + k_i
                )
                ya = _load_lds_f32(
                    pY, (fx.Int32(yr0) + k_i) * fx.Int32(strY) + fx.Int32(yc0) + ln16
                )
                acc = _mfma_16x16x4_f32(ya, xb, acc)
            return fx.Vector(acc)

        def _load_blk16(pBuf, br, bc, strB):
            row_off = (
                (fx.Int32(br) + ln16) * fx.Int32(strB)
                + fx.Int32(bc)
                + lg16 * fx.Int32(4)
            )
            return fx.Vector.from_elements(
                [
                    _load_lds_f32(pBuf, row_off + fx.Int32(i))
                    for i in range_constexpr(4)
                ],
                fx.Float32,
            )

        def _store_blk16(vec4, pBuf, br, bc, strB):
            row_off = (
                (fx.Int32(br) + ln16) * fx.Int32(strB)
                + fx.Int32(bc)
                + lg16 * fx.Int32(4)
            )
            for i in range_constexpr(4):
                _store_lds_f32(pBuf, row_off + fx.Int32(i), vec4[i])

        def _store_ai_blk(vec4, br, bc, f32_dst=None):
            """Store the negated tile in BF16 and optionally FP32."""
            rr = fx.Int32(br) + ln16
            c0_b = fx.Int32(bc) + lg16 * fx.Int32(4)
            m_r = rr < n_rows_clamped
            vals = []
            for i in range_constexpr(4):
                v = fx.Float32(0.0) - fx.Float32(vec4[i])
                if f32_dst is not None:
                    dr, dc = f32_dst
                    _store_lds_f32(
                        p_A_f32,
                        (fx.Int32(dr) + ln16) * fx.Int32(STR_A)
                        + fx.Int32(dc)
                        + lg16 * fx.Int32(4)
                        + fx.Int32(i),
                        v,
                    )
                vals.append(m_r.select(v, fx.Float32(0.0)))
            pk01 = _cvt_pk_bf16_i32(vals[0], vals[1])
            pk23 = _cvt_pk_bf16_i32(vals[2], vals[3])
            q_i32_off = (rr * fx.Int32(STR_V) + c0_b) >> fx.Int32(1)
            _store_lds_i32(p_QAi_i32, q_i32_off, pk01)
            _store_lds_i32(p_QAi_i32, q_i32_off + fx.Int32(1), pk23)

        # Step 3b: Ai_21 -> @(0,16), Ai_32 -> @(0,32), Ai_43 (bf16 only), t41a ->
        # p_tmp_f32
        if wid == fx.Int32(0):
            t21 = _mm16(p_A_f32, 16, 16, STR_A, p_A_f32, 16, 0, STR_A)
            _store_blk16(t21, p_A_f32, 16, 32, STR_A)
            ai21 = _mm16(p_A_f32, 16, 32, STR_A, p_A_f32, 0, 0, STR_A)
            _store_ai_blk(ai21, 16, 0, f32_dst=(0, 16))
        elif wid == fx.Int32(1):
            t32 = _mm16(p_A_f32, 32, 32, STR_A, p_A_f32, 32, 16, STR_A)
            _store_blk16(t32, p_A_f32, 16, 48, STR_A)
            ai32 = _mm16(p_A_f32, 16, 48, STR_A, p_A_f32, 16, 16, STR_A)
            _store_ai_blk(ai32, 32, 16, f32_dst=(0, 32))
        elif wid == fx.Int32(2):
            t43 = _mm16(p_A_f32, 48, 48, STR_A, p_A_f32, 48, 32, STR_A)
            _store_blk16(t43, p_A_f32, 32, 48, STR_A)
            ai43 = _mm16(p_A_f32, 32, 48, STR_A, p_A_f32, 32, 32, STR_A)
            _store_ai_blk(ai43, 48, 32, f32_dst=None)
        else:
            t41a = _mm16(p_A_f32, 48, 0, STR_A, p_A_f32, 0, 0, STR_A)
            _store_blk16(t41a, p_tmp_f32, 0, 0, STR_T)

        gpu.barrier()  # BARRIER 4: Ai_21@(0,16), Ai_32@(0,32), t41a@p_tmp_f32 ready

        # Step 3c: Ai_31 -> @(0,48), Ai_42 (bf16 only), s41ab -> @(32,48), vb^T scale
        # (wave 3)
        if wid == fx.Int32(0):
            s31a = _mm16(p_A_f32, 32, 0, STR_A, p_A_f32, 0, 0, STR_A)
            s31 = _mm16(p_A_f32, 32, 16, STR_A, p_A_f32, 0, 16, STR_A, acc_in=s31a)
            _store_blk16(s31, p_A_f32, 16, 32, STR_A)
            ai31 = _mm16(p_A_f32, 32, 32, STR_A, p_A_f32, 16, 32, STR_A)
            _store_ai_blk(ai31, 32, 0, f32_dst=(0, 48))
        elif wid == fx.Int32(1):
            s42a = _mm16(p_A_f32, 48, 16, STR_A, p_A_f32, 16, 16, STR_A)
            s42 = _mm16(p_A_f32, 48, 32, STR_A, p_A_f32, 0, 32, STR_A, acc_in=s42a)
            _store_blk16(s42, p_A_f32, 16, 48, STR_A)
            ai42 = _mm16(p_A_f32, 48, 48, STR_A, p_A_f32, 16, 48, STR_A)
            _store_ai_blk(ai42, 48, 16, f32_dst=None)
        elif wid == fx.Int32(2):
            s41a = _load_blk16(p_tmp_f32, 0, 0, STR_T)
            s41ab = _mm16(p_A_f32, 48, 16, STR_A, p_A_f32, 0, 16, STR_A, acc_in=s41a)
            _store_blk16(s41ab, p_A_f32, 32, 48, STR_A)
        else:
            # Wave 3 scales transposed lds_VT[v, t=lane] -> vb^T[v, t=lane] in-place!
            b_lane = _load_lds_f32(p_gb_f32, fx.Int32(64) + lane)
            for v_r in range(64):
                off_vt = fx.Int32(v_r) * fx.Int32(STR_V) + lane
                u16_v = _zext_i32(
                    fx.ptr_load(p_VT_u16 + fx.Int64(off_vt), result_type=T.i16)
                )
                vf = (u16_v << fx.Int32(16)).bitcast(fx.Float32)
                pk = _cvt_pk_bf16_i32(vf * b_lane, fx.Float32(0.0))
                _store_lds_u16(p_VT_u16, off_vt, pk & fx.Int32(0xFFFF))

        gpu.barrier()  # BARRIER 5: Ai_31@(0,48), s41ab@(32,48), vb^T ready

        # Step 3d: Ai_41 (wave 0) + all 4 waves scale lds_K -> kb (vectorized 128-bit)
        if wid == fx.Int32(0):
            s41ab = _load_blk16(p_A_f32, 32, 48, STR_A)
            s41 = _mm16(p_A_f32, 48, 32, STR_A, p_A_f32, 0, 48, STR_A, acc_in=s41ab)
            _store_blk16(s41, p_tmp_f32, 0, 0, STR_T)
            ai41 = _mm16(p_A_f32, 48, 48, STR_A, p_tmp_f32, 0, 0, STR_T)
            _store_ai_blk(ai41, 48, 0, f32_dst=None)

        # Vectorized 128-bit ds_read_b128/ds_write_b128 for lds_K -> kb (4 iters/wave
        # instead of 16!)
        for st in range(4):
            r_s = wid * fx.Int32(16) + fx.Int32(st) * fx.Int32(4) + row4
            b_s = _load_lds_f32(p_gb_f32, fx.Int32(64) + r_s)
            eg_s = _exp2_mul_triton_add(_load_lds_f32(p_gb_f32, r_s), _LOG2E)
            k_i32_off = (r_s * fx.Int32(STR_K) + col16 * fx.Int32(8)) >> fx.Int32(1)
            kb_v = _unpack_v4i32_8f32(
                fx.as_ir_value(
                    fx.ptr_load(
                        p_K_i32 + fx.Int64(k_i32_off), result_type=T.vec(4, T.i32)
                    )
                )
            )
            out_w = []
            for pi in range_constexpr(4):
                c0_i = pi * 2
                c1_i = pi * 2 + 1
                out_w.append(
                    _cvt_pk_bf16_i32(
                        (kb_v[c0_i] * b_s) * eg_s, (kb_v[c1_i] * b_s) * eg_s
                    )
                )
            fx.ptr_store(
                _make_v4i32(out_w[0], out_w[1], out_w[2], out_w[3]),
                p_K_i32 + fx.Int64(k_i32_off),
            )

        gpu.barrier()  # BARRIER 6: lds_Ai_bf16, lds_kb, lds_vb^T ready!

        # ===================================================================
        # SUB-STAGE 4: WY W = Ai @ kb [64, 128] and U = Ai @ vb [64, 64]
        # Exact v_mfma_f32_32x32x16_bf16 (4 chained T=16 steps).
        # ===================================================================
        t_row_base = (wid >> fx.Int32(1)) * fx.Int32(32)  # 0 or 32
        t_row = t_row_base + ln32
        m_tr = t_row < n_rows_clamped
        half_w = wid & fx.Int32(1)  # 0 or 1

        ai_fr = [
            _load_lds_v8bf16(
                p_QAi_bf16,
                t_row * fx.Int32(STR_V) + fx.Int32(ts * 16) + lg32 * fx.Int32(8),
            )
            for ts in range_constexpr(4)
        ]

        # 4a. U tile: vb^T is ALREADY transposed in lds_VT -> single ds_read_b128!!
        u_col_base = half_w * fx.Int32(32)
        acc_u = fx.Vector.filled(16, 0.0, fx.Float32).ir_value()
        for ts in range_constexpr(4):
            vb_fr = _load_lds_v8bf16(
                p_VT_bf16,
                (u_col_base + ln32) * fx.Int32(STR_V)
                + fx.Int32(ts * 16)
                + lg32 * fx.Int32(8),
            )
            acc_u = _mfma_32x32x16_bf16(vb_fr, ai_fr[ts], acc_u)
        acc_uv = fx.Vector(acc_u)
        for g_i in range_constexpr(4):
            v_col = u_col_base + fx.Int32(g_i * 8) + lg32 * fx.Int32(4)
            iv_idx = v_col >> fx.Int32(4)
            v_loc = v_col & fx.Int32(15)
            v0 = m_tr.select(fx.Float32(acc_uv[g_i * 4 + 0]), fx.Float32(0.0))
            v1 = m_tr.select(fx.Float32(acc_uv[g_i * 4 + 1]), fx.Float32(0.0))
            v2 = m_tr.select(fx.Float32(acc_uv[g_i * 4 + 2]), fx.Float32(0.0))
            v3 = m_tr.select(fx.Float32(acc_uv[g_i * 4 + 3]), fx.Float32(0.0))
            u_i32_off = fx.Int64(
                iv_idx * fx.Int32(512) + t_row * fx.Int32(8) + (v_loc >> fx.Int32(1))
            )
            fx.ptr_store(_cvt_pk_bf16_i32(v0, v1).ir_value(), ws_u_i32 + u_i32_off)
            fx.ptr_store(
                _cvt_pk_bf16_i32(v2, v3).ir_value(), ws_u_i32 + u_i32_off + fx.Int64(1)
            )

        # 4b. W tiles: 2 tiles of 32x32 per wave -> [t_row_base:+32, half_w*64 +
        # sub*32:+32]
        def _load_kcol8(col_idx, ts_idx):
            t0 = fx.Int32(ts_idx * 16) + lg32 * fx.Int32(8)
            words = []
            for p_i in range_constexpr(4):
                e0 = _zext_i32(
                    fx.ptr_load(
                        p_K_u16
                        + fx.Int64(
                            (t0 + fx.Int32(p_i * 2)) * fx.Int32(STR_K) + col_idx
                        ),
                        result_type=T.i16,
                    )
                )
                e1 = _zext_i32(
                    fx.ptr_load(
                        p_K_u16
                        + fx.Int64(
                            (t0 + fx.Int32(p_i * 2 + 1)) * fx.Int32(STR_K) + col_idx
                        ),
                        result_type=T.i16,
                    )
                )
                words.append(e0 | (e1 << fx.Int32(16)))
            return _v4i32_to_v8bf16(_make_v4i32(words[0], words[1], words[2], words[3]))

        for sub in range_constexpr(2):
            w_col_base = half_w * fx.Int32(64) + fx.Int32(sub * 32)
            acc_w = fx.Vector.filled(16, 0.0, fx.Float32).ir_value()
            for ts in range_constexpr(4):
                kb_fr = _load_kcol8(w_col_base + ln32, ts)
                acc_w = _mfma_32x32x16_bf16(kb_fr, ai_fr[ts], acc_w)
            acc_wv = fx.Vector(acc_w)
            for g_i in range_constexpr(4):
                k_col = w_col_base + fx.Int32(g_i * 8) + lg32 * fx.Int32(4)
                w0 = m_tr.select(fx.Float32(acc_wv[g_i * 4 + 0]), fx.Float32(0.0))
                w1 = m_tr.select(fx.Float32(acc_wv[g_i * 4 + 1]), fx.Float32(0.0))
                w2 = m_tr.select(fx.Float32(acc_wv[g_i * 4 + 2]), fx.Float32(0.0))
                w3 = m_tr.select(fx.Float32(acc_wv[g_i * 4 + 3]), fx.Float32(0.0))
                w_i32_off = fx.Int64(t_row * fx.Int32(64) + (k_col >> fx.Int32(1)))
                fx.ptr_store(_cvt_pk_bf16_i32(w0, w1).ir_value(), ws_w_i32 + w_i32_off)
                fx.ptr_store(
                    _cvt_pk_bf16_i32(w2, w3).ir_value(),
                    ws_w_i32 + w_i32_off + fx.Int64(1),
                )

    @flyc.jit
    def launch_stage_a(
        x: fx.Tensor,
        w: fx.Tensor,
        cs: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        slots: fx.Tensor,
        has_init: fx.Tensor,
        cu_steps: fx.Tensor,
        chunk_idx: fx.Tensor,
        ws: fx.Tensor,
        s_xt: fx.Int32,
        s_idx: fx.Int32,
        s_wd: fx.Int32,
        s_ww: fx.Int32,
        s_cs_seq: fx.Int32,
        s_cs_dim: fx.Int32,
        s_cs_tok: fx.Int32,
        eps: fx.Float32,
        nt: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        stage_a_kernel(
            x,
            w,
            cs,
            g,
            beta,
            slots,
            has_init,
            cu_steps,
            chunk_idx,
            ws,
            s_xt,
            s_idx,
            s_wd,
            s_ww,
            s_cs_seq,
            s_cs_dim,
            s_cs_tok,
            eps,
        ).launch(grid=(nt, H, 1), block=(256, 1, 1), stream=stream)

    return launch_stage_a


# ---------------------------------------------------------------------------
# Kernel 2: Stage B — 6-Wave Pipelined Recurrent fwd_h + chunk_o + state updates
#           with double-buffered W / K^T register prefetch!
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def _build_stage_b(H: int):
    Q_DIM = H * _K
    K_DIM = H * _U * _K
    STR_H = 136
    STR_VT = 72

    @fx.struct
    class StageBSmem:
        # 17 rows/buf: row 16 is zero-padded so Waves 4-5 clamp ln32>=16 -> row 16 (zero
        # selects!)
        lds_H: fx.Array[fx.BFloat16, 2 * 17 * STR_H, 16]
        lds_Vnew: fx.Array[fx.BFloat16, 2 * 17 * STR_VT, 16]
        lds_Vdec: fx.Array[fx.BFloat16, 16 * STR_VT, 16]
        lds_g: fx.Array[fx.Float32, 2 * 64, 16]

    @flyc.kernel(
        name=f"gdp_scan_o_gfx950_h{H}",
        known_block_size=[384, 1, 1],
    )
    def stage_b_kernel(
        x_ptr: fx.Tensor,  # bf16 [T, conv_dim] (for conv_state epilogue)
        cs_ptr: fx.Tensor,  # bf16 [slots, conv_dim, >=3] (updated in-place!)
        ws_ptr: fx.Tensor,  # i32  [NT * H * _PACKET_I32]
        ssm_ptr: fx.Tensor,  # f32  [slots, H, 64, 128] (updated in-place!)
        out_ptr: fx.Tensor,  # bf16 [T, H, 64]
        slots_ptr: fx.Tensor,  # i64  [N] (stride s_idx)
        has_init_ptr: fx.Tensor,  # u8   [N]
        cu_steps_ptr: fx.Tensor,  # i32  [N + 1]
        chunk_off_ptr: fx.Tensor,  # i32  [N + 1]
        num_seq_heads: fx.Int32,  # N * H
        s_xt: fx.Int32,
        s_idx: fx.Int32,
        s_cs_seq: fx.Int32,
        s_cs_dim: fx.Int32,
        s_cs_tok: fx.Int32,
        s_ssm_slot: fx.Int32,
        scale: fx.Float32,
    ):
        bid = fx.Int32(fx.block_idx.x)
        xcd = bid & fx.Int32(7)
        q_blk = bid >> fx.Int32(3)
        i_v = q_blk & fx.Int32(3)  # 0..3
        i_nh = (q_blk >> fx.Int32(2)) * fx.Int32(8) + xcd
        if i_nh < num_seq_heads:
            i_n = i_nh // fx.Int32(H)
            i_h = i_nh - i_n * fx.Int32(H)

            tid = fx.Int32(fx.thread_idx.x)
            wid = tid >> fx.Int32(6)  # 0..5 (0..3: fwd_h, 4..5: ping-pong chunk_o)
            lane = tid & fx.Int32(63)  # 0..63
            ln16 = lane & fx.Int32(15)  # 0..15
            lg16 = lane >> fx.Int32(4)  # 0..3
            ln32 = lane & fx.Int32(31)  # 0..31
            lg32 = lane >> fx.Int32(5)  # 0..1

            lds = fx.SharedAllocator().allocate(StageBSmem).peek()
            p_H_bf16 = lds.lds_H.ptr
            p_H_i32 = fx.recast_iter(fx.Int32, p_H_bf16)
            p_Vn_bf16 = lds.lds_Vnew.ptr
            p_Vn_u16 = fx.recast_iter(fx.Uint16, p_Vn_bf16)
            p_Vd_bf16 = lds.lds_Vdec.ptr
            p_Vd_u16 = fx.recast_iter(fx.Uint16, p_Vd_bf16)
            p_g_f32 = lds.lds_g.ptr

            slots_i64 = _gptr(slots_ptr, fx.Int64)
            hi_u8 = _gptr(has_init_ptr, fx.Uint8)
            cu_i32 = _gptr(cu_steps_ptr, fx.Int32)
            co_i32 = _gptr(chunk_off_ptr, fx.Int32)
            ssm_f32 = _gptr(ssm_ptr, fx.Float32)
            out_i32 = fx.inttoptr(
                fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                _gptr_i64(out_ptr),
            )

            bos_s = fx.Int32(fx.ptr_load(cu_i32 + fx.Int64(i_n), result_type=T.i32))
            eos_s = fx.Int32(
                fx.ptr_load(cu_i32 + fx.Int64(i_n + fx.Int32(1)), result_type=T.i32)
            )
            T_steps = eos_s - bos_s
            if T_steps > fx.Int32(0):
                NT = (T_steps + fx.Int32(63)) >> fx.Int32(6)
                boh = fx.Int32(fx.ptr_load(co_i32 + fx.Int64(i_n), result_type=T.i32))
                bos_tok = bos_s // fx.Int32(3)
                seqlen_tok = T_steps // fx.Int32(3)

                slot_id = fx.Int64(
                    fx.ptr_load(
                        slots_i64 + fx.Int64(i_n) * fx.Int64(s_idx), result_type=T.i64
                    )
                )
                hi_val = _zext_i32(fx.ptr_load(hi_u8 + fx.Int64(i_n), result_type=T.i8))
                has_init = hi_val != fx.Int32(0)

                ssm_base = (
                    slot_id * fx.Int64(s_ssm_slot)
                    + fx.Int64(i_h) * fx.Int64(_V * _K)
                    + fx.Int64(i_v * fx.Int32(_BV)) * fx.Int64(_K)
                )
                ws_root_i64 = _gptr_i64(ws_ptr)
                ws_seq_base = ws_root_i64 + (
                    fx.Int64(boh) * fx.Int64(H) + fx.Int64(i_h)
                ) * fx.Int64(_PACKET_BYTES)
                ws_chunk_stride = fx.Int64(H * _PACKET_BYTES)

                # Persistent FP32 state S (8 VGPRs/lane in waves 0..3)
                h0_0 = fx.Float32(0.0)
                h0_1 = fx.Float32(0.0)
                h0_2 = fx.Float32(0.0)
                h0_3 = fx.Float32(0.0)
                h1_0 = fx.Float32(0.0)
                h1_1 = fx.Float32(0.0)
                h1_2 = fx.Float32(0.0)
                h1_3 = fx.Float32(0.0)

                # 2-chunk-ahead software-pipelined register buffers:
                #   Waves 0..3: 2 slots (even=0, odd=1) for W, U, KT, g -> 2.0 full
                # chunks ahead!
                #   Waves 4..5: Wave 4 owns even chunks, Wave 5 owns odd chunks -> Q 1.5
                # chunks ahead, AO 2.0 chunks ahead!
                z8_bf = fx.Vector.filled(8, fx.BFloat16(0.0), fx.BFloat16).ir_value()
                wf0_0, wf0_1, wf0_2, wf0_3 = z8_bf, z8_bf, z8_bf, z8_bf
                wf1_0, wf1_1, wf1_2, wf1_3 = z8_bf, z8_bf, z8_bf, z8_bf
                u0_01, u0_23 = fx.Int32(0), fx.Int32(0)
                u1_01, u1_23 = fx.Int32(0), fx.Int32(0)
                kt0_00, kt0_01, kt0_10, kt0_11 = z8_bf, z8_bf, z8_bf, z8_bf
                kt1_00, kt1_01, kt1_10, kt1_11 = z8_bf, z8_bf, z8_bf, z8_bf
                g_reg0 = fx.Float32(0.0)
                g_reg1 = fx.Float32(0.0)

                qf0, qf1, qf2, qf3 = z8_bf, z8_bf, z8_bf, z8_bf
                qf4, qf5, qf6, qf7 = z8_bf, z8_bf, z8_bf, z8_bf
                aof0, aof1, aof2, aof3 = z8_bf, z8_bf, z8_bf, z8_bf
                q_r_safe = (ln32 < fx.Int32(_Q_ROWS - 1)).select(
                    ln32, fx.Int32(_Q_ROWS - 1)
                )
                last_c = NT - fx.Int32(1)
                c1_idx = (NT > fx.Int32(1)).select(fx.Int32(1), fx.Int32(0))  # noqa: SIM300
                c1_byte = ws_seq_base + fx.Int64(c1_idx) * ws_chunk_stride

                def _load_w_u(base_byte):
                    w_p = fx.inttoptr(
                        fx.PointerType.get(T.bf16, fx.AddressSpace.Global, 16),
                        base_byte + fx.Int64(_OFF_W),
                    )
                    u_p = fx.inttoptr(
                        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16),
                        base_byte + fx.Int64(_OFF_U),
                    )
                    tr = wid * fx.Int32(16) + ln16
                    w0 = fx.as_ir_value(
                        fx.ptr_load(
                            w_p
                            + fx.Int64(
                                tr * fx.Int32(128) + fx.Int32(0) + lg16 * fx.Int32(8)
                            ),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    w1 = fx.as_ir_value(
                        fx.ptr_load(
                            w_p
                            + fx.Int64(
                                tr * fx.Int32(128) + fx.Int32(32) + lg16 * fx.Int32(8)
                            ),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    w2 = fx.as_ir_value(
                        fx.ptr_load(
                            w_p
                            + fx.Int64(
                                tr * fx.Int32(128) + fx.Int32(64) + lg16 * fx.Int32(8)
                            ),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    w3 = fx.as_ir_value(
                        fx.ptr_load(
                            w_p
                            + fx.Int64(
                                tr * fx.Int32(128) + fx.Int32(96) + lg16 * fx.Int32(8)
                            ),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    uo = fx.Int64(
                        i_v * fx.Int32(512) + tr * fx.Int32(8) + lg16 * fx.Int32(2)
                    )
                    u01 = fx.Int32(fx.ptr_load(u_p + uo, result_type=T.i32))
                    u23 = fx.Int32(
                        fx.ptr_load(u_p + uo + fx.Int64(1), result_type=T.i32)
                    )
                    return w0, w1, w2, w3, u01, u23

                def _load_kt(base_byte):
                    kt_p = fx.inttoptr(
                        fx.PointerType.get(T.bf16, fx.AddressSpace.Global, 16),
                        base_byte + fx.Int64(_OFF_KT),
                    )
                    kr0 = wid * fx.Int32(32) + ln16
                    kr1 = kr0 + fx.Int32(16)
                    k00 = fx.as_ir_value(
                        fx.ptr_load(
                            kt_p + fx.Int64(kr0 * fx.Int32(64) + lg16 * fx.Int32(8)),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    k01 = fx.as_ir_value(
                        fx.ptr_load(
                            kt_p
                            + fx.Int64(
                                kr0 * fx.Int32(64) + fx.Int32(32) + lg16 * fx.Int32(8)
                            ),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    k10 = fx.as_ir_value(
                        fx.ptr_load(
                            kt_p + fx.Int64(kr1 * fx.Int32(64) + lg16 * fx.Int32(8)),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    k11 = fx.as_ir_value(
                        fx.ptr_load(
                            kt_p
                            + fx.Int64(
                                kr1 * fx.Int32(64) + fx.Int32(32) + lg16 * fx.Int32(8)
                            ),
                            result_type=T.vec(8, T.bf16),
                        )
                    )
                    return k00, k01, k10, k11

                def _load_q8(base_byte):
                    qp = fx.inttoptr(
                        fx.PointerType.get(T.bf16, fx.AddressSpace.Global, 16),
                        base_byte + fx.Int64(_OFF_Q),
                    )
                    qo = q_r_safe * fx.Int32(128) + lg32 * fx.Int32(8)
                    return (
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(0)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(16)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(32)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(48)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(64)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(80)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(96)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                qp + fx.Int64(qo + fx.Int32(112)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                    )

                def _load_ao4(base_byte):
                    ap = fx.inttoptr(
                        fx.PointerType.get(T.bf16, fx.AddressSpace.Global, 16),
                        base_byte + fx.Int64(_OFF_AO),
                    )
                    ao = q_r_safe * fx.Int32(64) + lg32 * fx.Int32(8)
                    return (
                        fx.as_ir_value(
                            fx.ptr_load(
                                ap + fx.Int64(ao + fx.Int32(0)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                ap + fx.Int64(ao + fx.Int32(16)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                ap + fx.Int64(ao + fx.Int32(32)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                        fx.as_ir_value(
                            fx.ptr_load(
                                ap + fx.Int64(ao + fx.Int32(48)),
                                result_type=T.vec(8, T.bf16),
                            )
                        ),
                    )

                def _load_g1(base_byte):
                    gp = fx.inttoptr(
                        fx.PointerType.get(T.f32, fx.AddressSpace.Global, 16),
                        base_byte + fx.Int64(_OFF_G),
                    )
                    return fx.Float32(
                        fx.ptr_load(gp + fx.Int64(lane), result_type=T.f32)
                    )

                bo_acc = fx.Vector.filled(16, 0.0, fx.Float32).ir_value()
                v_safe_z = (ln32 < fx.Int32(16)).select(ln32, fx.Int32(16))

                def _finish_chunk_o(
                    c_idx, bo_scaled_vec, vnew_buf_const: int, ao0, ao1, ao2, ao3
                ):
                    vn_base = fx.Int32(vnew_buf_const * 17 * STR_VT)
                    acc_av = fx.Vector.filled(16, 0.0, fx.Float32).ir_value()
                    for ts, ao_fr in ((0, ao0), (1, ao1), (2, ao2), (3, ao3)):
                        t_off = fx.Int32(ts * 16) + lg32 * fx.Int32(8)
                        vn_fr = _load_lds_v8bf16(
                            p_Vn_bf16, vn_base + v_safe_z * fx.Int32(STR_VT) + t_off
                        )
                        acc_av = _mfma_32x32x16_bf16(vn_fr, ao_fr, acc_av)
                    av_vec = fx.Vector(acc_av)
                    c0_o = c_idx * fx.Int32(64)
                    c0_m3 = c0_o - (c0_o // fx.Int32(3)) * fx.Int32(3)
                    p0_o = fx.Int32(2) - c0_m3
                    p_q = p0_o + ln32 * fx.Int32(3)
                    s_q = c0_o + p_q
                    if (ln32 < fx.Int32(22)) & (p_q < fx.Int32(64)) & (s_q < T_steps):
                        g_tok = bos_tok + (s_q // fx.Int32(3))
                        out_row_i32 = (
                            fx.Int64(g_tok) * fx.Int64(H) + fx.Int64(i_h)
                        ) * fx.Int64(32)
                        v_base_i32 = fx.Int64(
                            (i_v * fx.Int32(16) + lg32 * fx.Int32(4)) >> fx.Int32(1)
                        )
                        o0 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[0]),
                            fx.Float32(av_vec[0]) * scale,
                        )
                        o1 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[1]),
                            fx.Float32(av_vec[1]) * scale,
                        )
                        o2 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[2]),
                            fx.Float32(av_vec[2]) * scale,
                        )
                        o3 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[3]),
                            fx.Float32(av_vec[3]) * scale,
                        )
                        o4 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[4]),
                            fx.Float32(av_vec[4]) * scale,
                        )
                        o5 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[5]),
                            fx.Float32(av_vec[5]) * scale,
                        )
                        o6 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[6]),
                            fx.Float32(av_vec[6]) * scale,
                        )
                        o7 = _fma(
                            scale,
                            fx.Float32(bo_scaled_vec[7]),
                            fx.Float32(av_vec[7]) * scale,
                        )
                        v01 = fx.Vector.from_elements(
                            [_cvt_pk_bf16_i32(o0, o1), _cvt_pk_bf16_i32(o2, o3)],
                            fx.Int32,
                        ).ir_value()
                        v23 = fx.Vector.from_elements(
                            [_cvt_pk_bf16_i32(o4, o5), _cvt_pk_bf16_i32(o6, o7)],
                            fx.Int32,
                        ).ir_value()
                        fx.ptr_store(
                            v01, out_i32 + out_row_i32 + v_base_i32 + fx.Int64(0)
                        )
                        fx.ptr_store(
                            v23, out_i32 + out_row_i32 + v_base_i32 + fx.Int64(4)
                        )

                def _step_waves03_hs1(
                    cur_const: int, rem_clamped, last_p, w0, w1, w2, w3, u01, u23
                ):
                    t_row = wid * fx.Int32(16) + ln16
                    h_buf_base = fx.Int32(cur_const * 17 * STR_H)
                    h_fr0 = _load_lds_v8bf16(
                        p_H_bf16,
                        h_buf_base
                        + ln16 * fx.Int32(STR_H)
                        + fx.Int32(0)
                        + lg16 * fx.Int32(8),
                    )
                    h_fr1 = _load_lds_v8bf16(
                        p_H_bf16,
                        h_buf_base
                        + ln16 * fx.Int32(STR_H)
                        + fx.Int32(32)
                        + lg16 * fx.Int32(8),
                    )
                    h_fr2 = _load_lds_v8bf16(
                        p_H_bf16,
                        h_buf_base
                        + ln16 * fx.Int32(STR_H)
                        + fx.Int32(64)
                        + lg16 * fx.Int32(8),
                    )
                    h_fr3 = _load_lds_v8bf16(
                        p_H_bf16,
                        h_buf_base
                        + ln16 * fx.Int32(STR_H)
                        + fx.Int32(96)
                        + lg16 * fx.Int32(8),
                    )
                    acc_v = _mfma_16x16x32_bf16(
                        h_fr0, w0, fx.Vector.filled(4, 0.0, fx.Float32).ir_value()
                    )
                    acc_v = _mfma_16x16x32_bf16(h_fr1, w1, acc_v)
                    acc_v = _mfma_16x16x32_bf16(h_fr2, w2, acc_v)
                    acc_v = _mfma_16x16x32_bf16(h_fr3, w3, acc_v)
                    av = fx.Vector(acc_v)

                    bv0 = _bf16_lo_f32(u01) - fx.Float32(av[0])
                    bv1 = _bf16_hi_f32(u01) - fx.Float32(av[1])
                    bv2 = _bf16_lo_f32(u23) - fx.Float32(av[2])
                    bv3 = _bf16_hi_f32(u23) - fx.Float32(av[3])

                    m_t = t_row < rem_clamped
                    vn_buf_base = fx.Int32(cur_const * 17 * STR_VT)
                    pk_n01 = _cvt_pk_bf16_i32(bv0, bv1)
                    pk_n23 = _cvt_pk_bf16_i32(bv2, bv3)
                    v0_idx = lg16 * fx.Int32(4)
                    _store_lds_u16(
                        p_Vn_u16,
                        vn_buf_base + (v0_idx + fx.Int32(0)) * fx.Int32(STR_VT) + t_row,
                        m_t.select(pk_n01 & fx.Int32(0xFFFF), fx.Int32(0)),
                    )
                    _store_lds_u16(
                        p_Vn_u16,
                        vn_buf_base + (v0_idx + fx.Int32(1)) * fx.Int32(STR_VT) + t_row,
                        m_t.select(
                            (pk_n01 >> fx.Int32(16)) & fx.Int32(0xFFFF), fx.Int32(0)
                        ),
                    )
                    _store_lds_u16(
                        p_Vn_u16,
                        vn_buf_base + (v0_idx + fx.Int32(2)) * fx.Int32(STR_VT) + t_row,
                        m_t.select(pk_n23 & fx.Int32(0xFFFF), fx.Int32(0)),
                    )
                    _store_lds_u16(
                        p_Vn_u16,
                        vn_buf_base + (v0_idx + fx.Int32(3)) * fx.Int32(STR_VT) + t_row,
                        m_t.select(
                            (pk_n23 >> fx.Int32(16)) & fx.Int32(0xFFFF), fx.Int32(0)
                        ),
                    )

                    g_buf_base = fx.Int32(cur_const * 64)
                    g_last = _load_lds_f32(p_g_f32, g_buf_base + last_p)
                    g_t = _load_lds_f32(p_g_f32, g_buf_base + t_row)
                    dec = m_t.select(
                        _exp2_mul_triton_fma(g_last - g_t, _LOG2E), fx.Float32(0.0)
                    )
                    pk_d01 = _cvt_pk_bf16_i32(bv0 * dec, bv1 * dec)
                    pk_d23 = _cvt_pk_bf16_i32(bv2 * dec, bv3 * dec)
                    _store_lds_u16(
                        p_Vd_u16,
                        (v0_idx + fx.Int32(0)) * fx.Int32(STR_VT) + t_row,
                        pk_d01 & fx.Int32(0xFFFF),
                    )
                    _store_lds_u16(
                        p_Vd_u16,
                        (v0_idx + fx.Int32(1)) * fx.Int32(STR_VT) + t_row,
                        (pk_d01 >> fx.Int32(16)) & fx.Int32(0xFFFF),
                    )
                    _store_lds_u16(
                        p_Vd_u16,
                        (v0_idx + fx.Int32(2)) * fx.Int32(STR_VT) + t_row,
                        pk_d23 & fx.Int32(0xFFFF),
                    )
                    _store_lds_u16(
                        p_Vd_u16,
                        (v0_idx + fx.Int32(3)) * fx.Int32(STR_VT) + t_row,
                        (pk_d23 >> fx.Int32(16)) & fx.Int32(0xFFFF),
                    )

                def _step_waves03_hs2(
                    cur_const: int,
                    nxt_const: int,
                    last_p,
                    k00,
                    k01,
                    k10,
                    k11,
                    h00,
                    h01,
                    h02,
                    h03,
                    h10,
                    h11,
                    h12,
                    h13,
                    store_h: bool,
                ):
                    g_last = _load_lds_f32(p_g_f32, fx.Int32(cur_const * 64) + last_p)
                    g_decay = _exp2_mul_triton_fma(g_last, _LOG2E)
                    vd_0 = _load_lds_v8bf16(
                        p_Vd_bf16, ln16 * fx.Int32(STR_VT) + lg16 * fx.Int32(8)
                    )
                    vd_1 = _load_lds_v8bf16(
                        p_Vd_bf16,
                        ln16 * fx.Int32(STR_VT) + fx.Int32(32) + lg16 * fx.Int32(8),
                    )

                    d0 = _mfma_16x16x32_bf16(
                        k00, vd_0, fx.Vector.filled(4, 0.0, fx.Float32).ir_value()
                    )
                    d0 = _mfma_16x16x32_bf16(k01, vd_1, d0)
                    d0v = fx.Vector(d0)
                    h00 = _fma(h00, g_decay, d0v[0])
                    h01 = _fma(h01, g_decay, d0v[1])
                    h02 = _fma(h02, g_decay, d0v[2])
                    h03 = _fma(h03, g_decay, d0v[3])

                    d1 = _mfma_16x16x32_bf16(
                        k10, vd_0, fx.Vector.filled(4, 0.0, fx.Float32).ir_value()
                    )
                    d1 = _mfma_16x16x32_bf16(k11, vd_1, d1)
                    d1v = fx.Vector(d1)
                    h10 = _fma(h10, g_decay, d1v[0])
                    h11 = _fma(h11, g_decay, d1v[1])
                    h12 = _fma(h12, g_decay, d1v[2])
                    h13 = _fma(h13, g_decay, d1v[3])

                    if const_expr(store_h):
                        k0_off = wid * fx.Int32(32) + lg16 * fx.Int32(4)
                        h_nxt_i32 = (
                            fx.Int32(nxt_const * 17 * STR_H)
                            + ln16 * fx.Int32(STR_H)
                            + k0_off
                        ) >> fx.Int32(1)
                        _store_lds_i32(
                            p_H_i32, h_nxt_i32 + fx.Int32(0), _cvt_pk_bf16_i32(h00, h01)
                        )
                        _store_lds_i32(
                            p_H_i32, h_nxt_i32 + fx.Int32(1), _cvt_pk_bf16_i32(h02, h03)
                        )
                        _store_lds_i32(
                            p_H_i32, h_nxt_i32 + fx.Int32(8), _cvt_pk_bf16_i32(h10, h11)
                        )
                        _store_lds_i32(
                            p_H_i32, h_nxt_i32 + fx.Int32(9), _cvt_pk_bf16_i32(h12, h13)
                        )
                    return h00, h01, h02, h03, h10, h11, h12, h13

                def _step_q_hs1(cur_const: int, q0, q1, q2, q3):
                    h_buf_base = fx.Int32(cur_const * 17 * STR_H)
                    acc_q = fx.Vector.filled(16, 0.0, fx.Float32).ir_value()
                    for ks, q_fr in ((0, q0), (1, q1), (2, q2), (3, q3)):
                        k_off = fx.Int32(ks * 16) + lg32 * fx.Int32(8)
                        h_fr = _load_lds_v8bf16(
                            p_H_bf16, h_buf_base + v_safe_z * fx.Int32(STR_H) + k_off
                        )
                        acc_q = _mfma_32x32x16_bf16(h_fr, q_fr, acc_q)
                    return acc_q

                def _step_q_hs2(
                    cur_const: int, c0, rem_clamped, acc_q_in, q4, q5, q6, q7
                ):
                    h_buf_base = fx.Int32(cur_const * 17 * STR_H)
                    acc_q = acc_q_in
                    for ks, q_fr in ((4, q4), (5, q5), (6, q6), (7, q7)):
                        k_off = fx.Int32(ks * 16) + lg32 * fx.Int32(8)
                        h_fr = _load_lds_v8bf16(
                            p_H_bf16, h_buf_base + v_safe_z * fx.Int32(STR_H) + k_off
                        )
                        acc_q = _mfma_32x32x16_bf16(h_fr, q_fr, acc_q)
                    c0_m3 = c0 - (c0 // fx.Int32(3)) * fx.Int32(3)
                    p0_o = fx.Int32(2) - c0_m3
                    p_q = p0_o + ln32 * fx.Int32(3)
                    m_q = (
                        (ln32 < fx.Int32(22))
                        & (p_q < fx.Int32(64))
                        & (p_q < rem_clamped)
                    )
                    gq = _load_lds_f32(
                        p_g_f32, fx.Int32(cur_const * 64) + m_q.select(p_q, fx.Int32(0))
                    )
                    egq = _exp2_mul_triton_add(gq, _LOG2E)
                    qv = fx.Vector(acc_q)
                    return fx.Vector.from_elements(
                        [fx.Float32(qv[i]) * egq for i in range_constexpr(16)],
                        fx.Float32,
                    ).ir_value()

                # -------------------------------------------------------------------
                # Warp-Specialized Unrolled-by-2 Loops (ZERO CFG merges across roles!)
                #   Hoisting `if wid < 4` / `elif wid == 4` / `else` OUTSIDE the loop
                #   eliminates all 9 LLVM `s_waitcnt vmcnt(0)` barrier drains and keeps
                #   W, U, KT, g, Q, and AO 2.0 full chunks ahead with ~128 VGPRs!
                #   All 3 branches execute the exact same barrier count:
                #     4 barriers per `i_pair` + 2 barriers if `NT` is odd.
                # -------------------------------------------------------------------
                nt_pairs = NT >> fx.Int32(1)
                nt_odd = (NT & fx.Int32(1)) != fx.Int32(0)

                if wid < fx.Int32(4):
                    # Zero row 16 of lds_H[0,1] and lds_Vnew[0,1] once in prologue (for
                    # Wave 4/5 zero-select reads!)
                    if wid == fx.Int32(0):
                        _store_lds_i32(
                            p_H_i32, fx.Int32((16 * STR_H) >> 1) + lane, fx.Int32(0)
                        )
                        _store_lds_i32(
                            p_H_i32,
                            fx.Int32(((17 + 16) * STR_H) >> 1) + lane,
                            fx.Int32(0),
                        )
                    elif wid == fx.Int32(1):
                        p_Vn_i32 = fx.recast_iter(fx.Int32, p_Vn_bf16)
                        if lane < fx.Int32(32):
                            _store_lds_i32(
                                p_Vn_i32,
                                fx.Int32((16 * STR_VT) >> 1) + lane,
                                fx.Int32(0),
                            )
                            _store_lds_i32(
                                p_Vn_i32,
                                fx.Int32(((17 + 16) * STR_VT) >> 1) + lane,
                                fx.Int32(0),
                            )
                    # Prologue (Waves 0..3): load init H -> lds_H[0], prefetch slots 0 &
                    # 1
                    k0_off = wid * fx.Int32(32) + lg16 * fx.Int32(4)
                    s_off0 = ssm_base + fx.Int64(ln16 * fx.Int32(_K) + k0_off)
                    s_off1 = s_off0 + fx.Int64(16)
                    if has_init:
                        v0 = fx.Vector(
                            fx.ptr_load(ssm_f32 + s_off0, result_type=T.f32x4)
                        )
                        v1 = fx.Vector(
                            fx.ptr_load(ssm_f32 + s_off1, result_type=T.f32x4)
                        )
                        h0_0, h0_1, h0_2, h0_3 = (
                            fx.Float32(v0[0]),
                            fx.Float32(v0[1]),
                            fx.Float32(v0[2]),
                            fx.Float32(v0[3]),
                        )
                        h1_0, h1_1, h1_2, h1_3 = (
                            fx.Float32(v1[0]),
                            fx.Float32(v1[1]),
                            fx.Float32(v1[2]),
                            fx.Float32(v1[3]),
                        )
                    h_row_i32 = (ln16 * fx.Int32(STR_H) + k0_off) >> fx.Int32(1)
                    _store_lds_i32(
                        p_H_i32, h_row_i32 + fx.Int32(0), _cvt_pk_bf16_i32(h0_0, h0_1)
                    )
                    _store_lds_i32(
                        p_H_i32, h_row_i32 + fx.Int32(1), _cvt_pk_bf16_i32(h0_2, h0_3)
                    )
                    _store_lds_i32(
                        p_H_i32, h_row_i32 + fx.Int32(8), _cvt_pk_bf16_i32(h1_0, h1_1)
                    )
                    _store_lds_i32(
                        p_H_i32, h_row_i32 + fx.Int32(9), _cvt_pk_bf16_i32(h1_2, h1_3)
                    )

                    wf0_0, wf0_1, wf0_2, wf0_3, u0_01, u0_23 = _load_w_u(ws_seq_base)
                    kt0_00, kt0_01, kt0_10, kt0_11 = _load_kt(ws_seq_base)
                    wf1_0, wf1_1, wf1_2, wf1_3, u1_01, u1_23 = _load_w_u(c1_byte)
                    kt1_00, kt1_01, kt1_10, kt1_11 = _load_kt(c1_byte)
                    g_init0 = _load_g1(ws_seq_base)
                    g_reg1 = _load_g1(c1_byte)
                    if wid == fx.Int32(0):
                        _store_lds_f32(p_g_f32, lane, g_init0)

                    for i_pair in range(nt_pairs):
                        # --- Even chunk i_e (buf 0) ---
                        i_e = i_pair << fx.Int32(1)
                        c0_e = i_e * fx.Int32(64)
                        rem_e = T_steps - c0_e
                        rem_ec = (rem_e > fx.Int32(64)).select(fx.Int32(64), rem_e)
                        lp_e = rem_ec - fx.Int32(1)
                        ie_p2 = i_e + fx.Int32(2)
                        ie_p2_c = (ie_p2 < NT).select(ie_p2, last_c)
                        ce_p2_byte = ws_seq_base + fx.Int64(ie_p2_c) * ws_chunk_stride

                        gpu.barrier()  # B1 (even)
                        _step_waves03_hs1(
                            0, rem_ec, lp_e, wf0_0, wf0_1, wf0_2, wf0_3, u0_01, u0_23
                        )
                        wf0_0, wf0_1, wf0_2, wf0_3, u0_01, u0_23 = _load_w_u(ce_p2_byte)

                        gpu.barrier()  # B2 (even)
                        h0_0, h0_1, h0_2, h0_3, h1_0, h1_1, h1_2, h1_3 = (
                            _step_waves03_hs2(
                                0,
                                1,
                                lp_e,
                                kt0_00,
                                kt0_01,
                                kt0_10,
                                kt0_11,
                                h0_0,
                                h0_1,
                                h0_2,
                                h0_3,
                                h1_0,
                                h1_1,
                                h1_2,
                                h1_3,
                                True,
                            )
                        )
                        kt0_00, kt0_01, kt0_10, kt0_11 = _load_kt(ce_p2_byte)
                        # All 4 waves load g_reg0 branchlessly (broadcast L1 hit, zero
                        # CFG merge!)
                        if wid == fx.Int32(0):
                            _store_lds_f32(p_g_f32, fx.Int32(64) + lane, g_reg1)
                        g_reg0 = _load_g1(ce_p2_byte)

                        # --- Odd chunk i_o (buf 1) ---
                        i_o = i_e + fx.Int32(1)
                        c0_o = i_o * fx.Int32(64)
                        rem_o = T_steps - c0_o
                        rem_oc = (rem_o > fx.Int32(64)).select(fx.Int32(64), rem_o)
                        lp_o = rem_oc - fx.Int32(1)
                        io_p2 = i_o + fx.Int32(2)
                        io_p2_c = (io_p2 < NT).select(io_p2, last_c)
                        co_p2_byte = ws_seq_base + fx.Int64(io_p2_c) * ws_chunk_stride

                        gpu.barrier()  # B1 (odd)
                        _step_waves03_hs1(
                            1, rem_oc, lp_o, wf1_0, wf1_1, wf1_2, wf1_3, u1_01, u1_23
                        )
                        wf1_0, wf1_1, wf1_2, wf1_3, u1_01, u1_23 = _load_w_u(co_p2_byte)

                        gpu.barrier()  # B2 (odd)
                        h0_0, h0_1, h0_2, h0_3, h1_0, h1_1, h1_2, h1_3 = (
                            _step_waves03_hs2(
                                1,
                                0,
                                lp_o,
                                kt1_00,
                                kt1_01,
                                kt1_10,
                                kt1_11,
                                h0_0,
                                h0_1,
                                h0_2,
                                h0_3,
                                h1_0,
                                h1_1,
                                h1_2,
                                h1_3,
                                True,
                            )
                        )
                        kt1_00, kt1_01, kt1_10, kt1_11 = _load_kt(co_p2_byte)
                        if wid == fx.Int32(0):
                            _store_lds_f32(p_g_f32, lane, g_reg0)
                        g_reg1 = _load_g1(co_p2_byte)

                    if nt_odd:
                        c0_e = last_c * fx.Int32(64)
                        rem_e = T_steps - c0_e
                        rem_ec = (rem_e > fx.Int32(64)).select(fx.Int32(64), rem_e)
                        lp_e = rem_ec - fx.Int32(1)
                        gpu.barrier()
                        _step_waves03_hs1(
                            0, rem_ec, lp_e, wf0_0, wf0_1, wf0_2, wf0_3, u0_01, u0_23
                        )
                        gpu.barrier()
                        h0_0, h0_1, h0_2, h0_3, h1_0, h1_1, h1_2, h1_3 = (
                            _step_waves03_hs2(
                                0,
                                1,
                                lp_e,
                                kt0_00,
                                kt0_01,
                                kt0_10,
                                kt0_11,
                                h0_0,
                                h0_1,
                                h0_2,
                                h0_3,
                                h1_0,
                                h1_1,
                                h1_2,
                                h1_3,
                                False,
                            )
                        )

                    # Epilogue (Waves 0..3): write final ssm_state + conv_state
                    v0_out = fx.Vector.from_elements(
                        [h0_0, h0_1, h0_2, h0_3], fx.Float32
                    ).ir_value()
                    v1_out = fx.Vector.from_elements(
                        [h1_0, h1_1, h1_2, h1_3], fx.Float32
                    ).ir_value()
                    fx.ptr_store(v0_out, ssm_f32 + s_off0)
                    fx.ptr_store(v1_out, ssm_f32 + s_off1)

                    if i_v == fx.Int32(0):
                        x_u16 = _gptr(x_ptr, fx.Uint16)
                        cs_u16 = _gptr(cs_ptr, fx.Uint16)
                        s_xt_i64 = fx.Int64(s_xt)
                        s_cs_seq_i64 = fx.Int64(s_cs_seq)
                        s_cs_dim_i64 = fx.Int64(s_cs_dim)
                        s_cs_tok_i64 = fx.Int64(s_cs_tok)
                        cs_slot_base = slot_id * s_cs_seq_i64

                        for ci in range_constexpr(3):
                            local_c = tid + fx.Int32(ci * 256)
                            if local_c < fx.Int32(704):
                                is_q = local_c < fx.Int32(128)
                                is_k = local_c < fx.Int32(512)
                                ch_q = i_h * fx.Int32(128) + local_c
                                ch_k = (
                                    fx.Int32(Q_DIM)
                                    + i_h * fx.Int32(384)
                                    + (local_c - fx.Int32(128))
                                )
                                ch_v = (
                                    fx.Int32(Q_DIM + K_DIM)
                                    + i_h * fx.Int32(192)
                                    + (local_c - fx.Int32(512))
                                )
                                ch = is_q.select(ch_q, is_k.select(ch_k, ch_v))
                                ch_cs_base = cs_slot_base + fx.Int64(ch) * s_cs_dim_i64
                                v_t0 = fx.Int32(0)
                                v_t1 = fx.Int32(0)
                                v_t2 = fx.Int32(0)
                                if seqlen_tok >= fx.Int32(3):
                                    t_base = bos_tok + seqlen_tok - fx.Int32(3)
                                    v_t0 = _load_global_bf16_u16(
                                        x_u16,
                                        fx.Int64(t_base + fx.Int32(0)) * s_xt_i64
                                        + fx.Int64(ch),
                                        fx.Int32(1) == fx.Int32(1),
                                    )
                                    v_t1 = _load_global_bf16_u16(
                                        x_u16,
                                        fx.Int64(t_base + fx.Int32(1)) * s_xt_i64
                                        + fx.Int64(ch),
                                        fx.Int32(1) == fx.Int32(1),
                                    )
                                    v_t2 = _load_global_bf16_u16(
                                        x_u16,
                                        fx.Int64(t_base + fx.Int32(2)) * s_xt_i64
                                        + fx.Int64(ch),
                                        fx.Int32(1) == fx.Int32(1),
                                    )
                                else:
                                    val_shift = fx.Int32(3) - seqlen_tok
                                    taps = []
                                    for ti in range_constexpr(3):
                                        src_x = fx.Int32(ti) - val_shift
                                        from_x = (src_x >= fx.Int32(0)) & (
                                            src_x < seqlen_tok
                                        )
                                        lx = _load_global_bf16_u16(
                                            x_u16,
                                            fx.Int64(bos_tok + src_x) * s_xt_i64
                                            + fx.Int64(ch),
                                            from_x,
                                        )
                                        src_s = fx.Int32(ti) + seqlen_tok
                                        from_s = has_init & (src_s < fx.Int32(3))
                                        ls = _load_global_bf16_u16(
                                            cs_u16,
                                            ch_cs_base + fx.Int64(src_s) * s_cs_tok_i64,
                                            from_s,
                                        )
                                        taps.append(from_s.select(ls, lx))
                                    v_t0, v_t1, v_t2 = taps[0], taps[1], taps[2]
                                _store_global_u16(
                                    cs_u16,
                                    ch_cs_base + fx.Int64(0) * s_cs_tok_i64,
                                    v_t0,
                                )
                                _store_global_u16(
                                    cs_u16,
                                    ch_cs_base + fx.Int64(1) * s_cs_tok_i64,
                                    v_t1,
                                )
                                _store_global_u16(
                                    cs_u16,
                                    ch_cs_base + fx.Int64(2) * s_cs_tok_i64,
                                    v_t2,
                                )
                elif wid == fx.Int32(4):
                    # Wave 4: owns ALL EVEN chunks (0, 2, 4, ...) — ZERO CFG merges!
                    qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7 = _load_q8(ws_seq_base)
                    aof0, aof1, aof2, aof3 = _load_ao4(ws_seq_base)
                    for i_pair in range(nt_pairs):
                        i_e = i_pair << fx.Int32(1)
                        c0_e = i_e * fx.Int32(64)
                        rem_e = T_steps - c0_e
                        rem_ec = (rem_e > fx.Int32(64)).select(fx.Int32(64), rem_e)
                        ie_p2 = i_e + fx.Int32(2)
                        ie_p2_c = (ie_p2 < NT).select(ie_p2, last_c)
                        ce_p2_byte = ws_seq_base + fx.Int64(ie_p2_c) * ws_chunk_stride

                        gpu.barrier()  # B1 (even)
                        bo_acc = _step_q_hs1(0, qf0, qf1, qf2, qf3)
                        gpu.barrier()  # B2 (even)
                        bo_acc = _step_q_hs2(
                            0, c0_e, rem_ec, bo_acc, qf4, qf5, qf6, qf7
                        )
                        qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7 = _load_q8(ce_p2_byte)
                        gpu.barrier()  # B1 (odd)
                        _finish_chunk_o(
                            i_e, fx.Vector(bo_acc), 0, aof0, aof1, aof2, aof3
                        )
                        gpu.barrier()  # B2 (odd)
                        # Place AO[i_e+2] prefetch AFTER B2(odd) so no two barriers are
                        # adjacent!
                        aof0, aof1, aof2, aof3 = _load_ao4(ce_p2_byte)
                    if nt_odd:
                        c0_e = last_c * fx.Int32(64)
                        rem_e = T_steps - c0_e
                        rem_ec = (rem_e > fx.Int32(64)).select(fx.Int32(64), rem_e)
                        gpu.barrier()
                        bo_acc = _step_q_hs1(0, qf0, qf1, qf2, qf3)
                        gpu.barrier()
                        bo_acc = _step_q_hs2(
                            0, c0_e, rem_ec, bo_acc, qf4, qf5, qf6, qf7
                        )
                        _finish_chunk_o(
                            last_c, fx.Vector(bo_acc), 0, aof0, aof1, aof2, aof3
                        )
                else:
                    # Wave 5: owns ALL ODD chunks (1, 3, 5, ...) — non-empty work
                    # between all 4 barriers!
                    qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7 = _load_q8(c1_byte)
                    aof0, aof1, aof2, aof3 = _load_ao4(c1_byte)
                    for i_pair in range(nt_pairs):
                        i_e = i_pair << fx.Int32(1)
                        i_o = i_e + fx.Int32(1)
                        c0_o = i_o * fx.Int32(64)
                        rem_o = T_steps - c0_o
                        rem_oc = (rem_o > fx.Int32(64)).select(fx.Int32(64), rem_o)
                        io_p2 = i_o + fx.Int32(2)
                        io_p2_c = (io_p2 < NT).select(io_p2, last_c)
                        co_p2_byte = ws_seq_base + fx.Int64(io_p2_c) * ws_chunk_stride

                        gpu.barrier()  # B1 (even)
                        if i_e > fx.Int32(0):
                            _finish_chunk_o(
                                i_e - fx.Int32(1),
                                fx.Vector(bo_acc),
                                1,
                                aof0,
                                aof1,
                                aof2,
                                aof3,
                            )
                        gpu.barrier()  # B2 (even)
                        # Place AO[i_o] prefetch BETWEEN B2(even) and B1(odd) so
                        # barriers never merge!
                        ie_p1_c = (i_o < NT).select(i_o, last_c)
                        aof0, aof1, aof2, aof3 = _load_ao4(
                            ws_seq_base + fx.Int64(ie_p1_c) * ws_chunk_stride
                        )
                        gpu.barrier()  # B1 (odd)
                        bo_acc = _step_q_hs1(1, qf0, qf1, qf2, qf3)
                        gpu.barrier()  # B2 (odd)
                        bo_acc = _step_q_hs2(
                            1, c0_o, rem_oc, bo_acc, qf4, qf5, qf6, qf7
                        )
                        qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7 = _load_q8(co_p2_byte)
                    if nt_odd:
                        gpu.barrier()
                        if last_c > fx.Int32(0):
                            _finish_chunk_o(
                                last_c - fx.Int32(1),
                                fx.Vector(bo_acc),
                                1,
                                aof0,
                                aof1,
                                aof2,
                                aof3,
                            )
                        gpu.barrier()
                    else:
                        if NT > fx.Int32(0):  # noqa: SIM300
                            _finish_chunk_o(
                                last_c, fx.Vector(bo_acc), 1, aof0, aof1, aof2, aof3
                            )

    @flyc.jit
    def launch_stage_b(
        x: fx.Tensor,
        cs: fx.Tensor,
        ws: fx.Tensor,
        ssm: fx.Tensor,
        out: fx.Tensor,
        slots: fx.Tensor,
        has_init: fx.Tensor,
        cu_steps: fx.Tensor,
        chunk_off: fx.Tensor,
        num_seq_heads: fx.Int32,
        s_xt: fx.Int32,
        s_idx: fx.Int32,
        s_cs_seq: fx.Int32,
        s_cs_dim: fx.Int32,
        s_cs_tok: fx.Int32,
        s_ssm_slot: fx.Int32,
        scale: fx.Float32,
        grid_x: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        stage_b_kernel(
            x,
            cs,
            ws,
            ssm,
            out,
            slots,
            has_init,
            cu_steps,
            chunk_off,
            num_seq_heads,
            s_xt,
            s_idx,
            s_cs_seq,
            s_cs_dim,
            s_cs_tok,
            s_ssm_slot,
            scale,
        ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), stream=stream)

    return launch_stage_b


# ---------------------------------------------------------------------------
# Public Python entrypoints
# ---------------------------------------------------------------------------
def gdp_prefill_fused_gfx950_supported(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    output: torch.Tensor,
    heads: int,
) -> bool:
    if heads not in (12, 24):
        return False
    conv_dim = heads * (_K + _U * (_K + _V))
    if (
        mixed_qkv.ndim != 2
        or mixed_qkv.shape[1] != conv_dim
        or mixed_qkv.stride(-1) != 1
        or (mixed_qkv.stride(0) % 8) != 0
        or mixed_qkv.dtype != torch.bfloat16
    ):
        return False
    if (
        conv_weight.shape != (conv_dim, 4)
        or not conv_weight.is_contiguous()
        or conv_weight.dtype != torch.bfloat16
    ):
        return False
    if (
        conv_state.ndim != 3
        or conv_state.shape[1] != conv_dim
        or conv_state.shape[2] < 3
        or conv_state.dtype != torch.bfloat16
    ):
        return False
    if (
        g.dtype != torch.float32
        or not g.is_contiguous()
        or beta.dtype != torch.float32
        or not beta.is_contiguous()
    ):
        return False
    if (
        ssm_state.ndim != 4
        or ssm_state.shape[1:] != (heads, _V, _K)
        or ssm_state.dtype != torch.float32
        or tuple(ssm_state.stride()[1:]) != (_V * _K, _K, 1)
    ):
        return False
    return (
        output.dtype == torch.bfloat16
        and output.is_contiguous()
        and output.shape[-2:] == (heads, _V)
    )


def _launch_stage_a(
    mixed_qkv, conv_weight, conv_state, g, beta, slots_i64, hi_u8, cu_i32,
    ci_i32, ws, eps, stream,
):  # fmt: skip
    _run_compiled(
        _build_stage_a(g.shape[1]),
        mixed_qkv,
        conv_weight,
        conv_state,
        g,
        beta,
        slots_i64,
        hi_u8,
        cu_i32,
        ci_i32,
        ws,
        fx.Int32(mixed_qkv.stride(0)),
        fx.Int32(slots_i64.stride(0)),
        fx.Int32(conv_weight.stride(0)),
        fx.Int32(conv_weight.stride(1)),
        fx.Int32(conv_state.stride(0)),
        fx.Int32(conv_state.stride(1)),
        fx.Int32(conv_state.stride(2)),
        fx.Float32(eps),
        fx.Int32(ci_i32.shape[0]),
        stream,
    )


def _launch_stage_b(
    mixed_qkv, conv_state, ws, ssm_state, output, slots_i64, hi_u8, cu_i32,
    co_i32, nh, cs_seq_stride, stream,
):  # fmt: skip
    grid_x = ((nh + 7) // 8) * 8 * _NV
    _run_compiled(
        _build_stage_b(ssm_state.shape[1]),
        mixed_qkv,
        conv_state,
        ws,
        ssm_state,
        output,
        slots_i64,
        hi_u8,
        cu_i32,
        co_i32,
        fx.Int32(nh),
        fx.Int32(mixed_qkv.stride(0)),
        fx.Int32(slots_i64.stride(0)),
        fx.Int32(cs_seq_stride),
        fx.Int32(conv_state.stride(1)),
        fx.Int32(conv_state.stride(2)),
        fx.Int32(ssm_state.stride(0)),
        fx.Float32(_QSCALE),
        fx.Int32(grid_x),
        stream,
    )


def gdp_prefill_fused_gfx950(
    mixed_qkv: torch.Tensor,  # [T, conv_dim] bf16 (token stride free)
    conv_weight: torch.Tensor,  # [conv_dim, 4] bf16
    conv_state: torch.Tensor,  # [slots, conv_dim, >=3] bf16 (in-place updated)
    g: torch.Tensor,  # [T, H] fp32 contiguous
    beta: torch.Tensor,  # [T, H, 3] fp32 contiguous
    ssm_state: torch.Tensor,  # [slots, H, 64, 128] fp32 (in-place updated)
    prefill_slots: torch.Tensor,  # [N] int64/int32 (stride free)
    has_initial_state: torch.Tensor,  # [N] bool
    query_start_loc: torch.Tensor,  # [N + 1] int32 (tokens)
    output: torch.Tensor,  # [T, H, 64] bf16 contiguous
    step_starts: torch.Tensor,  # [N + 1] int32 (tokens * 3)
    chunk_indices: torch.Tensor,  # [NT, 2] int32
    chunk_offsets: torch.Tensor,  # [N + 1] int32
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run bit-exact 2-kernel fused conv1d + GDP prefill on gfx950."""
    T_tok = mixed_qkv.shape[0]
    if T_tok == 0:
        return output
    H = g.shape[1]
    N = query_start_loc.numel() - 1
    NT = chunk_indices.shape[0]
    if NT == 0 or N == 0:
        return output

    slots_i64 = (
        prefill_slots
        if prefill_slots.dtype == torch.int64
        else prefill_slots.to(torch.int64)
    )
    hi_u8 = has_initial_state.view(torch.uint8).contiguous()
    cu_i32 = (
        step_starts if step_starts.dtype == torch.int32 else step_starts.to(torch.int32)
    )
    ci_i32 = (
        chunk_indices
        if chunk_indices.dtype == torch.int32
        else chunk_indices.to(torch.int32)
    )
    co_i32 = (
        chunk_offsets
        if chunk_offsets.dtype == torch.int32
        else chunk_offsets.to(torch.int32)
    )
    ws = _get_workspace(mixed_qkv.device, NT, H)
    stream = (
        fx.Stream(torch.cuda.current_stream(mixed_qkv.device))
        if mixed_qkv.is_cuda
        else _DEFAULT_STREAM
    )
    _launch_stage_a(
        mixed_qkv, conv_weight, conv_state, g, beta, slots_i64, hi_u8, cu_i32,
        ci_i32, ws, eps, stream,
    )  # fmt: skip
    _launch_stage_b(
        mixed_qkv, conv_state, ws, ssm_state, output, slots_i64, hi_u8, cu_i32,
        co_i32, N * H, conv_state.stride(0), stream,
    )  # fmt: skip
    return output
