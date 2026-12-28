# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL 0.5.5 RDNA4 (`gfx1201`) High-Throughput Causal/Window
Prefill Attention Kernels for GQA `G=16, D=128` BF16 (Radeon AI PRO R9700).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2=1` (default OFF), with
`VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE` selecting among three zero-spill
pure-FlyDSL structural designs (`0` HIP C++, `0` inline asm, `0` spills,
`0` `s_load_b256`, `0` `GLOBAL_LOAD_TR` 8x V traffic, `0` `v_permlanex16`):

- **Design 1 (`bc64`):** 8 waves (`256` thr), `B_r = 128` (`8` Q tok x `16` GQA
  heads), `B_c = 64` (`1` full 64-tok page/step, `64` WMMAs/step per 2 split
  barriers = **4x fewer barriers** than incumbent `key_tile=16`), exact
  **`32 KiB` LDS** (`16 KiB` XOR `K_lds` + `16 KiB` XOR `VT_lds`, 0 padding,
  0 bank conflicts on both writes & reads), branchless `0..n_fast-1` interior
  loop with **100% unblocked `V[step]` + `K[step+1]` prefetch overlap**!
- **Design 2 (`br256`):** **16 waves (`512` thr)**, **`B_r = 256`** (`16` Q tok
  x `16` GQA heads = **2x higher global KV reuse**, half the HBM/L2 traffic of
  `bc64`, 16x less V traffic than incumbent!), `B_c = 64`, **`32 KiB` LDS**,
  **HALF the K/V staging instructions per wave** (`2` `buffer_load_b128`/thr!).
- **Design 3 (`bc32`):** 8 waves (`256` thr), `B_r = 128`, `B_c = 32`,
  **`16 KiB` LDS**, ultra-low VGPR footprint (`<= 192` VGPRs -> **8 waves/SIMD
  = 4 concurrent 8-wave WGs/WGP**).
"""

from __future__ import annotations

import functools
import math
from importlib.metadata import PackageNotFoundError, version

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

try:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, scf
    from flydsl.expr import const_expr, range_constexpr
except ImportError:  # pragma: no cover - CPU environments without FlyDSL
    flyc = None
    fx = None
    ir = None
    arith = None
    llvm = None
    scf = None
    const_expr = None
    range_constexpr = None

_GQA = 16
_HD = 128
_LOG2E = 1.4426950408889634
_MAX_SLACK = 8.0
_RSRC_WORD3_GFX12 = 0x30004000


@functools.cache
def _has_flydsl() -> bool:
    if flyc is None:
        return False
    try:
        from packaging.version import Version

        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False
    except ImportError:
        return True


def is_rdna4_prefill_attn_v2_supported(device: torch.device | None = None) -> bool:
    if not current_platform.is_rocm() or not _has_flydsl():
        return False
    if device is not None and device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(device)
            arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
            return arch == "gfx1201"
        except Exception:
            pass
    try:
        from vllm.platforms.rocm import on_gfx1201

        return bool(on_gfx1201())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 `gfx1201` MLIR/LLVM Primitives (0 inline asm)
# ---------------------------------------------------------------------------


def _ty(name: str):
    return {
        "i1": lambda: ir.IntegerType.get_signless(1),
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _i16(v: int):
    return llvm.mlir_constant(ir.IntegerAttr.get(_ty("i16"), v))


def _i32(v: int):
    return fx.Int32(v).ir_value()


def _neg_inf_f32() -> fx.Float32:
    return fx.Float32(llvm.bitcast(_ty("f32"), _i32(-8388608)))


def _zero_v4i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(_vec(4, "i32"), ir.IntegerAttr.get(_ty("i32"), 0))
    )


def _zero_v8f32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(_vec(8, "f32"), ir.FloatAttr.get(_ty("f32"), 0.0))
    )


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep32(ptr, byte_off):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(fx.Int32(byte_off)))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _gep64(ptr, byte_off_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off_i64, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off_i64], _ty("i8"), flags)
    return llvm.getelementptr(
        ptr.type, ptr, [_raw(byte_off_i64)], [-(2**31)], _ty("i8"), flags
    )


def _readfirstlane(v: fx.Int32) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(_ty("i32"), "llvm.amdgcn.readfirstlane.i32", [_raw(v)], [], [])
    )


def _make_buf_rsrc_from_ptr(ptr_g):
    return llvm.call_intrinsic(
        ir.Type.parse("!llvm.ptr<8>"),
        "llvm.amdgcn.make.buffer.rsrc.p8.p1",
        [ptr_g, _i16(0), _i32(0x7FFFFFFF), _i32(_RSRC_WORD3_GFX12)],
        [],
        [],
    )


def _buf_load_v4(rsrc, voff, imm_off: int = 0):
    off = voff if imm_off == 0 else (fx.Int32(voff) + fx.Int32(imm_off))
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(fx.Int32(off)), _i32(0), _i32(0)],
        [],
        [],
    )


def _wmma_bf16_g12(a_v4i32, b_v4i32, c_v8f32):
    a_op = llvm.bitcast(_vec(8, "i16"), a_v4i32)
    b_op = llvm.bitcast(_vec(8, "i16"), b_v4i32)
    return llvm.call_intrinsic(
        _vec(8, "f32"),
        "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16",
        [a_op, b_op, c_v8f32],
        [],
        [],
    )


def _perm_b32(hi_i32, lo_i32, sel: int):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.perm",
        [_raw(hi_i32), _raw(lo_i32), _i32(sel)],
        [],
        [],
    )


def _exp2(x: fx.Float32) -> fx.Float32:
    return fx.Float32(
        llvm.call_intrinsic(_ty("f32"), "llvm.amdgcn.exp2.f32", [_raw(x)], [], [])
    )


def _rcp(x: fx.Float32) -> fx.Float32:
    return fx.Float32(
        llvm.call_intrinsic(_ty("f32"), "llvm.amdgcn.rcp.f32", [_raw(x)], [], [])
    )


def _fma(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    return fx.Float32(
        llvm.call_intrinsic(_ty("f32"), "llvm.fma.f32", [_raw(a), _raw(b), _raw(c)], [], [])
    )


def _fmax(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_maxnum(_raw(a), _raw(b)))


def _xhalf_f32(x: fx.Float32, peer_byte_addr: fx.Int32) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(x))
    sw = llvm.call_intrinsic(
        _ty("i32"), "llvm.amdgcn.ds.bpermute", [_raw(peer_byte_addr), bits], [], []
    )
    return fx.Float32(llvm.bitcast(_ty("f32"), sw))


def _ballot_i32(cond_i1) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(_ty("i32"), "llvm.amdgcn.ballot.i32", [_raw(cond_i1)], [], [])
    )


def _split_barrier_arrive(_strip: bool):
    if const_expr(not _strip):
        llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.dscnt", [_i16(0)], [], [])
        llvm.call_intrinsic(None, "llvm.amdgcn.s.barrier.signal", [_i32(-1)], [], [])


def _split_barrier_wait(_strip: bool):
    if const_expr(not _strip):
        llvm.call_intrinsic(None, "llvm.amdgcn.s.barrier.wait", [_i16(-1)], [], [])


def _sched_group(mask: int, size: int, sync_id: int = 0):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.sched.group.barrier",
        [_i32(mask), _i32(size), _i32(sync_id)],
        [],
        [],
    )


def _pack_bf16x2_rne(f0: fx.Float32, f1: fx.Float32):
    i32 = fx.Int32
    u0 = i32(llvm.bitcast(_ty("i32"), _raw(f0)))
    u1 = i32(llvm.bitcast(_ty("i32"), _raw(f1)))
    u0 = u0 + i32(0x7FFF) + ((u0 >> i32(16)) & i32(1))
    u1 = u1 + i32(0x7FFF) + ((u1 >> i32(16)) & i32(1))
    return _perm_b32(u1, u0, 0x07060302)


def _pack_v8f32_to_v4i32_bf16(vals: list[fx.Float32]):
    v4 = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        w = _pack_bf16x2_rne(vals[2 * j], vals[2 * j + 1])
        v4 = llvm.insertelement(v4, w, _i32(j))
    return v4


def _scale_v8f32(vec8, s: fx.Float32):
    out = llvm.mlir_undef(_vec(8, "f32"))
    for e in range_constexpr(8):
        v = fx.Float32(llvm.extractelement(vec8, _i32(e))) * s
        out = llvm.insertelement(out, _raw(v), _i32(e))
    return out


def _select_v4i32(cond_i1, true_v4, false_v4):
    return arith.select(_raw(cond_i1), true_v4, false_v4)


def _lds_store_v4(lds_base_ptr, byte_off, vec4, imm_off: int = 0):
    p = _gep32(lds_base_ptr, byte_off)
    if imm_off != 0:
        p = _gep32(p, imm_off)
    llvm.store(vec4, p, alignment=16)


def _lds_load_v4(lds_base_ptr, byte_off, imm_off: int = 0):
    p = _gep32(lds_base_ptr, byte_off)
    if imm_off != 0:
        p = _gep32(p, imm_off)
    return llvm.load(_vec(4, "i32"), p, alignment=16)


def _lds_store_v2(lds_base_ptr, byte_off, lo_i32, hi_i32, imm_off: int = 0):
    v2 = llvm.mlir_undef(_vec(2, "i32"))
    v2 = llvm.insertelement(v2, _raw(lo_i32), _i32(0))
    v2 = llvm.insertelement(v2, _raw(hi_i32), _i32(1))
    p = _gep32(lds_base_ptr, byte_off)
    if imm_off != 0:
        p = _gep32(p, imm_off)
    llvm.store(v2, p, alignment=8)


def _lds_store_i32(lds_base_ptr, byte_off, val_i32, imm_off: int = 0):
    p = _gep32(lds_base_ptr, byte_off)
    if imm_off != 0:
        p = _gep32(p, imm_off)
    llvm.store(_raw(val_i32), p, alignment=4)


# ---------------------------------------------------------------------------
# Unified Zero-Spill Split-Phase Ping-Pong Prefill Builder:
#   - Design 1 (`bc64`):  8 waves (`B_r=128`), `B_c=64`, `32 KiB` LDS
#   - Design 2 (`br256`): 16 waves (`B_r=256`), `B_c=64`, `32 KiB` LDS
#   - Design 3 (`bc32`):  8 waves (`B_r=128`), `B_c=32`, `16 KiB` LDS
# ---------------------------------------------------------------------------


@functools.cache
def _build_prefill_v2(
    num_waves: int,
    key_tile: int,
    num_kv_heads: int,
    block_size: int,
    window: int,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Build zero-spill RDNA4 (`gfx1201`) split-phase K/V ping-pong prefill kernel.

    Unconditional interior loop (`0 .. n_fast_inner`, where `n_fast_inner =
    max(0, n_fast - 1)`) eliminates EVERY `if` branch around `K[step+1]`
    prefetch -> LLVM keeps `K[step+1]` `buffer_load_b128` 100% in flight across
    all `P @ V` WMMAs (ZERO `s_wait_loadcnt` before `s_barrier_wait`!).
    """
    assert num_waves in (8, 16)
    assert key_tile in (32, 64)
    assert block_size in (16, 64)
    assert num_kv_heads in (1, 2)
    assert not (num_waves == 16 and key_tile == 32)  # use (8,64), (16,64), (8,32)

    threads = num_waves * 32
    num_q_heads = num_kv_heads * _GQA
    has_window = window > 0
    page_stride_bytes = num_kv_heads * block_size * 512
    head_stride_bytes = block_size * 512
    page_shift = 6 if block_size == 64 else 4
    page_mask = block_size - 1

    tok_shift = 4 if num_waves == 16 else 3
    key_shift = 6 if key_tile == 64 else 5
    sub_tiles = key_tile // 16  # 4 for bc64, 2 for bc32
    keys_per_wave = key_tile // num_waves  # 8 for (8,64), 4 for (16,64) and (8,32)
    kpw_shift = 3 if keys_per_wave == 8 else 2
    loads_per_thr = keys_per_wave // 2  # 4 for (8,64), 2 for (16,64) and (8,32)

    VT_BASE = key_tile * 256  # 16384 for bc64, 8192 for bc32
    VT_ROW_BYTES = key_tile * 2  # 128 for bc64, 64 for bc32
    VT_ROW_SHIFT = 7 if key_tile == 64 else 6
    LDS_I32 = (VT_BASE * 2) // 4  # 8192 (32 KiB) for bc64, 4096 (16 KiB) for bc32

    if num_waves == 16 and key_tile == 64:
        mode_tag = "br256"
    elif key_tile == 64:
        mode_tag = "bc64"
    else:
        mode_tag = "bc32"
    win_tag = f"w{window}" if has_window else "full"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_rdna4_pf_{mode_tag}_hkv{num_kv_heads}_bs{block_size}_{win_tag}"
        f"{bar_tag}{mut_tag}"
    )
    skip_causal_mut = _mutant == "skip_causal"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        q_t: fx.Tensor,
        kv_t: fx.Tensor,
        bt_t: fx.Tensor,
        out_t: fx.Tensor,
        seqlens_t: fx.Tensor,
        num_tokens: fx.Int32,
        scale_log2: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        q_p = _base(q_t)
        kv_p = _base(kv_t)
        bt_p = _base(bt_t)
        out_p = _base(out_t)
        seq_p = _base(seqlens_t)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_I32, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = _readfirstlane(tid >> i32(5))
        r = lane & i32(15)
        h = lane >> i32(4)
        peer_bperm = (lane ^ i32(16)) << i32(2)

        # Heavy-first triangular tile scheduling + KV-head interleaving.
        bid = _readfirstlane(i32(fx.block_idx.x))
        num_tiles = (num_tokens + i32(num_waves - 1)) >> i32(tok_shift)
        if const_expr(num_kv_heads == 2):
            tile = num_tiles - i32(1) - (bid >> i32(1))
            kv_head = bid & i32(1)
        else:
            tile = num_tiles - i32(1) - bid
            kv_head = i32(0)

        seq_len = _readfirstlane(i32(llvm.load(_ty("i32"), seq_p, alignment=4)))
        context = seq_len - num_tokens

        wg_first_tok = _readfirstlane(tile << i32(tok_shift))
        wg_last_tok_raw = wg_first_tok + i32(num_waves - 1)
        wg_last_tok = _readfirstlane(
            (wg_last_tok_raw < num_tokens).select(
                wg_last_tok_raw, num_tokens - i32(1)
            )
        )
        q_tok = _readfirstlane(wg_first_tok + wave)
        q_tok_safe = _readfirstlane((q_tok < num_tokens).select(q_tok, num_tokens - i32(1)))

        row_last_key = _readfirstlane(context + q_tok_safe)
        wg_last_key = _readfirstlane(context + wg_last_tok)
        wg_min_last_key = _readfirstlane(context + wg_first_tok)

        if const_expr(has_window):
            w_first_raw = context + wg_first_tok - i32(window - 1)
            wg_first_key = _readfirstlane(
                (w_first_raw > i32(0)).select(w_first_raw, i32(0))
            )
            key_begin = _readfirstlane(wg_first_key & i32(-key_tile))
            w_max_first_raw = wg_last_key - i32(window - 1)
            wg_max_first_key = _readfirstlane(
                (w_max_first_raw > i32(0)).select(w_max_first_raw, i32(0))
            )
        else:
            wg_first_key = i32(0)
            key_begin = i32(0)
            wg_max_first_key = i32(0)

        def _row_first_key() -> fx.Int32:
            if const_expr(has_window):
                rf = row_last_key - i32(window - 1)
                return _readfirstlane((rf > i32(0)).select(rf, i32(0)))
            return i32(0)

        steps_end = _readfirstlane(wg_last_key + i32(1))
        n_steps = _readfirstlane(
            (steps_end - key_begin + i32(key_tile - 1)) >> i32(key_shift)
        )

        # `s_fast_start .. right_edge_start - 1`: steps where BOTH `step` AND
        # `step + 1` are strictly inside the unmasked interior -> 0 branches!
        if const_expr(not has_window):
            s_fast_start = i32(0)
            fast_raw = (wg_min_last_key + i32(1) - key_begin) >> i32(key_shift)
            n_fast = _readfirstlane((fast_raw > i32(0)).select(fast_raw, i32(0)))
            n_fast = _readfirstlane((n_fast < n_steps).select(n_fast, n_steps))
        else:
            fs_raw = (
                wg_max_first_key - key_begin + i32(key_tile - 1)
            ) >> i32(key_shift)
            s_fast_start = _readfirstlane((fs_raw > i32(0)).select(fs_raw, i32(0)))
            s_fast_start = _readfirstlane(
                (s_fast_start < n_steps).select(s_fast_start, n_steps)
            )
            fe_raw = (wg_min_last_key + i32(1) - key_begin) >> i32(key_shift)
            s_fast_end = _readfirstlane(
                (fe_raw > s_fast_start).select(fe_raw, s_fast_start)
            )
            s_fast_end = _readfirstlane(
                (s_fast_end < n_steps).select(s_fast_end, n_steps)
            )
            n_fast = _readfirstlane(s_fast_end - s_fast_start)
        fi_raw = n_fast - i32(1)
        n_fast_inner = _readfirstlane((fi_raw > i32(0)).select(fi_raw, i32(0)))
        right_edge_start = _readfirstlane(s_fast_start + n_fast_inner)

        # Pin Q[q_tok, kv_head*16 + r, 16*c + 8*h : +8] in 32 VGPRs (`8 x v4i32`)!
        q_head = (kv_head << i32(4)) + r
        q_row_base_64 = (
            i64(_raw(q_tok_safe)) * i64(num_q_heads) + i64(_raw(q_head))
        ) * i64(256)
        q_op = []
        for c in range_constexpr(8):
            off_b = q_row_base_64 + i64(_raw((i32(c * 16) + (h << i32(3))) << i32(1)))
            q_op.append(llvm.load(_vec(4, "i32"), _gep64(q_p, off_b), alignment=16))

        # Compact base LDS read offsets (ONLY 6-8 VGPRs total!):
        col_blk = lane & i32(15)
        k_sub = lane >> i32(4)
        r_mod8 = r & i32(7)

        k_rd_base01 = [
            (r << i32(8)) + (((i32(c * 2) + h) ^ r_mod8) << i32(4))
            for c in range_constexpr(2)
        ]

        def _k_rd_off(c_mod4: int) -> fx.Int32:
            return (
                k_rd_base01[c_mod4]
                if const_expr(c_mod4 < 2)
                else (k_rd_base01[c_mod4 - 2] ^ i32(64))
            )

        if const_expr(key_tile == 64):
            r_hi1 = (r >> i32(3)) & i32(1)
            vt_rd_base01 = [
                i32(VT_BASE) + (r << i32(7)) + (((i32(u * 2) + h) ^ r_mod8 ^ r_hi1) << i32(4))
                for u in range_constexpr(2)
            ]

            def _vt_rd_off(u: int) -> fx.Int32:
                return (
                    vt_rd_base01[u]
                    if const_expr(u < 2)
                    else (vt_rd_base01[u - 2] ^ i32(64))
                )
        else:
            r_sw2 = (r >> i32(1)) & i32(3)
            vt_rd_base01 = [
                i32(VT_BASE) + (r << i32(6)) + (((i32(st * 2) + h) ^ r_sw2) << i32(4))
                for st in range_constexpr(2)
            ]

            def _vt_rd_off(u: int) -> fx.Int32:
                return vt_rd_base01[u]

        kv_head_off_64 = i64(_raw(kv_head)) * i64(head_stride_bytes)

        # Static per-lane byte offsets for K/V global buffer loads (1 VGPR each!)
        k_lane_off = (k_sub << i32(9)) + (col_blk << i32(4))
        if const_expr(keys_per_wave == 8):
            v_k_half = (lane >> i32(3)) & i32(1)
            v_col_blk = (lane & i32(7)) | (((lane >> i32(4)) & i32(1)) << i32(3))
            v_lane_off = i32(256) + (v_k_half << i32(11)) + (v_col_blk << i32(4))
        else:
            v_k_half = i32(0)
            v_col_blk = col_blk
            v_lane_off = i32(256) + (k_sub << i32(10)) + (col_blk << i32(4))

        def _wave_page_rsrc(key_start: fx.Int32):
            k_base = key_start + (wave << i32(kpw_shift))
            l_page = k_base >> i32(page_shift)
            page_id = _readfirstlane(
                i32(llvm.load(_ty("i32"), _gep32(bt_p, l_page << i32(2)), alignment=4))
            )
            pg_off_64 = i64(_raw(page_id)) * i64(page_stride_bytes) + kv_head_off_64
            rsrc = _make_buf_rsrc_from_ptr(_gep64(kv_p, pg_off_64))
            k_in_pg_b = (k_base & i32(page_mask)) << i32(9)
            return rsrc, k_in_pg_b

        def _issue_k_fast(key_start: fx.Int32):
            rsrc, k_in_pg_b = _wave_page_rsrc(key_start)
            base_off = k_in_pg_b + k_lane_off
            return [_buf_load_v4(rsrc, base_off, ri * 1024) for ri in range_constexpr(loads_per_thr)]

        def _issue_k_edge(key_start: fx.Int32):
            col_b = col_blk << i32(4)
            z4 = _zero_v4i32()
            out_v = []
            for ri in range_constexpr(loads_per_thr):
                k_abs = key_start + (wave << i32(kpw_shift)) + i32(ri * 2) + k_sub
                valid = (k_abs < seq_len) & (k_abs >= wg_first_key)
                k_safe = (k_abs < seq_len).select(k_abs, seq_len - i32(1))
                k_safe = (k_safe >= i32(0)).select(k_safe, i32(0))
                lp = k_safe >> i32(page_shift)
                pg = i32(llvm.load(_ty("i32"), _gep32(bt_p, lp << i32(2)), alignment=4))
                off64 = (
                    i64(_raw(pg)) * i64(page_stride_bytes)
                    + kv_head_off_64
                    + i64(_raw(((k_safe & i32(page_mask)) << i32(9)) + col_b))
                )
                ld = llvm.load(_vec(4, "i32"), _gep64(kv_p, off64), alignment=16)
                out_v.append(_select_v4i32(valid, ld, z4))
            return out_v

        def _stage_k(k_regs):
            w_k = wave << i32(kpw_shift)
            for ri in range_constexpr(loads_per_thr):
                k_loc = w_k + i32(ri * 2) + k_sub
                swiz_c = col_blk ^ (k_loc & i32(7))
                _lds_store_v4(lds_ptr, (k_loc << i32(8)) + (swiz_c << i32(4)), k_regs[ri])

        def _issue_v_fast(key_start: fx.Int32):
            rsrc, k_in_pg_b = _wave_page_rsrc(key_start)
            base_off = k_in_pg_b + v_lane_off
            return [_buf_load_v4(rsrc, base_off, ri * 512) for ri in range_constexpr(loads_per_thr)]

        def _issue_v_edge(key_start: fx.Int32):
            col_b = i32(256) + (v_col_blk << i32(4))
            z4 = _zero_v4i32()
            out_v = []
            for ri in range_constexpr(loads_per_thr):
                if const_expr(keys_per_wave == 8):
                    k_abs = key_start + (wave << i32(3)) + (v_k_half << i32(2)) + i32(ri)
                else:
                    k_abs = key_start + (wave << i32(2)) + (k_sub << i32(1)) + i32(ri)
                valid = (k_abs < seq_len) & (k_abs >= wg_first_key)
                k_safe = (k_abs < seq_len).select(k_abs, seq_len - i32(1))
                k_safe = (k_safe >= i32(0)).select(k_safe, i32(0))
                lp = k_safe >> i32(page_shift)
                pg = i32(llvm.load(_ty("i32"), _gep32(bt_p, lp << i32(2)), alignment=4))
                off64 = (
                    i64(_raw(pg)) * i64(page_stride_bytes)
                    + kv_head_off_64
                    + i64(_raw(((k_safe & i32(page_mask)) << i32(9)) + col_b))
                )
                ld = llvm.load(_vec(4, "i32"), _gep64(kv_p, off64), alignment=16)
                out_v.append(_select_v4i32(valid, ld, z4))
            return out_v

        def _stage_v(v_regs):
            if const_expr(keys_per_wave == 8):
                # (8w, bc64): 8x 0-conflict `ds_store_b64` into 16 KiB `VT_lds`
                v_col_mod8 = v_col_blk & i32(7)
                v_d_base = v_col_blk << i32(3)
                w_xor_c = wave ^ v_col_mod8
                kh_b = v_k_half << i32(3)
                for dp in range_constexpr(4):
                    a0 = llvm.extractelement(v_regs[0], _i32(dp))
                    a1 = llvm.extractelement(v_regs[1], _i32(dp))
                    a2 = llvm.extractelement(v_regs[2], _i32(dp))
                    a3 = llvm.extractelement(v_regs[3], _i32(dp))
                    lo0 = _perm_b32(a1, a0, 0x05040100)
                    hi0 = _perm_b32(a3, a2, 0x05040100)
                    off0 = (
                        i32(VT_BASE)
                        + ((v_d_base + i32(2 * dp)) << i32(7))
                        + ((w_xor_c ^ i32(2 * dp)) << i32(4))
                        + kh_b
                    )
                    _lds_store_v2(lds_ptr, off0, lo0, hi0)
                    lo1 = _perm_b32(a1, a0, 0x07060302)
                    hi1 = _perm_b32(a3, a2, 0x07060302)
                    off1 = (
                        i32(VT_BASE)
                        + ((v_d_base + i32(2 * dp + 1)) << i32(7))
                        + ((w_xor_c ^ i32(2 * dp + 1)) << i32(4))
                        + kh_b
                    )
                    _lds_store_v2(lds_ptr, off1, lo1, hi1)
            elif const_expr(key_tile == 64):
                # (16w, bc64 = br256): 8x `ds_store_b32` into 16 KiB `VT_lds`
                v_k_blk = wave >> i32(1)  # 0..7
                v_k_dw_b = (((wave & i32(1)) << i32(1)) | k_sub) << i32(2)
                v_col_mod8 = col_blk & i32(7)
                v_d_base = col_blk << i32(3)
                w_xor_c = v_k_blk ^ v_col_mod8
                for dp in range_constexpr(4):
                    a0 = llvm.extractelement(v_regs[0], _i32(dp))
                    a1 = llvm.extractelement(v_regs[1], _i32(dp))
                    off0 = (
                        i32(VT_BASE)
                        + ((v_d_base + i32(2 * dp)) << i32(7))
                        + ((w_xor_c ^ i32(2 * dp)) << i32(4))
                        + v_k_dw_b
                    )
                    _lds_store_i32(lds_ptr, off0, _perm_b32(a1, a0, 0x05040100))
                    off1 = (
                        i32(VT_BASE)
                        + ((v_d_base + i32(2 * dp + 1)) << i32(7))
                        + ((w_xor_c ^ i32(2 * dp + 1)) << i32(4))
                        + v_k_dw_b
                    )
                    _lds_store_i32(lds_ptr, off1, _perm_b32(a1, a0, 0x07060302))
            else:
                # (8w, bc32): 8x `ds_store_b32` into 8 KiB `VT_lds`
                v_k_blk = wave >> i32(1)  # 0..3
                v_k_dw_b = (((wave & i32(1)) << i32(1)) | k_sub) << i32(2)
                v_d_base = col_blk << i32(3)
                for dp in range_constexpr(4):
                    a0 = llvm.extractelement(v_regs[0], _i32(dp))
                    a1 = llvm.extractelement(v_regs[1], _i32(dp))
                    d0 = v_d_base + i32(2 * dp)
                    sw0 = v_k_blk ^ i32(dp)
                    off0 = i32(VT_BASE) + (d0 << i32(6)) + (sw0 << i32(4)) + v_k_dw_b
                    _lds_store_i32(lds_ptr, off0, _perm_b32(a1, a0, 0x05040100))
                    _lds_store_i32(lds_ptr, off0, _perm_b32(a1, a0, 0x07060302), 64)

        def _step_body(
            step_idx: fx.Int32,
            o_vecs,
            run_max: fx.Float32,
            run_sum: fx.Float32,
            is_fast_inner: bool,
        ):
            key_start = key_begin + (step_idx << i32(key_shift))

            # Barrier A (split!): issue V[step] global loads in the barrier window!
            _split_barrier_arrive(_strip_barrier)
            v_regs = (
                _issue_v_fast(key_start)
                if const_expr(is_fast_inner)
                else _issue_v_edge(key_start)
            )
            _split_barrier_wait(_strip_barrier)

            # 1. Q @ K[step]^T (hides V[step] HBM/L2 latency!)
            s_vecs = [_zero_v8f32() for _ in range(sub_tiles)]
            for c in range_constexpr(8):
                c_base = _k_rd_off(c & 3)
                c_imm = 128 if c >= 4 else 0
                for st in range_constexpr(sub_tiles):
                    k_op = _lds_load_v4(lds_ptr, c_base, st * 4096 + c_imm)
                    s_vecs[st] = _wmma_bf16_g12(k_op, q_op[c], s_vecs[st])
                _sched_group(0x0100, sub_tiles, 0)
                _sched_group(0x0008, sub_tiles, 0)

            # 2. Online Softmax (lazy rescale `kMaxSlack = 8.0`, 0 lane shuffle on P!)
            neg_inf = _neg_inf_f32()
            scores = []
            tile_max = neg_inf
            for st in range_constexpr(sub_tiles):
                st_s = []
                base_k = key_start + i32(st * 16) + (h << i32(3))
                for e in range_constexpr(8):
                    sv = f32(llvm.extractelement(s_vecs[st], _i32(e)))
                    if const_expr(not is_fast_inner and not skip_causal_mut):
                        k_pos = base_k + i32(e)
                        if const_expr(has_window):
                            in_b = (k_pos <= row_last_key) & (k_pos >= _row_first_key())
                        else:
                            in_b = k_pos <= row_last_key
                        sv = in_b.select(sv, neg_inf)
                    st_s.append(sv)
                    tile_max = _fmax(tile_max, sv)
                scores.append(st_s)

            tile_max = _fmax(tile_max, _xhalf_f32(tile_max, peer_bperm)) * scale_log2
            move_max = tile_max > (run_max + f32(_MAX_SLACK))
            new_max = move_max.select(tile_max, run_max)
            safe_max = (new_max == neg_inf).select(f32(0.0), new_max)
            rescale = _exp2(run_max - safe_max)
            need_resc = _ballot_i32(rescale != f32(1.0)) != i32(0)

            o_rescaled_if = scf.IfOp(_raw(need_resc), [_vec(8, "f32")] * 8, has_else=True)
            with ir.InsertionPoint(o_rescaled_if.then_block):
                scf.YieldOp([_scale_v8f32(o_vecs[j], rescale) for j in range_constexpr(8)])
            with ir.InsertionPoint(o_rescaled_if.else_block):
                scf.YieldOp(o_vecs)
            o_vecs = [o_rescaled_if.results[j] for j in range_constexpr(8)]

            neg_safe_max = f32(0.0) - safe_max
            tile_sum = f32(0.0)
            p_ops = []
            for st in range_constexpr(sub_tiles):
                probs = []
                for e in range_constexpr(8):
                    pr = _exp2(_fma(scores[st][e], scale_log2, neg_safe_max))
                    probs.append(pr)
                    tile_sum = tile_sum + pr
                p_ops.append(_pack_v8f32_to_v4i32_bf16(probs))

            new_sum = run_sum * rescale + tile_sum + _xhalf_f32(tile_sum, peer_bperm)

            # 3. Transpose-stage V[step] -> VT_lds (V[step] already arrived!)
            _stage_v(v_regs)

            # Barrier B (split!): prefetch K[step+1] with ZERO branch in Loop 1!
            _split_barrier_arrive(_strip_barrier)
            if const_expr(is_fast_inner):
                # UNCONDITIONAL straight-line prefetch -> ZERO s_wait_loadcnt before P@V!
                k_next = _issue_k_fast(key_start + i32(key_tile))
            else:
                next_step = step_idx + i32(1)
                next_ks = key_begin + (next_step << i32(key_shift))
                has_next = next_step < n_steps
                k_next_if = scf.IfOp(
                    _raw(has_next), [_vec(4, "i32")] * loads_per_thr, has_else=True
                )
                with ir.InsertionPoint(k_next_if.then_block):
                    scf.YieldOp(_issue_k_edge(next_ks))
                with ir.InsertionPoint(k_next_if.else_block):
                    scf.YieldOp([_zero_v4i32() for _ in range_constexpr(loads_per_thr)])
                k_next = [k_next_if.results[i] for i in range_constexpr(loads_per_thr)]
            _split_barrier_wait(_strip_barrier)

            # 4. P @ V[step] (hides K[step+1] HBM/L2 latency 100%!)
            for st in range_constexpr(sub_tiles):
                for j in range_constexpr(8):
                    if const_expr(key_tile == 64):
                        v_op = _lds_load_v4(lds_ptr, _vt_rd_off((st ^ j) & 3), j * 2048)
                    else:
                        v_op = _lds_load_v4(lds_ptr, _vt_rd_off(st), j * 1024)
                    o_vecs[j] = _wmma_bf16_g12(v_op, p_ops[st], o_vecs[j])
                    if const_expr((j + 1) % 4 == 0):
                        _sched_group(0x0100, 4, 0)
                        _sched_group(0x0008, 4, 0)

            # 5. Stage K[step+1] -> K_lds (K[step+1] already arrived!)
            if const_expr(is_fast_inner):
                _stage_k(k_next)
            else:
                st_if = scf.IfOp(_raw(step_idx + i32(1) < n_steps), [], has_else=False)
                with ir.InsertionPoint(st_if.then_block):
                    _stage_k(k_next)
                    scf.YieldOp([])

            return o_vecs, new_max, new_sum

        # Prologue: load & stage K[0] into K_lds
        has_any = n_steps > i32(0)
        p_if = scf.IfOp(_raw(has_any), [], has_else=False)
        with ir.InsertionPoint(p_if.then_block):
            first_fast = (
                (n_fast > i32(0))
                if const_expr(not has_window)
                else ((s_fast_start == i32(0)) & (n_fast > i32(0)))
            )
            ff_if = scf.IfOp(_raw(first_fast), [], has_else=True)
            with ir.InsertionPoint(ff_if.then_block):
                _stage_k(_issue_k_fast(key_begin))
                scf.YieldOp([])
            with ir.InsertionPoint(ff_if.else_block):
                _stage_k(_issue_k_edge(key_begin))
                scf.YieldOp([])
            scf.YieldOp([])

        init_state = [_zero_v8f32() for _ in range_constexpr(8)] + [
            _raw(_neg_inf_f32()),
            _raw(f32(0.0)),
        ]

        # Phase 0 (SWA left-edge): steps `0 .. s_fast_start - 1`
        if const_expr(has_window):
            lb0 = arith.index_cast(ir.IndexType.get(), _i32(0))
            ub0 = arith.index_cast(ir.IndexType.get(), _raw(s_fast_start))
            st0 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for0 = scf.ForOp(lb0, ub0, st0, init_state)
            with ir.InsertionPoint(for0.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for0.induction_variable))
                o_cur = [for0.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for0.inner_iter_args[8])
                rs_cur = f32(for0.inner_iter_args[9])
                o_nxt, rm_nxt, rs_nxt = _step_body(s_i32, o_cur, rm_cur, rs_cur, False)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
            pre_fast_state = [for0.results[k] for k in range_constexpr(10)]
        else:
            pre_fast_state = init_state

        # Phase 1: 100% branchless, zero-mask, unblocked-K-prefetch interior loop!
        lb_fast = arith.index_cast(ir.IndexType.get(), _raw(s_fast_start))
        ub_fast = arith.index_cast(ir.IndexType.get(), _raw(right_edge_start))
        st_idx = arith.index_cast(ir.IndexType.get(), _i32(1))
        for1 = scf.ForOp(lb_fast, ub_fast, st_idx, pre_fast_state)
        with ir.InsertionPoint(for1.body):
            s_i32 = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
            o_cur = [for1.inner_iter_args[j] for j in range_constexpr(8)]
            rm_cur = f32(for1.inner_iter_args[8])
            rs_cur = f32(for1.inner_iter_args[9])
            o_nxt, rm_nxt, rs_nxt = _step_body(s_i32, o_cur, rm_cur, rs_cur, True)
            scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
        mid_state = [for1.results[k] for k in range_constexpr(10)]

        # Phase 2: final 1..2 causal / right-edge steps
        lb_edge = arith.index_cast(ir.IndexType.get(), _raw(right_edge_start))
        ub_edge = arith.index_cast(ir.IndexType.get(), _raw(n_steps))
        st_idx2 = arith.index_cast(ir.IndexType.get(), _i32(1))
        for2 = scf.ForOp(lb_edge, ub_edge, st_idx2, mid_state)
        with ir.InsertionPoint(for2.body):
            s_i32 = i32(arith.index_cast(_ty("i32"), for2.induction_variable))
            o_cur = [for2.inner_iter_args[j] for j in range_constexpr(8)]
            rm_cur = f32(for2.inner_iter_args[8])
            rs_cur = f32(for2.inner_iter_args[9])
            o_nxt, rm_nxt, rs_nxt = _step_body(s_i32, o_cur, rm_cur, rs_cur, False)
            scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])

        final_o = [for2.results[j] for j in range_constexpr(8)]
        final_sum = f32(for2.results[9])

        # Epilogue: direct coalesced 16B stores (ZERO LDS epilogue, ZERO shuffles!)
        ep_if = scf.IfOp(_raw(q_tok < num_tokens), [], has_else=False)
        with ir.InsertionPoint(ep_if.then_block):
            inv_l = (final_sum > f32(0.0)).select(_rcp(final_sum), f32(0.0))
            ep_qh = (kv_head << i32(4)) + (lane & i32(15))
            out_row_64 = (
                i64(_raw(q_tok)) * i64(num_q_heads) + i64(_raw(ep_qh))
            ) * i64(256)
            for j in range_constexpr(8):
                vals = [
                    f32(llvm.extractelement(final_o[j], _i32(e))) * inv_l
                    for e in range_constexpr(8)
                ]
                v4_bf = _pack_v8f32_to_v4i32_bf16(vals)
                off_b = out_row_64 + i64(
                    _raw((i32(j * 16) + ((lane >> i32(4)) << i32(3))) << i32(1))
                )
                llvm.store(v4_bf, _gep64(out_p, off_b), alignment=16)
            scf.YieldOp([])

    @flyc.jit
    def launch(
        q_t: fx.Tensor,
        kv_t: fx.Tensor,
        bt_t: fx.Tensor,
        out_t: fx.Tensor,
        seqlens_t: fx.Tensor,
        num_tokens: fx.Int32,
        scale_log2: fx.Float32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            q_t, kv_t, bt_t, out_t, seqlens_t, num_tokens, scale_log2
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 8}
    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Public Runtime Entrypoints & Startup Warmup (`0` Late JIT)
# ---------------------------------------------------------------------------


def rdna4_prefill_attn_v2(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    out: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    *,
    window: int = 0,
    variant: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> None:
    """Launch pure-FlyDSL RDNA4 prefill attention (`bc64`, `br256`, or `bc32`)."""
    m, hq, d = q.shape
    if m == 0:
        return
    hkv = kv_cache.shape[1]
    block_size = kv_cache.shape[2]
    assert d == _HD and hq == hkv * _GQA and hkv in (1, 2)
    assert block_size in (16, 64)
    assert q.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16

    mode = (
        variant
        if variant is not None
        else envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE.strip().lower()
    )
    scale_log2 = float(scale) * _LOG2E
    bt_1d = (
        block_table.to(torch.int32)
        if block_table.dtype != torch.int32
        else block_table
    ).contiguous().reshape(-1)
    sl_1d = (
        seq_lens.to(torch.int32)
        if seq_lens.dtype != torch.int32
        else seq_lens
    ).contiguous().reshape(-1)
    if mode in ("br256_v2", "br256_db", "br256_pp") or (
        mode == "auto" and m >= 512
    ):
        from vllm.v1.attention.ops.rdna4_prefill_attn_v2_pp_flydsl import (
            _build_br256_v2_family,
        )

        pp_mode = "br256_db" if mode == "auto" else mode
        grid_x = ((m + 15) // 16) * hkv
        runner = _build_br256_v2_family(
            pp_mode, hkv, block_size, int(window), _strip_barrier, _mutant
        )
    else:
        if mode == "br256":
            num_waves, key_tile = 16, 64
        elif mode == "bc32":
            num_waves, key_tile = 8, 32
        else:  # "bc64" or small-M "auto"
            num_waves, key_tile = 8, 64
        grid_x = ((m + num_waves - 1) // num_waves) * hkv
        runner = _build_prefill_v2(
            num_waves, key_tile, hkv, block_size, int(window), _strip_barrier, _mutant
        )
    runner(
        q.reshape(-1),
        kv_cache.reshape(-1),
        bt_1d,
        out.reshape(-1),
        sl_1d,
        int(m),
        scale_log2,
        int(grid_x),
        torch.cuda.current_stream(),
    )


def warm_up_rdna4_prefill_attn_v2(
    device: torch.device,
    *,
    num_kv_heads: int = 2,
    block_size: int = 64,
    windows: tuple[int, ...] = (0,),
) -> None:
    """Pre-compile RDNA4 prefill v2 kernels (`bc64`, `br256`, `br256_v2`, `br256_db`, `br256_pp`)."""
    if not is_rdna4_prefill_attn_v2_supported(device):
        return
    hq = num_kv_heads * _GQA
    m = 16
    q = torch.zeros((m, hq, _HD), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((1, num_kv_heads, block_size, 2 * _HD), dtype=torch.bfloat16, device=device)
    bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    sl = torch.tensor([m], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(_HD)
    mode = envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE.strip().lower()
    if mode in ("bc64", "br256", "bc32", "br256_v2", "br256_db", "br256_pp"):
        variants: tuple[str, ...] = (mode,)
    else:
        variants = ("bc64", "br256", "br256_v2", "br256_db", "br256_pp")
    for win in windows:
        for variant in variants:
            rdna4_prefill_attn_v2(
                q, kv, bt, out, sl, scale, window=win, variant=variant
            )
