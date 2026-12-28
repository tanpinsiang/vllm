# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL RDNA 3.5 (`gfx1151` Strix Halo) High-TFLOPS Prefill
Attention Kernels (`br256_db`, `br128_db`, `br256_db_bc32`, `br128_v2`) for
GQA `G=16, D=128` BF16 (`page_size in {16, 64}`, HND KV cache layout).

Opt-in behind `VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2=1` (default OFF), with
`VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT` selecting among four zero-spill
pure-FlyDSL structural designs (`0` HIP C++, `0` inline asm, `0` spills,
`0` `s_load_b256`, `0` `v_permlanex16`):

Key `gfx1151` (40 CUs / 20 WGPs, `59.4 TFLOP/s` BF16 WMMA, 128 KiB LDS/WGP)
structural innovations vs shipped HIP prefill (`build_index=456`, `24.1 TF`):
1. **Even/Odd `V^T` LDS Permutation Trick (`gfx11` WMMA Match):**
   On RDNA 3.5 `v_wmma_f32_16x16x16_bf16`, lane `(r=l&15, h=l>>4)` holds
   even keys (`2*e`) for `h=0` and odd keys (`2*e+1`) for `h=1`. Staging `V^T`
   in even-first / odd-second order (`c16 = 2*st + parity`) lets each half
   pack its 8 probabilities with 4 single-op `v_perm_b32` (`trunc_shft`),
   exchange 4 words via `ds_bpermute_b32` (`0` `permlanex16`), and feed
   `P_op` directly into `P@V` WMMA with ZERO de-interleaving VALU and ZERO
   `ds_load_b128` bank conflicts!
2. **SMEM `s_buffer_load_b32` page-table lookups + shared page `rsrc`**
   (`_RSRC_WORD3_GFX11 = 0x31027000`): eliminates per-step VMEM page-table
   stalls across both `page_size=64` and `page_size=16`.
3. **1-op `v_perm_b32` `trunc_shft` BF16 `P` pack (`+0.003904` bias cancelled
   once in epilogue by `0.99729763`) + lazy sub-tile Softmax interleaved
   inside `P@V` WMMAs** + 1-wide double-buffered `ds_load_b128` (hides 16-cyc
   LDS inside 32-cyc `gfx1151` WMMA while saving 16 VGPRs vs 2-wide!).
4. **Four distinct structural pipelines:**
   - **`br256_db`:** 16 waves (`B_r=256`), `B_c=64`, `64 KiB` double-buffered
     K+V LDS, **1 barrier per 64-key step**, 2× higher KV reuse.
   - **`br128_db`:** 8 waves (`B_r=128`), `B_c=64`, `64 KiB` double-buffered
     K+V LDS, **1 barrier per 64-key step**, **2 concurrent WGs/WGP** even at
     `<= 256` VGPRs (zero barrier bubble!) + 512-WG fine causal load-balance.
   - **`br256_db_bc32`:** 16 waves (`B_r=256`), `B_c=32`, `32 KiB` double-
     buffered K+V LDS, `<= 192` VGPRs (**2 concurrent 16-wave WGs/WGP =
     8 w/SIMD** + 2× KV reuse!).
   - **`br128_v2`:** 8 waves (`B_r=128`), `B_c=64`, `32 KiB` split-phase K/V
     LDS (**3 concurrent WGs/WGP = 6 w/SIMD**!).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version

import torch

from vllm import envs
from vllm.platforms import current_platform

try:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, gpu, llvm, scf
    from flydsl.compiler.kernel_function import CompilationContext
    from flydsl.expr import const_expr, range_constexpr
except ImportError:  # pragma: no cover
    flyc = None
    fx = None
    ir = None
    arith = None
    gpu = None
    llvm = None
    scf = None
    CompilationContext = None
    const_expr = None
    range_constexpr = None

_GQA = 16
_HD = 128
_LOG2E = 1.4426950408889634
_MAX_SLACK = 8.0
# Optimal bias-cancelling shift for 1-op `v_perm_b32` BF16 truncation on exp2:
_TRUNC_EXP_SHIFT = 0.003904
_TRUNC_SUM_SCALE = 0.99729763

# Exact RDNA 3 / 3.5 (`gfx1151`) raw buffer resource descriptor word3:
#   DATA_FORMAT=7<<12 | NUM_FORMAT=4<<15 | reserved(1<<24) | OOB_SELECT=3<<28
_RSRC_WORD3_GFX11 = (3 << 28) | (1 << 24) | (4 << 15) | (7 << 12)  # 0x31027000

VALID_VARIANTS = ("br256_db", "br256_db_qs", "br128_db", "br256_db_bc32", "br128_v2")

_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter: list[int] = [0]


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


def reset_cache() -> None:
    _compiled.clear()
    _compile_counter[0] = 0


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


def is_strix_prefill_attn_v2_supported(device: torch.device | None = None) -> bool:
    if not current_platform.is_rocm() or not _has_flydsl():
        return False
    if device is not None and device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(device)
            arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
            return arch == "gfx1151"
        except Exception:
            pass
    try:
        from vllm.platforms.rocm import on_gfx1151

        return bool(on_gfx1151())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Pure Native FlyDSL `gfx1151` MLIR/LLVM Primitives (0 inline asm, 0 b256)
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
        ir.DenseElementsAttr.get_splat(
            _vec(4, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _opaque_zero_v8f32():
    """Runtime-opaque zero `v8f32` guarding upstream LLVM `V_WMMA_twoaddr` bug."""
    z_i = llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.readfirstlane.i32",
        [_raw(fx.Uint32(fx.block_idx.x) >> fx.Uint32(30))],
        [],
        [],
    )
    z_f = llvm.bitcast(_ty("f32"), z_i)
    vec = llvm.mlir_undef(_vec(8, "f32"))
    for i in range_constexpr(8):
        vec = llvm.insertelement(vec, z_f, _i32(i))
    return vec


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
        llvm.call_intrinsic(
            _ty("i32"), "llvm.amdgcn.readfirstlane.i32", [_raw(v)], [], []
        )
    )


def _make_buf_rsrc_from_ptr(ptr_g):
    return llvm.call_intrinsic(
        ir.Type.parse("!llvm.ptr<8>"),
        "llvm.amdgcn.make.buffer.rsrc.p8.p1",
        [ptr_g, _i16(0), _i32(0x7FFFFFFF), _i32(_RSRC_WORD3_GFX11)],
        [],
        [],
    )


def _buf_load_v4_soff(rsrc, voff, soff_imm: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(fx.Int32(voff)), _i32(soff_imm), _i32(0)],
        [],
        [],
    )


def _pack_two_v4_to_v16i16(v_lo, v_hi):
    """Combine two `v4i32` (8+8 BF16s) into `vector<16xi16>` for `gfx1151` WMMA."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(4):
        out = llvm.insertelement(out, llvm.extractelement(v_lo, _i32(i)), _i32(i))
        out = llvm.insertelement(out, llvm.extractelement(v_hi, _i32(i)), _i32(4 + i))
    return llvm.bitcast(_vec(16, "i16"), out)


def _wmma_bf16_g11(a_v16i16, b_v16i16, c_v8f32):
    """Native `gfx1151` wave32 `v_wmma_f32_16x16x16_bf16`."""
    return fx.rocdl.wmma_f32_16x16x16_bf16_(_vec(8, "f32"), a_v16i16, b_v16i16, c_v8f32)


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
        llvm.call_intrinsic(
            _ty("f32"), "llvm.fma.f32", [_raw(a), _raw(b), _raw(c)], [], []
        )
    )


def _fmax(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_maxnum(_raw(a), _raw(b)))


def _bperm_i32(val_i32, peer_byte_addr: fx.Int32):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.ds.bpermute",
        [_raw(peer_byte_addr), _raw(val_i32)],
        [],
        [],
    )


def _xhalf_f32(x: fx.Float32, peer_byte_addr: fx.Int32) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(x))
    return fx.Float32(llvm.bitcast(_ty("f32"), _bperm_i32(bits, peer_byte_addr)))


def _exchange_v4_to_p_op(my_v4, is_odd_half_i1, peer_byte_addr: fx.Int32):
    """Build `gfx1151` `<16 x i16>` `P_op` = `[even_8_probs, odd_8_probs]` in both halves!

    Lane `r` (`h=0`) holds even keys `[p0,p2,...,p14]` in `my_v4`;
    Lane `r+16` (`h=1`) holds odd keys `[p1,p3,...,p15]` in `my_v4`.
    4x `ds_bpermute_b32` (0 `permlanex16`, 0 LDS!) builds identical 16-key
    even-then-odd `P_op` matching our even-then-odd `V^T` LDS layout!
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for j in range_constexpr(4):
        m_w = llvm.extractelement(my_v4, _i32(j))
        p_w = _bperm_i32(m_w, peer_byte_addr)
        ev_w = arith.select(_raw(is_odd_half_i1), p_w, m_w)
        od_w = arith.select(_raw(is_odd_half_i1), m_w, p_w)
        out = llvm.insertelement(out, ev_w, _i32(j))
        out = llvm.insertelement(out, od_w, _i32(4 + j))
    return llvm.bitcast(_vec(16, "i16"), out)


def _ballot_i32(cond_i1) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(
            _ty("i32"), "llvm.amdgcn.ballot.i32", [_raw(cond_i1)], [], []
        )
    )


def _wg_barrier(_strip: bool) -> None:
    if const_expr(not _strip):
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _wait_vmcnt_0() -> None:
    fx.rocdl.s_waitcnt(vmcnt=0)


def _sched_barrier(mask: int = 0) -> None:
    llvm.call_intrinsic(None, "llvm.amdgcn.sched.barrier", [_i32(mask)], [], [])


def _sched_group(mask: int, size: int, sync_id: int = 0) -> None:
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


def _lds_store_i32(lds_base_ptr, byte_off, val_i32, imm_off: int = 0):
    p = _gep32(lds_base_ptr, byte_off)
    if imm_off != 0:
        p = _gep32(p, imm_off)
    llvm.store(_raw(val_i32), p, alignment=4)


def _lds_store_i16(lds_base_ptr, byte_off, val_i16, imm_off: int = 0):
    p = _gep32(lds_base_ptr, byte_off)
    if imm_off != 0:
        p = _gep32(p, imm_off)
    llvm.store(val_i16, p, alignment=2)


def _make_bt_smem_buf(bt_t):
    bt_view = fx.rocdl.make_buffer_tensor(
        fx.make_view(fx.get_iter(bt_t), fx.make_layout(0xFFFFFFFF, 1))
    )
    return fx.get_iter(bt_view)


def _sload_page_id(bt_buf, l_page: fx.Int32) -> fx.Int32:
    return fx.Int32(fx.rocdl.s_buffer_load(bt_buf, _readfirstlane(l_page), count=1))


def _make_rsrc_for_page(
    kv_p, kv_head_off_64: fx.Int64, page_stride_bytes: int, page_id: fx.Int32
):
    pg_off_64 = (
        fx.Int64(_raw(_readfirstlane(page_id))) * fx.Int64(page_stride_bytes)
        + kv_head_off_64
    )
    return _make_buf_rsrc_from_ptr(_gep64(kv_p, pg_off_64))


# ---------------------------------------------------------------------------
# Unified Zero-Spill Strix Halo (`gfx1151`) Prefill Attention Builder
#   - `br256_db`      : 16 waves (B_r=256), B_c=64, 64 KiB double-buf, 1 bar/step
#   - `br128_db`      :  8 waves (B_r=128), B_c=64, 64 KiB double-buf, 1 bar/step (2 WG/WGP!)
#   - `br256_db_bc32` : 16 waves (B_r=256), B_c=32, 32 KiB double-buf, 1 bar/step (2 WG/WGP!)
#   - `br128_v2`      :  8 waves (B_r=128), B_c=64, 32 KiB split-phase (3 WG/WGP!)
# ---------------------------------------------------------------------------


@functools.cache
def _build_strix_prefill_v2(
    variant: str,
    num_kv_heads: int,
    block_size: int,
    window: int,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int | None]:
    assert variant in VALID_VARIANTS, f"Unknown variant: {variant!r}"
    assert num_kv_heads in (1, 2)
    assert block_size in (16, 64)

    is_db = variant != "br128_v2"
    q_stream = variant in ("br256_db_qs", "br128_v2")
    num_waves = 16 if variant in ("br256_db", "br256_db_qs", "br256_db_bc32") else 8
    key_tile = 32 if variant == "br256_db_bc32" else 64
    threads = num_waves * 32
    tok_shift = 4 if num_waves == 16 else 3
    key_shift = 5 if key_tile == 32 else 6
    sub_tiles = key_tile // 16  # 4 for bc64, 2 for bc32
    keys_per_wave = key_tile // num_waves  # 8 (br128_bc64), 4 (br256_bc64), 2 (br256_bc32)
    kpw_shift = {2: 1, 4: 2, 8: 3}[keys_per_wave]
    loads_per_thr = keys_per_wave // 2  # 4, 2, or 1

    num_q_heads = num_kv_heads * _GQA
    has_window = window > 0
    page_stride_bytes = num_kv_heads * block_size * 512
    head_stride_bytes = block_size * 512
    page_shift = 6 if block_size == 64 else 4
    page_mask = block_size - 1

    # LDS geometry:
    #   Each slot holds `K_lds (key_tile * 256 B)` + `VT_lds (key_tile * 256 B)`:
    #     - bc64: 16 KiB K + 16 KiB VT = 32 KiB/slot -> 64 KiB (db) or 32 KiB (v2)
    #     - bc32:  8 KiB K +  8 KiB VT = 16 KiB/slot -> 32 KiB (db)
    VT_REL_BASE = key_tile * 256
    SLOT_STRIDE = 2 * VT_REL_BASE
    LDS_BYTES = (2 * SLOT_STRIDE) if is_db else SLOT_STRIDE
    assert LDS_BYTES <= 64 * 1024
    LDS_I32 = LDS_BYTES // 4

    # `br256_db_qs` targets `<= 192` VGPRs (`waves_per_eu=8` -> 2 concurrent
    # 16-wave WGs/WGP = 32 waves/WGP with 0 spills!).
    wpe_hint = 8 if variant == "br256_db_qs" else None

    win_tag = f"w{window}" if has_window else "full"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_strix_pf_{variant}_hkv{num_kv_heads}_bs{block_size}_{win_tag}"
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
        bt_buf = _make_bt_smem_buf(bt_t)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_I32, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = _readfirstlane(tid >> i32(5))
        r = lane & i32(15)
        h = lane >> i32(4)
        is_odd_h = h != i32(0)

        def _peer_bperm() -> fx.Int32:
            return (lane ^ i32(16)) << i32(2)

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

        wg_first_tok = tile << i32(tok_shift)
        wg_last_tok_raw = wg_first_tok + i32(num_waves - 1)
        wg_last_tok = (wg_last_tok_raw < num_tokens).select(
            wg_last_tok_raw, num_tokens - i32(1)
        )
        wg_last_key = context + wg_last_tok
        wg_min_last_key = context + wg_first_tok

        def _q_tok() -> fx.Int32:
            return _readfirstlane(wg_first_tok + wave)

        def _q_tok_safe() -> fx.Int32:
            qt = _q_tok()
            return (qt < num_tokens).select(qt, num_tokens - i32(1))

        def _row_last_key() -> fx.Int32:
            return context + _q_tok_safe()

        if const_expr(has_window):
            w_first_raw = context + wg_first_tok - i32(window - 1)
            wg_first_key = (w_first_raw > i32(0)).select(w_first_raw, i32(0))
            key_begin = wg_first_key & i32(-key_tile)
            w_max_first_raw = wg_last_key - i32(window - 1)
            wg_max_first_key = (w_max_first_raw > i32(0)).select(
                w_max_first_raw, i32(0)
            )
        else:
            wg_first_key = i32(0)
            key_begin = i32(0)
            wg_max_first_key = i32(0)

        def _row_first_key() -> fx.Int32:
            if const_expr(has_window):
                rf = _row_last_key() - i32(window - 1)
                return (rf > i32(0)).select(rf, i32(0))
            return i32(0)

        steps_end = wg_last_key + i32(1)
        n_steps = (steps_end - key_begin + i32(key_tile - 1)) >> i32(key_shift)

        if const_expr(not has_window):
            s_fast_start = i32(0)
            fast_raw = (wg_min_last_key + i32(1) - key_begin) >> i32(key_shift)
            n_fast = (fast_raw > i32(0)).select(fast_raw, i32(0))
            n_fast = (n_fast < n_steps).select(n_fast, n_steps)
        else:
            # 3-phase SWA interior bounds: step s covers
            # `[key_begin + s*key_tile, key_begin + (s+1)*key_tile - 1]`.
            # Unmasked & strictly in-bounds for ALL waves iff:
            #   key_begin + s*key_tile >= wg_max_first_key (left window)
            #   key_begin + (s+1)*key_tile <= wg_min_last_key + 1 (right causal)
            fs_raw = (
                wg_max_first_key - key_begin + i32(key_tile - 1)
            ) >> i32(key_shift)
            s_fast_start = (fs_raw > i32(0)).select(fs_raw, i32(0))
            s_fast_start = (s_fast_start < n_steps).select(s_fast_start, n_steps)
            fe_raw = (wg_min_last_key + i32(1) - key_begin) >> i32(key_shift)
            s_fast_end = (fe_raw > s_fast_start).select(fe_raw, s_fast_start)
            s_fast_end = (s_fast_end < n_steps).select(s_fast_end, n_steps)
            n_fast = s_fast_end - s_fast_start

        # Q operands: either pinned in 64 VGPRs (`q_stream=False`) OR streamed
        # per-`c` from L0/L1 cache via raw buffer rsrc (`q_stream=True`, frees
        # 56 VGPRs -> `<= 192` VGPRs = 2 concurrent 16-wave WGs/WGP!).
        q_row_base_64 = (
            i64(_raw(_q_tok_safe())) * i64(num_q_heads)
            + i64(_raw((kv_head << i32(4)) + r))
        ) * i64(256)
        if const_expr(q_stream):
            q_wave_base_64 = (
                i64(_raw(_q_tok_safe())) * i64(num_q_heads) + i64(_raw(kv_head << i32(4)))
            ) * i64(256)
            q_rsrc = _make_buf_rsrc_from_ptr(_gep64(q_p, q_wave_base_64))
            q_voff = r << i32(8)
            q_op = None
        else:
            q_rsrc = None
            q_voff = None
            q_op = []
            for c in range_constexpr(8):
                off0 = q_row_base_64 + i64(c * 32)
                q0 = llvm.load(_vec(4, "i32"), _gep64(q_p, off0), alignment=16)
                q1 = llvm.load(_vec(4, "i32"), _gep64(q_p, off0 + i64(16)), alignment=16)
                q_op.append(_pack_two_v4_to_v16i16(q0, q1))
            _wait_vmcnt_0()

        def _load_q_c(c: int):
            q0 = _buf_load_v4_soff(q_rsrc, q_voff, c * 32)
            q1 = _buf_load_v4_soff(q_rsrc, q_voff, c * 32 + 16)
            return _pack_two_v4_to_v16i16(q0, q1)

        # 2-VGPR ultra-compact LDS read base offsets (`0` bank conflicts!):
        #   - K_lds: `k_rd_ev = (r << 8) + ((r & 7) << 4)`
        #     XOR bits `4..6` with `(2*(c&3) + sub) << 4` + imm `(128 if c>=4 else 0) + st*4096`
        #   - VT_lds (bc64, row=128B): `vt_rd_ev = (r << 7) + (((r & 7) ^ (r >> 3)) << 4)`
        #     XOR bits `4..6` with `((2*st + parity) ^ ((2*j) & 7)) << 4` + imm `j*2048`
        #   - VT_lds (bc32, row=64B):  `vt_rd_ev = (r << 6) + ((((r >> 1) & 3) ^ (r >> 3)) << 4)`
        #     XOR bits `4..5` with `((2*st + parity) ^ ((2*j) & 3)) << 4` + imm `j*1024`
        k_rd_ev = (r << i32(8)) + ((r & i32(7)) << i32(4))
        if const_expr(key_tile == 64):
            vt_rd_ev = (r << i32(7)) + (((r & i32(7)) ^ (r >> i32(3))) << i32(4))
        else:
            vt_rd_ev = (r << i32(6)) + ((((r >> i32(1)) & i32(3)) ^ (r >> i32(3))) << i32(4))

        kv_head_off_64 = i64(_raw(kv_head)) * i64(head_stride_bytes)

        # Page lookup: when `block_size == 64`, all 64 keys in a step lie in ONE page!
        # When `block_size == 16`, keys `wave * keys_per_wave .. +keys_per_wave - 1`
        # always lie inside a single 16-token page (since `keys_per_wave <= 8`!).
        def _lpage_for(key_start: fx.Int32) -> fx.Int32:
            return _readfirstlane((key_start + (wave << i32(kpw_shift))) >> i32(page_shift))

        def _issue_k_from_rsrc(rsrc, ks: fx.Int32):
            k_in_pg = (
                ((ks + (wave << i32(kpw_shift))) & i32(page_mask))
                if const_expr(key_tile < block_size)
                else ((wave << i32(kpw_shift)) & i32(page_mask))
            )
            wave_k_in_pg_b = k_in_pg << i32(9)
            k_voff = (
                wave_k_in_pg_b + ((lane >> i32(4)) << i32(9)) + ((lane & i32(15)) << i32(4))
            )
            return [
                _buf_load_v4_soff(rsrc, k_voff, ri * 1024)
                for ri in range_constexpr(loads_per_thr)
            ]

        def _issue_v_from_rsrc(rsrc, ks: fx.Int32):
            # SAME parity-grouped addressing as K (+256 B):
            #   k_sub=0 loads EVEN keys (0, 2, 4, 6); k_sub=1 loads ODD keys (1, 3, 5, 7)!
            k_in_pg = (
                ((ks + (wave << i32(kpw_shift))) & i32(page_mask))
                if const_expr(key_tile < block_size)
                else ((wave << i32(kpw_shift)) & i32(page_mask))
            )
            wave_k_in_pg_b = k_in_pg << i32(9)
            v_voff = (
                wave_k_in_pg_b
                + i32(256)
                + ((lane >> i32(4)) << i32(9))
                + ((lane & i32(15)) << i32(4))
            )
            return [
                _buf_load_v4_soff(rsrc, v_voff, ri * 1024)
                for ri in range_constexpr(loads_per_thr)
            ]

        def _issue_kv_edge(key_start: fx.Int32, is_v: bool):
            w_k = wave << i32(kpw_shift)
            col_blk = lane & i32(15)
            k_sub = lane >> i32(4)
            col_b = (i32(256) if const_expr(is_v) else i32(0)) + (col_blk << i32(4))
            z4 = _zero_v4i32()
            out_v = []
            for ri in range_constexpr(loads_per_thr):
                k_abs = key_start + w_k + i32(ri * 2) + k_sub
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

        def _stage_k(k_regs, slot: int):
            s_imm = slot * SLOT_STRIDE
            w_k = wave << i32(kpw_shift)
            col_blk = lane & i32(15)
            k_sub = lane >> i32(4)
            for ri in range_constexpr(loads_per_thr):
                k_loc = w_k + i32(ri * 2) + k_sub
                swiz_c = col_blk ^ (k_loc & i32(7))
                _lds_store_v4(
                    lds_ptr, (k_loc << i32(8)) + (swiz_c << i32(4)), k_regs[ri], s_imm
                )

        def _stage_v(v_regs, slot: int):
            """Transpose V into Even-first / Odd-second XOR-swizzled `VT_lds`!"""
            vt_imm = slot * SLOT_STRIDE + VT_REL_BASE
            col_blk = lane & i32(15)
            k_sub = lane >> i32(4)  # 0 = even keys, 1 = odd keys!
            v_d_base = col_blk << i32(3)

            if const_expr(key_tile == 64):
                # `loads_per_thr` is 2 (br256) or 4 (br128) -> pairs of same-parity keys!
                n_pairs_v = loads_per_thr // 2
                st_w = wave >> i32(2 if num_waves == 16 else 1)
                c16 = (st_w << i32(1)) | k_sub  # 0..7
                c_xor_col = c16 ^ (col_blk & i32(7))
                for p in range_constexpr(n_pairs_v):
                    v0_reg = v_regs[2 * p]
                    v1_reg = v_regs[2 * p + 1]
                    if const_expr(num_waves == 16):
                        w_loc = wave & i32(3)
                    else:
                        w_loc = ((wave & i32(1)) << i32(1)) + i32(p)
                    dw_b = w_loc << i32(2)
                    for dp in range_constexpr(4):
                        a0 = llvm.extractelement(v0_reg, _i32(dp))
                        a1 = llvm.extractelement(v1_reg, _i32(dp))
                        off0 = (
                            ((v_d_base + i32(2 * dp)) << i32(7))
                            + ((c_xor_col ^ i32(2 * dp)) << i32(4))
                            + dw_b
                        )
                        _lds_store_i32(
                            lds_ptr, off0, _perm_b32(a1, a0, 0x05040100), vt_imm
                        )
                        off1 = (
                            ((v_d_base + i32(2 * dp + 1)) << i32(7))
                            + ((c_xor_col ^ i32(2 * dp + 1)) << i32(4))
                            + dw_b
                        )
                        _lds_store_i32(
                            lds_ptr, off1, _perm_b32(a1, a0, 0x07060302), vt_imm
                        )
            else:
                # `br256_db_bc32`: `loads_per_thr == 1`, `k_loc = 2*wave + k_sub`
                st_w = wave >> i32(3)  # 0..1
                slot_in_half = wave & i32(7)  # 0..7 -> 2-byte offset inside 16B chunk
                c16 = (st_w << i32(1)) | k_sub  # 0..3
                c_xor_col = c16 ^ (col_blk & i32(3))
                v_i16 = llvm.bitcast(_vec(8, "i16"), v_regs[0])
                hb = slot_in_half << i32(1)
                for e in range_constexpr(8):
                    d_idx = v_d_base + i32(e)
                    swiz = c_xor_col ^ i32(e >> 1)
                    off = (d_idx << i32(6)) + (swiz << i32(4)) + hb
                    _lds_store_i16(
                        lds_ptr, off, llvm.extractelement(v_i16, _i32(e)), vt_imm
                    )

        def _load_k_op(slot: int, st: int, c: int):
            s_base = slot * SLOT_STRIDE + st * 4096 + (128 if c >= 4 else 0)
            m0 = (2 * (c & 3)) << 4
            m1 = (2 * (c & 3) + 1) << 4
            off0 = k_rd_ev if m0 == 0 else (k_rd_ev ^ i32(m0))
            off1 = k_rd_ev ^ i32(m1)
            k0 = _lds_load_v4(lds_ptr, off0, s_base)
            k1 = _lds_load_v4(lds_ptr, off1, s_base)
            return _pack_two_v4_to_v16i16(k0, k1)

        def _load_v_op(slot: int, st: int, j: int):
            if const_expr(key_tile == 64):
                vt_base = slot * SLOT_STRIDE + VT_REL_BASE + j * 2048
                m_ev = ((2 * st) ^ ((2 * j) & 7)) << 4
                m_od = ((2 * st + 1) ^ ((2 * j) & 7)) << 4
            else:
                vt_base = slot * SLOT_STRIDE + VT_REL_BASE + j * 1024
                m_ev = ((2 * st) ^ ((2 * j) & 3)) << 4
                m_od = ((2 * st + 1) ^ ((2 * j) & 3)) << 4
            off0 = vt_rd_ev if m_ev == 0 else (vt_rd_ev ^ i32(m_ev))
            off1 = vt_rd_ev if m_od == 0 else (vt_rd_ev ^ i32(m_od))
            v_ev = _lds_load_v4(lds_ptr, off0, vt_base)
            v_od = _lds_load_v4(lds_ptr, off1, vt_base)
            return _pack_two_v4_to_v16i16(v_ev, v_od)

        def _compute_qk_pipelined(slot: int):
            """1-wide double-buffered `ds_load_b128` Q@K^T (hides 16-cyc LDS in 32-cyc WMMA!)."""
            s_vecs = [_opaque_zero_v8f32() for _ in range_constexpr(sub_tiles)]
            total_ops = 8 * sub_tiles

            def _idx_to_sc(idx: int):
                if const_expr(sub_tiles == 4):
                    return idx >> 2, idx & 3
                return idx >> 1, idx & 1

            c0, st0 = _idx_to_sc(0)
            c1, st1 = _idx_to_sc(1)
            k_cur = _load_k_op(slot, st0, c0)
            k_nxt = _load_k_op(slot, st1, c1)
            if const_expr(q_stream):
                q_cur = _load_q_c(0)
                q_nxt = _load_q_c(1)
            _sched_group(0x0100, 4, 0)
            for idx in range_constexpr(total_ops):
                c_i, st_i = _idx_to_sc(idx)
                q_use = q_cur if const_expr(q_stream) else q_op[c_i]
                s_vecs[st_i] = _wmma_bf16_g11(k_cur, q_use, s_vecs[st_i])
                _sched_group(0x0008, 1, 0)
                k_cur = k_nxt
                if const_expr(idx + 2 < total_ops):
                    cn, stn = _idx_to_sc(idx + 2)
                    k_nxt = _load_k_op(slot, stn, cn)
                    _sched_group(0x0100, 2, 0)
                if const_expr(q_stream and st_i == sub_tiles - 1 and c_i < 7):
                    q_cur = q_nxt
                    if const_expr(c_i + 2 < 8):
                        q_nxt = _load_q_c(c_i + 2)
            return s_vecs

        def _softmax_head(
            s_vecs,
            o_vecs,
            run_max: fx.Float32,
            key_start: fx.Int32,
            is_fast: bool,
        ):
            """Mask (if edge), rowmax, lazy O-rescale, and pack ONLY `p_ops[0]`."""
            neg_inf = _neg_inf_f32()
            scores = []
            tile_max = neg_inf
            for st in range_constexpr(sub_tiles):
                st_s = []
                # `gfx1151` WMMA layout: lane `(r, h)` element `e` owns key `16*st + 2*e + h`!
                base_k = key_start + i32(st * 16) + h
                for e in range_constexpr(8):
                    sv = f32(llvm.extractelement(s_vecs[st], _i32(e)))
                    if const_expr(not is_fast and not skip_causal_mut):
                        k_pos = base_k + i32(2 * e)
                        if const_expr(has_window):
                            in_b = (k_pos <= _row_last_key()) & (
                                k_pos >= _row_first_key()
                            )
                        else:
                            in_b = k_pos <= _row_last_key()
                        sv = in_b.select(sv, neg_inf)
                    st_s.append(sv)
                    tile_max = _fmax(tile_max, sv)
                scores.append(st_s)

            tile_max = _fmax(tile_max, _xhalf_f32(tile_max, _peer_bperm())) * scale_log2
            move_max = tile_max > (run_max + f32(_MAX_SLACK))
            new_max = move_max.select(tile_max, run_max)
            safe_max = (new_max == neg_inf).select(f32(0.0), new_max)
            rescale = _exp2(run_max - safe_max)
            need_resc = _ballot_i32(rescale != f32(1.0)) != i32(0)

            o_rescaled_if = scf.IfOp(
                _raw(need_resc), [_vec(8, "f32")] * 8, has_else=True
            )
            with ir.InsertionPoint(o_rescaled_if.then_block):
                scf.YieldOp(
                    [_scale_v8f32(o_vecs[j], rescale) for j in range_constexpr(8)]
                )
            with ir.InsertionPoint(o_rescaled_if.else_block):
                scf.YieldOp(o_vecs)
            o_vecs = [o_rescaled_if.results[j] for j in range_constexpr(8)]

            neg_safe_sh = f32(_TRUNC_EXP_SHIFT) - safe_max
            p0_my = llvm.mlir_undef(_vec(4, "i32"))
            sum0 = f32(0.0)
            for j in range_constexpr(4):
                pr0 = _exp2(_fma(scores[0][2 * j], scale_log2, neg_safe_sh))
                pr1 = _exp2(_fma(scores[0][2 * j + 1], scale_log2, neg_safe_sh))
                sum0 = sum0 + pr0 + pr1
                w = _perm_b32(
                    llvm.bitcast(_ty("i32"), _raw(pr1)),
                    llvm.bitcast(_ty("i32"), _raw(pr0)),
                    0x07060302,
                )
                p0_my = llvm.insertelement(p0_my, w, _i32(j))
            p0_op = _exchange_v4_to_p_op(p0_my, is_odd_h, _peer_bperm())
            return scores, o_vecs, new_max, rescale, neg_safe_sh, p0_op, sum0

        def _compute_pv_pipelined(
            slot: int,
            o_vecs_in,
            scores,
            neg_safe_sh: fx.Float32,
            p0_op,
            sum0: fx.Float32,
            run_sum: fx.Float32,
            rescale: fx.Float32,
        ):
            """1-wide pipelined `ds_load_b128` P@V + interleaved lazy `p_ops[1..sub_tiles-1]`!"""
            o_vecs = list(o_vecs_in)
            total_ops = sub_tiles * 8
            pb = _peer_bperm()

            v_cur = _load_v_op(slot, 0, 0)
            v_nxt = _load_v_op(slot, 0, 1)
            _sched_group(0x0100, 4, 0)

            p_cur = p0_op
            tile_sum = sum0
            p_nxt_my = None
            for idx in range_constexpr(total_ops):
                st = idx >> 3
                j = idx & 7

                # Interleave 1 pair of `fma + exp2 + perm` on `j in {0, 2, 4, 6}`
                # (hides 1/4-rate TRANS `v_exp_f32` inside 32-cycle `P@V` WMMAs!).
                if const_expr(st + 1 < sub_tiles and j == 0):
                    p_nxt_my = llvm.mlir_undef(_vec(4, "i32"))
                if const_expr(st + 1 < sub_tiles and (j & 1) == 0):
                    pair = j >> 1
                    pr0 = _exp2(_fma(scores[st + 1][2 * pair], scale_log2, neg_safe_sh))
                    pr1 = _exp2(
                        _fma(scores[st + 1][2 * pair + 1], scale_log2, neg_safe_sh)
                    )
                    tile_sum = tile_sum + pr0 + pr1
                    w = _perm_b32(
                        llvm.bitcast(_ty("i32"), _raw(pr1)),
                        llvm.bitcast(_ty("i32"), _raw(pr0)),
                        0x07060302,
                    )
                    p_nxt_my = llvm.insertelement(p_nxt_my, w, _i32(pair))

                o_vecs[j] = _wmma_bf16_g11(v_cur, p_cur, o_vecs[j])
                _sched_group(0x0008, 1, 0)
                v_cur = v_nxt
                if const_expr(idx + 2 < total_ops):
                    n_idx = idx + 2
                    v_nxt = _load_v_op(slot, n_idx >> 3, n_idx & 7)
                    _sched_group(0x0100, 2, 0)
                if const_expr(st + 1 < sub_tiles and j == 7):
                    p_cur = _exchange_v4_to_p_op(p_nxt_my, is_odd_h, pb)

            new_sum = run_sum * rescale + tile_sum + _xhalf_f32(tile_sum, pb)
            return o_vecs, new_sum

        init_state = [_opaque_zero_v8f32() for _ in range_constexpr(8)] + [
            _raw(_neg_inf_f32()),
            _raw(f32(0.0)),
        ]

        # ===================================================================
        # PIPELINE 1: Double-Buffered K+V LDS (`br256_db`, `br128_db`, `br256_db_bc32`)
        #   ONLY 1 `s_barrier` per `key_tile`-key step!
        #   For `has_window`: 3-phase loop (`0..s_fast_start` left-edge ->
        #   `n_pairs` 1-bar DB fast interior -> `edge_start..n_steps` right-edge)!
        # ===================================================================
        if const_expr(is_db):
            np_raw = (n_fast - i32(1)) >> i32(1)
            n_pairs = (np_raw > i32(0)).select(np_raw, i32(0))
            edge_start = s_fast_start + (n_pairs << i32(1))

            # Prologue: stage K[0] + V[0] into slot 0, then 1 barrier!
            p_if = scf.IfOp(_raw(n_steps > i32(0)), [], has_else=False)
            with ir.InsertionPoint(p_if.then_block):
                first_fast = (
                    (n_fast > i32(0))
                    if const_expr(not has_window)
                    else ((s_fast_start == i32(0)) & (n_fast > i32(0)))
                )
                ff_if = scf.IfOp(_raw(first_fast), [], has_else=True)
                with ir.InsertionPoint(ff_if.then_block):
                    pg0 = _sload_page_id(bt_buf, _lpage_for(key_begin))
                    rsrc0 = _make_rsrc_for_page(
                        kv_p, kv_head_off_64, page_stride_bytes, pg0
                    )
                    k0 = _issue_k_from_rsrc(rsrc0, key_begin)
                    v0 = _issue_v_from_rsrc(rsrc0, key_begin)
                    _stage_k(k0, 0)
                    _stage_v(v0, 0)
                    scf.YieldOp([])
                with ir.InsertionPoint(ff_if.else_block):
                    k0 = _issue_kv_edge(key_begin, False)
                    v0 = _issue_kv_edge(key_begin, True)
                    _stage_k(k0, 0)
                    _stage_v(v0, 0)
                    scf.YieldOp([])
                _wg_barrier(_strip_barrier)
                scf.YieldOp([])

            def _db_edge_step(s_i32: fx.Int32, o_cur, rm_cur: fx.Float32, rs_cur: fx.Float32):
                ks = key_begin + (s_i32 << i32(key_shift))
                s_vecs = _compute_qk_pipelined(0)
                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, False
                )
                _sched_barrier(0)
                o_nxt, rs_nxt = _compute_pv_pipelined(
                    0, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                nxt_s = s_i32 + i32(1)
                nx_if = scf.IfOp(_raw(nxt_s < n_steps), [], has_else=False)
                with ir.InsertionPoint(nx_if.then_block):
                    nxt_ks = key_begin + (nxt_s << i32(key_shift))
                    kn = _issue_kv_edge(nxt_ks, False)
                    vn = _issue_kv_edge(nxt_ks, True)
                    _wg_barrier(_strip_barrier)
                    _stage_k(kn, 0)
                    _stage_v(vn, 0)
                    _wg_barrier(_strip_barrier)
                    scf.YieldOp([])
                return o_nxt, rm_nxt, rs_nxt

            def _db_half_step(
                ks: fx.Int32,
                o_cur,
                rm_cur: fx.Float32,
                rs_cur: fx.Float32,
                cur_slot: int,
                nxt_slot: int,
            ):
                ks_nxt = ks + i32(key_tile)
                pg_nxt = _sload_page_id(bt_buf, _lpage_for(ks_nxt))
                rsrc_nxt = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_nxt
                )
                k_nxt = _issue_k_from_rsrc(rsrc_nxt, ks_nxt)

                s_vecs = _compute_qk_pipelined(cur_slot)
                # Disjoint `nxt_slot.K` -> stage BEFORE Softmax so `k_nxt` dies -> 0 spills!
                _stage_k(k_nxt, nxt_slot)

                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, True
                )
                _sched_barrier(0)
                v_nxt = _issue_v_from_rsrc(rsrc_nxt, ks_nxt)
                o_nxt, rs_nxt = _compute_pv_pipelined(
                    cur_slot, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                _stage_v(v_nxt, nxt_slot)
                # ONLY ONE BARRIER PER STEP!
                _wg_barrier(_strip_barrier)
                return o_nxt, rm_nxt, rs_nxt

            # Phase 0 (SWA left-edge): 0..s_fast_start-1, leaves step `s_fast_start` in slot 0!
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
                    o_nxt, rm_nxt, rs_nxt = _db_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                    scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
                pre_fast_state = [for0.results[k] for k in range_constexpr(10)]
            else:
                pre_fast_state = init_state

            # Phase 1: 1-barrier DB fast interior pairs (`s_fast_start .. edge_start - 1`)
            lb1 = arith.index_cast(ir.IndexType.get(), _i32(0))
            ub1 = arith.index_cast(ir.IndexType.get(), _raw(n_pairs))
            st1 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for1 = scf.ForOp(lb1, ub1, st1, pre_fast_state)
            with ir.InsertionPoint(for1.body):
                p_i32 = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
                o_cur = [for1.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for1.inner_iter_args[8])
                rs_cur = f32(for1.inner_iter_args[9])
                s0 = (
                    (p_i32 << i32(1))
                    if const_expr(not has_window)
                    else (s_fast_start + (p_i32 << i32(1)))
                )
                ks0 = key_begin + (s0 << i32(key_shift))
                o_mid, rm_mid, rs_mid = _db_half_step(
                    ks0, o_cur, rm_cur, rs_cur, 0, 1
                )
                o_nxt, rm_nxt, rs_nxt = _db_half_step(
                    ks0 + i32(key_tile), o_mid, rm_mid, rs_mid, 1, 0
                )
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
            mid_state = [for1.results[k] for k in range_constexpr(10)]

            # Phase 2: right-edge / causal loop (`edge_start .. n_steps - 1`, slot 0 ready!)
            lb2 = arith.index_cast(ir.IndexType.get(), _raw(edge_start))
            ub2 = arith.index_cast(ir.IndexType.get(), _raw(n_steps))
            st2 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for2 = scf.ForOp(lb2, ub2, st2, mid_state)
            with ir.InsertionPoint(for2.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for2.induction_variable))
                o_cur = [for2.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for2.inner_iter_args[8])
                rs_cur = f32(for2.inner_iter_args[9])
                o_nxt, rm_nxt, rs_nxt = _db_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])

            final_o = [for2.results[j] for j in range_constexpr(8)]
            final_sum = f32(for2.results[9])

        # ===================================================================
        # PIPELINE 2: Split-Phase 32 KiB LDS (`br128_v2` -> 3 concurrent WGs/WGP!)
        # ===================================================================
        else:
            fi_raw = n_fast - i32(1)
            n_fast_inner = (fi_raw > i32(0)).select(fi_raw, i32(0))
            right_edge_start = s_fast_start + n_fast_inner

            p_if = scf.IfOp(_raw(n_steps > i32(0)), [_ty("i32")], has_else=True)
            with ir.InsertionPoint(p_if.then_block):
                first_fast = (
                    (n_fast > i32(0))
                    if const_expr(not has_window)
                    else ((s_fast_start == i32(0)) & (n_fast > i32(0)))
                )
                ff_if = scf.IfOp(_raw(first_fast), [_ty("i32")], has_else=True)
                with ir.InsertionPoint(ff_if.then_block):
                    pg0 = _sload_page_id(bt_buf, _lpage_for(key_begin))
                    rsrc0 = _make_rsrc_for_page(
                        kv_p, kv_head_off_64, page_stride_bytes, pg0
                    )
                    _stage_k(_issue_k_from_rsrc(rsrc0, key_begin), 0)
                    scf.YieldOp([_raw(pg0)])
                with ir.InsertionPoint(ff_if.else_block):
                    _stage_k(_issue_kv_edge(key_begin, False), 0)
                    scf.YieldOp([_i32(0)])
                scf.YieldOp([ff_if.results[0]])
            with ir.InsertionPoint(p_if.else_block):
                scf.YieldOp([_i32(0)])
            pg_init = p_if.results[0]

            def _sp_edge_step(s_i32: fx.Int32, o_cur, rm_cur: fx.Float32, rs_cur: fx.Float32):
                ks = key_begin + (s_i32 << i32(key_shift))
                v_regs = _issue_kv_edge(ks, True)
                _wg_barrier(_strip_barrier)

                s_vecs = _compute_qk_pipelined(0)
                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, False
                )
                _stage_v(v_regs, 0)

                nxt_s = s_i32 + i32(1)
                kn_if = scf.IfOp(
                    _raw(nxt_s < n_steps),
                    [_vec(4, "i32")] * loads_per_thr,
                    has_else=True,
                )
                with ir.InsertionPoint(kn_if.then_block):
                    scf.YieldOp(
                        _issue_kv_edge(key_begin + (nxt_s << i32(key_shift)), False)
                    )
                with ir.InsertionPoint(kn_if.else_block):
                    scf.YieldOp([_zero_v4i32() for _ in range_constexpr(loads_per_thr)])
                k_nxt = [kn_if.results[i] for i in range_constexpr(loads_per_thr)]
                _wg_barrier(_strip_barrier)

                o_nxt, rs_nxt = _compute_pv_pipelined(
                    0, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                st_if = scf.IfOp(_raw(nxt_s < n_steps), [], has_else=False)
                with ir.InsertionPoint(st_if.then_block):
                    _stage_k(k_nxt, 0)
                    scf.YieldOp([])
                return o_nxt, rm_nxt, rs_nxt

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
                    o_nxt, rm_nxt, rs_nxt = _sp_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                    scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
                pre_fast_state = [for0.results[k] for k in range_constexpr(10)]

                pg_if = scf.IfOp(_raw(n_fast_inner > i32(0)), [_ty("i32")], has_else=True)
                with ir.InsertionPoint(pg_if.then_block):
                    ks_fs = key_begin + (s_fast_start << i32(key_shift))
                    scf.YieldOp([_raw(_sload_page_id(bt_buf, _lpage_for(ks_fs)))])
                with ir.InsertionPoint(pg_if.else_block):
                    scf.YieldOp([_i32(0)])
                pg_fast_init = pg_if.results[0]
            else:
                pre_fast_state = init_state
                pg_fast_init = pg_init

            lb1 = arith.index_cast(ir.IndexType.get(), _raw(s_fast_start))
            ub1 = arith.index_cast(ir.IndexType.get(), _raw(right_edge_start))
            st1 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for1 = scf.ForOp(lb1, ub1, st1, pre_fast_state + [pg_fast_init])
            with ir.InsertionPoint(for1.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
                o_cur = [for1.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for1.inner_iter_args[8])
                rs_cur = f32(for1.inner_iter_args[9])
                pg_cur = i32(for1.inner_iter_args[10])
                ks = key_begin + (s_i32 << i32(key_shift))

                ks_nxt = ks + i32(key_tile)
                pg_nxt = _sload_page_id(bt_buf, _lpage_for(ks_nxt))
                rsrc_cur = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_cur
                )
                v_regs = _issue_v_from_rsrc(rsrc_cur, ks)
                _wg_barrier(_strip_barrier)

                s_vecs = _compute_qk_pipelined(0)
                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, True
                )
                _stage_v(v_regs, 0)

                rsrc_nxt = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_nxt
                )
                k_nxt = _issue_k_from_rsrc(rsrc_nxt, ks_nxt)
                _wg_barrier(_strip_barrier)

                o_nxt, rs_nxt = _compute_pv_pipelined(
                    0, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                _stage_k(k_nxt, 0)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt), _raw(pg_nxt)])
            mid_state = [for1.results[k] for k in range_constexpr(10)]

            lb2 = arith.index_cast(ir.IndexType.get(), _raw(right_edge_start))
            ub2 = arith.index_cast(ir.IndexType.get(), _raw(n_steps))
            st2 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for2 = scf.ForOp(lb2, ub2, st2, mid_state)
            with ir.InsertionPoint(for2.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for2.induction_variable))
                o_cur = [for2.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for2.inner_iter_args[8])
                rs_cur = f32(for2.inner_iter_args[9])
                o_nxt, rm_nxt, rs_nxt = _sp_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])

            final_o = [for2.results[j] for j in range_constexpr(8)]
            final_sum = f32(for2.results[9])

        # ===================================================================
        # Zero-LDS Coalesced Epilogue on `gfx1151`:
        #   Lane `(r, h)` owns `d = 16*j + 2*e + h` (even/odd interleaved).
        #   4x `ds_bpermute` + `v_perm_b32` re-interleaves to contiguous 8 BF16s:
        #     h=0 -> d = 16*j + 0..7;  h=1 -> d = 16*j + 8..15 (16B aligned store!)
        # ===================================================================
        ep_qt = _q_tok()
        ep_if = scf.IfOp(_raw(ep_qt < num_tokens), [], has_else=False)
        with ir.InsertionPoint(ep_if.then_block):
            adj_sum = final_sum * f32(_TRUNC_SUM_SCALE)
            inv_l = (adj_sum > f32(0.0)).select(_rcp(adj_sum), f32(0.0))
            ep_qh = (kv_head << i32(4)) + r
            out_row_64 = (
                i64(_raw(ep_qt)) * i64(num_q_heads) + i64(_raw(ep_qh))
            ) * i64(256)
            pb = _peer_bperm()
            for j in range_constexpr(8):
                # Pack my 8 same-parity BF16s (IEEE RNE) into 4 i32 words
                my_w = [
                    _pack_bf16x2_rne(
                        f32(llvm.extractelement(final_o[j], _i32(2 * k_i))) * inv_l,
                        f32(llvm.extractelement(final_o[j], _i32(2 * k_i + 1))) * inv_l,
                    )
                    for k_i in range_constexpr(4)
                ]
                peer_w = [_bperm_i32(my_w[k_i], pb) for k_i in range_constexpr(4)]
                # h=0 takes pairs (0,1) -> d=0..7; h=1 takes pairs (2,3) -> d=8..15
                ev0 = arith.select(_raw(is_odd_h), peer_w[2], my_w[0])
                od0 = arith.select(_raw(is_odd_h), my_w[2], peer_w[0])
                ev1 = arith.select(_raw(is_odd_h), peer_w[3], my_w[1])
                od1 = arith.select(_raw(is_odd_h), my_w[3], peer_w[1])
                v4_bf = llvm.mlir_undef(_vec(4, "i32"))
                v4_bf = llvm.insertelement(
                    v4_bf, _perm_b32(od0, ev0, 0x05040100), _i32(0)
                )
                v4_bf = llvm.insertelement(
                    v4_bf, _perm_b32(od0, ev0, 0x07060302), _i32(1)
                )
                v4_bf = llvm.insertelement(
                    v4_bf, _perm_b32(od1, ev1, 0x05040100), _i32(2)
                )
                v4_bf = llvm.insertelement(
                    v4_bf, _perm_b32(od1, ev1, 0x07060302), _i32(3)
                )
                off_b = out_row_64 + i64(
                    _raw((i32(j * 16) + (h << i32(3))) << i32(1))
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
        _kernel(q_t, kv_t, bt_t, out_t, seqlens_t, num_tokens, scale_log2).launch(
            grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch, wpe_hint


def _run_compiled(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
    *,
    waves_per_eu: int | None = None,
) -> None:
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    # Pointer-only ABI (`dynamic_layout=False`): all addressing uses explicit
    # 64-bit byte offsets from `_base(t)` + runtime `num_tokens`. Never call
    # `mark_shape_dynamic(0)` here — FlyDSL's `_LayoutPlan` packs dynamic shape
    # dims as signed int32 (`struct.Struct("<i")`), which raises `struct.error`
    # on >4 GiB BF16 KV caches (`numel() > 2^31-1`, routine on 128 GiB Strix).
    wrapped = [flyc.from_torch_tensor(t) for t in tensors]
    if waves_per_eu is not None:
        with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
            compiled = flyc.compile(launch, *wrapped, *runtime_args)
    else:
        compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled


def resolve_strix_prefill_variant(m: int, variant: str | None = None) -> str:
    mode = (
        variant
        if variant is not None
        else (envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT or "auto")
    )
    mode = mode.strip().lower()
    if mode in VALID_VARIANTS:
        return mode
    if mode == "auto":
        return "br256_db_qs" if m >= 256 else "br128_db"
    raise ValueError(
        f"Unknown VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT={mode!r}; "
        f"expected one of 'auto', {VALID_VARIANTS}"
    )


def strix_prefill_attn_v2(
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
    """Launch pure-FlyDSL Strix Halo (`gfx1151`) prefill attention v2."""
    m, hq, d = q.shape
    if m == 0:
        return
    hkv = kv_cache.shape[1]
    block_size = kv_cache.shape[2]
    assert d == _HD and hq == hkv * _GQA and hkv in (1, 2)
    assert block_size in (16, 64)
    assert q.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16

    vname = resolve_strix_prefill_variant(m, variant)
    num_waves = 16 if vname in ("br256_db", "br256_db_qs", "br256_db_bc32") else 8
    grid_x = ((m + num_waves - 1) // num_waves) * hkv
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
    launch, wpe = _build_strix_prefill_v2(
        vname, hkv, block_size, int(window), _strip_barrier, _mutant
    )
    ckey = (
        "strix_prefill_v2",
        q.device,
        vname,
        hkv,
        block_size,
        int(window),
        bool(_strip_barrier),
        _mutant,
    )
    tensors = (
        q,
        kv_cache,
        bt_1d,
        out,
        sl_1d,
    )
    stream = fx.Stream(torch.cuda.current_stream(q.device).cuda_stream)
    _run_compiled(
        ckey,
        launch,
        tensors,
        (int(m), float(scale_log2), int(grid_x), stream),
        waves_per_eu=wpe,
    )


def warm_up_strix_prefill_attn_v2(
    device: torch.device,
    *,
    num_kv_heads: int = 2,
    block_size: int = 64,
    windows: tuple[int, ...] = (0,),
) -> None:
    """Precompile reachable Strix Halo prefill attention v2 kernels (0 late JIT)."""
    if not is_strix_prefill_attn_v2_supported(device):
        return
    hq = num_kv_heads * _GQA
    m = 16
    q = torch.zeros((m, hq, _HD), dtype=torch.bfloat16, device=device)
    kv = torch.zeros(
        (1, num_kv_heads, block_size, 2 * _HD), dtype=torch.bfloat16, device=device
    )
    bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    sl = torch.tensor([m], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(_HD)
    raw = (envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT or "auto").strip().lower()
    if raw in VALID_VARIANTS:
        variants: tuple[str, ...] = (raw,)
    else:
        variants = ("br256_db", "br256_db_qs", "br128_db")
    for win in windows:
        for vname in variants:
            strix_prefill_attn_v2(
                q, kv, bt, out, sl, scale, window=win, variant=vname
            )
