# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL RDNA 3.5 (`gfx1151` Strix Halo, 20 WGPs / 40 CUs) M<=16
Sliding-Window (`window=2048`), Short/4K, and Long-Context (`32K`/`128K`)
Decode & Tree-Verify Split-KV Attention v2 for Muse Glimmer GQA (`G=16, D=128`,
`Hq=32/Hkv=2`, `BF16`, `page_size in {16, 64}`, HND KV layout).

Opt-in behind:
- `VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2=0` (full attention >= MIN_SEQ)
- `VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2=0` (39x `window=2048` SWA + 4K full)

Two genuinely different zero-spill pure-FlyDSL structural designs (`0` HIP C++,
`0` inline asm, `0` spills, `0` `ds_*_b256`, `0` `v_permlanex16`, pointer-only
FlyDSL ABI, 100% FULL HIP-graph safe, freed-page SWA safe):

### Design 1: `16`-Wave Shared-KV Balanced-Window Split-KV (`1x` KV read!)
1. **`hix2_split_qs`** (`B_c=64`, `32 KiB` split K+V LDS, L0-streamed Q,
   `<=176` VGPRs = `2` WGs/WGP) — `stx-51` winner at `32K` (`36.38 TF`).
2. **`db_qs`** (`B_c=64`, `64 KiB` DB K+V LDS, L0-streamed Q, `<=192` VGPRs,
   `1` barrier/64 keys).
3. **`db_bc32_qpin`** (`B_c=32`, `32 KiB` DB K+V LDS, Q pinned in 64 VGPRs,
   fine 32-key split balance for `2K` SWA).
4. **`db_qpin`** (`B_c=64`, `64 KiB` DB K+V LDS, Q pinned in 64 VGPRs) —
   `stx-51` winner at `128K` (`37.26 TF`, `1.86x`).
5. **`hix2_reused`** (`B_c=64`, `16 KiB` reused K/V^T LDS, Q pinned in 64 VGPRs).

### Design 2: `8`-Wave 2-Row-Group (`rg2`) `B_c=32` Split-KV (`2x` fewer splits!)
6. **`rg2_hix2_bc32_qs`** (`8` waves/WG, `B_c=32`, **`16 KiB` LDS -> up to `4`
   WGs/WGP**, L0-streamed Q, full-width `ds_store_b32` V^T staging, `2x` smaller
   `o_part` & barrier waves, automatic `grid_rg=1` for `M<=8`).
7. **`rg2_db_bc32_qs`** (`8` waves/WG, `B_c=32`, `32 KiB` DB LDS -> `2` WGs/WGP,
   L0-streamed Q, `1` barrier/32 keys, full-width `ds_store_b32` V^T staging).
8. **`rg2_db_bc32_qpin`** (`8` waves/WG, `B_c=32`, `32 KiB` DB LDS, Q pinned in
   64 VGPRs, `1` barrier/32 keys).

### Shared Structural Wins Across Both Designs
- **Exact Sliding-Window + Tree Depth + Freed-Page Safety:** Per-row
  `own_start = max(0, prefix + row_depth + 1 - window)` across linear causal,
  `paths [16,17]`, `tree_rows [16,2]`, and `mask_u16`; NEVER reads freed
  `block_table` entries `< wg_start` and zeroes out-of-window K/V before LDS.
- **Balanced ALL-Tile Split Partitioning + Pipelined `rem==2` Fast Tail:**
  Partitions `[first_tile, end_tile)` evenly across splits so `split 0` and
  `split N-1` don't suffer `+50%` tail imbalance on 2K SWA (`33` tiles).
- **Compact MALL-Friendly `(rows, hq, splits_stride, 128)` `o_part` + Wave32
  Parallel-Weight 1-Pass Stage 2 Combine (`sp <= 32`):** Cuts `o_part` footprint
  from `25.2 MB` down to `2.62 MB` (`sp<=10`) / `5.24 MB` (`sp<=20`), loads all
  `(m_s, l_s)` in 1 coalesced vector load, computes normalized split weights via
  butterfly `ds_bpermute` + 1 parallel `v_exp_f32`, and streams contiguous
  `o_part` in a single pass via `v_readlane_b32`.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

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
    if TYPE_CHECKING:
        raise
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
_TRUNC_EXP_SHIFT = 0.003904
_TRUNC_SUM_SCALE = 0.99729763

# Exact RDNA 3 / 3.5 (`gfx1151`) raw buffer descriptor word3:
_RSRC_WORD3_GFX11 = (3 << 28) | (1 << 24) | (4 << 15) | (7 << 12)  # 0x31027000

VALID_STRIX_DECODE_VARIANTS = (
    "db_qs",
    "hix2_split_qs",
    "db_bc32_qpin",
    "db_qpin",
    "hix2_reused",
    "rg2_hix2_bc32_qs",
    "rg2_db_bc32_qs",
    "rg2_db_bc32_qpin",
)
_RG2_VARIANTS = frozenset(
    ("rg2_hix2_bc32_qs", "rg2_db_bc32_qs", "rg2_db_bc32_qpin")
)
_MAX_SPLITS = 96

_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter: list[int] = [0]
_SCRATCH_CACHE: dict[
    tuple[torch.device, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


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


def is_strix_long_decode_attn_v2_supported(device: torch.device | None = None) -> bool:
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


def _scratch_split_bucket(num_splits: int) -> int:
    """Compact MALL-friendly static split bucket (100% HIP-graph safe)."""
    if num_splits <= 10:
        return 10
    if num_splits <= 20:
        return 20
    if num_splits <= 32:
        return 32
    return max(_MAX_SPLITS, num_splits)


def default_strix_decode_splits(
    num_kv_heads: int = 2,
    max_seq_len: int = 0,
    *,
    window: int = 0,
    variant: str = "hix2_split_qs",
) -> int:
    """20-WGP / 40-CU Strix Halo split count (full vs SWA, 16-wave vs 8-wave rg2)."""
    if window > 0:
        env_sp = int(
            getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS", 0) or 0
        )
        if env_sp > 0:
            return min(_MAX_SPLITS, env_sp)
        if variant in _RG2_VARIANTS:
            # 8-wave rg2: sp=10 -> 10 * 2 * 2 = 40 WGs (1 WG/CU), 2.62 MB o_part!
            return 10 if num_kv_heads == 2 else 20
        # 16-wave shared-KV on 2K SWA (32-33 tiles): sp=16 -> 32 WGs, 2 tiles/WG
        return 16 if num_kv_heads == 2 else 32
    env_sp = int(
        getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_SPLITS", 0) or 0
    )
    if env_sp > 0:
        return min(_MAX_SPLITS, env_sp)
    if variant in _RG2_VARIANTS:
        return 10 if num_kv_heads == 2 else 20
    # Silicon-pinned (`stx-51`): sp=20 -> 40 WGs (1 WG/WGP per KV head)
    return 20 if num_kv_heads == 2 else 40


def _get_scratch(
    device: torch.device, cap_rows: int, num_q_heads: int, num_splits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate compact contiguous `(rows, hq, splits_bucket, D)` scratch."""
    rows = max(16, cap_rows)
    splits = _scratch_split_bucket(num_splits)
    key = (device, rows, num_q_heads, splits)
    bufs = _SCRATCH_CACHE.get(key)
    if bufs is None:
        o_part = torch.zeros(
            (rows, num_q_heads, splits, _HD), dtype=torch.float32, device=device
        )
        m_part = torch.zeros(
            (rows, num_q_heads, splits), dtype=torch.float32, device=device
        )
        l_part = torch.zeros(
            (rows, num_q_heads, splits), dtype=torch.float32, device=device
        )
        bufs = (o_part, m_part, l_part)
        _SCRATCH_CACHE[key] = bufs
    return bufs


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


def _zero_v4f32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(4, "f32"), ir.FloatAttr.get(_ty("f32"), 0.0)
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


def _global_ptr(addr):
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), _raw(addr)).result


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


def _readlane_i32(v_i32, lane_sgpr: fx.Int32):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.readlane.i32",
        [_raw(v_i32), _raw(_readfirstlane(lane_sgpr))],
        [],
        [],
    )


def _ctpop_i32(v: fx.Int32) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(_ty("i32"), "llvm.ctpop.i32", [_raw(v)], [], [])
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
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(4):
        out = llvm.insertelement(out, llvm.extractelement(v_lo, _i32(i)), _i32(i))
        out = llvm.insertelement(out, llvm.extractelement(v_hi, _i32(i)), _i32(4 + i))
    return llvm.bitcast(_vec(16, "i16"), out)


def _wmma_bf16_g11(a_v16i16, b_v16i16, c_v8f32):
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


def _bperm_f32(x: fx.Float32, peer_byte_addr: fx.Int32) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(x))
    return fx.Float32(llvm.bitcast(_ty("f32"), _bperm_i32(bits, peer_byte_addr)))


def _xhalf_f32(x: fx.Float32, peer_byte_addr: fx.Int32) -> fx.Float32:
    return _bperm_f32(x, peer_byte_addr)


def _exchange_v4_to_p_op(my_v4, is_odd_half_i1, peer_byte_addr: fx.Int32):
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
    llvm.store(_raw(val_i16), p, alignment=2)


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
# Stage 1: Split-KV Global / SWA Decode + Tree-Verify Builder (`gfx1151`)
# ---------------------------------------------------------------------------


@functools.cache
def _build_strix_decode_s1(
    variant: str,
    num_kv_heads: int,
    block_size: int,
    tree_mode: int,
    has_window: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
    *,
    xtx_native: bool = False,
) -> tuple[Callable, int | None]:
    """Build Stage 1 RDNA3 M<=16 decode / tree-verify kernel (full & SWA).

    `tree_mode`:
      0 = linear causal (`ancestor_mask = (1 << (row + 1)) - 1`, `depth = row`)
      1 = `paths [16, 17]` (`depth = paths[row, 0]`)
      2 = `tree_rows [16, 2]` (ancestor mask, logical depth)
      3 = `mask_u16 [16]` (`depth = popcount(ancestor_mask) - 1`)
    """
    assert variant in VALID_STRIX_DECODE_VARIANTS
    assert num_kv_heads in (1, 2)
    assert block_size in (16, 64)
    assert tree_mode in (0, 1, 2, 3)

    is_rg2 = variant in _RG2_VARIANTS
    num_waves = 8 if is_rg2 else 16
    threads = num_waves * 32
    num_q_heads = num_kv_heads * _GQA
    page_stride_bytes = num_kv_heads * block_size * 512
    head_stride_bytes = block_size * 512
    page_shift = 6 if block_size == 64 else 4
    page_mask = block_size - 1

    is_bc32 = is_rg2 or variant == "db_bc32_qpin"
    is_db = variant in (
        "db_qs",
        "db_qpin",
        "db_bc32_qpin",
        "rg2_db_bc32_qs",
        "rg2_db_bc32_qpin",
    )
    is_reused = variant == "hix2_reused"
    q_stream = variant in (
        "db_qs",
        "hix2_split_qs",
        "rg2_hix2_bc32_qs",
        "rg2_db_bc32_qs",
    )

    key_tile = 32 if is_bc32 else 64
    key_shift = 5 if is_bc32 else 6
    sub_tiles = 2 if is_bc32 else 4
    # Keys loaded per wave:
    #   16-wave B_c=64 -> 4 keys/wave (2 loads/thr)
    #   16-wave B_c=32 -> 2 keys/wave (1 load/thr)
    #    8-wave B_c=32 -> 4 keys/wave (2 loads/thr -> full-width ds_store_b32!)
    kpw_shift = 1 if (is_bc32 and not is_rg2) else 2
    loads_per_thr = 1 if (is_bc32 and not is_rg2) else 2

    if is_bc32:
        SLOT_STRIDE = 16384
        VT_REL_BASE = 8192
        LDS_BYTES = 32768 if is_db else 16384
    elif is_db:
        SLOT_STRIDE = 32768
        VT_REL_BASE = 16384
        LDS_BYTES = 65536
    elif is_reused:
        SLOT_STRIDE = 32768
        VT_REL_BASE = 0
        LDS_BYTES = 16384
    else:
        SLOT_STRIDE = 32768
        VT_REL_BASE = 16384
        LDS_BYTES = 32768
    LDS_I32 = LDS_BYTES // 4

    wpe_hint = 8 if q_stream else None
    win_tag = "_win" if has_window else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_stx_dec2_{variant}_hkv{num_kv_heads}_bs{block_size}_tm{tree_mode}"
        f"{win_tag}{bar_tag}{mut_tag}"
    )
    skip_mask_mut = _mutant == "skip_mask"
    skip_win_mut = _mutant == "skip_window"

    # XTX passes raw addresses and keeps the WMMA lane order in scratch.
    if xtx_native:
        kname = kname.replace("stx_dec2", "xtx_dec3")

    def _address(arg):
        if const_expr(xtx_native):
            return _global_ptr(arg)
        return _base(arg)

    def _page(buf, index):
        if const_expr(xtx_native):
            ptr = _gep32(buf, index << fx.Int32(2))
            return _readfirstlane(fx.Int32(llvm.load(_ty("i32"), ptr, alignment=4)))
        return _sload_page_id(buf, index)

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        q_t,
        kv_t,
        bt_t,
        tree_t,
        seqlens_t,
        o_part_t,
        m_part_t,
        l_part_t,
        num_tokens: fx.Int32,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        window_keys: fx.Int32,
        scale_log2: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        q_p = _address(q_t)
        kv_p = _address(kv_t)
        bt_p = _address(bt_t)
        tree_p = _address(tree_t)
        seq_p = _address(seqlens_t)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_I32, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        tid = i32(fx.thread_idx.x)
        wave = _readfirstlane(tid >> i32(5))

        def _r() -> fx.Int32:
            return tid & i32(15)

        def _h() -> fx.Int32:
            return (tid >> i32(4)) & i32(1)

        def _is_odd_h():
            return ((tid >> i32(4)) & i32(1)) != i32(0)

        def _peer_bperm() -> fx.Int32:
            return ((tid & i32(31)) ^ i32(16)) << i32(2)

        split_id = _readfirstlane(i32(fx.block_idx.x))
        kv_head = _readfirstlane(i32(fx.block_idx.y))
        if const_expr(is_rg2):
            rg_id = _readfirstlane(i32(fx.block_idx.z))
            row_id = _readfirstlane((rg_id << i32(3)) + wave)
        else:
            row_id = wave

        seq_len = _readfirstlane(i32(llvm.load(_ty("i32"), seq_p, alignment=4)))
        valid_seq = (seq_len >= num_tokens) & (num_tokens > i32(0))
        prefix = valid_seq.select(seq_len - num_tokens, i32(0))

        row_active = row_id < num_tokens
        row_safe = _readfirstlane(row_active.select(row_id, i32(0)))

        # Unified 16-bit ancestor bitmask + logical tree depth in 2 SGPRs!
        if const_expr(tree_mode == 0):
            ancestor_mask = _readfirstlane((i32(1) << (row_safe + i32(1))) - i32(1))
            row_depth = row_safe
        elif const_expr(tree_mode == 2):
            ancestor_mask = _readfirstlane(
                i32(
                    llvm.load(
                        _ty("i32"), _gep32(tree_p, row_safe << i32(3)), alignment=4
                    )
                )
            )
            row_depth = _readfirstlane(
                i32(
                    llvm.load(
                        _ty("i32"),
                        _gep32(tree_p, (row_safe << i32(3)) + i32(4)),
                        alignment=4,
                    )
                )
            )
        elif const_expr(tree_mode == 3):
            ancestor_mask = _readfirstlane(
                i32(
                    llvm.load(
                        _ty("i32"), _gep32(tree_p, row_safe << i32(2)), alignment=4
                    )
                )
            )
            pop = _readfirstlane(_ctpop_i32(ancestor_mask))
            row_depth = _readfirstlane((pop > i32(0)).select(pop - i32(1), i32(0)))
        else:
            p_base_off = row_safe * i32(68)
            row_depth = _readfirstlane(
                i32(llvm.load(_ty("i32"), _gep32(tree_p, p_base_off), alignment=4))
            )
            mask_acc = i32(0)
            for si in range_constexpr(16):
                in_d = i32(si) <= row_depth
                ancestor_idx = _readfirstlane(
                    i32(
                        llvm.load(
                            _ty("i32"),
                            _gep32(tree_p, p_base_off + i32((1 + si) * 4)),
                            alignment=4,
                        )
                    )
                )
                bit = in_d.select(i32(1) << (ancestor_idx & i32(15)), i32(0))
                mask_acc = mask_acc | bit
            ancestor_mask = _readfirstlane(mask_acc)

        # Exact sliding-window bounds & balanced ALL-tile split partitioning
        # (kept minimal in SGPRs so 256-VGPR qpin kernels have 0 spills!).
        num_full_tiles = _readfirstlane(prefix >> i32(key_shift))
        if const_expr(has_window):
            cand_own = prefix + row_depth + i32(1) - window_keys
            own_start = _readfirstlane(
                (cand_own > i32(0)).select(cand_own, i32(0))
            )
            cand_wg = prefix + i32(1) - window_keys
            wg_start = _readfirstlane(
                (cand_wg > i32(0)).select(cand_wg, i32(0))
            )
            cand_fast = prefix + num_tokens - window_keys
            wg_fast_key = _readfirstlane(
                (cand_fast > i32(0)).select(cand_fast, i32(0))
            )
            first_tile = _readfirstlane(wg_start >> i32(key_shift))
            end_tile = _readfirstlane(
                valid_seq.select(
                    (seq_len + i32(key_tile - 1)) >> i32(key_shift), first_tile
                )
            )
            total_tiles_raw = end_tile - first_tile
            total_tiles = valid_seq.select(
                (total_tiles_raw > i32(0)).select(total_tiles_raw, i32(0)), i32(0)
            )
            base_t = total_tiles // num_splits
            rem_t = total_tiles - base_t * num_splits
            extra_before = (split_id < rem_t).select(split_id, rem_t)
            s_beg = _readfirstlane(first_tile + split_id * base_t + extra_before)
            my_tiles = _readfirstlane(
                base_t + (split_id < rem_t).select(i32(1), i32(0))
            )
            s_end = _readfirstlane(s_beg + my_tiles)
            fast_beg_raw = (wg_fast_key + i32(key_tile - 1)) >> i32(key_shift)
            fast_beg_lo = (fast_beg_raw > first_tile).select(fast_beg_raw, first_tile)
            fast_beg = (fast_beg_lo < num_full_tiles).select(
                fast_beg_lo, num_full_tiles
            )
            le_hi = (fast_beg < s_end).select(fast_beg, s_end)
            left_end = _readfirstlane((le_hi > s_beg).select(le_hi, s_beg))
            n_left = _readfirstlane(left_end - s_beg)
            fast_end = (num_full_tiles > first_tile).select(num_full_tiles, first_tile)
            me_hi = (fast_end < s_end).select(fast_end, s_end)
            n_fast = _readfirstlane(
                (me_hi > left_end).select(me_hi - left_end, i32(0))
            )
        else:
            own_start = i32(0)
            wg_start = i32(0)
            end_tile = _readfirstlane(
                valid_seq.select(
                    (seq_len + i32(key_tile - 1)) >> i32(key_shift), i32(0)
                )
            )
            base_t = end_tile // num_splits
            rem_t = end_tile - base_t * num_splits
            extra_before = (split_id < rem_t).select(split_id, rem_t)
            s_beg = _readfirstlane(split_id * base_t + extra_before)
            my_tiles = _readfirstlane(
                base_t + (split_id < rem_t).select(i32(1), i32(0))
            )
            s_end = _readfirstlane(s_beg + my_tiles)
            left_end = s_beg
            n_left = i32(0)
            me_hi = (num_full_tiles < s_end).select(num_full_tiles, s_end)
            n_fast = _readfirstlane((me_hi > s_beg).select(me_hi - s_beg, i32(0)))
        has_work = my_tiles > i32(0)

        # Q operands: L0-streamed (`q_stream=True`) OR pinned in 64 VGPRs!
        if const_expr(q_stream):
            q_wave_base_64 = (
                i64(_raw(row_safe)) * i64(num_q_heads) + i64(_raw(kv_head << i32(4)))
            ) * i64(256)
            q_rsrc = _make_buf_rsrc_from_ptr(_gep64(q_p, q_wave_base_64))
            q_op = None
        else:
            q_rsrc = None
            q_wave_sgpr = _readfirstlane(
                row_safe * i32(num_q_heads) + (kv_head << i32(4))
            )
            q_row_base_64 = i64(_raw(q_wave_sgpr)) * i64(256) + i64(
                _raw(_r() << i32(8))
            )
            q_op = []
            for c in range_constexpr(8):
                off0 = q_row_base_64 + i64(c * 32)
                q0 = llvm.load(_vec(4, "i32"), _gep64(q_p, off0), alignment=16)
                q1 = llvm.load(
                    _vec(4, "i32"), _gep64(q_p, off0 + i64(16)), alignment=16
                )
                q_op.append(_pack_two_v4_to_v16i16(q0, q1))
            _wait_vmcnt_0()

        def _load_q_c(c: int):
            qv = _r() << i32(8)
            q0 = _buf_load_v4_soff(q_rsrc, qv, c * 32)
            q1 = _buf_load_v4_soff(q_rsrc, qv, c * 32 + 16)
            return _pack_two_v4_to_v16i16(q0, q1)

        kv_head_off_64 = i64(_raw(kv_head)) * i64(head_stride_bytes)

        def _lpage_for(key_start: fx.Int32) -> fx.Int32:
            return _readfirstlane(
                (key_start + (wave << i32(kpw_shift))) >> i32(page_shift)
            )

        def _issue_k_from_rsrc(rsrc, ks: fx.Int32):
            k_in_pg = (
                ((ks + (wave << i32(kpw_shift))) & i32(page_mask))
                if const_expr(key_tile < block_size)
                else ((wave << i32(kpw_shift)) & i32(page_mask))
            )
            k_voff = (k_in_pg << i32(9)) + (_h() << i32(9)) + (_r() << i32(4))
            return [
                _buf_load_v4_soff(rsrc, k_voff, ri * 1024)
                for ri in range_constexpr(loads_per_thr)
            ]

        def _issue_v_from_rsrc(rsrc, ks: fx.Int32):
            k_in_pg = (
                ((ks + (wave << i32(kpw_shift))) & i32(page_mask))
                if const_expr(key_tile < block_size)
                else ((wave << i32(kpw_shift)) & i32(page_mask))
            )
            v_voff = (
                (k_in_pg << i32(9)) + i32(256) + (_h() << i32(9)) + (_r() << i32(4))
            )
            return [
                _buf_load_v4_soff(rsrc, v_voff, ri * 1024)
                for ri in range_constexpr(loads_per_thr)
            ]

        def _issue_kv_edge(key_start: fx.Int32, is_v: bool):
            w_k = wave << i32(kpw_shift)
            col_blk = _r()
            k_sub = _h()
            col_b = (i32(256) if const_expr(is_v) else i32(0)) + (col_blk << i32(4))
            z4 = _zero_v4i32()
            out_v = []
            for ri in range_constexpr(loads_per_thr):
                k_abs = key_start + w_k + i32(ri * 2) + k_sub
                if const_expr(has_window):
                    valid = (k_abs >= wg_start) & (k_abs < seq_len)
                    k_lo = (k_abs >= wg_start).select(k_abs, wg_start)
                    k_safe = (k_lo < seq_len).select(k_lo, seq_len - i32(1))
                else:
                    valid = k_abs < seq_len
                    k_safe = valid.select(k_abs, seq_len - i32(1))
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
            col_blk = _r()
            k_sub = _h()
            for ri in range_constexpr(loads_per_thr):
                k_loc = w_k + i32(ri * 2) + k_sub
                swiz_c = col_blk ^ (k_loc & i32(7))
                _lds_store_v4(
                    lds_ptr, (k_loc << i32(8)) + (swiz_c << i32(4)), k_regs[ri], s_imm
                )

        def _stage_v(v_regs, slot: int):
            vt_imm = slot * SLOT_STRIDE + VT_REL_BASE
            col_blk = _r()
            k_sub = _h()
            v_d_base = col_blk << i32(3)
            if const_expr(key_tile == 64):
                st_w = wave >> i32(2)
                w_loc = wave & i32(3)
                c16 = (st_w << i32(1)) | k_sub
                c_xor_col = c16 ^ (col_blk & i32(7))
                dw_b = w_loc << i32(2)
                for dp in range_constexpr(4):
                    a0 = llvm.extractelement(v_regs[0], _i32(dp))
                    a1 = llvm.extractelement(v_regs[1], _i32(dp))
                    off0 = (
                        ((v_d_base + i32(2 * dp)) << i32(7))
                        + ((c_xor_col ^ i32(2 * dp)) << i32(4))
                        + dw_b
                    )
                    _lds_store_i32(lds_ptr, off0, _perm_b32(a1, a0, 0x05040100), vt_imm)
                    off1 = (
                        ((v_d_base + i32(2 * dp + 1)) << i32(7))
                        + ((c_xor_col ^ i32(2 * dp + 1)) << i32(4))
                        + dw_b
                    )
                    _lds_store_i32(lds_ptr, off1, _perm_b32(a1, a0, 0x07060302), vt_imm)
            elif const_expr(is_rg2):
                # 8 waves x 4 keys/wave -> full-width 32-bit ds_store_b32!
                st_w = wave >> i32(2)
                w_loc = wave & i32(3)
                c16 = (st_w << i32(1)) | k_sub
                c_xor_col = c16 ^ (col_blk & i32(3))
                dw_b = w_loc << i32(2)
                for dp in range_constexpr(4):
                    a0 = llvm.extractelement(v_regs[0], _i32(dp))
                    a1 = llvm.extractelement(v_regs[1], _i32(dp))
                    swiz = c_xor_col ^ i32(dp)
                    off0 = (
                        ((v_d_base + i32(2 * dp)) << i32(6)) + (swiz << i32(4)) + dw_b
                    )
                    _lds_store_i32(lds_ptr, off0, _perm_b32(a1, a0, 0x05040100), vt_imm)
                    off1 = (
                        ((v_d_base + i32(2 * dp + 1)) << i32(6))
                        + (swiz << i32(4))
                        + dw_b
                    )
                    _lds_store_i32(lds_ptr, off1, _perm_b32(a1, a0, 0x07060302), vt_imm)
            else:
                st_w = wave >> i32(3)
                slot_in_half = wave & i32(7)
                c16 = (st_w << i32(1)) | k_sub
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

        def _load_k_op(k_rd_ev: fx.Int32, slot: int, st: int, c: int):
            s_base = slot * SLOT_STRIDE + st * 4096 + (128 if c >= 4 else 0)
            m0 = (2 * (c & 3)) << 4
            m1 = (2 * (c & 3) + 1) << 4
            off0 = k_rd_ev if m0 == 0 else (k_rd_ev ^ i32(m0))
            off1 = k_rd_ev ^ i32(m1)
            return _pack_two_v4_to_v16i16(
                _lds_load_v4(lds_ptr, off0, s_base),
                _lds_load_v4(lds_ptr, off1, s_base),
            )

        def _load_v_op(vt_rd_ev: fx.Int32, slot: int, st: int, j: int):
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
            return _pack_two_v4_to_v16i16(
                _lds_load_v4(lds_ptr, off0, vt_base),
                _lds_load_v4(lds_ptr, off1, vt_base),
            )

        def _compute_qk(slot: int):
            r_loc = _r()
            k_rd_ev = (r_loc << i32(8)) + ((r_loc & i32(7)) << i32(4))
            s_vecs = [_opaque_zero_v8f32() for _ in range_constexpr(sub_tiles)]
            total_ops = 8 * sub_tiles

            def _idx_to_sc(idx: int):
                if const_expr(sub_tiles == 4):
                    return idx >> 2, idx & 3
                return idx >> 1, idx & 1

            c0, st0 = _idx_to_sc(0)
            c1, st1 = _idx_to_sc(1)
            k_cur = _load_k_op(k_rd_ev, slot, st0, c0)
            k_nxt = _load_k_op(k_rd_ev, slot, st1, c1)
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
                    k_nxt = _load_k_op(k_rd_ev, slot, stn, cn)
                    _sched_group(0x0100, 2, 0)
                if const_expr(q_stream and st_i == sub_tiles - 1 and c_i < 7):
                    q_cur = q_nxt
                    if const_expr(c_i + 2 < 8):
                        q_nxt = _load_q_c(c_i + 2)
            return s_vecs

        def _softmax_head(
            s_vecs, o_vecs, run_max: fx.Float32, key_start: fx.Int32, is_fast: bool
        ):
            neg_inf = _neg_inf_f32()
            h_loc = _h()
            scores = []
            tile_max = neg_inf
            for st in range_constexpr(sub_tiles):
                st_s = []
                base_k = key_start + i32(st * 16) + h_loc
                for e in range_constexpr(8):
                    sv = f32(llvm.extractelement(s_vecs[st], _i32(e)))
                    if const_expr(not is_fast and not skip_mask_mut):
                        k_pos = base_k + i32(2 * e)
                        lt_pre = k_pos < prefix
                        if const_expr(has_window and not skip_win_mut):
                            in_pre = lt_pre & (k_pos >= own_start)
                        else:
                            in_pre = lt_pre
                        d_raw = k_pos - prefix
                        d_safe = lt_pre.select(i32(0), d_raw & i32(15))
                        in_suf = (
                            (k_pos >= prefix)
                            & (k_pos < seq_len)
                            & (((ancestor_mask >> d_safe) & i32(1)) != i32(0))
                        )
                        in_b = in_pre | in_suf
                        sv = in_b.select(sv, neg_inf)
                    st_s.append(sv)
                    tile_max = _fmax(tile_max, sv)
                scores.append(st_s)

            tile_max = _fmax(tile_max, _xhalf_f32(tile_max, _peer_bperm())) * scale_log2
            move_max = tile_max > (run_max + f32(_MAX_SLACK))
            new_max = move_max.select(tile_max, run_max)
            safe_max = (new_max == neg_inf).select(f32(0.0), new_max)
            rescale = _exp2(run_max - safe_max)
            if const_expr(xtx_native):
                # On the first tile O is already zero in both half waves.
                need_resc = _ballot_i32(move_max & (run_max != neg_inf)) != i32(0)
            else:
                need_resc = _ballot_i32(rescale != f32(1.0)) != i32(0)

            o_if = scf.IfOp(_raw(need_resc), [_vec(8, "f32")] * 8, has_else=True)
            with ir.InsertionPoint(o_if.then_block):
                scf.YieldOp(
                    [_scale_v8f32(o_vecs[j], rescale) for j in range_constexpr(8)]
                )
            with ir.InsertionPoint(o_if.else_block):
                scf.YieldOp(o_vecs)
            o_vecs = [o_if.results[j] for j in range_constexpr(8)]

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
            p0_op = _exchange_v4_to_p_op(p0_my, _is_odd_h(), _peer_bperm())
            return scores, o_vecs, new_max, rescale, neg_safe_sh, p0_op, sum0

        def _compute_pv(
            slot: int,
            o_vecs_in,
            scores,
            neg_safe_sh: fx.Float32,
            p0_op,
            sum0: fx.Float32,
            run_sum: fx.Float32,
            rescale: fx.Float32,
        ):
            o_vecs = list(o_vecs_in)
            r_loc = _r()
            if const_expr(key_tile == 64):
                vt_rd_ev = (r_loc << i32(7)) + (
                    ((r_loc & i32(7)) ^ (r_loc >> i32(3))) << i32(4)
                )
            else:
                vt_rd_ev = (r_loc << i32(6)) + (
                    (((r_loc >> i32(1)) & i32(3)) ^ (r_loc >> i32(3))) << i32(4)
                )
            pb = _peer_bperm()
            odd_h = _is_odd_h()
            total_ops = sub_tiles * 8
            v_cur = _load_v_op(vt_rd_ev, slot, 0, 0)
            v_nxt = _load_v_op(vt_rd_ev, slot, 0, 1)
            _sched_group(0x0100, 4, 0)

            p_cur = p0_op
            tile_sum = sum0
            p_nxt_my = None
            for idx in range_constexpr(total_ops):
                st = idx >> 3
                j = idx & 7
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
                if const_expr(is_db):
                    _sched_group(0x0008, 1, 0)
                elif const_expr(j == 3 or j == 7):
                    _sched_group(0x0008, 4, 0)
                v_cur = v_nxt
                if const_expr(idx + 2 < total_ops):
                    n_idx = idx + 2
                    v_nxt = _load_v_op(vt_rd_ev, slot, n_idx >> 3, n_idx & 7)
                    _sched_group(0x0100, 2, 0)
                if const_expr(st + 1 < sub_tiles and j == 7):
                    p_cur = _exchange_v4_to_p_op(p_nxt_my, odd_h, pb)

            new_sum = run_sum * rescale + tile_sum
            if const_expr(not xtx_native):
                new_sum = new_sum + _xhalf_f32(tile_sum, pb)
            return o_vecs, new_sum

        init_state = [_opaque_zero_v8f32() for _ in range_constexpr(8)] + [
            _raw(_neg_inf_f32()),
            _raw(f32(0.0)),
        ]

        # Unified fast-first + single merged edge loop (online softmax is
        # associative/commutative across disjoint KV tiles -> 1 edge loop
        # handles BOTH left window edge & right causal/tree tail, cutting code
        # size & SGPR/VGPR pressure for 0 spills across ALL 8 variants!).
        fast_key_begin = left_end << i32(key_shift)
        has_fast = n_fast > i32(0)
        mid_end = _readfirstlane(left_end + n_fast)
        n_right = _readfirstlane(s_end - mid_end)
        bt_buf = bt_p if const_expr(xtx_native) else _make_bt_smem_buf(bt_t)

        if const_expr(is_db):
            n_pairs = has_fast.select((n_fast - i32(1)) >> i32(1), i32(0))
            n_frem = _readfirstlane(n_fast - (n_pairs << i32(1)))
            rem_t0 = _readfirstlane(left_end + (n_pairs << i32(1)))
            n_edge_tot = _readfirstlane(my_tiles - (n_pairs << i32(1)))

            def _db_edge_tile(ei: fx.Int32) -> fx.Int32:
                in_frem = ei < n_frem
                ei2 = ei - n_frem
                if const_expr(has_window):
                    tail_t = (ei2 < n_left).select(
                        s_beg + ei2, mid_end + (ei2 - n_left)
                    )
                else:
                    tail_t = mid_end + ei2
                return in_frem.select(rem_t0 + ei, tail_t)

            p_if = scf.IfOp(_raw(has_work), [], has_else=False)
            with ir.InsertionPoint(p_if.then_block):
                ff_if = scf.IfOp(_raw(has_fast), [], has_else=True)
                with ir.InsertionPoint(ff_if.then_block):
                    pg0 = _page(bt_buf, _lpage_for(fast_key_begin))
                    rsrc0 = _make_rsrc_for_page(
                        kv_p, kv_head_off_64, page_stride_bytes, pg0
                    )
                    k0 = _issue_k_from_rsrc(rsrc0, fast_key_begin)
                    v0 = _issue_v_from_rsrc(rsrc0, fast_key_begin)
                    _stage_k(k0, 0)
                    _stage_v(v0, 0)
                    scf.YieldOp([])
                with ir.InsertionPoint(ff_if.else_block):
                    ks_e0 = s_beg << i32(key_shift)
                    k0 = _issue_kv_edge(ks_e0, False)
                    v0 = _issue_kv_edge(ks_e0, True)
                    _stage_k(k0, 0)
                    _stage_v(v0, 0)
                    scf.YieldOp([])
                _wg_barrier(_strip_barrier)
                scf.YieldOp([])

            def _db_half(ks, o_c, rm_c, rs_c, cur_s: int, nxt_s: int):
                ks_nxt = ks + i32(key_tile)
                pg_n = _page(bt_buf, _lpage_for(ks_nxt))
                rsrc_n = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_n
                )
                k_n = _issue_k_from_rsrc(rsrc_n, ks_nxt)
                sv = _compute_qk(cur_s)
                _stage_k(k_n, nxt_s)
                sc, o_c, rm_n, resc, nsh, p0, s0 = _softmax_head(
                    sv, o_c, rm_c, ks, True
                )
                _sched_barrier(0)
                v_n = _issue_v_from_rsrc(rsrc_n, ks_nxt)
                o_n, rs_n = _compute_pv(cur_s, o_c, sc, nsh, p0, s0, rs_c, resc)
                _stage_v(v_n, nxt_s)
                _wg_barrier(_strip_barrier)
                return o_n, rm_n, rs_n

            lb1 = arith.index_cast(ir.IndexType.get(), _i32(0))
            ub1 = arith.index_cast(ir.IndexType.get(), _raw(n_pairs))
            st1 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for1 = scf.ForOp(lb1, ub1, st1, init_state)
            with ir.InsertionPoint(for1.body):
                pi = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
                oc = [for1.inner_iter_args[j] for j in range_constexpr(8)]
                rmc = f32(for1.inner_iter_args[8])
                rsc = f32(for1.inner_iter_args[9])
                ks0 = fast_key_begin + (pi << i32(key_shift + 1))
                om, rmm, rsm = _db_half(ks0, oc, rmc, rsc, 0, 1)
                on, rmn, rsn = _db_half(ks0 + i32(key_tile), om, rmm, rsm, 1, 0)
                scf.YieldOp(on + [_raw(rmn), _raw(rsn)])
            mid_state = [for1.results[k] for k in range_constexpr(10)]

            lb2 = arith.index_cast(ir.IndexType.get(), _i32(0))
            ub2 = arith.index_cast(ir.IndexType.get(), _raw(n_edge_tot))
            for2 = scf.ForOp(lb2, ub2, st1, mid_state)
            with ir.InsertionPoint(for2.body):
                ei = i32(arith.index_cast(_ty("i32"), for2.induction_variable))
                oc = [for2.inner_iter_args[j] for j in range_constexpr(8)]
                rmc = f32(for2.inner_iter_args[8])
                rsc = f32(for2.inner_iter_args[9])
                ks = _db_edge_tile(ei) << i32(key_shift)
                sv = _compute_qk(0)
                sc, oc, rmn, resc, nsh, p0, s0 = _softmax_head(
                    sv, oc, rmc, ks, False
                )
                _sched_barrier(0)
                on, rsn = _compute_pv(0, oc, sc, nsh, p0, s0, rsc, resc)
                nxt_e = ei + i32(1)
                nx_if = scf.IfOp(_raw(nxt_e < n_edge_tot), [], has_else=False)
                with ir.InsertionPoint(nx_if.then_block):
                    nxt_ks = _db_edge_tile(nxt_e) << i32(key_shift)
                    kn = _issue_kv_edge(nxt_ks, False)
                    vn = _issue_kv_edge(nxt_ks, True)
                    _wg_barrier(_strip_barrier)
                    _stage_k(kn, 0)
                    _stage_v(vn, 0)
                    _wg_barrier(_strip_barrier)
                    scf.YieldOp([])
                scf.YieldOp(on + [_raw(rmn), _raw(rsn)])
            state_final = [for2.results[k] for k in range_constexpr(10)]
        else:
            # Phi-free hix2 fast loop (returns 1 SGPR pg0 instead of 66 VGPRs!)
            pg0_if = scf.IfOp(_raw(has_fast), [_ty("i32")], has_else=True)
            with ir.InsertionPoint(pg0_if.else_block):
                scf.YieldOp([_i32(0)])
            with ir.InsertionPoint(pg0_if.then_block):
                pg0 = _page(bt_buf, _lpage_for(fast_key_begin))
                rsrc0 = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg0
                )
                _stage_k(_issue_k_from_rsrc(rsrc0, fast_key_begin), 0)
                scf.YieldOp([_raw(pg0)])
            pg0_val = pg0_if.results[0]

            lb1 = arith.index_cast(ir.IndexType.get(), _i32(0))
            ub1 = arith.index_cast(ir.IndexType.get(), _raw(n_fast))
            st1 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for1 = scf.ForOp(lb1, ub1, st1, init_state + [pg0_val])
            with ir.InsertionPoint(for1.body):
                ti = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
                oc = [for1.inner_iter_args[j] for j in range_constexpr(8)]
                rmc = f32(for1.inner_iter_args[8])
                rsc = f32(for1.inner_iter_args[9])
                pg_c = i32(for1.inner_iter_args[10])
                ks = fast_key_begin + (ti << i32(key_shift))
                rsrc_c = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_c
                )
                _wg_barrier(_strip_barrier)
                v_regs = _issue_v_from_rsrc(rsrc_c, ks)

                sv = _compute_qk(0)
                sc, oc, rmn, resc, nsh, p0, s0 = _softmax_head(
                    sv, oc, rmc, ks, True
                )
                if const_expr(is_reused):
                    _wg_barrier(_strip_barrier)
                _stage_v(v_regs, 0)
                _wg_barrier(_strip_barrier)

                nxt_t = ti + i32(1)
                has_nxt = nxt_t < n_fast
                ks_nxt = fast_key_begin + (has_nxt.select(nxt_t, ti) << i32(key_shift))
                pg_n = _page(bt_buf, _lpage_for(ks_nxt))
                rsrc_n = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_n
                )
                k_n = _issue_k_from_rsrc(rsrc_n, ks_nxt)
                _sched_barrier(0)
                on, rsn = _compute_pv(0, oc, sc, nsh, p0, s0, rsc, resc)

                if const_expr(is_reused):
                    _wg_barrier(_strip_barrier)
                st_if = scf.IfOp(_raw(has_nxt), [], has_else=False)
                with ir.InsertionPoint(st_if.then_block):
                    _stage_k(k_n, 0)
                    scf.YieldOp([])
                scf.YieldOp(on + [_raw(rmn), _raw(rsn), _raw(pg_n)])
            fin_bar_if = scf.IfOp(_raw(has_fast), [], has_else=False)
            with ir.InsertionPoint(fin_bar_if.then_block):
                _wg_barrier(_strip_barrier)
                scf.YieldOp([])
            state_after_fast = [for1.results[k] for k in range_constexpr(10)]

            # Single merged edge loop for left window edge + right causal/tree tail
            n_edge = (
                _readfirstlane(n_left + n_right) if const_expr(has_window) else n_right
            )
            lb_e = arith.index_cast(ir.IndexType.get(), _i32(0))
            ub_e = arith.index_cast(ir.IndexType.get(), _raw(n_edge))
            for_e = scf.ForOp(lb_e, ub_e, st1, state_after_fast)
            with ir.InsertionPoint(for_e.body):
                ei = i32(arith.index_cast(_ty("i32"), for_e.induction_variable))
                oc = [for_e.inner_iter_args[j] for j in range_constexpr(8)]
                rmc = f32(for_e.inner_iter_args[8])
                rsc = f32(for_e.inner_iter_args[9])
                if const_expr(has_window):
                    t_id = (ei < n_left).select(s_beg + ei, mid_end + (ei - n_left))
                else:
                    t_id = mid_end + ei
                ks = t_id << i32(key_shift)
                kn = _issue_kv_edge(ks, False)
                _stage_k(kn, 0)
                if const_expr(is_reused):
                    _wg_barrier(_strip_barrier)
                    sv = _compute_qk(0)
                    sc, oc, rmn, resc, nsh, p0, s0 = _softmax_head(
                        sv, oc, rmc, ks, False
                    )
                    vn = _issue_kv_edge(ks, True)
                    _wg_barrier(_strip_barrier)
                    _stage_v(vn, 0)
                    _wg_barrier(_strip_barrier)
                    on, rsn = _compute_pv(0, oc, sc, nsh, p0, s0, rsc, resc)
                    _wg_barrier(_strip_barrier)
                else:
                    vn = _issue_kv_edge(ks, True)
                    _stage_v(vn, 0)
                    _wg_barrier(_strip_barrier)
                    sv = _compute_qk(0)
                    sc, oc, rmn, resc, nsh, p0, s0 = _softmax_head(
                        sv, oc, rmc, ks, False
                    )
                    _sched_barrier(0)
                    on, rsn = _compute_pv(0, oc, sc, nsh, p0, s0, rsc, resc)
                    _wg_barrier(_strip_barrier)
                scf.YieldOp(on + [_raw(rmn), _raw(rsn)])
            state_final = [for_e.results[k] for k in range_constexpr(10)]

        final_o = [state_final[j] for j in range_constexpr(8)]
        final_max = f32(state_final[8])
        final_sum = f32(state_final[9])

        if const_expr(xtx_native):
            # Both halves use the same maximum. Reduce their sums just once.
            final_sum = final_sum + _xhalf_f32(final_sum, _peer_bperm())

        # Compact Union-LDS Coalesced FP32 `o_part` + `(m_part, l_part)` Epilogue
        # Layout: o_part[row, qh, split, 128] (contiguous across splits!)
        if const_expr(not xtx_native):
            _wg_barrier(_strip_barrier)
        ep_if = scf.IfOp(_raw(row_active), [], has_else=False)
        with ir.InsertionPoint(ep_if.then_block):
            o_part_p = _address(o_part_t)
            m_part_p = _address(m_part_t)
            l_part_p = _address(l_part_t)
            ep_r = _r()
            ep_h = _h()
            ep_rh_base = _readfirstlane(
                row_safe * i32(num_q_heads) + (kv_head << i32(4))
            )
            ep_rh = i64(_raw(ep_rh_base)) + i64(_raw(ep_r))
            adj_sum = final_sum * f32(_TRUNC_SUM_SCALE)
            has_mass = adj_sum > f32(0.0)
            if_h0 = scf.IfOp(_raw(ep_h == i32(0)), [], has_else=False)
            with ir.InsertionPoint(if_h0.then_block):
                ml_idx = ep_rh * i64(_raw(ml_split_stride)) + i64(_raw(split_id))
                m_out = has_mass.select(final_max, _neg_inf_f32())
                l_out = has_mass.select(adj_sum, f32(0.0))
                llvm.store(_raw(m_out), _gep64(m_part_p, ml_idx * i64(4)), alignment=4)
                llvm.store(_raw(l_out), _gep64(l_part_p, ml_idx * i64(4)), alignment=4)
                scf.YieldOp([])

            if const_expr(xtx_native):
                # [row, head, split, D/16, parity, 8]. Empty splits write
                # zero so that merge can issue every load unconditionally.
                base = (ep_rh * i64(_raw(o_split_stride)) + i64(_raw(split_id))) * i64(
                    512
                )
                dst = _gep64(o_part_p, base + i64(_raw(ep_h << i32(5))))
                for j in range_constexpr(8):
                    llvm.store(final_o[j], _gep32(dst, j * 64), alignment=16)
            else:
                if_wo = scf.IfOp(_raw(has_work), [], has_else=False)
                with ir.InsertionPoint(if_wo.then_block):
                    o_base_64 = (
                        ep_rh * i64(_raw(o_split_stride)) + i64(_raw(split_id))
                    ) * i64(512)
                    w_ep_base = wave << i32(10)
                    for j in range_constexpr(8):
                        row_lds = w_ep_base + (ep_r << i32(6))
                        for e in range_constexpr(8):
                            val_f = llvm.extractelement(final_o[j], _i32(e))
                            col_d = i32(2 * e) + ep_h
                            llvm.store(
                                val_f,
                                _gep32(lds_ptr, row_lds + (col_d << i32(2))),
                                alignment=4,
                            )
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        rd_base = row_lds + (ep_h << i32(5))
                        v4_0 = llvm.load(
                            _vec(4, "f32"), _gep32(lds_ptr, rd_base), alignment=16
                        )
                        v4_1 = llvm.load(
                            _vec(4, "f32"),
                            _gep32(lds_ptr, rd_base + i32(16)),
                            alignment=16,
                        )
                        off_b = o_base_64 + i64(
                            _raw((i32(j * 16) + (ep_h << i32(3))) << i32(2))
                        )
                        llvm.store(v4_0, _gep64(o_part_p, off_b), alignment=16)
                        llvm.store(
                            v4_1, _gep64(o_part_p, off_b + i64(16)), alignment=16
                        )
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                    scf.YieldOp([])
            scf.YieldOp([])

    @flyc.jit
    def launch(
        q_t,
        kv_t,
        bt_t,
        tree_t,
        seqlens_t,
        o_part_t,
        m_part_t,
        l_part_t,
        num_tokens: fx.Int32,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        window_keys: fx.Int32,
        scale_log2: fx.Float32,
        grid_splits: fx.Int32,
        grid_hkv: fx.Int32,
        grid_rg: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            q_t,
            kv_t,
            bt_t,
            tree_t,
            seqlens_t,
            o_part_t,
            m_part_t,
            l_part_t,
            num_tokens,
            num_splits,
            o_split_stride,
            ml_split_stride,
            window_keys,
            scale_log2,
        ).launch(
            grid=(grid_splits, grid_hkv, grid_rg), block=(threads, 1, 1), stream=stream
        )

    return launch, wpe_hint


# ---------------------------------------------------------------------------
# Stage 2A: Wave32 Parallel-Weight 1-Pass Contiguous Split-KV Combine (sp<=32)
# ---------------------------------------------------------------------------


@functools.cache
def _build_strix_decode_s2_fast(_mutant: str = "") -> Callable:
    """Single-pass wave32 split-KV combine for `num_splits <= 32`.

    Loads `m_part[0..sp-1]` and `l_part[0..sp-1]` in 1 coalesced vector load,
    computes normalized per-split weights across all lanes simultaneously via
    5-step `ds_bpermute` butterfly + 1 parallel `v_exp_f32` + `v_rcp_f32`, then
    accumulates contiguous `o_part[row, qh, si, 128]` in a single tight loop
    using 1-cycle `v_readlane_b32`.
    """
    drop_split_mut = _mutant == "drop_split"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_stx_dec2_combine_fast{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        o_part_t: fx.Tensor,
        m_part_t: fx.Tensor,
        l_part_t: fx.Tensor,
        out_t: fx.Tensor,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        num_q_heads: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        o_part_p = _base(o_part_t)
        m_part_p = _base(m_part_t)
        l_part_p = _base(l_part_t)
        out_p = _base(out_t)

        lane = i32(fx.thread_idx.x)
        row = _readfirstlane(i32(fx.block_idx.x))
        qh = _readfirstlane(i32(fx.block_idx.y))

        neg_inf = _neg_inf_f32()
        eff_splits = _readfirstlane(
            (num_splits > i32(1)).select(num_splits - i32(1), num_splits)
            if const_expr(drop_split_mut)
            else num_splits
        )

        rh = i64(_raw(row)) * i64(_raw(num_q_heads)) + i64(_raw(qh))
        ml_base = rh * i64(_raw(ml_split_stride)) * i64(4)

        in_sp = lane < eff_splits
        lane_safe = in_sp.select(lane, i32(0))
        m_raw = f32(
            llvm.load(
                _ty("f32"),
                _gep64(m_part_p, ml_base + i64(_raw(lane_safe << i32(2)))),
                alignment=4,
            )
        )
        l_raw = f32(
            llvm.load(
                _ty("f32"),
                _gep64(l_part_p, ml_base + i64(_raw(lane_safe << i32(2)))),
                alignment=4,
            )
        )
        act_s = in_sp & (l_raw > f32(0.0))
        m_s = act_s.select(m_raw, neg_inf)
        l_s = act_s.select(l_raw, f32(0.0))

        # 5-step wave32 butterfly fmax -> m_all
        m_all = m_s
        for mask in range_constexpr(5):
            xor_v = 16 >> mask
            m_all = _fmax(m_all, _bperm_f32(m_all, (lane ^ i32(xor_v)) << i32(2)))
        safe_m = (m_all == neg_inf).select(f32(0.0), m_all)

        # Parallel exp2 + 5-step butterfly fadd -> pre-normalized weight per split
        w_s = act_s.select(_exp2(m_s - safe_m), f32(0.0))
        den = w_s * l_s
        for mask in range_constexpr(5):
            xor_v = 16 >> mask
            den = den + _bperm_f32(den, (lane ^ i32(xor_v)) << i32(2))
        inv_den = (den > f32(0.0)).select(_rcp(den), f32(0.0))
        norm_w_bits = llvm.bitcast(_ty("i32"), _raw(w_s * inv_den))

        o_base_64 = (
            rh * i64(_raw(o_split_stride)) * i64(128) + i64(_raw(lane << i32(2)))
        ) * i64(4)
        o_step_b = i64(512)
        last_s = (eff_splits > i32(0)).select(eff_splits - i32(1), i32(0))
        o0 = llvm.load(_vec(4, "f32"), _gep64(o_part_p, o_base_64), alignment=16)

        lb = arith.index_cast(ir.IndexType.get(), _i32(0))
        ub = arith.index_cast(ir.IndexType.get(), _raw(eff_splits))
        st = arith.index_cast(ir.IndexType.get(), _i32(1))
        lp = scf.ForOp(lb, ub, st, [_zero_v4f32(), o0])
        with ir.InsertionPoint(lp.body):
            si = i32(arith.index_cast(_ty("i32"), lp.induction_variable))
            co = lp.inner_iter_args[0]
            oc = lp.inner_iter_args[1]
            ns = ((si + i32(1)) < eff_splits).select(si + i32(1), last_s)
            o_nxt = llvm.load(
                _vec(4, "f32"),
                _gep64(o_part_p, o_base_64 + i64(_raw(ns)) * o_step_b),
                alignment=16,
            )
            w_cur = f32(llvm.bitcast(_ty("f32"), _readlane_i32(norm_w_bits, si)))
            act_w = w_cur > f32(0.0)
            no = llvm.mlir_undef(_vec(4, "f32"))
            for e in range_constexpr(4):
                ce = f32(llvm.extractelement(co, _i32(e)))
                oe = f32(llvm.extractelement(oc, _i32(e)))
                ne = act_w.select(_fma(oe, w_cur, ce), ce)
                no = llvm.insertelement(no, _raw(ne), _i32(e))
            scf.YieldOp([no, o_nxt])

        o_tot = lp.results[0]
        y = [f32(llvm.extractelement(o_tot, _i32(e))) for e in range_constexpr(4)]
        v2 = llvm.mlir_undef(_vec(2, "i32"))
        v2 = llvm.insertelement(v2, _pack_bf16x2_rne(y[0], y[1]), _i32(0))
        v2 = llvm.insertelement(v2, _pack_bf16x2_rne(y[2], y[3]), _i32(1))
        out_off = (rh * i64(128) + i64(_raw(lane << i32(2)))) * i64(2)
        llvm.store(v2, _gep64(out_p, out_off), alignment=8)

    @flyc.jit
    def launch(
        o_part_t: fx.Tensor,
        m_part_t: fx.Tensor,
        l_part_t: fx.Tensor,
        out_t: fx.Tensor,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        num_q_heads: fx.Int32,
        grid_rows: fx.Int32,
        grid_heads: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            o_part_t,
            m_part_t,
            l_part_t,
            out_t,
            num_splits,
            o_split_stride,
            ml_split_stride,
            num_q_heads,
        ).launch(grid=(grid_rows, grid_heads, 1), block=(32, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# Stage 2B: General Contiguous Wave32 Split-KV Combine (sp > 32)
# ---------------------------------------------------------------------------


@functools.cache
def _build_strix_decode_s2(_mutant: str = "") -> Callable:
    drop_split_mut = _mutant == "drop_split"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_stx_dec2_combine{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        o_part_t: fx.Tensor,
        m_part_t: fx.Tensor,
        l_part_t: fx.Tensor,
        out_t: fx.Tensor,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        num_q_heads: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        o_part_p = _base(o_part_t)
        m_part_p = _base(m_part_t)
        l_part_p = _base(l_part_t)
        out_p = _base(out_t)

        lane = i32(fx.thread_idx.x)
        row = _readfirstlane(i32(fx.block_idx.x))
        qh = _readfirstlane(i32(fx.block_idx.y))

        neg_inf = _neg_inf_f32()
        rh = i64(_raw(row)) * i64(_raw(num_q_heads)) + i64(_raw(qh))
        ml_base = rh * i64(_raw(ml_split_stride))
        p_m = _gep64(m_part_p, ml_base * i64(4))
        p_l = _gep64(l_part_p, ml_base * i64(4))

        eff_splits = (
            (num_splits > i32(1)).select(num_splits - i32(1), num_splits)
            if const_expr(drop_split_mut)
            else num_splits
        )
        last_s = (eff_splits > i32(0)).select(eff_splits - i32(1), i32(0))
        lb = arith.index_cast(ir.IndexType.get(), _i32(0))
        ub = arith.index_cast(ir.IndexType.get(), _raw(eff_splits))
        st = arith.index_cast(ir.IndexType.get(), _i32(1))

        m0 = f32(llvm.load(_ty("f32"), p_m, alignment=4))
        l0 = f32(llvm.load(_ty("f32"), p_l, alignment=4))
        lp1 = scf.ForOp(lb, ub, st, [_raw(neg_inf), _raw(m0), _raw(l0)])
        with ir.InsertionPoint(lp1.body):
            si = i32(arith.index_cast(_ty("i32"), lp1.induction_variable))
            cm = f32(lp1.inner_iter_args[0])
            ms = f32(lp1.inner_iter_args[1])
            ls = f32(lp1.inner_iter_args[2])
            ns = ((si + i32(1)) < eff_splits).select(si + i32(1), last_s)
            m_nxt = f32(llvm.load(_ty("f32"), _gep32(p_m, ns << i32(2)), alignment=4))
            l_nxt = f32(llvm.load(_ty("f32"), _gep32(p_l, ns << i32(2)), alignment=4))
            nm = (ls > f32(0.0)).select(_fmax(cm, ms), cm)
            scf.YieldOp([_raw(nm), _raw(m_nxt), _raw(l_nxt)])
        m_all = f32(lp1.results[0])
        safe_m = (m_all == neg_inf).select(f32(0.0), m_all)

        o_base_64 = (
            rh * i64(_raw(o_split_stride)) * i64(128) + i64(_raw(lane << i32(2)))
        ) * i64(4)
        o_step_b = i64(512)
        p_o0 = _gep64(o_part_p, o_base_64)

        m0_a = f32(llvm.load(_ty("f32"), p_m, alignment=4))
        l0_a = f32(llvm.load(_ty("f32"), p_l, alignment=4))
        o0 = llvm.load(_vec(4, "f32"), p_o0, alignment=16)

        lp2 = scf.ForOp(
            lb,
            ub,
            st,
            [_raw(f32(0.0)), _zero_v4f32(), _raw(m0_a), _raw(l0_a), o0],
        )
        with ir.InsertionPoint(lp2.body):
            si = i32(arith.index_cast(_ty("i32"), lp2.induction_variable))
            cden = f32(lp2.inner_iter_args[0])
            co = lp2.inner_iter_args[1]
            ms = f32(lp2.inner_iter_args[2])
            ls = f32(lp2.inner_iter_args[3])
            oc = lp2.inner_iter_args[4]

            ns = ((si + i32(1)) < eff_splits).select(si + i32(1), last_s)
            m_nxt = f32(llvm.load(_ty("f32"), _gep32(p_m, ns << i32(2)), alignment=4))
            l_nxt = f32(llvm.load(_ty("f32"), _gep32(p_l, ns << i32(2)), alignment=4))
            o_nxt = llvm.load(
                _vec(4, "f32"),
                _gep64(o_part_p, o_base_64 + i64(_raw(ns)) * o_step_b),
                alignment=16,
            )

            act = ls > f32(0.0)
            w = act.select(_exp2(ms - safe_m), f32(0.0))
            no = llvm.mlir_undef(_vec(4, "f32"))
            for e in range_constexpr(4):
                ce = f32(llvm.extractelement(co, _i32(e)))
                oe = f32(llvm.extractelement(oc, _i32(e)))
                ne = act.select(_fma(oe, w, ce), ce)
                no = llvm.insertelement(no, _raw(ne), _i32(e))
            nden = act.select(_fma(ls, w, cden), cden)
            scf.YieldOp([_raw(nden), no, _raw(m_nxt), _raw(l_nxt), o_nxt])

        den_tot = f32(lp2.results[0])
        o_tot = lp2.results[1]
        inv_l = (den_tot > f32(0.0)).select(_rcp(den_tot), f32(0.0))
        y = [
            f32(llvm.extractelement(o_tot, _i32(e))) * inv_l for e in range_constexpr(4)
        ]
        v2 = llvm.mlir_undef(_vec(2, "i32"))
        v2 = llvm.insertelement(v2, _pack_bf16x2_rne(y[0], y[1]), _i32(0))
        v2 = llvm.insertelement(v2, _pack_bf16x2_rne(y[2], y[3]), _i32(1))
        out_off = (rh * i64(128) + i64(_raw(lane << i32(2)))) * i64(2)
        llvm.store(v2, _gep64(out_p, out_off), alignment=8)

    @flyc.jit
    def launch(
        o_part_t: fx.Tensor,
        m_part_t: fx.Tensor,
        l_part_t: fx.Tensor,
        out_t: fx.Tensor,
        num_splits: fx.Int32,
        o_split_stride: fx.Int32,
        ml_split_stride: fx.Int32,
        num_q_heads: fx.Int32,
        grid_rows: fx.Int32,
        grid_heads: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            o_part_t,
            m_part_t,
            l_part_t,
            out_t,
            num_splits,
            o_split_stride,
            ml_split_stride,
            num_q_heads,
        ).launch(grid=(grid_rows, grid_heads, 1), block=(32, 1, 1), stream=stream)

    return launch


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
    # 64-bit byte offsets from `_base(t)` + runtime scalar args. Never call
    # `mark_shape_dynamic(0)` (FlyDSL packs dynamic dims as signed int32,
    # overflowing >4 GiB BF16 KV caches on 128 GiB Strix Halo).
    wrapped = [flyc.from_torch_tensor(t) for t in tensors]
    if waves_per_eu is not None:
        with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
            compiled = flyc.compile(launch, *wrapped, *runtime_args)
    else:
        compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled


def resolve_strix_decode_variant(
    variant: str | None = None,
    *,
    num_kv_heads: int = 2,
    max_seq_len: int = 0,
    window: int = 0,
) -> str:
    if variant is not None:
        mode = variant
    elif window > 0:
        mode = (
            getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT", "auto")
            or "auto"
        )
    else:
        mode = (
            getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_VARIANT", "auto")
            or "auto"
        )
    mode = mode.strip().lower()
    if mode in VALID_STRIX_DECODE_VARIANTS:
        return mode
    if mode == "auto":
        if window > 0:
            # SWA (2048 keys): default to 8-wave rg2_hix2_bc32_qs (16 KiB LDS,
            # sp=10 -> 40 WGs, 2.62 MB o_part) until silicon bench pins winner.
            return "rg2_hix2_bc32_qs"
        # Silicon-pinned (`stx-51`, Strix Halo, sp=20):
        return "db_qpin" if max_seq_len > 65536 else "hix2_split_qs"
    raise ValueError(
        f"Unknown Strix decode v2 variant={mode!r}; "
        f"expected 'auto' or one of {VALID_STRIX_DECODE_VARIANTS}"
    )


def resolve_strix_decode_plan(
    num_kv_heads: int = 2,
    *,
    max_seq_len: int = 0,
    window: int = 0,
    variant: str | None = None,
    num_splits: int | None = None,
) -> tuple[str, int]:
    vname = resolve_strix_decode_variant(
        variant, num_kv_heads=num_kv_heads, max_seq_len=max_seq_len, window=window
    )
    splits = (
        int(num_splits)
        if num_splits is not None
        else default_strix_decode_splits(
            num_kv_heads, max_seq_len=max_seq_len, window=window, variant=vname
        )
    )
    return vname, splits


def strix_long_decode_attn_v2(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    out: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    *,
    window: int = 0,
    paths: torch.Tensor | None = None,
    tree_rows: torch.Tensor | None = None,
    mask_u16: torch.Tensor | None = None,
    variant: str | None = None,
    num_splits: int | None = None,
    max_seq_len: int = 0,
    _strip_barrier: bool = False,
    _mutant_s1: str = "",
    _mutant_s2: str = "",
) -> None:
    """Launch 2-stage pure-FlyDSL `gfx1151` M<=16 full or SWA decode attention."""
    m, hq, d = q.shape
    if m == 0:
        return
    hkv = kv_cache.shape[1]
    block_size = kv_cache.shape[2]
    assert 1 <= m <= 16 and d == _HD and hq == hkv * _GQA and hkv in (1, 2)
    assert block_size in (16, 64)
    assert q.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16
    win_keys = int(window) if window and int(window) > 0 else 0
    has_window = win_keys > 0
    if has_window:
        assert win_keys >= m, f"window={win_keys} must be >= num_tokens={m}"

    sl_1d = (
        seq_lens.to(torch.int32) if seq_lens.dtype != torch.int32 else seq_lens
    ).contiguous().reshape(-1)
    if paths is not None:
        tree_mode = 1
        tree_t = (
            paths.to(torch.int32) if paths.dtype != torch.int32 else paths
        ).contiguous().reshape(-1)
    elif tree_rows is not None:
        tree_mode = 2
        tree_t = (
            tree_rows.to(torch.int32)
            if tree_rows.dtype != torch.int32
            else tree_rows
        ).contiguous().reshape(-1)
    elif mask_u16 is not None:
        tree_mode = 3
        tree_t = (
            mask_u16.to(torch.int32) if mask_u16.dtype != torch.int32 else mask_u16
        ).contiguous().reshape(-1)
    else:
        tree_mode = 0
        tree_t = sl_1d

    eff_seq = 0 if torch.cuda.is_current_stream_capturing() else int(max_seq_len)
    vname, splits = resolve_strix_decode_plan(
        hkv,
        max_seq_len=eff_seq,
        window=win_keys,
        variant=variant,
        num_splits=num_splits,
    )
    o_part, m_part, l_part = _get_scratch(q.device, m, hq, splits)
    o_split_stride = o_part.shape[2]
    ml_split_stride = m_part.shape[2]
    scale_log2 = float(scale) * _LOG2E
    bt_1d = (
        block_table.to(torch.int32)
        if block_table.dtype != torch.int32
        else block_table
    ).contiguous().reshape(-1)
    stream = fx.Stream(torch.cuda.current_stream(q.device).cuda_stream)

    grid_rg = (1 if m <= 8 else 2) if vname in _RG2_VARIANTS else 1

    s1_launch, wpe = _build_strix_decode_s1(
        vname, hkv, block_size, tree_mode, has_window, _strip_barrier, _mutant_s1
    )
    s1_key = (
        "stx_dec2_s1",
        q.device,
        vname,
        hkv,
        block_size,
        tree_mode,
        bool(has_window),
        bool(_strip_barrier),
        _mutant_s1,
    )
    _run_compiled(
        s1_key,
        s1_launch,
        (
            q,
            kv_cache,
            bt_1d,
            tree_t,
            sl_1d,
            o_part,
            m_part,
            l_part,
        ),
        (
            int(m),
            int(splits),
            int(o_split_stride),
            int(ml_split_stride),
            int(win_keys),
            float(scale_log2),
            int(splits),
            int(hkv),
            int(grid_rg),
            stream,
        ),
        waves_per_eu=wpe,
    )

    if splits <= 32:
        s2_launch = _build_strix_decode_s2_fast(_mutant_s2)
        s2_key = ("stx_dec2_s2_fast", q.device, _mutant_s2)
    else:
        s2_launch = _build_strix_decode_s2(_mutant_s2)
        s2_key = ("stx_dec2_s2", q.device, _mutant_s2)
    _run_compiled(
        s2_key,
        s2_launch,
        (
            o_part,
            m_part,
            l_part,
            out,
        ),
        (
            int(splits),
            int(o_split_stride),
            int(ml_split_stride),
            int(hq),
            int(m),
            int(hq),
            stream,
        ),
    )


def warm_up_strix_long_decode_attn_v2(
    device: torch.device,
    *,
    num_kv_heads: int = 2,
    block_sizes: tuple[int, ...] = (16, 64),
    tree_modes: tuple[int, ...] = (0, 1, 2),
    include_full: bool = True,
    include_swa: bool = False,
) -> None:
    """Precompile reachable `gfx1151` full & SWA decode v2 kernels (0 late JIT)."""
    if not is_strix_long_decode_attn_v2_supported(device):
        return
    hq = num_kv_heads * _GQA
    m = 16
    q = torch.zeros((m, hq, _HD), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(q)
    sl = torch.tensor([m], dtype=torch.int32, device=device)
    rows_cpu = torch.arange(16, dtype=torch.int32)
    paths = torch.cat((rows_cpu[:, None], rows_cpu.expand(16, 16)), dim=1).to(device)
    tree_rows = torch.stack(((1 << (rows_cpu + 1)) - 1, rows_cpu), dim=1).to(device)
    scale = 1.0 / math.sqrt(_HD)

    plans: list[tuple[str, int, int]] = []  # (variant, splits, window)
    if include_full:
        raw_f = (
            getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_VARIANT", "auto")
            or "auto"
        ).strip().lower()
        if raw_f in VALID_STRIX_DECODE_VARIANTS:
            sp_f = default_strix_decode_splits(num_kv_heads, window=0, variant=raw_f)
            plans.append((raw_f, sp_f, 0))
        else:
            for vn in ("hix2_split_qs", "db_qpin"):
                plans.append(
                    (
                        vn,
                        default_strix_decode_splits(num_kv_heads, window=0, variant=vn),
                        0,
                    )
                )
    if include_swa:
        raw_s = (
            getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT", "auto")
            or "auto"
        ).strip().lower()
        vn_s = (
            raw_s
            if raw_s in VALID_STRIX_DECODE_VARIANTS
            else resolve_strix_decode_variant(
                "auto", num_kv_heads=num_kv_heads, window=2048
            )
        )
        sp_s = default_strix_decode_splits(num_kv_heads, window=2048, variant=vn_s)
        plans.append((vn_s, sp_s, 2048))

    for bs in block_sizes:
        kv = torch.zeros(
            (1, num_kv_heads, bs, 2 * _HD), dtype=torch.bfloat16, device=device
        )
        bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
        for vname, cur_sp, win_k in plans:
            for tm in tree_modes:
                strix_long_decode_attn_v2(
                    q,
                    kv,
                    bt,
                    out,
                    sl,
                    scale,
                    window=win_k,
                    paths=paths if tm == 1 else None,
                    tree_rows=tree_rows if tm == 2 else None,
                    variant=vname,
                    num_splits=cur_sp,
                )
            # Also exercise m=1 (grid_rg=1 on rg2 SWA variants) so single-token
            # AR / short verify steps never trigger post-warmup JIT.
            if 0 in tree_modes:
                strix_long_decode_attn_v2(
                    q[:1],
                    kv,
                    bt,
                    out[:1],
                    sl,
                    scale,
                    window=win_k,
                    variant=vname,
                    num_splits=cur_sp,
                )
