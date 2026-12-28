# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ultra-TOPS native FlyDSL 0.5.5 RDNA 4 (`gfx1201`) W4A8 v5 kernel suite.

Implements Deliverable 2 (`VLLM_ROCM_GLIMMER_R9700_W4A8_V5`, `..._SPEC`) AND
the shared zero-preprocess `iu4` GEMM engines consumed by Deliverable 1
(`VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5`):

1. **`ab_direct_v5`** (True double-buffered `A+B` LDS, ZERO `split_planes` launch):
   - Reads raw `qx` `[M, K]` INT8 directly via 32-byte L2-coalesced `b128`
     loads (`pos = lane >> 1`, `half = lane & 1`), unpacks nibbles in registers,
     and stores into `A`-LDS with the exact 0-bank-conflict XOR bijection
     `slot(pos, half) = (half << 4) | (pos ^ (half << 3))` (0 bank conflicts on
     both `ds_store_b64` and `ds_load_2addr_b64`!).
   - Uses 8-VGPR `tmp_hi` folding (`acc += (tmp_hi << 4)` via single-cycle
     `v_lshl_add_u32`), saving 56 VGPRs vs dual `acc_hi`/`acc_lo` and unlocking
     `TM=2, TN=4` (`128` `iu4` WMMAs/wave) on `128x256` (`W/V=16.0`, `3x` less
     L2 traffic than `128x128` `B`-LDS!), `64x256`, `128x128`, `64x128`, and
     `48x128` tiles with both `k_stage=64` and `k_stage=128` (`2` bars/group).

2. **`bl_direct_v5`** (Full-`K=256` / `K=128` double-buffered `B`-LDS, ZERO
   `split_planes` launch):
   - Only `1` barrier per entire `K=256` group (`k_stage=256`), adjacent-`k32`
     `B`-LDS layout (`[k64, tile_slot, k32_in_k64, lane, 2 dw]`) so `1x
     ds_load_2addr_b64` feeds `8` WMMAs (`0.125` DS/WMMA for `TM=2`), exact
     `v_cvt_f32_i32` (saves 64 VALU/group vs magic-bias trick), and 1-`k64`-ahead
     raw `qx` prefetch (`kloop_vm0 == 0`).

3. **`m16_iu4_v5`** (Ultra-BW `sk=1` `M=3..32` `m16_ldsx` & `m16_reg`):
   - Shared `4/8 KiB` LDS-X (0 weight LDS) or 0-LDS-K-loop direct register `iu4`
     for both standalone W4A8 (`M=16..32`) and paired SwiGLU (`M=3..32`), with
     strict `M=1..32` cross-M row invariance (`diff_bytes == 0`).

Hard RDNA 4 (`gfx1201`) ISA & compliance invariants across every kernel:
- 100% pure FlyDSL 0.5.5 (ZERO HIP C++, ZERO Triton, ZERO `llvm.inline_asm`,
  ZERO weight repacking — reads untouched `int4_rdna4.pack()` tensors).
- `sMax <= 128` (`b256 == 0`), `permlanex16 == 0` (ENTIRE binary, K-loop AND
  epilogue!), `0` VGPR/SGPR spills, `0` private/scratch bytes, `kloop_vm0 == 0`.
- Strictly cached `CompiledFunction` launch (`functools.partial(_run_compiled,
  launch)` -> `compiles == 0, retraces == 0`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


def _i32(value):
    return fx.Int32(value).ir_value()


def _flag(value: bool):
    i1 = ir.IntegerType.get_signless(1)
    return llvm.mlir_constant(ir.IntegerAttr.get(i1, int(value)))


def _uniform(value):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(value)], [], [])
    )


def _lane_id():
    """Pure native intrinsic Wave32 lane ID (ZERO inline asm)."""
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
    )


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(hint)]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _store(ptr, offset, words, width: int = 4, soffset=0):
    vec = fx.Vector.from_elements(words, fx.Int32)
    name = f"v{width}i32"
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(0),
    ]
    llvm.call_intrinsic(None, f"llvm.amdgcn.raw.ptr.buffer.store.{name}", args, [], [])


def _load_f16_raw(ptr, offset, soffset=0):
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    return llvm.call_intrinsic(
        ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
    )


def _f16_to_f32(half_val):
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, half_val))


def _sload4(ptr, offset):
    """FlyDSL 0.5.5 native 128-bit scalar load (`count=4` ONLY -> `sMax <= 128`)."""
    vec = fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)
    return (fx.Int32(vec[0]), fx.Int32(vec[1]), fx.Int32(vec[2]), fx.Int32(vec[3]))


def _sload1(ptr, offset):
    """FlyDSL 0.5.5 native 32-bit scalar load (`count=1`)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=1))


def _load_tile_factors_b128(fp, zp, f_dw):
    """Load 16 FP16 `ws` and 16 FP16 `off` strictly via 128-bit `s_buffer_load`.

    Interleaves `fp`/`zp` with `sched_barrier(0)` so LLVM never merges two
    adjacent `b128` scalar loads into `s_buffer_load_b256` (`sMax <= 128`).
    """
    fdw0 = _uniform(f_dw)
    ws_lo = _sload4(fp, fdw0)
    off_lo = _sload4(zp, fdw0)
    fx.rocdl.sched_barrier(0)
    fdw1 = _uniform(fdw0 + 4)
    ws_hi = _sload4(fp, fdw1)
    off_hi = _sload4(zp, fdw1)
    return ws_lo, ws_hi, off_lo, off_hi


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _bits_f32(word):
    return fx.Int32(word).bitcast(fx.Float32)


def _unpack_f16_pair(word):
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _bf16_f32(val):
    return fx.Float32(
        llvm.fpext(
            ir.F32Type.get(),
            llvm.fptrunc(ir.BF16Type.get(), fx.Float32(val).ir_value()),
        )
    )


def _bf16_pair(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v0).to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v1).to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _bf16_pair_raw(h0_raw, h1_raw):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, h0_raw))
    b1 = llvm.zext(i32, llvm.bitcast(i16, h1_raw))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _swiglu_bf16(g_acc, u_acc, scale, single_round: bool, drop_silu: bool = False):
    """Exact BF16 SwiGLU matching `int4_rdna4.w4a8()` + `fuse_mlp`."""
    g_bf16 = _bf16_f32(fx.Float32(g_acc) * scale)
    u_bf16 = _bf16_f32(fx.Float32(u_acc) * scale)
    if const_expr(drop_silu):
        act = g_bf16
    else:
        exp_v = fx.Float32(llvm.intr_exp((-g_bf16).ir_value()))
        act = g_bf16 / (fx.Float32(1.0) + exp_v)
        if const_expr(not single_round):
            act = _bf16_f32(act)
    h_raw = llvm.fptrunc(ir.BF16Type.get(), (act * u_bf16).ir_value())
    h_f32 = fx.Float32(llvm.fpext(ir.F32Type.get(), h_raw))
    return h_raw, h_f32


def _wmma_iu4_ab(w2, x2, acc, signed_x: bool):
    """A/B-swapped `v_wmma_i32_16x16x32_iu4`: A_hw=W (uint4), B_hw=X (int4/uint4)."""
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v = fx.Vector.from_elements(w2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(x2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=False, sign_b=signed_x, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _dot4(a, b, acc):
    """Hardware `v_dot4_i32_iu8`: signed INT8 `a` x unsigned UINT8 `b`."""
    args = [_flag(True), _i32(a), _flag(False), _i32(b), _i32(acc), _flag(False)]
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.amdgcn.sudot4", args, [], []))


def _nibbles(words):
    """Split 16 INT8 bytes (4 dwords) into `(hi[2], lo[2])` UINT4/INT4 planes."""
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _fold_hi_into_acc(acc_v, tmp_hi):
    """Exact INT32 fold: `acc_v + (tmp_hi << 4)` -> 8x `v_lshl_add_u32`."""
    return fx.Vector.from_elements(
        [fx.Int32(acc_v[e]) + (fx.Int32(tmp_hi[e]) << 4) for e in range_constexpr(8)],
        fx.Int32,
    )


def _code_offset(tile, k: int, block, pos):
    return tile // 2 * (k * 16) + block * 512 + (tile % 2 * 16 + pos) * 16


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


def _if_then(cond, fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([])


def _swizzle_pid(pid, grid_m, grid_n, group_n: int):
    if const_expr(group_n > 1):
        strip_size = _uniform(grid_m * group_n)
        strip = _uniform(pid // strip_size)
        first_n = _uniform(strip * group_n)
        rem_n_blk = _uniform(grid_n - first_n)
        gsz_n = _uniform((rem_n_blk < group_n).select(rem_n_blk, fx.Int32(group_n)))
        in_strip = _uniform(pid % strip_size)
        m_block = _uniform(in_strip // gsz_n)
        n_block = _uniform(first_n + in_strip % gsz_n)
        return m_block, n_block
    return _uniform(pid % grid_m), _uniform(pid // grid_m)


def _select_unpack_tile_factors(ws_lo, ws_hi, off_lo, off_hi, is_h0):
    ws_v, off_v = [], []
    for e in range_constexpr(4):
        ww = is_h0.select(ws_lo[e], ws_hi[e])
        ow = is_h0.select(off_lo[e], off_hi[e])
        w0, w1 = _unpack_f16_pair(ww)
        o0, o1 = _unpack_f16_pair(ow)
        ws_v.append(w0)
        ws_v.append(w1)
        off_v.append(o0)
        off_v.append(o1)
    return ws_v, off_v


# ============================================================================
# Shared Epilogues (64-bit indexing -> M=8192+ safe; ZERO `v_permlanex16`!)
# ============================================================================


def _epilogue_w4a8_direct(
    op,
    xs,
    res,
    row0,
    band0,
    tile0,
    wtile0,
    m,
    n,
    TM: int,
    TN: int,
    HAS_TOTAL: bool,
):
    """Direct register->global coalesced `global_store_b128` BF16 epilogue."""
    ep_lane = _lane_id()
    ep_pos = ep_lane & 15
    ep_half = ep_lane >> 4
    n_dw = fx.Int64(n // 2)
    n_tiles = _uniform(n // 16)

    for b in range_constexpr(TM):
        row = row0 + (band0 + b) * 16 + ep_pos
        row_ok = row < m

        def _emit_row(b_idx=b, r_val=row):
            scale = fx.Float32(xs[r_val])
            row_dw = fx.Int64(r_val) * n_dw
            for j in range_constexpr(TN):
                t_idx = _uniform(tile0 + wtile0 + j)

                def _emit_tile(j_idx=j, ti=t_idx):
                    col0 = ti * 16 + (ep_half << 3)
                    c = b_idx * TN + j_idx
                    words = []
                    for e in range_constexpr(4):
                        v0_f = fx.Float32(res[c * 8 + 2 * e])
                        v1_f = fx.Float32(res[c * 8 + 2 * e + 1])
                        if const_expr(not HAS_TOTAL):
                            v0_f = fx.Float32(0.0) + v0_f
                            v1_f = fx.Float32(0.0) + v1_f
                        words.append(_bf16_pair(v0_f * scale, v1_f * scale))
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (row_dw + fx.Int64(col0 // 2)),
                    )

                _if_then(t_idx < n_tiles, _emit_tile)

        _if_then(row_ok, _emit_row)


def _epilogue_swiglu_direct(
    hp,
    peak_p,
    xs,
    peak_lds_i32,
    res_g,
    res_u,
    row0,
    wm,
    wn,
    out_tile0,
    n_block,
    m,
    half_n,
    grid_n,
    TM: int,
    N_PAIRS: int,
    waves_m: int,
    waves_n: int,
    HAS_TOTAL: bool,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
    interleaved: bool = False,
):
    """Direct register->global BF16 SwiGLU + tile-peak epilogue (ZERO `plx`!).

    Stores each half-wave's row peak `(wn * 2 + ep_half)` into `peak_lds_i32`,
    syncs once via `_barrier()`, and reduces `2 * waves_n` peaks per row in
    `wn == 0` — eliminating `shuffle_xor(16, 32)` so `v_permlanex16 == 0`
    across the ENTIRE compiled binary!
    """
    ep_lane = _lane_id()
    ep_pos = ep_lane & 15
    ep_half = ep_lane >> 4
    BM_WAVE = 16 * TM
    SLOTS = 2 * waves_n
    half_tiles16 = _uniform(half_n // 16)
    n_half_dw = fx.Int64(half_n // 2)
    grid_n_i64 = fx.Int64(grid_n)
    wm_peak_off = _uniform(wm * (BM_WAVE * SLOTS))
    drop_silu = _mutant == "drop_silu"

    for r in range_constexpr(TM):
        r_loc = r * 16 + ep_pos
        row = row0 + wm * BM_WAVE + r_loc
        row_ok = row < m
        r_safe = row_ok.select(row, fx.Int32(0))
        scale = fx.Float32(xs[r_safe])
        p_max = fx.Float32(0.0)

        for p_idx in range_constexpr(N_PAIRS):
            out_t = _uniform(out_tile0 + wn * N_PAIRS + p_idx)
            t_ok = out_t < half_tiles16
            if const_expr(interleaved):
                cg = (r * (2 * N_PAIRS) + 2 * p_idx) * 8
                cu = cg + 8
            else:
                cg = (r * N_PAIRS + p_idx) * 8
                cu = cg
            pair_words = []
            for e in range_constexpr(4):
                i0, i1 = 2 * e, 2 * e + 1
                gv0 = fx.Float32(res_g[cg + i0])
                uv0 = fx.Float32(res_u[cu + i0])
                gv1 = fx.Float32(res_g[cg + i1])
                uv1 = fx.Float32(res_u[cu + i1])
                if const_expr(not HAS_TOTAL):
                    gv0 = fx.Float32(0.0) + gv0
                    uv0 = fx.Float32(0.0) + uv0
                    gv1 = fx.Float32(0.0) + gv1
                    uv1 = fx.Float32(0.0) + uv1
                h0_raw, h0_f = _swiglu_bf16(gv0, uv0, scale, single_round, drop_silu)
                h1_raw, h1_f = _swiglu_bf16(gv1, uv1, scale, single_round, drop_silu)
                pair_words.append(_bf16_pair_raw(h0_raw, h1_raw))
                a0 = fx.Float32(llvm.intr_fabs(h0_f.ir_value()))
                a1 = fx.Float32(llvm.intr_fabs(h1_f.ir_value()))
                pm = fx.Float32(llvm.intr_maxnum(a0.ir_value(), a1.ir_value()))
                pm = t_ok.select(pm, fx.Float32(0.0))
                p_max = fx.Float32(llvm.intr_maxnum(p_max.ir_value(), pm.ir_value()))

            def _store_h(ot=out_t, pw=pair_words, rv=row):
                col0 = ot * 16 + (ep_half << 3)
                fx.ptr_store(
                    fx.Vector.from_elements(pw, fx.Int32),
                    hp + (fx.Int64(rv) * n_half_dw + fx.Int64(col0 // 2)),
                )

            _if_then(row_ok & t_ok, _store_h)

        # Write both halves (ep_half=0 and ep_half=1) into reused LDS — ZERO plx!
        fx.ptr_store(
            p_max.bitcast(fx.Int32),
            peak_lds_i32 + (wm_peak_off + r_loc * SLOTS + wn * 2 + ep_half),
        )

    if const_expr(not _strip_barrier):
        _barrier()

    def _reduce_peaks():
        rl_lane = _lane_id()
        for r_pass in range_constexpr(-(-BM_WAVE // 32)):
            rl = rl_lane + r_pass * 32

            def _emit_r(rl_v=rl):
                row = row0 + wm * BM_WAVE + rl_v

                def _do_row(rv=row, rl_inner=rl_v):
                    p_acc = fx.Float32(0.0)
                    base_p = wm_peak_off + rl_inner * SLOTS
                    for s_i in range_constexpr(SLOTS):
                        val = fx.ptr_load(
                            peak_lds_i32 + (base_p + s_i), result_type=fx.Int32
                        ).bitcast(fx.Float32)
                        p_acc = fx.Float32(
                            llvm.intr_maxnum(p_acc.ir_value(), val.ir_value())
                        )
                    fx.ptr_store(
                        p_acc,
                        peak_p + (fx.Int64(rv) * grid_n_i64 + fx.Int64(n_block)),
                    )

                _if_then(row < m, _do_row)

            if const_expr((r_pass + 1) * 32 <= BM_WAVE):
                _emit_r()
            else:
                _if_then(rl < fx.Int32(BM_WAVE), _emit_r)

    if const_expr(waves_n > 1):
        _if_then(wn == 0, _reduce_peaks)
    else:
        _reduce_peaks()


# ============================================================================
# Unified V5 Configuration & SPEC Override System
# ============================================================================


@dataclass(frozen=True)
class V5TileConfig:
    """Unified tile descriptor across `ab_v5`, `bl_v5`, and `m16_v5`.

    For paired SwiGLU (`is_swiglu=True`), `bn` is the TOTAL column width
    (`bn = 2 * bn_out`: `bn // 2` gate + `bn // 2` up cols) for `ab_v5` and
    `bl_v5`, and `bn` is the OUTPUT column width (`bn_out`) for `m16_ldsx` /
    `m16_reg` / `sw_m1_dot4`.
    """

    family: str  # "ab_v5" | "bl_v5" | "m16_ldsx" | "m16_reg" | "sw_m1_dot4"
    bm: int
    bn: int
    waves_m: int = 1
    waves_n: int = 4
    k_stage: int = 64
    waves_k: int = 1
    depth: int = 2
    group_n: int = 8
    hint: int = 0


# Named tile registry for `VLLM_ROCM_GLIMMER_R9700_W4A8_V5_SPEC` & sweep harnesses.
NAMED_V5_TILES: dict[str, V5TileConfig] = {
    # --- Ultra-TOPS 256-col & 128-col Double-Buffered A+B LDS (0 split_planes!) ---
    "ab_128x256_w4x4_ks64": V5TileConfig("ab_v5", 128, 256, 4, 4, 64, 1, 2, 8, 0),
    "ab_128x256_w4x4_ks64_gn4": V5TileConfig("ab_v5", 128, 256, 4, 4, 64, 1, 2, 4, 0),
    "ab_128x256_w8x4_ks64": V5TileConfig("ab_v5", 128, 256, 8, 4, 64, 1, 2, 8, 0),
    "ab_128x256_w8x4_ks64_gn4": V5TileConfig("ab_v5", 128, 256, 8, 4, 64, 1, 2, 4, 0),
    "ab_64x256_w4x4_ks64": V5TileConfig("ab_v5", 64, 256, 4, 4, 64, 1, 2, 8, 0),
    "ab_64x256_w4x4_ks64_gn4": V5TileConfig("ab_v5", 64, 256, 4, 4, 64, 1, 2, 4, 0),
    "ab_64x256_w4x4_ks128": V5TileConfig("ab_v5", 64, 256, 4, 4, 128, 1, 2, 8, 0),
    "ab_64x256_w4x4_ks128_gn4": V5TileConfig("ab_v5", 64, 256, 4, 4, 128, 1, 2, 4, 0),
    "ab_128x128_w4x4_ks64": V5TileConfig("ab_v5", 128, 128, 4, 4, 64, 1, 2, 8, 0),
    "ab_128x128_w4x4_ks64_gn4": V5TileConfig("ab_v5", 128, 128, 4, 4, 64, 1, 2, 4, 0),
    "ab_64x128_w2x4_ks128": V5TileConfig("ab_v5", 64, 128, 2, 4, 128, 1, 2, 4, 0),
    "ab_64x128_w4x2_ks64": V5TileConfig("ab_v5", 64, 128, 4, 2, 64, 1, 2, 4, 0),
    "ab_48x128_w3x2_ks64": V5TileConfig("ab_v5", 48, 128, 3, 2, 64, 1, 2, 4, 0),
    # --- Full-K=256 / K=128 Double-Buffered B-LDS (1-2 bars/G, 0 split_planes!) ---
    "bl_128x128_w4x2_ks256": V5TileConfig("bl_v5", 128, 128, 4, 2, 256, 1, 2, 8, 0),
    "bl_128x128_w4x2_ks256_gn4": V5TileConfig("bl_v5", 128, 128, 4, 2, 256, 1, 2, 4, 0),
    "bl_128x128_w8x2_ks256": V5TileConfig("bl_v5", 128, 128, 8, 2, 256, 1, 2, 8, 0),
    "bl_128x128_w8x2_ks256_gn4": V5TileConfig("bl_v5", 128, 128, 8, 2, 256, 1, 2, 4, 0),
    "bl_64x128_w4x2_ks256": V5TileConfig("bl_v5", 64, 128, 4, 2, 256, 1, 2, 4, 0),
    "bl_128x256_w4x4_ks128": V5TileConfig("bl_v5", 128, 256, 4, 4, 128, 1, 2, 8, 0),
    "bl_128x256_w4x4_ks128_gn4": V5TileConfig("bl_v5", 128, 256, 4, 4, 128, 1, 2, 4, 0),
    # --- Ultra-BW M=16..32 `sk=1` Direct-`iu4` (0 weight LDS, 0 plx!) ---
    "m16_ldsx_bn64_wk1_d2": V5TileConfig("m16_ldsx", 16, 64, 1, 4, 256, 1, 2, 1, 1),
    "m16_ldsx_bn64_wk2_d2": V5TileConfig("m16_ldsx", 16, 64, 1, 4, 256, 2, 2, 1, 1),
    "m16_ldsx_bn128_wk1_d2": V5TileConfig("m16_ldsx", 16, 128, 1, 8, 256, 1, 2, 1, 1),
    "m16_reg_bn64_wk1_d2": V5TileConfig("m16_reg", 16, 64, 1, 4, 256, 1, 2, 1, 1),
    "m16_reg_bn64_wk2_d2": V5TileConfig("m16_reg", 16, 64, 1, 4, 256, 2, 2, 1, 1),
    "m32_ldsx_bn64_wk1_d2": V5TileConfig("m16_ldsx", 32, 64, 1, 4, 256, 1, 2, 1, 1),
    "m32_ldsx_bn64_wk2_d2": V5TileConfig("m16_ldsx", 32, 64, 1, 4, 256, 2, 2, 1, 1),
    # --- Ultra-BW M=1..2 Paired SwiGLU `dot4` (SMEM qx, 0 plx!) ---
    "sw_m1_dot4_r1_bn32_wk1_d2": V5TileConfig(
        "sw_m1_dot4", 1, 32, 1, 1, 256, 1, 2, 1, 1
    ),
    "sw_m1_dot4_r1_bn32_wk2_d2": V5TileConfig(
        "sw_m1_dot4", 1, 32, 1, 1, 256, 2, 2, 1, 1
    ),
    "sw_m1_dot4_r2_bn32_wk1_d2": V5TileConfig(
        "sw_m1_dot4", 2, 32, 1, 1, 256, 1, 2, 1, 1
    ),
    "sw_m1_dot4_r2_bn32_wk2_d2": V5TileConfig(
        "sw_m1_dot4", 2, 32, 1, 1, 256, 2, 2, 1, 1
    ),
}


def _proj_tag(n: int, k: int, is_swiglu: bool = False) -> str:
    if is_swiglu:
        return "swiglu"
    if (n, k) in ((8704, 6656), (4352, 6656)):
        return "qkv"
    if (n, k) in ((6656, 4096), (6656, 2048)):
        return "o"
    if (n, k) in ((6656, 19968), (6656, 9984)):
        return "dn"
    if (n, k) in ((39936, 6656), (19968, 6656)):
        return "gu"
    if n >= 100000:
        return "head"
    return "other"


@functools.cache
def parse_w4a8_v5_spec(spec: str) -> dict:
    """Parse `VLLM_ROCM_GLIMMER_R9700_W4A8_V5_SPEC` into structured overrides.

    Supported clauses (comma-separated):
      - `min_m=<int>`, `max_m=<int>`
      - `qkv|o|dn|gu|head|swiglu=0|1`
      - `<proj>:<M>=<tile|off>` (exact row count)
      - `<proj>:<lo>..<hi>=<tile|off>` (inclusive row range)
      - `<M>x<N>x<K>=<tile|off>` (exact GEMM shape)
    """
    out: dict = {
        "min_m": 16,
        "max_m": 1 << 30,
        "enabled": {},
        "proj_exact": {},
        "proj_ranges": [],
        "shape_exact": {},
    }
    if not spec or not spec.strip():
        return out
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok or "=" not in tok:
            continue
        lhs, rhs = (p.strip() for p in tok.split("=", 1))
        if lhs == "min_m":
            out["min_m"] = int(rhs)
        elif lhs == "max_m":
            out["max_m"] = int(rhs)
        elif lhs in ("qkv", "o", "dn", "gu", "head", "swiglu"):
            out["enabled"][lhs] = rhs.lower() in ("1", "true", "on")
        elif ":" in lhs:
            proj, m_part = (p.strip() for p in lhs.split(":", 1))
            if ".." in m_part:
                lo_s, hi_s = m_part.split("..", 1)
                out["proj_ranges"].append((proj, int(lo_s), int(hi_s), rhs))
            else:
                out["proj_exact"][(proj, int(m_part))] = rhs
        elif lhs.count("x") == 2:
            ms, ns, ks = lhs.split("x")
            out["shape_exact"][(int(ms), int(ns), int(ks))] = rhs
    return out


def _resolve_spec_override(
    m: int, n: int, k: int, *, is_swiglu: bool = False, spec: str | None = None
) -> tuple[bool, V5TileConfig | None]:
    """Return `(override_active, cfg_or_None)`. `override_active=True, None` = off."""
    spec_str = envs.VLLM_ROCM_GLIMMER_R9700_W4A8_V5_SPEC if spec is None else spec
    if not spec_str:
        return False, None
    parsed = parse_w4a8_v5_spec(spec_str)
    proj = _proj_tag(n, k, is_swiglu=is_swiglu)
    if not is_swiglu and (m < parsed["min_m"] or m > parsed["max_m"]):
        return True, None
    if proj in parsed["enabled"] and not parsed["enabled"][proj]:
        return True, None
    val = parsed["shape_exact"].get((m, n, k))
    if val is None:
        val = parsed["proj_exact"].get((proj, m))
    if val is None:
        for p, lo, hi, tile_name in parsed["proj_ranges"]:
            if p == proj and lo <= m <= hi:
                val = tile_name
                break
    if val is None:
        return False, None
    if val.lower() in ("off", "none", "0"):
        return True, None
    cfg = NAMED_V5_TILES.get(val)
    if cfg is None:
        raise ValueError(f"Unknown R9700 v5 tile name in SPEC: {val!r}")
    return True, cfg


def _valid_cfg_for_k(cfg: V5TileConfig, k: int) -> bool:
    if k <= 0 or k % GROUP != 0:
        return False
    g = k // GROUP
    segs = g // segment_groups(g)
    return not (cfg.waves_k > 1 and (segs % cfg.waves_k != 0))


def _m_bucket_v5(m: int) -> int:
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 48:
        return 48
    if m <= 80:
        return 64
    if m <= 112:
        return 96
    if m <= 192:
        return 128
    if m <= 384:
        return 256
    return 512


def pick_w4a8_v5_config(
    m: int, n: int, k: int, *, spec: str | None = None
) -> V5TileConfig | None:
    """Select an Ultra-TOPS standalone W4A8 v5 schedule (`M >= 16`, TP1 & TP2)."""
    if m < 16 or n <= 0 or n % 32 != 0 or k <= 0 or k % GROUP != 0:
        return None
    override, ocfg = _resolve_spec_override(m, n, k, is_swiglu=False, spec=spec)
    if override:
        if ocfg is not None and not _valid_cfg_for_k(ocfg, k):
            return None
        return ocfg

    gn = 8 if k <= 8192 else 4
    bucket = _m_bucket_v5(m)

    if bucket == 16:
        # M=16 ultra-BW `sk=1` direct-`iu4` (0 weight LDS, 0 plx).
        if k <= 6656 and n <= 9216:
            return V5TileConfig("m16_ldsx", 16, 64, 1, 4, 256, 1, 2, 1, 1)
        return V5TileConfig("m16_reg", 16, 64, 1, 4, 256, 1, 2, 1, 1)

    if bucket == 32:
        # M=17..32 single weight pass across 2 bands (0 weight LDS, 0 plx).
        g = k // GROUP
        segs = g // segment_groups(g)
        wk = 2 if (segs == 2 and n <= 9216) else 1
        return V5TileConfig("m16_ldsx", 32, 64, 1, 4, 256, wk, 2, 1, 1)

    if bucket == 48:
        return V5TileConfig("ab_v5", 48, 128, 3, 2, 64, 1, 2, 4, 0)

    if bucket == 64:
        # 64x128 w2x4 ks128: 2 barriers/G, ~144 VGPRs, 0 split_planes!
        return V5TileConfig("ab_v5", 64, 128, 2, 4, 128, 1, 2, 4, 0)

    if bucket == 96:
        if n <= 9216:
            return V5TileConfig("ab_v5", 48, 128, 3, 2, 64, 1, 2, 4, 0)
        return V5TileConfig("ab_v5", 64, 128, 2, 4, 128, 1, 2, 4, 0)

    if bucket == 128:
        # M=113..192: high-occupancy 16w `ab_128x128_w4x4_ks64` (24 KiB -> 2 WGs/WGP!)
        return V5TileConfig("ab_v5", 128, 128, 4, 4, 64, 1, 2, gn, 0)

    if bucket == 256:
        # M=193..384: `bl_128x128_w4x2_ks256` (1 bar/G, 0 split_planes!) for narrow N;
        # `ab_64x256_w4x4_ks64` (256-col, 9 w/SIMD, 2 WGs/WGP!) for wide N.
        if n >= 16384:
            return V5TileConfig("ab_v5", 64, 256, 4, 4, 64, 1, 2, gn, 0)
        return V5TileConfig("bl_v5", 128, 128, 4, 2, 256, 1, 2, gn, 0)

    # M >= 385 (512, 1024, 2048, 4096, 8192 prefill!):
    # Flagship `ab_128x256_w4x4_ks64` (`W/V=16.0`, 3x less L2 traffic, 0 split_planes!)
    # on wide N / long K (`down` / `gate_up` / `qkv`), `bl_128x128_w4x2_ks256` on TP2.
    if n >= 6656:
        return V5TileConfig("ab_v5", 128, 256, 4, 4, 64, 1, 2, gn, 0)
    return V5TileConfig("bl_v5", 128, 128, 4, 2, 256, 1, 2, gn, 0)


def get_w4a8_v5_sweep_configs(m: int, n: int, k: int) -> list[tuple[str, V5TileConfig]]:
    """Return sweepable standalone W4A8 v5 tiles for R9700 silicon tuning."""
    if m < 16 or n % 32 != 0 or k % GROUP != 0:
        return []
    gn = 8 if k <= 8192 else 4
    g = k // GROUP
    segs = g // segment_groups(g)
    out: list[tuple[str, V5TileConfig]] = []

    if m <= 32:
        bm = 16 if m <= 16 else 32
        for wk in (1, 2):
            if wk > 1 and segs % wk != 0:
                continue
            out.append(
                (
                    f"m{bm}_ldsx_bn64_wk{wk}_d2",
                    V5TileConfig("m16_ldsx", bm, 64, 1, 4, 256, wk, 2, 1, 1),
                )
            )
        if bm == 16:
            out.append(
                (
                    "m16_ldsx_bn128_wk1_d2",
                    V5TileConfig("m16_ldsx", 16, 128, 1, 8, 256, 1, 2, 1, 1),
                )
            )
            out.append(
                (
                    "m16_reg_bn64_wk1_d2",
                    V5TileConfig("m16_reg", 16, 64, 1, 4, 256, 1, 2, 1, 1),
                )
            )
        return out

    if m <= 80:
        cands = [
            (
                "ab_48x128_w3x2_ks64",
                V5TileConfig("ab_v5", 48, 128, 3, 2, 64, 1, 2, 4, 0),
            ),
            (
                "ab_64x128_w4x2_ks64",
                V5TileConfig("ab_v5", 64, 128, 4, 2, 64, 1, 2, 4, 0),
            ),
            (
                "ab_64x128_w2x4_ks128",
                V5TileConfig("ab_v5", 64, 128, 2, 4, 128, 1, 2, 4, 0),
            ),
            (
                "bl_64x128_w4x2_ks256",
                V5TileConfig("bl_v5", 64, 128, 4, 2, 256, 1, 2, 4, 0),
            ),
            (
                "ab_64x256_w4x4_ks64",
                V5TileConfig("ab_v5", 64, 256, 4, 4, 64, 1, 2, 4, 0),
            ),
            (
                "ab_64x256_w4x4_ks128",
                V5TileConfig("ab_v5", 64, 256, 4, 4, 128, 1, 2, 4, 0),
            ),
        ]
        return cands

    cands = [
        (
            "ab_128x256_w4x4_ks64",
            V5TileConfig("ab_v5", 128, 256, 4, 4, 64, 1, 2, gn, 0),
        ),
        (
            "ab_128x256_w8x4_ks64",
            V5TileConfig("ab_v5", 128, 256, 8, 4, 64, 1, 2, gn, 0),
        ),
        ("ab_64x256_w4x4_ks64", V5TileConfig("ab_v5", 64, 256, 4, 4, 64, 1, 2, gn, 0)),
        (
            "ab_64x256_w4x4_ks128",
            V5TileConfig("ab_v5", 64, 256, 4, 4, 128, 1, 2, gn, 0),
        ),
        (
            "ab_128x128_w4x4_ks64",
            V5TileConfig("ab_v5", 128, 128, 4, 4, 64, 1, 2, gn, 0),
        ),
        ("ab_64x128_w2x4_ks128", V5TileConfig("ab_v5", 64, 128, 2, 4, 128, 1, 2, 4, 0)),
        (
            "bl_128x128_w4x2_ks256",
            V5TileConfig("bl_v5", 128, 128, 4, 2, 256, 1, 2, gn, 0),
        ),
        (
            "bl_128x128_w8x2_ks256",
            V5TileConfig("bl_v5", 128, 128, 8, 2, 256, 1, 2, gn, 0),
        ),
        (
            "bl_128x256_w4x4_ks128",
            V5TileConfig("bl_v5", 128, 256, 4, 4, 128, 1, 2, gn, 0),
        ),
    ]
    if m <= 128:
        cands.insert(
            0,
            (
                "ab_48x128_w3x2_ks64",
                V5TileConfig("ab_v5", 48, 128, 3, 2, 64, 1, 2, 4, 0),
            ),
        )
        cands.insert(
            1,
            (
                "bl_64x128_w4x2_ks256",
                V5TileConfig("bl_v5", 64, 128, 4, 2, 256, 1, 2, 4, 0),
            ),
        )
    for name, cfg in cands:
        if cfg.bm > max(128, 2 * m):
            continue
        out.append((name, cfg))
    return out


# ============================================================================
# Engine A: `ab_direct_v5` — Double-Buffered `A+B` LDS Consuming Raw `qx`!
# ============================================================================


@functools.cache
def _build_ab_direct_v5(
    K: int,
    cfg: V5TileConfig,
    is_swiglu: bool = False,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """True double-buffered `A+B` LDS `iu4` kernel consuming raw `qx` directly.

    - ZERO `split_planes` launch & ZERO `qp` VRAM traffic!
    - 32-byte L2-coalesced `qx` global load (`pos = lane >> 1`, `half = lane & 1`)
      -> in-register `_nibbles` -> 0-bank-conflict XOR-swizzled `A`-LDS
      (`slot(pos, half) = (half << 4) | (pos ^ (half << 3))`).
    - Adjacent-`k32` `B`-LDS (`[tile_slot, k32_in_k64, lane, 2 dw]`) so `1x
      ds_load_2addr_b64` fetches BOTH `k32=0` and `k32=1` of tile `j`!
    - 8-VGPR `tmp_hi` folding (`acc += (tmp_hi << 4)` via `v_lshl_add_u32`):
      unlocks `TM=2, TN=4` on `128x256` (`W/V=16.0`, `0.25` DS/WMMA, `0` spills)!
    - 2-slot ping-pong `hold` guarantees `kloop_vm0 == 0` on every stage.
    - ZERO `v_permlanex16` across the ENTIRE binary (`0` in K-loop & epilogue!).
    """
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage = cfg.k_stage
    group_n, hint = cfg.group_n, cfg.hint
    assert k_stage in (64, 128)
    assert bm % (16 * waves_m) == 0 and bn % (16 * waves_n) == 0 and bn % 32 == 0
    BM_TILES = bm // 16
    BN_TILES = bn // 16
    BN_STRIPS = bn // 32
    TM = BM_TILES // waves_m
    TN = BN_TILES // waves_n
    assert TN % 2 == 0
    TN_PAIRS = TN // 2
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    STAGES = GROUP // k_stage  # 4 (ks=64) or 2 (ks=128)
    K32_S = k_stage // 32  # 2 (ks=64) or 4 (ks=128)
    K64_S = K32_S // 2  # 1 (ks=64) or 2 (ks=128)

    # LDS layout per stage (0 bank conflicts everywhere!):
    # A: [m_loc (0..BM_TILES-1), k32_s (0..K32_S-1), plane (0..1), slot (0..31), 2 dw]
    #    -> `m_loc` stride = `K32_S * 128` dw; `(k32_s, plane)` stride = 128, 64 dw.
    #    -> 1x `ds_load_2addr_b64` (+64 dw) reads BOTH hi and lo for `(m_loc, k32_s)`!
    # B: [k64_s (0..K64_S-1), tile_slot (0..BN_TILES-1), k32_h (0..1), lane, 2dw]
    #    -> 1x `ds_load_2addr_b64` (+64 dw) reads BOTH k32_h=0 and k32_h=1 for tile!
    A_M_STRIDE = K32_S * 128
    A_STAGE_DW = BM_TILES * A_M_STRIDE
    B_K64_STRIDE = BN_TILES * 128
    B_STAGE_DW = K64_S * B_K64_STRIDE
    STAGE_DW = A_STAGE_DW + B_STAGE_DW

    PEAK_LDS_DW = (bm * 2 * waves_n) if is_swiglu else 0
    LDS_DW = max(2 * STAGE_DW, PEAK_LDS_DW)

    # Global 512B `b128` load units per stage:
    # A_UNITS = BM_TILES * K32_S; B_UNITS = BN_STRIPS * K32_S.
    A_UNITS = BM_TILES * K32_S
    B_UNITS = BN_STRIPS * K32_S
    SPLIT_32W = (WAVES == 32) and (A_UNITS == 16) and (B_UNITS == 16)
    A_PER_W = 0 if SPLIT_32W else -(-A_UNITS // WAVES)
    B_PER_W = 0 if SPLIT_32W else -(-B_UNITS // WAVES)
    A_EXACT = (A_UNITS % WAVES) == 0
    B_EXACT = (B_UNITS % WAVES) == 0
    LOADS_W = 1 if SPLIT_32W else (A_PER_W + B_PER_W)
    CELLS = TM * TN * 8

    tag = ("sw_" + ("sr1" if single_round else "sr0")) if is_swiglu else "w4a8"
    kname = (
        f"glimmer_v5_ab_{tag}_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v5_ab_direct(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n) if const_expr(waves_n > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        row0 = _uniform(m_block * bm)

        if const_expr(is_swiglu):
            half_n = _uniform(n // 2)
            half_strips = _uniform(n // 64)
            half_tiles16 = _uniform(n // 32)
            out_strip0 = _uniform(n_block * (BN_STRIPS // 2))
            out_tile0 = _uniform(n_block * (BN_TILES // 2))
        else:
            n_strips = _uniform(n // 32)
            n_tiles = _uniform(n // 16)
            strip0 = _uniform(n_block * BN_STRIPS)
            tile0 = _uniform(n_block * BN_TILES)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        # Precompute per-tile factor dword bases (uniform SGPRs!).
        f_dw_bases = []
        for j in range_constexpr(TN):
            if const_expr(is_swiglu):
                p_idx = j // 2
                is_u = (j % 2) == 1
                ot = _uniform(out_tile0 + wn * TN_PAIRS + p_idx)
                ot_safe = _uniform((ot < half_tiles16).select(ot, fx.Int32(0)))
                use_up = is_u if const_expr(_mutant != "swap_gate_up") else (not is_u)
                tl = _uniform(ot_safe + half_tiles16) if use_up else ot_safe
            else:
                t_abs = _uniform(tile0 + wn * TN + j)
                tl = _uniform((t_abs < n_tiles).select(t_abs, fx.Int32(0)))
            f_dw_bases.append(_uniform((tl // 2) * (G * 16) + (tl % 2) * 8))

        # 32B-coalesced raw `qx` loader geometry: `a_pos = lane >> 1` (row 0..15),
        # `a_half = lane & 1` (0..1 -> 0/16 B). Recomputing `voff` inside `fetch_stage`
        # keeps 0 `a_voff` VGPRs live across the K-loop (0 spills on `128x256 w4x4`!).
        def _decode_a_unit(au):
            m_loc = _uniform(au // K32_S)
            u_k32 = _uniform(au % K32_S)
            soff = _uniform(u_k32 * 32)
            lds_base = _uniform(m_loc * A_M_STRIDE + u_k32 * 128)
            return m_loc, soff, lds_base

        def _a_voff_for(m_loc):
            lid = _lane_id()
            ap = lid >> 1
            ah = lid & 1
            return clamp_m(row0 + m_loc * 16 + ap) * K + (ah << 4)

        def _decode_b_unit(bu):
            u_k32 = _uniform(bu // BN_STRIPS)  # 0..K32_S-1
            u_s = _uniform(bu % BN_STRIPS)  # 0..BN_STRIPS-1
            u_k64 = _uniform(u_k32 >> 1)
            u_kh = _uniform(u_k32 & 1)
            if const_expr(is_swiglu):
                half_st = BN_STRIPS // 2
                is_up_u = (
                    (u_s >= half_st)
                    if const_expr(_mutant != "swap_gate_up")
                    else (u_s < half_st)
                )
                s_loc = _uniform(u_s % half_st)
                s_g = _uniform(out_strip0 + s_loc)
                s_g_safe = _uniform((s_g < half_strips).select(s_g, fx.Int32(0)))
                st_abs = _uniform(
                    is_up_u.select(_uniform(s_g_safe + half_strips), s_g_safe)
                )
                soff = _uniform(st_abs * (K * 16) + u_k32 * 512)
                up_off = _uniform((u_s >= half_st).select(fx.Int32(1), fx.Int32(0)))
                slot0 = _uniform(s_loc * 4 + up_off)
                slot1 = _uniform(s_loc * 4 + 2 + up_off)
                k64_b = _uniform(A_STAGE_DW + u_k64 * B_K64_STRIDE)
                lt0 = _uniform(k64_b + (slot0 * 2 + u_kh) * 64)
                lt1 = _uniform(k64_b + (slot1 * 2 + u_kh) * 64)
                return soff, lt0, lt1
            st_abs = _uniform(strip0 + u_s)
            st_safe = _uniform((st_abs < n_strips).select(st_abs, fx.Int32(0)))
            soff = _uniform(st_safe * (K * 16) + u_k32 * 512)
            k64_b = _uniform(A_STAGE_DW + u_k64 * B_K64_STRIDE)
            lt0 = _uniform(k64_b + ((u_s * 2) * 2 + u_kh) * 64)
            lt1 = _uniform(k64_b + ((u_s * 2 + 1) * 2 + u_kh) * 64)
            return soff, lt0, lt1

        if const_expr(SPLIT_32W):
            is_b_w = wave < 16
            b_soff_s, b_lt0_s, b_lt1_s = _decode_b_unit(_uniform(wave & 15))
            a_mloc_s, a_soff_s, a_lds_s = _decode_a_unit(_uniform(wave & 15))
        else:
            a_ok_l, a_mloc_l, a_soff_l, a_lds_l = [], [], [], []
            for ci in range_constexpr(A_PER_W):
                au = _uniform(wave + ci * WAVES)
                ok = True if const_expr(A_EXACT) else (au < A_UNITS)
                au_s = (
                    au if const_expr(A_EXACT) else _uniform(ok.select(au, fx.Int32(0)))
                )
                ml, so, lo = _decode_a_unit(au_s)
                a_ok_l.append(ok)
                a_mloc_l.append(ml)
                a_soff_l.append(so)
                a_lds_l.append(lo)
            b_ok_l, b_soff_l, b_lt0_l, b_lt1_l = [], [], [], []
            for ci in range_constexpr(B_PER_W):
                bu = _uniform(wave + ci * WAVES)
                ok = True if const_expr(B_EXACT) else (bu < B_UNITS)
                bu_s = (
                    bu if const_expr(B_EXACT) else _uniform(ok.select(bu, fx.Int32(0)))
                )
                so, lt0, lt1 = _decode_b_unit(bu_s)
                b_ok_l.append(ok)
                b_soff_l.append(so)
                b_lt0_l.append(lt0)
                b_lt1_l.append(lt1)

        # 2-slot ping-pong reg buffer -> s_wait_loadcnt >= LOADS_W (kloop_vm0 == 0!).
        hold = fx.make_rmem_tensor(2 * LOADS_W * 4, fx.Int32)

        def fetch_stage(slot: int, g_val, s_idx: int):
            b_voff = _lane_id() << 4
            a_st_soff = _uniform(g_val * GROUP + s_idx * k_stage)
            b_st_soff = _uniform(g_val * _CODE_BYTES + s_idx * (k_stage * 16))
            base_h = slot * LOADS_W * 4
            if const_expr(SPLIT_32W):

                def _fb():
                    v = _load(
                        wp,
                        b_voff,
                        width=4,
                        hint=hint,
                        soffset=_uniform(b_soff_s + b_st_soff),
                    )
                    for e in range_constexpr(4):
                        hold[base_h + e] = v[e]

                def _fa():
                    v = _load(
                        xp,
                        _a_voff_for(a_mloc_s),
                        width=4,
                        soffset=_uniform(a_soff_s + a_st_soff),
                    )
                    for e in range_constexpr(4):
                        hold[base_h + e] = v[e]

                if_op = scf.IfOp(is_b_w.ir_value(), [], has_else=True)
                with ir.InsertionPoint(if_op.regions[0].blocks[0]):
                    _fb()
                    scf.YieldOp([])
                with ir.InsertionPoint(if_op.regions[1].blocks[0]):
                    _fa()
                    scf.YieldOp([])
            else:
                for ci in range_constexpr(B_PER_W):

                    def _fb(i=ci):
                        v = _load(
                            wp,
                            b_voff,
                            width=4,
                            hint=hint,
                            soffset=_uniform(b_soff_l[i] + b_st_soff),
                        )
                        for e in range_constexpr(4):
                            hold[base_h + i * 4 + e] = v[e]

                    if const_expr(B_EXACT):
                        _fb()
                    else:
                        _if_then(b_ok_l[ci], _fb)
                for ci in range_constexpr(A_PER_W):

                    def _fa(i=ci):
                        v = _load(
                            xp,
                            _a_voff_for(a_mloc_l[i]),
                            width=4,
                            soffset=_uniform(a_soff_l[i] + a_st_soff),
                        )
                        for e in range_constexpr(4):
                            hold[base_h + (B_PER_W + i) * 4 + e] = v[e]

                    if const_expr(A_EXACT):
                        _fa()
                    else:
                        _if_then(a_ok_l[ci], _fa)

        def store_stage(slot: int, buf_off):
            bl = _lane_id()
            is_h0 = bl < 16
            p2 = (bl & 15) << 1
            base_h = slot * LOADS_W * 4

            def _st_b(h_off: int, lt0, lt1):
                bp = buf_off + is_h0.select(lt0, lt1) + p2
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold[h_off + 0]), fx.Int32(hold[h_off + 1])], fx.Int32
                    ),
                    lds_i32 + bp,
                )
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold[h_off + 2]), fx.Int32(hold[h_off + 3])], fx.Int32
                    ),
                    lds_i32 + (bp + 32),
                )

            def _st_a(h_off: int, alds):
                words = [fx.Int32(hold[h_off + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                if const_expr(_mutant == "nibble_swap"):
                    hi2, lo2 = lo2, hi2
                a_p = bl >> 1
                a_h = bl & 1
                aw_l2 = ((a_h << 4) | (a_p ^ (a_h << 3))) << 1
                ap = buf_off + alds + aw_l2
                fx.ptr_store(fx.Vector.from_elements(hi2, fx.Int32), lds_i32 + ap)
                fx.ptr_store(
                    fx.Vector.from_elements(lo2, fx.Int32), lds_i32 + (ap + 64)
                )

            if const_expr(SPLIT_32W):
                if_op = scf.IfOp(is_b_w.ir_value(), [], has_else=True)
                with ir.InsertionPoint(if_op.regions[0].blocks[0]):
                    _st_b(base_h, b_lt0_s, b_lt1_s)
                    scf.YieldOp([])
                with ir.InsertionPoint(if_op.regions[1].blocks[0]):
                    _st_a(base_h, a_lds_s)
                    scf.YieldOp([])
            else:
                for ci in range_constexpr(B_PER_W):
                    if const_expr(B_EXACT):
                        _st_b(base_h + ci * 4, b_lt0_l[ci], b_lt1_l[ci])
                    else:
                        _if_then(
                            b_ok_l[ci],
                            lambda i=ci: _st_b(base_h + i * 4, b_lt0_l[i], b_lt1_l[i]),
                        )
                for ci in range_constexpr(A_PER_W):
                    if const_expr(A_EXACT):
                        _st_a(base_h + (B_PER_W + ci) * 4, a_lds_l[ci])
                    else:
                        _if_then(
                            a_ok_l[ci],
                            lambda i=ci: _st_a(base_h + (B_PER_W + i) * 4, a_lds_l[i]),
                        )

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        a_rd_l2_const = _uniform(wm * TM * A_M_STRIDE)
        b_rd_l2_const = _uniform(A_STAGE_DW + wn * TN * 128)

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        # Prologue: stage (0,0) -> buf 0 -> barrier -> prefetch next 2 stages (0 & 1)!
        fetch_stage(0, fx.Int32(0), 0)
        store_stage(0, fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        g_1 = _uniform((fx.Int32(1) < fx.Int32(G)).select(fx.Int32(1), fx.Int32(0)))
        if const_expr(STAGES == 4):
            fetch_stage(0, fx.Int32(0), 1)
            fetch_stage(1, fx.Int32(0), 2)
        else:
            # STAGES == 2: next stages are (0, 1) and (1, 0).
            fetch_stage(0, fx.Int32(0), 1)
            fetch_stage(1, g_1, 0)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform(
                    (g_val + 1 < fx.Int32(G)).select(g_val + 1, fx.Int32(0))
                )
                g_nxt2 = _uniform(
                    (g_val + 2 < fx.Int32(G)).select(g_val + 2, fx.Int32(0))
                )
                acc = [zero_v8] * (TM * TN)
                sx_raw = None
                f_cur = None

                for s_i in range_constexpr(STAGES):
                    cur_off = fx.Int32(0 if (s_i % 2 == 0) else STAGE_DW)
                    nxt_off = fx.Int32(STAGE_DW if (s_i % 2 == 0) else 0)
                    cur_slot = s_i % 2

                    # Store pre-fetched stage `s_i + 1` into `nxt_off` while `s_i + 2`
                    # stays in flight (`s_wait_loadcnt >= LOADS_W`, ZERO `kloop_vm0`!).
                    store_stage(cur_slot, nxt_off)
                    if const_expr(s_i == STAGES - 1):
                        sx_pos = _lane_id() & 15
                        sx_soff = _uniform(g_val * 4)
                        sx_raw = [
                            _load(
                                sp,
                                clamp_m(row0 + (wm * TM + r) * 16 + sx_pos) * (G * 4),
                                width=1,
                                soffset=sx_soff,
                            )
                            for r in range_constexpr(TM)
                        ]
                        f_cur = _load_tile_factors_b128(
                            fp, zp, _uniform(f_dw_bases[0] + g_val * 16)
                        )
                    # Prefetch stage `s_i + 3` into freed `cur_slot`.
                    pf_lin = s_i + 3
                    pf_g_off = pf_lin // STAGES
                    pf_s = pf_lin % STAGES
                    pf_g = (
                        g_val if pf_g_off == 0 else (g_nxt if pf_g_off == 1 else g_nxt2)
                    )
                    fetch_stage(cur_slot, pf_g, pf_s)
                    fx.rocdl.sched_barrier(0)

                    # Compute `K64_S` x 64-K sub-blocks using 8-VGPR `tmp_hi` folding!
                    # For `TM*TN >= 8`, split `hi` load/WMMA and `lo` load/WMMA per
                    # `(r, j)` so only 4 A VGPRs + 4 B VGPRs are live at once ->
                    # `<= 252` VGPRs (`0` spills even on `128x256 w4x4` at `K=6656`!).
                    c_lane = _lane_id()
                    a_rd_v = a_rd_l2_const + ((c_lane ^ ((c_lane >> 4) << 3)) << 1)
                    b_rd_v = b_rd_l2_const + (c_lane << 1)
                    for k64_i in range_constexpr(K64_S):
                        bo_k64 = cur_off + b_rd_v + k64_i * B_K64_STRIDE
                        if const_expr(TM * TN >= 8):
                            for r in range_constexpr(TM):
                                ao0 = (
                                    cur_off
                                    + a_rd_v
                                    + r * A_M_STRIDE
                                    + (k64_i * 2) * 128
                                )
                                for j in range_constexpr(TN):
                                    bo_j = bo_k64 + j * 128
                                    c = r * TN + j
                                    h0 = fx.ptr_load(lds_i32 + ao0, result_type=v2i32)
                                    b0 = fx.ptr_load(lds_i32 + bo_j, result_type=v2i32)
                                    fx.rocdl.sched_barrier(0)
                                    tmp_hi = _wmma_iu4_ab(
                                        [fx.Int32(b0[0]), fx.Int32(b0[1])],
                                        [fx.Int32(h0[0]), fx.Int32(h0[1])],
                                        zero_v8,
                                        True,
                                    )
                                    h1 = fx.ptr_load(
                                        lds_i32 + (ao0 + 128), result_type=v2i32
                                    )
                                    b1 = fx.ptr_load(
                                        lds_i32 + (bo_j + 64), result_type=v2i32
                                    )
                                    fx.rocdl.sched_barrier(0)
                                    tmp_hi = _wmma_iu4_ab(
                                        [fx.Int32(b1[0]), fx.Int32(b1[1])],
                                        [fx.Int32(h1[0]), fx.Int32(h1[1])],
                                        tmp_hi,
                                        True,
                                    )
                                    acc[c] = _fold_hi_into_acc(acc[c], tmp_hi)
                                    l0 = fx.ptr_load(
                                        lds_i32 + (ao0 + 64), result_type=v2i32
                                    )
                                    b0_l = fx.ptr_load(
                                        lds_i32 + bo_j, result_type=v2i32
                                    )
                                    fx.rocdl.sched_barrier(0)
                                    acc[c] = _wmma_iu4_ab(
                                        [fx.Int32(b0_l[0]), fx.Int32(b0_l[1])],
                                        [fx.Int32(l0[0]), fx.Int32(l0[1])],
                                        acc[c],
                                        False,
                                    )
                                    l1 = fx.ptr_load(
                                        lds_i32 + (ao0 + 192), result_type=v2i32
                                    )
                                    b1_l = fx.ptr_load(
                                        lds_i32 + (bo_j + 64), result_type=v2i32
                                    )
                                    fx.rocdl.sched_barrier(0)
                                    acc[c] = _wmma_iu4_ab(
                                        [fx.Int32(b1_l[0]), fx.Int32(b1_l[1])],
                                        [fx.Int32(l1[0]), fx.Int32(l1[1])],
                                        acc[c],
                                        False,
                                    )
                                fx.rocdl.sched_barrier(0)
                        else:
                            a_hi_0, a_lo_0, a_hi_1, a_lo_1 = [], [], [], []
                            for r in range_constexpr(TM):
                                ao0 = (
                                    cur_off
                                    + a_rd_v
                                    + r * A_M_STRIDE
                                    + (k64_i * 2) * 128
                                )
                                h0 = fx.ptr_load(lds_i32 + ao0, result_type=v2i32)
                                l0 = fx.ptr_load(
                                    lds_i32 + (ao0 + 64), result_type=v2i32
                                )
                                h1 = fx.ptr_load(
                                    lds_i32 + (ao0 + 128), result_type=v2i32
                                )
                                l1 = fx.ptr_load(
                                    lds_i32 + (ao0 + 192), result_type=v2i32
                                )
                                a_hi_0.append([fx.Int32(h0[0]), fx.Int32(h0[1])])
                                a_lo_0.append([fx.Int32(l0[0]), fx.Int32(l0[1])])
                                a_hi_1.append([fx.Int32(h1[0]), fx.Int32(h1[1])])
                                a_lo_1.append([fx.Int32(l1[0]), fx.Int32(l1[1])])
                            b0_cur = fx.ptr_load(lds_i32 + bo_k64, result_type=v2i32)
                            b1_cur = fx.ptr_load(
                                lds_i32 + (bo_k64 + 64), result_type=v2i32
                            )
                            for j in range_constexpr(TN):
                                if const_expr(j + 1 < TN):
                                    bo_n = bo_k64 + (j + 1) * 128
                                    b0_nxt = fx.ptr_load(
                                        lds_i32 + bo_n, result_type=v2i32
                                    )
                                    b1_nxt = fx.ptr_load(
                                        lds_i32 + (bo_n + 64), result_type=v2i32
                                    )
                                fx.rocdl.sched_barrier(0)
                                w0 = [fx.Int32(b0_cur[0]), fx.Int32(b0_cur[1])]
                                w1 = [fx.Int32(b1_cur[0]), fx.Int32(b1_cur[1])]
                                for r in range_constexpr(TM):
                                    c = r * TN + j
                                    tmp_hi = _wmma_iu4_ab(w0, a_hi_0[r], zero_v8, True)
                                    tmp_hi = _wmma_iu4_ab(w1, a_hi_1[r], tmp_hi, True)
                                    acc[c] = _fold_hi_into_acc(acc[c], tmp_hi)
                                    acc[c] = _wmma_iu4_ab(w0, a_lo_0[r], acc[c], False)
                                    acc[c] = _wmma_iu4_ab(w1, a_lo_1[r], acc[c], False)
                                if const_expr(j + 1 < TN):
                                    b0_cur, b1_cur = b0_nxt, b1_nxt
                            fx.rocdl.sched_barrier(0)

                    if const_expr(not _strip_barrier):
                        _barrier()

                # Rolling 1-tile-ahead SMEM dequant (sMax <= 128, exact v_cvt_f32_i32).
                is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[r]).to(fx.Float32) for r in range_constexpr(TM)]
                g_fdw = _uniform(g_val * 16)
                for j in range_constexpr(TN):
                    if const_expr(j + 1 < TN):
                        f_nxt = _load_tile_factors_b128(
                            fp, zp, _uniform(f_dw_bases[j + 1] + g_fdw)
                        )
                    ws_v, off_v = _select_unpack_tile_factors(*f_cur, is_h0)
                    for r in range_constexpr(TM):
                        c = r * TN + j
                        s_r = sx_f[r]
                        for e in range_constexpr(8):
                            dot_f = fx.Int32(acc[c][e]).to(fx.Float32)
                            val_f = (
                                dot_f
                                if const_expr(_mutant == "drop_offset")
                                else _fma(off_v[e], s_r, dot_f)
                            )
                            part[c * 8 + e] = _fma(ws_v[e], val_f, part[c * 8 + e])
                    if const_expr(j + 1 < TN):
                        f_cur = f_nxt
                    fx.rocdl.sched_barrier(0)

            if const_expr(HAS_TOTAL):
                for idx in range_constexpr(CELLS):
                    total[idx] = fx.Float32(total[idx]) + fx.Float32(part[idx])

        res = total if const_expr(HAS_TOTAL) else part
        if const_expr(is_swiglu):
            _epilogue_swiglu_direct(
                op,
                peak_p,
                xs,
                lds_i32,
                res,
                res,
                row0,
                wm,
                wn,
                out_tile0,
                n_block,
                m,
                half_n,
                grid_n,
                TM,
                TN_PAIRS,
                waves_m,
                waves_n,
                HAS_TOTAL,
                single_round,
                _strip_barrier=_strip_barrier,
                _mutant=_mutant,
                interleaved=True,
            )
        else:
            _epilogue_w4a8_direct(
                op,
                xs,
                res,
                row0,
                _uniform(wm * TM),
                tile0,
                _uniform(wn * TN),
                m,
                n,
                TM,
                TN,
                HAS_TOTAL,
            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v5_ab_direct(
            qx, xs, sx, qw, ws, off, out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Engine B: `bl_direct_v5` — Full-`K=256`/`K=128` DB `B`-LDS, ZERO `split_planes`!
# ============================================================================


@functools.cache
def _build_bl_direct_v5(
    K: int,
    cfg: V5TileConfig,
    is_swiglu: bool = False,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Double-buffered B-LDS `iu4` kernel consuming raw `qx` directly (0 split_planes).

    - `k_stage=256`: ONLY `1` barrier per entire `K=256` group (32 KiB DB for BN=128).
    - `k_stage=128`: `2` barriers per `K=256` group (`32 KiB` DB for `BN=256`).
    - Adjacent-`k32` `B`-LDS (`[k64, tile_slot, k32_in_k64, lane, 2 dw]`): `1x
      ds_load_2addr_b64` fetches BOTH `k32=0` and `k32=1` for tile `j` (`0.125`
      DS/WMMA for `TM=2`!).
    - Raw `qx` prefetched 1 `k64` ahead (`kloop_vm0 == 0`) with in-register
      `_nibbles` + 8-VGPR `tmp_hi` folding + exact `v_cvt_f32_i32`!
    """
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage = cfg.k_stage
    group_n, hint = cfg.group_n, cfg.hint
    assert k_stage in (128, 256)
    assert bm % (16 * waves_m) == 0 and bn % (16 * waves_n) == 0 and bn % 32 == 0
    BN_TILES = bn // 16
    BN_STRIPS = bn // 32
    TM = bm // (16 * waves_m)
    TN = BN_TILES // waves_n
    assert TN % 2 == 0
    TN_PAIRS = TN // 2
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    STAGES = GROUP // k_stage  # 1 (ks=256) or 2 (ks=128)
    K32_S = k_stage // 32  # 8 or 4
    K64_S = K32_S // 2  # 4 or 2

    # B-LDS per stage: [k64 (0..K64_S-1), tile_slot (0..BN_TILES-1), k32_h, lane, 2dw]
    B_K64_STRIDE = BN_TILES * 128
    STAGE_DW = (
        K64_S * B_K64_STRIDE
    )  # 4,096 dw (16 KiB) for (BN=128,ks=256) & (BN=256,ks=128)
    B_UNITS = K32_S * BN_STRIPS  # 32 units
    B_PER_WAVE = -(-B_UNITS // WAVES)
    B_EXACT = (B_UNITS % WAVES) == 0

    CELLS = TM * TN * 8
    PEAK_LDS_DW = (bm * 2 * waves_n) if is_swiglu else 0
    LDS_DW = max(2 * STAGE_DW, PEAK_LDS_DW)

    tag = ("sw_" + ("sr1" if single_round else "sr0")) if is_swiglu else "w4a8"
    kname = (
        f"glimmer_v5_bl_{tag}_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v5_bl_direct(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n) if const_expr(waves_n > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        row0 = _uniform(m_block * bm)

        if const_expr(is_swiglu):
            half_n = _uniform(n // 2)
            half_strips = _uniform(n // 64)
            half_tiles16 = _uniform(n // 32)
            out_strip0 = _uniform(n_block * (BN_STRIPS // 2))
            out_tile0 = _uniform(n_block * (BN_TILES // 2))
        else:
            n_strips = _uniform(n // 32)
            n_tiles = _uniform(n // 16)
            strip0 = _uniform(n_block * BN_STRIPS)
            tile0 = _uniform(n_block * BN_TILES)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        # Per-band raw `qx` offsets: `lane = 16*half + pos` reads 16B at `+half*16`.
        x_voffs = [
            clamp_m(row0 + (wm * TM + r) * 16 + pos) * K + (half << 4)
            for r in range_constexpr(TM)
        ]

        # Precompute B-loader unit assignments (32 x 512B contiguous `b128` units).
        b_unit_ok, b_unit_soffs, b_lds_t0, b_lds_t1 = [], [], [], []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave + c * WAVES)
            u_ok = True if const_expr(B_EXACT) else (u < B_UNITS)
            u_safe = u if const_expr(B_EXACT) else _uniform(u_ok.select(u, fx.Int32(0)))
            u_k32 = _uniform(u_safe // BN_STRIPS)
            u_s = _uniform(u_safe % BN_STRIPS)
            u_k64 = _uniform(u_k32 >> 1)
            u_kh = _uniform(u_k32 & 1)
            k64_b = _uniform(u_k64 * B_K64_STRIDE)
            if const_expr(is_swiglu):
                half_st = BN_STRIPS // 2
                is_up_u = (
                    (u_s >= half_st)
                    if const_expr(_mutant != "swap_gate_up")
                    else (u_s < half_st)
                )
                s_loc = _uniform(u_s % half_st)
                s_g = _uniform(out_strip0 + s_loc)
                s_g_safe = _uniform((s_g < half_strips).select(s_g, fx.Int32(0)))
                st_abs = _uniform(
                    is_up_u.select(_uniform(s_g_safe + half_strips), s_g_safe)
                )
                b_unit_soffs.append(_uniform(st_abs * (K * 16) + u_k32 * 512))
                up_off = _uniform((u_s >= half_st).select(fx.Int32(1), fx.Int32(0)))
                slot0 = _uniform(s_loc * 4 + up_off)
                slot1 = _uniform(s_loc * 4 + 2 + up_off)
                b_lds_t0.append(_uniform(k64_b + (slot0 * 2 + u_kh) * 64))
                b_lds_t1.append(_uniform(k64_b + (slot1 * 2 + u_kh) * 64))
            else:
                st_abs = _uniform(strip0 + u_s)
                st_safe = _uniform((st_abs < n_strips).select(st_abs, fx.Int32(0)))
                b_unit_soffs.append(_uniform(st_safe * (K * 16) + u_k32 * 512))
                b_lds_t0.append(_uniform(k64_b + ((u_s * 2) * 2 + u_kh) * 64))
                b_lds_t1.append(_uniform(k64_b + ((u_s * 2 + 1) * 2 + u_kh) * 64))
            b_unit_ok.append(u_ok)

        f_dw_bases = []
        for j in range_constexpr(TN):
            if const_expr(is_swiglu):
                p_idx = j // 2
                is_u = (j % 2) == 1
                ot = _uniform(out_tile0 + wn * TN_PAIRS + p_idx)
                ot_safe = _uniform((ot < half_tiles16).select(ot, fx.Int32(0)))
                use_up = is_u if const_expr(_mutant != "swap_gate_up") else (not is_u)
                tl = _uniform(ot_safe + half_tiles16) if use_up else ot_safe
            else:
                t_abs = _uniform(tile0 + wn * TN + j)
                tl = _uniform((t_abs < n_tiles).select(t_abs, fx.Int32(0)))
            f_dw_bases.append(_uniform((tl // 2) * (G * 16) + (tl % 2) * 8))

        hold = fx.make_rmem_tensor(B_PER_WAVE * 4, fx.Int32)

        def fetch_b(g_val, st_idx: int):
            w_voff = _lane_id() << 4
            st_soff = _uniform(g_val * _CODE_BYTES + st_idx * (k_stage * 16))
            for c in range_constexpr(B_PER_WAVE):
                v = _load(
                    wp,
                    w_voff,
                    width=4,
                    hint=hint,
                    soffset=_uniform(b_unit_soffs[c] + st_soff),
                )
                for e in range_constexpr(4):
                    hold[c * 4 + e] = v[e]

        def store_b(buf_off):
            bl = _lane_id()
            is_h0 = bl < 16
            p2 = (bl & 15) << 1
            for c in range_constexpr(B_PER_WAVE):

                def _do_store(ci=c):
                    base_p = buf_off + is_h0.select(b_lds_t0[ci], b_lds_t1[ci]) + p2
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold[ci * 4 + 0]), fx.Int32(hold[ci * 4 + 1])],
                            fx.Int32,
                        ),
                        lds_i32 + base_p,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold[ci * 4 + 2]), fx.Int32(hold[ci * 4 + 3])],
                            fx.Int32,
                        ),
                        lds_i32 + (base_p + 32),
                    )

                if const_expr(B_EXACT):
                    _do_store()
                else:
                    _if_then(b_unit_ok[c], _do_store)

        def fetch_x_k32(g_val, k32_abs: int):
            so = _uniform(g_val * GROUP + k32_abs * 32)
            return [
                _load(xp, x_voffs[r], width=4, soffset=so) for r in range_constexpr(TM)
            ]

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        b_rd_base = _uniform(wn * TN * 128) + (lane << 1)

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        # Prologue: load B(0,0) -> store buf 0 -> barrier -> prefetch next B stage!
        fetch_b(fx.Int32(0), 0)
        store_b(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        g_1 = _uniform((fx.Int32(1) < fx.Int32(G)).select(fx.Int32(1), fx.Int32(0)))
        if const_expr(STAGES == 1):
            fetch_b(g_1, 0)
        else:
            fetch_b(fx.Int32(0), 1)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform(
                    (g_val + 1 < fx.Int32(G)).select(g_val + 1, fx.Int32(0))
                )
                g_nxt2 = _uniform(
                    (g_val + 2 < fx.Int32(G)).select(g_val + 2, fx.Int32(0))
                )
                acc = [zero_v8] * (TM * TN)
                sx_raw = None
                f_cur = None

                for s_i in range_constexpr(STAGES):
                    if const_expr(STAGES == 1):
                        parity = _uniform(g_val & 1)
                        cur_off = _uniform(
                            (parity == 0).select(fx.Int32(0), fx.Int32(STAGE_DW))
                        )
                        nxt_off = _uniform(
                            (parity == 0).select(fx.Int32(STAGE_DW), fx.Int32(0))
                        )
                    else:
                        cur_off = fx.Int32(0 if (s_i % 2 == 0) else STAGE_DW)
                        nxt_off = fx.Int32(STAGE_DW if (s_i % 2 == 0) else 0)

                    # Issue first raw `qx` k32 BEFORE store_b(nxt_off) -> store_b waits
                    # with `s_wait_loadcnt >= TM` (ZERO `kloop_vm0`!!).
                    x_cur = fetch_x_k32(g_val, s_i * K32_S)
                    fx.rocdl.sched_barrier(0)
                    store_b(nxt_off)
                    fx.rocdl.sched_barrier(0)

                    def _extract_plane(xv_list, is_hi: bool):
                        use_hi = (
                            (not is_hi)
                            if const_expr(_mutant == "nibble_swap")
                            else is_hi
                        )
                        out_a = []
                        for r in range_constexpr(TM):
                            w0 = fx.Int32(xv_list[r][0])
                            w1 = fx.Int32(xv_list[r][1])
                            w2 = fx.Int32(xv_list[r][2])
                            w3 = fx.Int32(xv_list[r][3])
                            if const_expr(use_hi):
                                out_a.append(
                                    [
                                        ((w0 >> 4) & _LOW) | (w1 & _HIGH),
                                        ((w2 >> 4) & _LOW) | (w3 & _HIGH),
                                    ]
                                )
                            else:
                                out_a.append(
                                    [
                                        (w0 & _LOW) | ((w1 << 4) & _HIGH),
                                        (w2 & _LOW) | ((w3 << 4) & _HIGH),
                                    ]
                                )
                        return out_a

                    def _mma_k32_plane(
                        stage_off, a_plane, k32_loc: int, signed_x: bool, acc_v
                    ):
                        k64_l = k32_loc >> 1
                        kh_l = k32_loc & 1
                        bo_base = (
                            stage_off + k64_l * B_K64_STRIDE + kh_l * 64 + b_rd_base
                        )
                        for j in range_constexpr(TN):
                            bj = fx.ptr_load(
                                lds_i32 + (bo_base + j * 128), result_type=v2i32
                            )
                            fx.rocdl.sched_barrier(0)
                            wj = [fx.Int32(bj[0]), fx.Int32(bj[1])]
                            for r in range_constexpr(TM):
                                c = r * TN + j
                                acc_v[c] = _wmma_iu4_ab(
                                    wj, a_plane[r], acc_v[c], signed_x
                                )
                        return acc_v

                    if const_expr(STAGES == 1):
                        # Full K=256 in B-LDS: Plane 0 (k32=0..7, hi) -> `acc <<= 4`
                        # -> Plane 1 (k32=0..7, lo from 100%-L1D-hot `qx`)!
                        # Eliminates `tmp_hi[8]` AND saves 192 VALU/group + 28 VGPRs!
                        for k32_i in range_constexpr(8):
                            if const_expr(k32_i + 1 < 8):
                                x_nxt = fetch_x_k32(g_val, k32_i + 1)
                            else:
                                x_nxt = fetch_x_k32(g_val, 0)
                            fx.rocdl.sched_barrier(0)
                            a_hi = _extract_plane(x_cur, True)
                            acc = _mma_k32_plane(cur_off, a_hi, k32_i, True, acc)
                            fx.rocdl.sched_barrier(0)
                            x_cur = x_nxt

                        for c in range_constexpr(TM * TN):
                            acc[c] = fx.Vector.from_elements(
                                [fx.Int32(acc[c][e]) << 4 for e in range_constexpr(8)],
                                fx.Int32,
                            )

                        for k32_i in range_constexpr(8):
                            if const_expr(k32_i + 1 < 8):
                                x_nxt = fetch_x_k32(g_val, k32_i + 1)
                            if const_expr(k32_i == 6):
                                sx_pos = _lane_id() & 15
                                sx_soff = _uniform(g_val * 4)
                                sx_raw = [
                                    _load(
                                        sp,
                                        clamp_m(row0 + (wm * TM + r) * 16 + sx_pos)
                                        * (G * 4),
                                        width=1,
                                        soffset=sx_soff,
                                    )
                                    for r in range_constexpr(TM)
                                ]
                                f_cur = _load_tile_factors_b128(
                                    fp, zp, _uniform(f_dw_bases[0] + g_val * 16)
                                )
                            if const_expr(k32_i == 7):
                                fetch_b(g_nxt2, 0)
                            fx.rocdl.sched_barrier(0)
                            a_lo = _extract_plane(x_cur, False)
                            acc = _mma_k32_plane(cur_off, a_lo, k32_i, False, acc)
                            fx.rocdl.sched_barrier(0)
                            if const_expr(k32_i + 1 < 8):
                                x_cur = x_nxt
                    else:
                        # STAGES == 2 (`k_stage=128`, 4 k32 steps/stage, `BN=256`):
                        # 1-k32 `hi`+`lo` per tile with `tmp_hi` (only 1 k32 of `x`
                        # live = 4 VGPRs -> 0 spills on `128x256_w4x4_ks128`!).
                        for k32_i in range_constexpr(4):
                            k32_abs = s_i * 4 + k32_i
                            if const_expr(k32_i + 1 < 4):
                                x_nxt = fetch_x_k32(g_val, k32_abs + 1)
                            else:
                                if const_expr(s_i == 1):
                                    sx_pos = _lane_id() & 15
                                    sx_soff = _uniform(g_val * 4)
                                    sx_raw = [
                                        _load(
                                            sp,
                                            clamp_m(row0 + (wm * TM + r) * 16 + sx_pos)
                                            * (G * 4),
                                            width=1,
                                            soffset=sx_soff,
                                        )
                                        for r in range_constexpr(TM)
                                    ]
                                    f_cur = _load_tile_factors_b128(
                                        fp, zp, _uniform(f_dw_bases[0] + g_val * 16)
                                    )
                                pf_lin = s_i + 2
                                pf_g_off = pf_lin // STAGES
                                pf_s = pf_lin % STAGES
                                pf_g = g_nxt if pf_g_off == 1 else g_nxt2
                                fetch_b(pf_g, pf_s)
                            fx.rocdl.sched_barrier(0)
                            a_hi = _extract_plane(x_cur, True)
                            a_lo = _extract_plane(x_cur, False)
                            k64_l = k32_i >> 1
                            kh_l = k32_i & 1
                            bo_base = (
                                cur_off + k64_l * B_K64_STRIDE + kh_l * 64 + b_rd_base
                            )
                            for j in range_constexpr(TN):
                                bj = fx.ptr_load(
                                    lds_i32 + (bo_base + j * 128), result_type=v2i32
                                )
                                fx.rocdl.sched_barrier(0)
                                wj = [fx.Int32(bj[0]), fx.Int32(bj[1])]
                                for r in range_constexpr(TM):
                                    c = r * TN + j
                                    tmp_hi = _wmma_iu4_ab(wj, a_hi[r], zero_v8, True)
                                    acc[c] = _fold_hi_into_acc(acc[c], tmp_hi)
                                    acc[c] = _wmma_iu4_ab(wj, a_lo[r], acc[c], False)
                            fx.rocdl.sched_barrier(0)
                            if const_expr(k32_i + 1 < 4):
                                x_cur = x_nxt

                    if const_expr(STAGES > 1 and not _strip_barrier):
                        _barrier()

                # Rolling 1-tile-ahead SMEM dequant (exact v_cvt_f32_i32, sMax <= 128).
                is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[r]).to(fx.Float32) for r in range_constexpr(TM)]
                g_fdw = _uniform(g_val * 16)
                for j in range_constexpr(TN):
                    if const_expr(j + 1 < TN):
                        f_nxt = _load_tile_factors_b128(
                            fp, zp, _uniform(f_dw_bases[j + 1] + g_fdw)
                        )
                    ws_v, off_v = _select_unpack_tile_factors(*f_cur, is_h0)
                    for r in range_constexpr(TM):
                        c = r * TN + j
                        s_r = sx_f[r]
                        for e in range_constexpr(8):
                            dot_f = fx.Int32(acc[c][e]).to(fx.Float32)
                            val_f = (
                                dot_f
                                if const_expr(_mutant == "drop_offset")
                                else _fma(off_v[e], s_r, dot_f)
                            )
                            part[c * 8 + e] = _fma(ws_v[e], val_f, part[c * 8 + e])
                    if const_expr(j + 1 < TN):
                        f_cur = f_nxt
                    fx.rocdl.sched_barrier(0)

                if const_expr(STAGES == 1 and not _strip_barrier):
                    _barrier()

            if const_expr(HAS_TOTAL):
                for idx in range_constexpr(CELLS):
                    total[idx] = fx.Float32(total[idx]) + fx.Float32(part[idx])

        res = total if const_expr(HAS_TOTAL) else part
        if const_expr(is_swiglu):
            _epilogue_swiglu_direct(
                op,
                peak_p,
                xs,
                lds_i32,
                res,
                res,
                row0,
                wm,
                wn,
                out_tile0,
                n_block,
                m,
                half_n,
                grid_n,
                TM,
                TN_PAIRS,
                waves_m,
                waves_n,
                HAS_TOTAL,
                single_round,
                _strip_barrier=_strip_barrier,
                _mutant=_mutant,
                interleaved=True,
            )
        else:
            _epilogue_w4a8_direct(
                op,
                xs,
                res,
                row0,
                _uniform(wm * TM),
                tile0,
                _uniform(wn * TN),
                m,
                n,
                TM,
                TN,
                HAS_TOTAL,
            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v5_bl_direct(
            qx, xs, sx, qw, ws, off, out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Engine C: `m16_iu4_v5` — Ultra-BW `sk=1` `M=3..32` `m16_ldsx` & `m16_reg`
#           (Serves BOTH Standalone W4A8 & Paired SwiGLU; 0 plx, 0 split_planes!)
# ============================================================================


@functools.cache
def _build_m16_ldsx_v5(
    K: int,
    cfg: V5TileConfig,
    is_swiglu: bool = False,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Ultra-BW `sk=1` LDS-X `iu4` kernel for `M=3..32` (standalone & paired SwiGLU).

    - Cooperative `4/8 KiB` double-buffered LDS-X pre-split into `[hi0, hi1, lo0, lo1]`
      (`100% ds_store_b128 / ds_load_b128`, 0 weight LDS, `4x-8x` A reuse!).
    - For `is_swiglu=True`: each wave owns 1 `(gate, up)` pair (`16` output cols)
      streaming `gate` & `up` weights in a 2-deep `b128` ring (`hint=1`) with
      hardware `v_wmma_i32_16x16x32_iu4` — replacing legacy `iu8`/`permlanex16`
      at `M=16` (`c1` Tree / BetterBench!) with ZERO `v_permlanex16`!
    - Supports `bm in {16, 32}` (`BANDS in {1, 2}`) and `waves_k in {1, 2}`
      (when `waves_k == 2` and `SEGS == 2`: `HAS_TOTAL=False`, exact ascending
      segment reduction in reused LDS!).
    """
    bm, bn = cfg.bm, cfg.bn
    waves_k, depth, hint = cfg.waves_k, cfg.depth, cfg.hint
    assert bm in (16, 32) and bn in (64, 128) and depth in (2, 3)
    BANDS = bm // 16
    WAVES_N = bn // 16  # 4 or 8 output tiles per WG
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG
    assert waves_k == 1 or WAVE_SEGS == 1
    WAVES = WAVES_N * waves_k
    THREADS = 32 * WAVES
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)

    # Cooperative A chunks/group: `BANDS * 8` (each chunk = 32 lanes * 4 dw = 128 dw).
    A_CHUNKS = BANDS * 8
    assert A_CHUNKS % WAVES_N == 0
    A_PER_W = A_CHUNKS // WAVES_N
    X_BUF_DW = A_CHUNKS * 128  # 1024 dw (4 KiB) for bm=16, 2048 dw (8 KiB) for bm=32
    X_SLICE_DW = 2 * X_BUF_DW
    X_LDS_DW = waves_k * X_SLICE_DW
    # Epilogue LDS for `waves_k > 1` reduction (+ peak reduction for SwiGLU):
    RED_ELEMS_PER_PAIR = (2 if is_swiglu else 1) * bm * bn
    RED_LDS_DW = SEGS * RED_ELEMS_PER_PAIR if waves_k > 1 else 0
    PEAK_LDS_DW = (bm * 2 * WAVES_N) if is_swiglu else 0
    LDS_DW = max(X_LDS_DW, RED_LDS_DW + PEAK_LDS_DW)

    tag = ("sw_" + ("sr1" if single_round else "sr0")) if is_swiglu else "w4a8"
    kname = (
        f"glimmer_v5_m{bm}ldsx_{tag}_k{K}_bn{bn}_wk{waves_k}_d{depth}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v5_m16_ldsx(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % WAVES_N)
        wk = _uniform(wave // WAVES_N) if const_expr(waves_k > 1) else fx.Int32(0)

        n_block = _uniform(fx.block_idx.x)
        row0 = _uniform(fx.block_idx.y * bm)
        tile0 = _uniform(n_block * WAVES_N)

        if const_expr(is_swiglu):
            half_n = _uniform(n // 2)
            half_tiles16 = _uniform(n // 32)
            out_t = _uniform(tile0 + wn)
            t_ok = out_t < half_tiles16
            t_safe = _uniform(t_ok.select(out_t, fx.Int32(0)))
            t_g = (
                _uniform(t_safe + half_tiles16)
                if const_expr(_mutant == "swap_gate_up")
                else t_safe
            )
            t_u = (
                t_safe
                if const_expr(_mutant == "swap_gate_up")
                else _uniform(t_safe + half_tiles16)
            )
            w_voff_g = _code_offset(t_g, K, half, pos)
            w_voff_u = _code_offset(t_u, K, half, pos)
            f_voff_g = ((t_g // 2) * (G * 64)) + ((t_g % 2) * 32) + (half << 4)
            f_voff_u = ((t_u // 2) * (G * 64)) + ((t_u % 2) * 32) + (half << 4)
        else:
            n_tiles = _uniform(n // 16)
            out_t = _uniform(tile0 + wn)
            t_ok = out_t < n_tiles
            t_safe = _uniform(t_ok.select(out_t, fx.Int32(0)))
            w_voff_g = _code_offset(t_safe, K, half, pos)
            f_voff_g = ((t_safe // 2) * (G * 64)) + ((t_safe % 2) * 32) + (half << 4)

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)
        X_BUF_Q = X_BUF_DW // 4
        X_SLICE_Q = X_SLICE_DW // 4
        wk_lds_q = _uniform(wk * X_SLICE_Q)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        x_voffs = [
            clamp_m(row0 + b * 16 + pos) * K + (half << 5)
            for b in range_constexpr(BANDS)
        ]
        sx_voffs = [
            clamp_m(row0 + b * 16 + pos) * (G * 4) for b in range_constexpr(BANDS)
        ]

        # Cooperative A-chunk geometry: `c = wn * A_PER_W + ci`,
        # `c_b = c // 8`, `c_sub = (c % 8) // 2`, `c_k32 = c % 2`.
        a_band_idx, a_soffs, a_lds_q = [], [], []
        for ci in range_constexpr(A_PER_W):
            c_idx = _uniform(wn * A_PER_W + ci)
            c_b = _uniform(c_idx >> 3)
            c_rem = _uniform(c_idx & 7)
            c_sub = _uniform(c_rem >> 1)
            c_k32 = _uniform(c_rem & 1)
            a_band_idx.append(c_b)
            a_soffs.append(_uniform(c_sub * 64 + c_k32 * 16))
            a_lds_q.append(_uniform(c_idx * 32))

        a_hold = fx.make_rmem_tensor(A_PER_W * 4, fx.Int32)
        N_STREAMS = 2 if is_swiglu else 1
        w_ring = fx.make_rmem_tensor(depth * N_STREAMS * 4, fx.Int32)

        def fetch_a(g_val):
            g_soff = _uniform(g_val * GROUP)
            for ci in range_constexpr(A_PER_W):
                if const_expr(BANDS == 1):
                    xv = x_voffs[0]
                else:
                    xv = (a_band_idx[ci] == 0).select(x_voffs[0], x_voffs[1])
                v = _load(xp, xv, width=4, soffset=_uniform(g_soff + a_soffs[ci]))
                for e in range_constexpr(4):
                    a_hold[ci * 4 + e] = v[e]

        def store_a(buf_q):
            l_id = _lane_id()
            for ci in range_constexpr(A_PER_W):
                words = [fx.Int32(a_hold[ci * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                if const_expr(_mutant == "nibble_swap"):
                    hi2, lo2 = lo2, hi2
                off_dw = (_uniform(buf_q + a_lds_q[ci]) + l_id) << 2
                fx.ptr_store(
                    fx.Vector.from_elements(hi2 + lo2, fx.Int32),
                    lds_i32 + off_dw,
                )

        def fetch_w_slot(slot: int, g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            vg = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            base = slot * N_STREAMS * 4
            for e in range_constexpr(4):
                w_ring[base + e] = vg[e]
            if const_expr(is_swiglu):
                vu = _load(wp, w_voff_u, width=4, hint=hint, soffset=w_soff)
                for e in range_constexpr(4):
                    w_ring[base + 4 + e] = vu[e]

        def pop_and_fetch_w(g_val, sub_val: int):
            w_cur = [fx.Int32(w_ring[i]) for i in range_constexpr(N_STREAMS * 4)]
            for d in range_constexpr(depth - 1):
                dst_b = d * N_STREAMS * 4
                src_b = (d + 1) * N_STREAMS * 4
                for i in range_constexpr(N_STREAMS * 4):
                    w_ring[dst_b + i] = w_ring[src_b + i]
            fetch_w_slot(depth - 1, g_val, sub_val)
            return w_cur

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        CELLS_S = BANDS * 8
        part_g = fx.make_rmem_tensor(CELLS_S, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(CELLS_S, fx.Float32)
            total_g.fill(0)
        if const_expr(is_swiglu):
            part_u = fx.make_rmem_tensor(CELLS_S, fx.Float32)
            if const_expr(HAS_TOTAL):
                total_u = fx.make_rmem_tensor(CELLS_S, fx.Float32)
                total_u.fill(0)

        # Prologue
        fetch_a(g_start)
        store_a(wk_lds_q)
        for d in range_constexpr(depth):
            fetch_w_slot(d, g_start, d)
        if const_expr(not _strip_barrier):
            _barrier()

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part_g.fill(0)
            if const_expr(is_swiglu):
                part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                rel_g = _uniform(g_val - g_start)
                parity = _uniform(rel_g & 1)
                cur_buf_q = _uniform(
                    wk_lds_q + (parity == 0).select(fx.Int32(0), fx.Int32(X_BUF_Q))
                )
                nxt_buf_q = _uniform(
                    wk_lds_q + (parity == 0).select(fx.Int32(X_BUF_Q), fx.Int32(0))
                )

                acc_g = [zero_v8] * BANDS
                acc_u = [zero_v8] * BANDS if const_expr(is_swiglu) else None
                sx_raw = None
                wsg_v = offg_v = wsu_v = offu_v = None

                for sub_i in range_constexpr(4):
                    if const_expr(sub_i == 0):
                        fetch_a(g_nxt)
                    if const_expr(sub_i == 2):
                        sx_soff = _uniform(g_val * 4)
                        sx_raw = [
                            _load(sp, sx_voffs[b], width=1, soffset=sx_soff)
                            for b in range_constexpr(BANDS)
                        ]
                        f_gsoff = _uniform(g_val * _FACTOR_BYTES)
                        wsg_v = _load(fp, f_voff_g, width=4, soffset=f_gsoff)
                        offg_v = _load(zp, f_voff_g, width=4, soffset=f_gsoff)
                        if const_expr(is_swiglu):
                            wsu_v = _load(fp, f_voff_u, width=4, soffset=f_gsoff)
                            offu_v = _load(zp, f_voff_u, width=4, soffset=f_gsoff)

                    pf_sub = sub_i + depth
                    if const_expr(pf_sub < 4):
                        w_cur = pop_and_fetch_w(g_val, pf_sub)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_sub - 4)
                    fx.rocdl.sched_barrier(0)

                    if const_expr(sub_i == 3):
                        store_a(nxt_buf_q)
                        fx.rocdl.sched_barrier(0)

                    wg0 = [w_cur[0], w_cur[1]]
                    wg1 = [w_cur[2], w_cur[3]]
                    if const_expr(is_swiglu):
                        wu0 = [w_cur[4], w_cur[5]]
                        wu1 = [w_cur[6], w_cur[7]]

                    for b in range_constexpr(BANDS):
                        c0_q = _uniform(cur_buf_q + (b * 8 + sub_i * 2) * 32)
                        a0 = fx.ptr_load(
                            lds_i32 + ((c0_q + lane) << 2), result_type=v4i32
                        )
                        a1 = fx.ptr_load(
                            lds_i32 + ((_uniform(c0_q + 32) + lane) << 2),
                            result_type=v4i32,
                        )
                        fx.rocdl.sched_barrier(0)
                        ah0 = [fx.Int32(a0[0]), fx.Int32(a0[1])]
                        al0 = [fx.Int32(a0[2]), fx.Int32(a0[3])]
                        ah1 = [fx.Int32(a1[0]), fx.Int32(a1[1])]
                        al1 = [fx.Int32(a1[2]), fx.Int32(a1[3])]

                        tmp_hi = _wmma_iu4_ab(wg0, ah0, zero_v8, True)
                        tmp_hi = _wmma_iu4_ab(wg1, ah1, tmp_hi, True)
                        acc_g[b] = _fold_hi_into_acc(acc_g[b], tmp_hi)
                        acc_g[b] = _wmma_iu4_ab(wg0, al0, acc_g[b], False)
                        acc_g[b] = _wmma_iu4_ab(wg1, al1, acc_g[b], False)

                        if const_expr(is_swiglu):
                            tmp_hi_u = _wmma_iu4_ab(wu0, ah0, zero_v8, True)
                            tmp_hi_u = _wmma_iu4_ab(wu1, ah1, tmp_hi_u, True)
                            acc_u[b] = _fold_hi_into_acc(acc_u[b], tmp_hi_u)
                            acc_u[b] = _wmma_iu4_ab(wu0, al0, acc_u[b], False)
                            acc_u[b] = _wmma_iu4_ab(wu1, al1, acc_u[b], False)
                    fx.rocdl.sched_barrier(0)

                sx_f = [
                    fx.Int32(sx_raw[b]).to(fx.Float32) for b in range_constexpr(BANDS)
                ]
                wsg, offg = [], []
                for e in range_constexpr(4):
                    w0, w1 = _unpack_f16_pair(wsg_v[e])
                    o0, o1 = _unpack_f16_pair(offg_v[e])
                    wsg.extend((w0, w1))
                    offg.extend((o0, o1))
                for b in range_constexpr(BANDS):
                    s_b = sx_f[b]
                    for e in range_constexpr(8):
                        dg = fx.Int32(acc_g[b][e]).to(fx.Float32)
                        vg = (
                            dg
                            if const_expr(_mutant == "drop_offset")
                            else _fma(offg[e], s_b, dg)
                        )
                        part_g[b * 8 + e] = _fma(wsg[e], vg, part_g[b * 8 + e])
                if const_expr(is_swiglu):
                    wsu, offu = [], []
                    for e in range_constexpr(4):
                        w0, w1 = _unpack_f16_pair(wsu_v[e])
                        o0, o1 = _unpack_f16_pair(offu_v[e])
                        wsu.extend((w0, w1))
                        offu.extend((o0, o1))
                    for b in range_constexpr(BANDS):
                        s_b = sx_f[b]
                        for e in range_constexpr(8):
                            du = fx.Int32(acc_u[b][e]).to(fx.Float32)
                            vu = (
                                du
                                if const_expr(_mutant == "drop_offset")
                                else _fma(offu[e], s_b, du)
                            )
                            part_u[b * 8 + e] = _fma(wsu[e], vu, part_u[b * 8 + e])

                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(HAS_TOTAL):
                for idx in range_constexpr(CELLS_S):
                    total_g[idx] = fx.Float32(total_g[idx]) + fx.Float32(part_g[idx])
                    if const_expr(is_swiglu):
                        total_u[idx] = fx.Float32(total_u[idx]) + fx.Float32(
                            part_u[idx]
                        )

        # Epilogue: handle `waves_k > 1` exact ascending segment sum in LDS.
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4

        if const_expr(waves_k > 1):
            # Last K-loop step ended with `_barrier()`, so `lds_i32` is free!
            for b in range_constexpr(BANDS):
                r_loc = b * 16 + ep_pos
                base_g = (
                    wave_seg0 * RED_ELEMS_PER_PAIR + r_loc * bn + wn * 16 + ep_half * 8
                )
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [
                            fx.Float32(part_g[b * 8 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    ),
                    lds_i32 + base_g,
                )
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [
                            fx.Float32(part_g[b * 8 + 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    ),
                    lds_i32 + (base_g + 4),
                )
                if const_expr(is_swiglu):
                    base_u = base_g + bm * bn
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [
                                fx.Float32(part_u[b * 8 + e]).bitcast(fx.Int32)
                                for e in range_constexpr(4)
                            ],
                            fx.Int32,
                        ),
                        lds_i32 + base_u,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [
                                fx.Float32(part_u[b * 8 + 4 + e]).bitcast(fx.Int32)
                                for e in range_constexpr(4)
                            ],
                            fx.Int32,
                        ),
                        lds_i32 + (base_u + 4),
                    )
            if const_expr(not _strip_barrier):
                _barrier()

            final_g = fx.make_rmem_tensor(CELLS_S, fx.Float32)
            final_u = (
                fx.make_rmem_tensor(CELLS_S, fx.Float32)
                if const_expr(is_swiglu)
                else final_g
            )
            if wk == 0:
                for b in range_constexpr(BANDS):
                    r_loc = b * 16 + ep_pos
                    for e in range_constexpr(8):
                        final_g[b * 8 + e] = fx.Float32(0.0)
                        if const_expr(is_swiglu):
                            final_u[b * 8 + e] = fx.Float32(0.0)
                    for s_i in range_constexpr(SEGS):
                        sg = (
                            s_i * RED_ELEMS_PER_PAIR
                            + r_loc * bn
                            + wn * 16
                            + ep_half * 8
                        )
                        rv0 = fx.ptr_load(lds_i32 + sg, result_type=v4i32)
                        rv1 = fx.ptr_load(lds_i32 + (sg + 4), result_type=v4i32)
                        for e in range_constexpr(4):
                            final_g[b * 8 + e] = fx.Float32(
                                final_g[b * 8 + e]
                            ) + fx.Int32(rv0[e]).bitcast(fx.Float32)
                            final_g[b * 8 + 4 + e] = fx.Float32(
                                final_g[b * 8 + 4 + e]
                            ) + fx.Int32(rv1[e]).bitcast(fx.Float32)
                        if const_expr(is_swiglu):
                            su = sg + bm * bn
                            uv0 = fx.ptr_load(lds_i32 + su, result_type=v4i32)
                            uv1 = fx.ptr_load(lds_i32 + (su + 4), result_type=v4i32)
                            for e in range_constexpr(4):
                                final_u[b * 8 + e] = fx.Float32(
                                    final_u[b * 8 + e]
                                ) + fx.Int32(uv0[e]).bitcast(fx.Float32)
                                final_u[b * 8 + 4 + e] = fx.Float32(
                                    final_u[b * 8 + 4 + e]
                                ) + fx.Int32(uv1[e]).bitcast(fx.Float32)
            if const_expr(is_swiglu):
                # Store peaks into tail of `lds_i32` (`+ RED_LDS_DW`) so all waves
                # reach the epilogue barrier safely!
                peak_lds_ptr = lds_i32 + RED_LDS_DW
                SLOTS = 2 * WAVES_N
                half_n_dw = fx.Int64(half_n // 2)
                grid_n_i64 = fx.Int64(grid_n)
                drop_silu = _mutant == "drop_silu"
                if wk == 0:
                    for b in range_constexpr(BANDS):
                        r_loc = b * 16 + ep_pos
                        row = row0 + r_loc
                        row_ok = row < m
                        r_safe = row_ok.select(row, fx.Int32(0))
                        scale = fx.Float32(xs[r_safe])
                        p_max = fx.Float32(0.0)
                        pair_words = []
                        for e in range_constexpr(4):
                            i0, i1 = 2 * e, 2 * e + 1
                            h0_raw, h0_f = _swiglu_bf16(
                                final_g[b * 8 + i0],
                                final_u[b * 8 + i0],
                                scale,
                                single_round,
                                drop_silu,
                            )
                            h1_raw, h1_f = _swiglu_bf16(
                                final_g[b * 8 + i1],
                                final_u[b * 8 + i1],
                                scale,
                                single_round,
                                drop_silu,
                            )
                            pair_words.append(_bf16_pair_raw(h0_raw, h1_raw))
                            a0 = fx.Float32(llvm.intr_fabs(h0_f.ir_value()))
                            a1 = fx.Float32(llvm.intr_fabs(h1_f.ir_value()))
                            pm = fx.Float32(
                                llvm.intr_maxnum(a0.ir_value(), a1.ir_value())
                            )
                            pm = t_ok.select(pm, fx.Float32(0.0))
                            p_max = fx.Float32(
                                llvm.intr_maxnum(p_max.ir_value(), pm.ir_value())
                            )

                        def _st_h(pw=pair_words, rv=row):
                            col0 = out_t * 16 + (ep_half << 3)
                            fx.ptr_store(
                                fx.Vector.from_elements(pw, fx.Int32),
                                op + (fx.Int64(rv) * half_n_dw + fx.Int64(col0 // 2)),
                            )

                        _if_then(row_ok & t_ok, _st_h)
                        fx.ptr_store(
                            p_max.bitcast(fx.Int32),
                            peak_lds_ptr + (r_loc * SLOTS + wn * 2 + ep_half),
                        )
                if const_expr(not _strip_barrier):
                    _barrier()
                if (wk == 0) & (wn == 0):
                    rl = _lane_id()

                    def _red_r(rl_v=rl):
                        row = row0 + rl_v

                        def _do_r(rv=row, ri=rl_v):
                            pa = fx.Float32(0.0)
                            for si in range_constexpr(SLOTS):
                                val = fx.ptr_load(
                                    peak_lds_ptr + (ri * SLOTS + si),
                                    result_type=fx.Int32,
                                ).bitcast(fx.Float32)
                                pa = fx.Float32(
                                    llvm.intr_maxnum(pa.ir_value(), val.ir_value())
                                )
                            fx.ptr_store(
                                pa,
                                peak_p
                                + (fx.Int64(rv) * grid_n_i64 + fx.Int64(n_block)),
                            )

                        _if_then(row < m, _do_r)

                    if const_expr(bm == 32):
                        _red_r()
                    else:
                        _if_then(rl < fx.Int32(bm), _red_r)
            else:
                if wk == 0:
                    _epilogue_w4a8_direct(
                        op,
                        xs,
                        final_g,
                        row0,
                        fx.Int32(0),
                        tile0,
                        wn,
                        m,
                        n,
                        BANDS,
                        1,
                        True,
                    )
        else:
            src_g = total_g if const_expr(HAS_TOTAL) else part_g
            if const_expr(is_swiglu):
                src_u = total_u if const_expr(HAS_TOTAL) else part_u
                _epilogue_swiglu_direct(
                    op,
                    peak_p,
                    xs,
                    lds_i32,
                    src_g,
                    src_u,
                    row0,
                    fx.Int32(0),
                    wn,
                    tile0,
                    n_block,
                    m,
                    half_n,
                    grid_n,
                    BANDS,
                    1,
                    1,
                    WAVES_N,
                    HAS_TOTAL,
                    single_round,
                    _strip_barrier=_strip_barrier,
                    _mutant=_mutant,
                )
            else:
                _epilogue_w4a8_direct(
                    op,
                    xs,
                    src_g,
                    row0,
                    fx.Int32(0),
                    tile0,
                    wn,
                    m,
                    n,
                    BANDS,
                    1,
                    HAS_TOTAL,
                )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v5_m16_ldsx(qx, xs, sx, qw, ws, off, out, peaks, m, n, grid_n).launch(
            grid=(grid_n, grid_m), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


@functools.cache
def _build_m16_reg_v5(
    K: int,
    cfg: V5TileConfig,
    is_swiglu: bool = False,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Zero-K-loop-LDS, zero-K-loop-barrier `M=3..16` direct-register `iu4` kernel."""
    bn, waves_k, hint = cfg.bn, cfg.waves_k, cfg.hint
    assert cfg.bm == 16 and bn == 64 and waves_k == 1
    WAVES_N = 4  # 4 waves = 64 output cols
    THREADS = 32 * WAVES_N
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1
    PEAK_LDS_DW = (16 * 2 * WAVES_N) if is_swiglu else 0

    tag = ("sw_" + ("sr1" if single_round else "sr0")) if is_swiglu else "w4a8"
    kname = (
        f"glimmer_v5_m16reg_{tag}_k{K}_bn{bn}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v5_m16_reg(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        peak_lds_i32 = None
        if const_expr(PEAK_LDS_DW > 0):
            peak_lds_i32, _ = _lds(shared, PEAK_LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wn = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4

        n_block = _uniform(fx.block_idx.x)
        row0 = _uniform(fx.block_idx.y * 16)
        tile0 = _uniform(n_block * WAVES_N)

        if const_expr(is_swiglu):
            half_n = _uniform(n // 2)
            half_tiles16 = _uniform(n // 32)
            out_t = _uniform(tile0 + wn)
            t_ok = out_t < half_tiles16
            t_safe = _uniform(t_ok.select(out_t, fx.Int32(0)))
            t_g = (
                _uniform(t_safe + half_tiles16)
                if const_expr(_mutant == "swap_gate_up")
                else t_safe
            )
            t_u = (
                t_safe
                if const_expr(_mutant == "swap_gate_up")
                else _uniform(t_safe + half_tiles16)
            )
            w_voff_g = _code_offset(t_g, K, half, pos)
            w_voff_u = _code_offset(t_u, K, half, pos)
            f_voff_g = ((t_g // 2) * (G * 64)) + ((t_g % 2) * 32) + (half << 4)
            f_voff_u = ((t_u // 2) * (G * 64)) + ((t_u % 2) * 32) + (half << 4)
        else:
            n_tiles = _uniform(n // 16)
            out_t = _uniform(tile0 + wn)
            t_ok = out_t < n_tiles
            t_safe = _uniform(t_ok.select(out_t, fx.Int32(0)))
            w_voff_g = _code_offset(t_safe, K, half, pos)
            f_voff_g = ((t_safe // 2) * (G * 64)) + ((t_safe % 2) * 32) + (half << 4)

        row_safe = ((row0 + pos) < m).select(row0 + pos, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        N_STREAMS = 2 if is_swiglu else 1
        w_ring = fx.make_rmem_tensor(2 * N_STREAMS * 4, fx.Int32)

        def fetch_w_slot(slot: int, g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            vg = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            base = slot * N_STREAMS * 4
            for e in range_constexpr(4):
                w_ring[base + e] = vg[e]
            if const_expr(is_swiglu):
                vu = _load(wp, w_voff_u, width=4, hint=hint, soffset=w_soff)
                for e in range_constexpr(4):
                    w_ring[base + 4 + e] = vu[e]

        def pop_and_fetch_w(g_val, sub_val: int):
            w_cur = [fx.Int32(w_ring[i]) for i in range_constexpr(N_STREAMS * 4)]
            for i in range_constexpr(N_STREAMS * 4):
                w_ring[i] = w_ring[N_STREAMS * 4 + i]
            fetch_w_slot(1, g_val, sub_val)
            return w_cur

        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part_g = fx.make_rmem_tensor(8, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(8, fx.Float32)
            total_g.fill(0)
        if const_expr(is_swiglu):
            part_u = fx.make_rmem_tensor(8, fx.Float32)
            if const_expr(HAS_TOTAL):
                total_u = fx.make_rmem_tensor(8, fx.Float32)
                total_u.fill(0)

        fetch_w_slot(0, fx.Int32(0), 0)
        fetch_w_slot(1, fx.Int32(0), 1)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part_g.fill(0)
            if const_expr(is_swiglu):
                part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform(
                    (g_val + 1 < fx.Int32(G)).select(g_val + 1, fx.Int32(0))
                )
                acc_g = zero_v8
                acc_u = zero_v8 if const_expr(is_swiglu) else None
                sx_raw = None
                wsg_v = offg_v = wsu_v = offu_v = None

                for sub_i in range_constexpr(4):
                    x_soff = _uniform(g_val * GROUP + sub_i * 64)
                    xv0 = _load(xp, x_voff, width=4, soffset=x_soff)
                    xv1 = _load(xp, x_voff, width=4, soffset=_uniform(x_soff + 16))
                    if const_expr(sub_i == 2):
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        f_gsoff = _uniform(g_val * _FACTOR_BYTES)
                        wsg_v = _load(fp, f_voff_g, width=4, soffset=f_gsoff)
                        offg_v = _load(zp, f_voff_g, width=4, soffset=f_gsoff)
                        if const_expr(is_swiglu):
                            wsu_v = _load(fp, f_voff_u, width=4, soffset=f_gsoff)
                            offu_v = _load(zp, f_voff_u, width=4, soffset=f_gsoff)

                    pf_sub = sub_i + 2
                    if const_expr(pf_sub < 4):
                        w_cur = pop_and_fetch_w(g_val, pf_sub)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_sub - 4)
                    fx.rocdl.sched_barrier(0)

                    ah0, al0 = _nibbles([fx.Int32(xv0[e]) for e in range_constexpr(4)])
                    ah1, al1 = _nibbles([fx.Int32(xv1[e]) for e in range_constexpr(4)])
                    if const_expr(_mutant == "nibble_swap"):
                        ah0, al0 = al0, ah0
                        ah1, al1 = al1, ah1

                    wg0, wg1 = [w_cur[0], w_cur[1]], [w_cur[2], w_cur[3]]
                    tmp_hi = _wmma_iu4_ab(wg0, ah0, zero_v8, True)
                    tmp_hi = _wmma_iu4_ab(wg1, ah1, tmp_hi, True)
                    acc_g = _fold_hi_into_acc(acc_g, tmp_hi)
                    acc_g = _wmma_iu4_ab(wg0, al0, acc_g, False)
                    acc_g = _wmma_iu4_ab(wg1, al1, acc_g, False)

                    if const_expr(is_swiglu):
                        wu0, wu1 = [w_cur[4], w_cur[5]], [w_cur[6], w_cur[7]]
                        tmp_hi_u = _wmma_iu4_ab(wu0, ah0, zero_v8, True)
                        tmp_hi_u = _wmma_iu4_ab(wu1, ah1, tmp_hi_u, True)
                        acc_u = _fold_hi_into_acc(acc_u, tmp_hi_u)
                        acc_u = _wmma_iu4_ab(wu0, al0, acc_u, False)
                        acc_u = _wmma_iu4_ab(wu1, al1, acc_u, False)
                    fx.rocdl.sched_barrier(0)

                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                wsg, offg = [], []
                for e in range_constexpr(4):
                    w0, w1 = _unpack_f16_pair(wsg_v[e])
                    o0, o1 = _unpack_f16_pair(offg_v[e])
                    wsg.extend((w0, w1))
                    offg.extend((o0, o1))
                for e in range_constexpr(8):
                    dg = fx.Int32(acc_g[e]).to(fx.Float32)
                    vg = (
                        dg
                        if const_expr(_mutant == "drop_offset")
                        else _fma(offg[e], sx_f, dg)
                    )
                    part_g[e] = _fma(wsg[e], vg, part_g[e])
                if const_expr(is_swiglu):
                    wsu, offu = [], []
                    for e in range_constexpr(4):
                        w0, w1 = _unpack_f16_pair(wsu_v[e])
                        o0, o1 = _unpack_f16_pair(offu_v[e])
                        wsu.extend((w0, w1))
                        offu.extend((o0, o1))
                    for e in range_constexpr(8):
                        du = fx.Int32(acc_u[e]).to(fx.Float32)
                        vu = (
                            du
                            if const_expr(_mutant == "drop_offset")
                            else _fma(offu[e], sx_f, du)
                        )
                        part_u[e] = _fma(wsu[e], vu, part_u[e])

            if const_expr(HAS_TOTAL):
                for e in range_constexpr(8):
                    total_g[e] = fx.Float32(total_g[e]) + fx.Float32(part_g[e])
                    if const_expr(is_swiglu):
                        total_u[e] = fx.Float32(total_u[e]) + fx.Float32(part_u[e])

        src_g = total_g if const_expr(HAS_TOTAL) else part_g
        if const_expr(is_swiglu):
            src_u = total_u if const_expr(HAS_TOTAL) else part_u
            _epilogue_swiglu_direct(
                op,
                peak_p,
                xs,
                peak_lds_i32,
                src_g,
                src_u,
                row0,
                fx.Int32(0),
                wn,
                tile0,
                n_block,
                m,
                half_n,
                grid_n,
                1,
                1,
                1,
                WAVES_N,
                HAS_TOTAL,
                single_round,
                _strip_barrier=_strip_barrier,
                _mutant=_mutant,
            )
        else:
            _epilogue_w4a8_direct(
                op, xs, src_g, row0, fx.Int32(0), tile0, wn, m, n, 1, 1, HAS_TOTAL
            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v5_m16_reg(qx, xs, sx, qw, ws, off, out, peaks, m, n, grid_n).launch(
            grid=(grid_n, grid_m), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Public Standalone W4A8 V5 Entrypoint & Warmup (`0` Late JIT)
# ============================================================================


def w4a8_v5(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: V5TileConfig | None = None,
    spec: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Standalone Ultra-TOPS RDNA 4 (gfx1201) W4A8 v5 (M >= 16, 0 split_planes)."""
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    cfg = pick_w4a8_v5_config(m, n, k, spec=spec) if config is None else config
    if cfg is None:
        raise ValueError(f"Unsupported w4a8_v5 shape m={m}, n={n}, k={k}")
    qx_c = qx.contiguous()
    xs_c = xs.contiguous()
    sx_c = sx.contiguous()
    dummy_peaks = xs_c
    stream = torch.cuda.current_stream()

    if cfg.family in ("m16_ldsx", "m16_reg"):
        grid_n = -(-n // cfg.bn)
        grid_m = -(-m // cfg.bm)
        builder = _build_m16_ldsx_v5 if cfg.family == "m16_ldsx" else _build_m16_reg_v5
        builder(
            k,
            cfg,
            is_swiglu=False,
            single_round=False,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qx_c.view(-1).view(torch.int32),
            xs_c,
            sx_c.view(-1),
            qw.view(-1).view(torch.int32),
            ws.view(-1).view(torch.int32),
            off.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            dummy_peaks,
            m,
            n,
            grid_n,
            grid_m,
            stream,
        )
        return out

    grid_m = -(-m // cfg.bm)
    grid_n = -(-n // cfg.bn)
    builder = _build_ab_direct_v5 if cfg.family == "ab_v5" else _build_bl_direct_v5
    builder(
        k,
        cfg,
        is_swiglu=False,
        single_round=False,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )(
        qx_c.view(-1).view(torch.int32),
        xs_c,
        sx_c.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1).view(torch.int32),
        off.view(-1).view(torch.int32),
        out.view(-1).view(torch.int32),
        dummy_peaks,
        m,
        n,
        grid_m,
        grid_n,
        stream,
    )
    return out


def warm_up_w4a8_v5(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    spec: str | None = None,
) -> None:
    """Precompile all standalone W4A8 v5 kernels for this layer (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    seen: set[V5TileConfig] = set()
    probe_ms = [16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096]
    spec_str = envs.VLLM_ROCM_GLIMMER_R9700_W4A8_V5_SPEC if spec is None else spec
    if spec_str:
        parsed = parse_w4a8_v5_spec(spec_str)
        proj = _proj_tag(n, k, is_swiglu=False)
        for p, pm in parsed["proj_exact"]:
            if p == proj:
                probe_ms.append(pm)
        for p, lo, hi, _ in parsed["proj_ranges"]:
            if p == proj:
                probe_ms.extend((lo, hi))
        for sm, sn, sk in parsed["shape_exact"]:
            if sn == n and sk == k:
                probe_ms.append(sm)
    for rows in probe_ms:
        cfg = pick_w4a8_v5_config(rows, n, k, spec=spec)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((rows, k), dtype=torch.int8, device=qw.device)
        xs = torch.ones((rows,), dtype=torch.float32, device=qw.device)
        sx = torch.zeros((rows, groups), dtype=torch.int32, device=qw.device)
        w4a8_v5(qx, xs, sx, qw, ws, off, config=cfg)
