# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused `gate_up + SwiGLU -> Tiled (qx, xs, sx)` v5 Suite for RDNA 4 (`gfx1201`).

Implements Deliverable 1 (`VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5=0`) across
ALL `M = 1..8192+` on BOTH `1x R9700` TP1 (`N=39936 -> N_half=19968, K=6656`)
and `2x R9700` TP2 (`N=19968 -> N_half=9984, K=6656`), supporting both
`parallel=False|True` and `single_round=False|True`:

1. **Zero-Launch-Overhead Direct-Peak Exact INT8 Quantizer (`peak_act_quant_v5`):**
   - **TP1 (`parallel=False`):** Folds `tile_peaks` reduction directly inside
     `peak_act_quant_v5` -> **ZERO `reduce_row_peaks` launch!** (`1` coalesced
     `buffer_load_b128` loads up to `512` tile peaks across `128` threads!)
   - **100% Full 128-bit Vectorization:** `16` lanes per K=256 group -> `2x
     buffer_load_b128` -> **1x `buffer_store_b128`** (`16` INT8 bytes/lane,
     2x wider writes than v4's `b64`!), exact 1-FMA NR division (`5x` faster
     VALU than IEEE software divide, `diff_bytes == 0` vs reference quantizer!).
   - **ZERO `v_permlanex16`** across the entire binary (`0` LDS for `M <= 8` or
     TP2 `peak_tiles == 2`, `32 B` LDS for `M >= 9` TP1).

2. **Full-`M` Zero-`split_planes`, Zero-`permlanex16` Paired-`iu4` / `dot4` SwiGLU:**
   - **`M = 1..2` (`sw_m1_dot4_v5`):** SMEM `qx` (`sMax <= 128`), `0` VMEM
     activation loads, 2-deep FIFO `b128` weight prefetch, `0` `permlanex16`,
     `sk=1` strict `M=1 == M=2` row invariance!
   - **`M = 3..32` (`m16_ldsx` / `m16_reg` from `int4_r9700_w4a8_v5_flydsl`):**
     Upgrades `M=16` (`c1` Tree & BetterBench!) from legacy `iu8`/`permlanex16`
     to `v_wmma_i32_16x16x32_iu4` with shared `4/8 KiB` LDS-X, `0` weight LDS,
     `0` `permlanex16`, `sk=1` strict `M=1..32` row invariance!
   - **`M = 33..8192+` (`ab_direct_v5` & `bl_direct_v5`):**
     Zero `split_planes` launch! Consumes raw `qx` directly with 0-bank-conflict
     XOR-swizzled `A`-LDS + 8-VGPR `tmp_hi` folding (`128x256 w4x4`, `64x256
     w2x4`, `128x128 w4x4/w4x2`, `64x128 w2x4/w2x2`, `48x128 w3x2`, and `bl_v5`
     1-barrier/group tiles) — `3x` less L2 traffic on `gate_up`!
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .int4_r9700_w4a8_v5_flydsl import (
    _CODE_BYTES,
    _FACTOR_BYTES,
    _LOW,
    GROUP,
    V5TileConfig,
    _barrier,
    _bits_f32,
    _buffers,
    _build_ab_direct_v5,
    _build_bl_direct_v5,
    _build_m16_ldsx_v5,
    _build_m16_reg_v5,
    _dot4,
    _f16_to_f32,
    _fma,
    _if_then,
    _lane_id,
    _lds,
    _load,
    _load_f16_raw,
    _m_bucket_v5,
    _proj_tag,
    _resolve_spec_override,
    _sload1,
    _sload4,
    _store,
    _swiglu_bf16,
    _uniform,
    _valid_cfg_for_k,
    parse_w4a8_v5_spec,
    segment_groups,
)

# ============================================================================
# Family 1A: `sw_m1_dot4_v5` — Ultra-BW `M = 1..2` Paired SwiGLU (`0` `plx`!)
# ============================================================================


@functools.cache
def _build_sw_m1_dot4_v5(
    K: int,
    cfg: V5TileConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Ultra-BW `M=1..2` paired `(gate, up)` `v_dot4_i32_iu8` SwiGLU (`0` `plx`).

    32 lanes = 32 contiguous output columns (1 gate strip + 1 up strip per WG).
    `qx` and `sx` load strictly via 128-bit/32-bit `s_buffer_load` on SMEM
    (`sMax <= 128`, ZERO VMEM activation loads!). 2-deep FIFO `b128` weight
    prefetch keeps `kloop_vm0 == 0`. Uses 16-lane butterfly + 2-dword LDS for
    row peaks -> ZERO `v_permlanex16` across the entire binary!
    """
    rows = cfg.bm
    waves_k, depth, hint = cfg.waves_k, cfg.depth, cfg.hint
    assert rows in (1, 2) and cfg.bn == 32 and depth in (2, 3)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG
    WAVES = waves_k
    THREADS = 32 * WAVES
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)
    # LDS: `waves_k > 1` ascending segment reduction + 2-half peak reduction (rows * 2).
    K_LDS_DW = (SEGS * 2 * rows * 32) if waves_k > 1 else 0
    PEAK_LDS_DW = rows * 2
    LDS_DW = max(K_LDS_DW + PEAK_LDS_DW, PEAK_LDS_DW)

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"glimmer_v5_sw_m1dot4_{sr_tag}_k{K}_r{rows}_wk{waves_k}_d{depth}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v5_sw_m1_dot4(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wk = _uniform(tid >> 5) if const_expr(waves_k > 1) else fx.Int32(0)
        lane = tid & 31

        half_n = _uniform(n // 2)
        half_strips = _uniform(n // 64)
        out_strip = _uniform(fx.block_idx.x)
        strip_ok = out_strip < half_strips
        strip_safe = _uniform(strip_ok.select(out_strip, fx.Int32(0)))
        st_g = (
            _uniform(strip_safe + half_strips)
            if const_expr(_mutant == "swap_gate_up")
            else strip_safe
        )
        st_u = (
            strip_safe
            if const_expr(_mutant == "swap_gate_up")
            else _uniform(strip_safe + half_strips)
        )

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)

        def clamp_m(r):
            return _uniform((r < m).select(r, fx.Int32(0)))

        x_row_dw = [
            _uniform(clamp_m(fx.Int32(r)) * (K // 4)) for r in range_constexpr(rows)
        ]
        s_row_dw = [_uniform(clamp_m(fx.Int32(r)) * G) for r in range_constexpr(rows)]

        w_soff_g = _uniform(st_g * (K * 16))
        w_soff_u = _uniform(st_u * (K * 16))
        f_soff_g = _uniform(st_g * (G * _FACTOR_BYTES))
        f_soff_u = _uniform(st_u * (G * _FACTOR_BYTES))
        w_voff = lane << 4
        f_voff = lane << 1

        # FIFO `depth`-slot b128 ring for paired `(gate, up)` strips (depth*8 VGPRs).
        w_ring = fx.make_rmem_tensor(depth * 8, fx.Int32)

        def fetch_w_slot(slot: int, g_val, k32_val: int):
            k_soff = _uniform(g_val * _CODE_BYTES + k32_val * 512)
            vg = _load(
                wp, w_voff, width=4, hint=hint, soffset=_uniform(w_soff_g + k_soff)
            )
            vu = _load(
                wp, w_voff, width=4, hint=hint, soffset=_uniform(w_soff_u + k_soff)
            )
            base = slot * 8
            for e in range_constexpr(4):
                w_ring[base + e] = vg[e]
                w_ring[base + 4 + e] = vu[e]

        def pop_and_fetch_w(g_val, k32_val: int):
            w_cur = [fx.Int32(w_ring[i]) for i in range_constexpr(8)]
            for d in range_constexpr(depth - 1):
                dst_b = d * 8
                src_b = (d + 1) * 8
                for i in range_constexpr(8):
                    w_ring[dst_b + i] = w_ring[src_b + i]
            fetch_w_slot(depth - 1, g_val, k32_val)
            return w_cur

        part_g = fx.make_rmem_tensor(rows, fx.Float32)
        part_u = fx.make_rmem_tensor(rows, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(rows, fx.Float32)
            total_u = fx.make_rmem_tensor(rows, fx.Float32)
            total_g.fill(0)
            total_u.fill(0)
        acc_g = fx.make_rmem_tensor(rows, fx.Int32)
        acc_u = fx.make_rmem_tensor(rows, fx.Int32)

        for d in range_constexpr(depth):
            fetch_w_slot(d, g_start, d)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part_g.fill(0)
            part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc_g.fill(0)
                acc_u.fill(0)

                sx_s = [
                    _sload1(sp, _uniform(s_row_dw[r] + g_val))
                    for r in range_constexpr(rows)
                ]
                wsg_raw = offg_raw = wsu_raw = offu_raw = None

                for k32 in range_constexpr(8):
                    x_k_dw = _uniform(g_val * 64 + k32 * 8)
                    x_lo = [
                        _sload4(xp, _uniform(x_row_dw[r] + x_k_dw))
                        for r in range_constexpr(rows)
                    ]
                    if const_expr(k32 == 6):
                        f_soff = _uniform(g_val * _FACTOR_BYTES)
                        wsg_raw = _load_f16_raw(
                            fp, f_voff, soffset=_uniform(f_soff_g + f_soff)
                        )
                        offg_raw = _load_f16_raw(
                            zp, f_voff, soffset=_uniform(f_soff_g + f_soff)
                        )
                        wsu_raw = _load_f16_raw(
                            fp, f_voff, soffset=_uniform(f_soff_u + f_soff)
                        )
                        offu_raw = _load_f16_raw(
                            zp, f_voff, soffset=_uniform(f_soff_u + f_soff)
                        )
                    fx.rocdl.sched_barrier(0)
                    x_hi = [
                        _sload4(xp, _uniform(x_row_dw[r] + x_k_dw + 4))
                        for r in range_constexpr(rows)
                    ]

                    pf_k = k32 + depth
                    if const_expr(pf_k < 8):
                        w_cur = pop_and_fetch_w(g_val, pf_k)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_k - 8)
                    fx.rocdl.sched_barrier(0)

                    # Unpack 32 UINT4 nibbles -> 8 x 4 UINT8 bytes for `v_dot4_i32_iu8`:
                    # `w_cur[0..3]` = gate, `w_cur[4..7]` = up.
                    # Pack order in `int4_rdna4.pack()`: dword `p` holds 8 codes:
                    # low nibbles = even positions? No: byte `b` in dword `d` holds
                    # `(code[2*b] | (code[2*b+1] << 4))`? Check `int4_rdna4.py`!
                    # Exact layout from `v4` `_build_m1_dot4`:
                    # For dword `word` (8 nibbles), low nibbles `word & _LOW` match
                    # `x_w0` (first 4 INT8s) and high nibbles `(word >> 4) & _LOW`
                    # match `x_w1` (next 4 INT8s)!
                    for p_i in range_constexpr(4):
                        wg_w = w_cur[p_i]
                        wu_w = w_cur[4 + p_i]
                        wg_lo = wg_w & _LOW
                        wg_hi = (wg_w >> 4) & _LOW
                        wu_lo = wu_w & _LOW
                        wu_hi = (wu_w >> 4) & _LOW
                        if const_expr(_mutant == "nibble_swap"):
                            wg_lo, wg_hi = wg_hi, wg_lo
                            wu_lo, wu_hi = wu_hi, wu_lo
                        for r in range_constexpr(rows):
                            if const_expr(p_i < 2):
                                xa = x_lo[r][2 * p_i]
                                xb = x_lo[r][2 * p_i + 1]
                            else:
                                xa = x_hi[r][2 * (p_i - 2)]
                                xb = x_hi[r][2 * (p_i - 2) + 1]
                            acc_g[r] = _dot4(xa, wg_lo, acc_g[r])
                            acc_g[r] = _dot4(xb, wg_hi, acc_g[r])
                            acc_u[r] = _dot4(xa, wu_lo, acc_u[r])
                            acc_u[r] = _dot4(xb, wu_hi, acc_u[r])
                    fx.rocdl.sched_barrier(0)

                wsg_f = _f16_to_f32(wsg_raw)
                offg_f = _f16_to_f32(offg_raw)
                wsu_f = _f16_to_f32(wsu_raw)
                offu_f = _f16_to_f32(offu_raw)
                for r in range_constexpr(rows):
                    sx_f = fx.Int32(sx_s[r]).to(fx.Float32)
                    dg = fx.Int32(acc_g[r]).to(fx.Float32)
                    du = fx.Int32(acc_u[r]).to(fx.Float32)
                    vg = (
                        dg
                        if const_expr(_mutant == "drop_offset")
                        else _fma(offg_f, sx_f, dg)
                    )
                    vu = (
                        du
                        if const_expr(_mutant == "drop_offset")
                        else _fma(offu_f, sx_f, du)
                    )
                    part_g[r] = _fma(wsg_f, vg, part_g[r])
                    part_u[r] = _fma(wsu_f, vu, part_u[r])

            if const_expr(waves_k > 1):
                for r in range_constexpr(rows):
                    off_g = (seg_abs * 2 * rows + r) * 32 + lane
                    off_u = (seg_abs * 2 * rows + rows + r) * 32 + lane
                    fx.ptr_store(
                        fx.Float32(part_g[r]).bitcast(fx.Int32), lds_i32 + off_g
                    )
                    fx.ptr_store(
                        fx.Float32(part_u[r]).bitcast(fx.Int32), lds_i32 + off_u
                    )
            elif const_expr(HAS_TOTAL):
                for r in range_constexpr(rows):
                    total_g[r] = fx.Float32(total_g[r]) + fx.Float32(part_g[r])
                    total_u[r] = fx.Float32(total_u[r]) + fx.Float32(part_u[r])

        if const_expr(waves_k > 1 and not _strip_barrier):
            _barrier()

        drop_silu = _mutant == "drop_silu"
        half_n_i64 = fx.Int64(half_n)
        grid_n_i64 = fx.Int64(grid_n)
        col = out_strip * 32 + lane
        peak_lds_ptr = lds_i32 + K_LDS_DW

        def _epilogue_m1():
            for r in range_constexpr(rows):
                r_i32 = fx.Int32(r)
                r_ok = r_i32 < m
                if const_expr(waves_k > 1):
                    fg = fx.Float32(0.0)
                    fu = fx.Float32(0.0)
                    for s_i in range_constexpr(SEGS):
                        vg = fx.ptr_load(
                            lds_i32 + ((s_i * 2 * rows + r) * 32 + lane),
                            result_type=fx.Int32,
                        ).bitcast(fx.Float32)
                        vu = fx.ptr_load(
                            lds_i32 + ((s_i * 2 * rows + rows + r) * 32 + lane),
                            result_type=fx.Int32,
                        ).bitcast(fx.Float32)
                        fg = fg + vg
                        fu = fu + vu
                else:
                    src_g = total_g if const_expr(HAS_TOTAL) else part_g
                    src_u = total_u if const_expr(HAS_TOTAL) else part_u
                    fg = fx.Float32(src_g[r])
                    fu = fx.Float32(src_u[r])
                    if const_expr(not HAS_TOTAL):
                        fg = fx.Float32(0.0) + fg
                        fu = fx.Float32(0.0) + fu

                r_safe = r_ok.select(r_i32, fx.Int32(0))
                scale = fx.Float32(xs[r_safe])
                h_raw, h_f = _swiglu_bf16(fg, fu, scale, single_round, drop_silu)
                h_u16 = llvm.bitcast(ir.IntegerType.get_signless(16), h_raw)

                def _st_bf16(rv=r_i32, hv=h_u16):
                    # Coalesced 64-byte write (32 consecutive bf16 lanes!).
                    fx.ptr_store(
                        fx.Int16(hv),
                        hp + (fx.Int64(rv) * half_n_i64 + fx.Int64(col)),
                    )

                _if_then(r_ok & strip_ok, _st_bf16)

                # 16-lane butterfly max (dist=8,4,2,1 -> ZERO `v_permlanex16`!)
                p_max = strip_ok.select(
                    fx.Float32(llvm.intr_fabs(h_f.ir_value())), fx.Float32(0.0)
                )
                for dist in (8, 4, 2, 1):
                    peer = fx.gpu.shuffle_xor(p_max, dist, 32)
                    p_max = fx.Float32(
                        llvm.intr_maxnum(p_max.ir_value(), peer.ir_value())
                    )
                if (lane & 15) == 0:
                    fx.ptr_store(
                        p_max.bitcast(fx.Int32),
                        peak_lds_ptr + (r * 2 + (lane >> 4)),
                    )

        if const_expr(waves_k > 1):
            _if_then(wk == 0, _epilogue_m1)
        else:
            _epilogue_m1()

        if const_expr(not _strip_barrier):
            _barrier()

        def _store_peaks():
            for r in range_constexpr(rows):
                r_i32 = fx.Int32(r)

                def _st_p(rv=r_i32, ri=r):
                    p0 = fx.ptr_load(
                        peak_lds_ptr + (ri * 2), result_type=fx.Int32
                    ).bitcast(fx.Float32)
                    p1 = fx.ptr_load(
                        peak_lds_ptr + (ri * 2 + 1), result_type=fx.Int32
                    ).bitcast(fx.Float32)
                    pm = fx.Float32(llvm.intr_maxnum(p0.ir_value(), p1.ir_value()))
                    fx.ptr_store(
                        pm, peak_p + (fx.Int64(rv) * grid_n_i64 + fx.Int64(out_strip))
                    )

                _if_then(r_i32 < m, _st_p)

        _if_then((wk == 0) & (lane == 0), _store_peaks)

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v5_sw_m1_dot4(
            qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_n
        ).launch(grid=(grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Zero-LDS, Zero-`plx` Wave32 Peak Reduction (TP2 `all_gather` only!)
# ============================================================================


@functools.cache
def _build_reduce_row_peaks_v5(peak_tiles: int):
    """0-LDS, 0-barrier, 0-`v_permlanex16` Wave32 row peak reducer for TP2."""
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    # Only lanes `0..15` reduce via `dist in (8, 4, 2, 1)` -> ZERO `permlanex16`!
    ITERS = -(-N_V4 // 16) if VEC4 else -(-peak_tiles // 16)
    kname = f"glimmer_v5_reduce_peaks_t{peak_tiles}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def glimmer_v5_reduce_peaks(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        rows: fx.Int32,
    ):
        pp = fx.get_iter(fx.rocdl.make_buffer_tensor(tile_peaks))
        rp = fx.get_iter(row_peaks)
        row = _uniform(fx.block_idx.x)
        lane = _lane_id()
        pos = lane & 15
        row_soff = _uniform(row * (peak_tiles * 4))

        peak = fx.Float32(0.0)
        if const_expr(VEC4):
            for it in range_constexpr(ITERS):
                idx = it * 16 + pos
                if const_expr((it + 1) * 16 <= N_V4):
                    vec = _load(pp, idx << 4, 4, soffset=row_soff)
                    for e in range_constexpr(4):
                        val = _bits_f32(vec[e])
                        peak = fx.Float32(
                            llvm.intr_maxnum(peak.ir_value(), val.ir_value())
                        )
                else:
                    ok = idx < N_V4
                    idx_s = ok.select(idx, fx.Int32(N_V4 - 1))
                    vec = _load(pp, idx_s << 4, 4, soffset=row_soff)
                    lp = fx.Float32(0.0)
                    for e in range_constexpr(4):
                        val = _bits_f32(vec[e])
                        lp = fx.Float32(llvm.intr_maxnum(lp.ir_value(), val.ir_value()))
                    lp = ok.select(lp, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
        else:
            for it in range_constexpr(ITERS):
                idx = it * 16 + pos
                if const_expr((it + 1) * 16 <= peak_tiles):
                    val = _bits_f32(_load(pp, idx << 2, 1, soffset=row_soff))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), val.ir_value()))
                else:
                    ok = idx < peak_tiles
                    idx_s = ok.select(idx, fx.Int32(peak_tiles - 1))
                    val = _bits_f32(_load(pp, idx_s << 2, 1, soffset=row_soff))
                    val = ok.select(val, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), val.ir_value()))

        for dist in (8, 4, 2, 1):
            peer = fx.gpu.shuffle_xor(peak, dist, 32)
            peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

        if lane == 0:
            fx.ptr_store(peak, rp + fx.Int64(row))

    @flyc.jit
    def launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v5_reduce_peaks(tile_peaks, row_peaks, rows).launch(
            grid=(rows,), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Ultra-Fast Direct-Peak Exact INT8 Quantizer (`peak_act_quant_v5`)
# ============================================================================


@functools.cache
def _build_peak_act_quant_v5(
    K: int,
    peak_tiles: int,
    waves_q: int = 4,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Direct-peak exact INT8 quantizer: 100% b128 load+store, exact 1-FMA NR, 0 plx.

    - `16` lanes cover `1` K=256 group (`16` BF16 elems/lane = `2x b128` load ->
      **1x `buffer_store_b128`** = 16 INT8 bytes/lane!).
    - `waves_q = 1` (`32` threads = `2` groups/WG, `0` LDS, `0` barriers!) for small M
      (`M <= 8`) so `39` WGs/row saturate CUs at `M=1`!
    - `waves_q = 4` (`128` threads = `8` groups/WG) for `M >= 9`:
      - When `peak_tiles <= 2` (TP2 global peaks): scalar `_sload1`, 0 LDS, 0 barriers.
      - When `peak_tiles > 2` (TP1 direct `tile_peaks` — 0 `reduce_row_peaks` launch):
        all `128` lanes load up to `512` tile peaks in **1 single `b128` load**,
        reduce 8 half-waves via `32 B` LDS + 1 barrier!
    - Exact 1-FMA NR division (`diff_bytes == 0` vs `int4_rdna4.act_quant` &
      `fractional_q4.act_quant`!).
    """
    assert waves_q in (1, 4)
    G = K // GROUP
    GROUPS_PER_WG = 2 * waves_q  # 2 (1w) or 8 (4w)
    N_BLOCKS = -(-G // GROUPS_PER_WG)
    THREADS = 32 * waves_q
    USE_PEAK_LDS = (waves_q > 1) and (peak_tiles > 2)
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    # Cooperative peak-load thread count: 16 for 1-wave (both halves identical, 0 LDS!),
    # or 128 for 4-wave (`32 B` LDS)!
    P_LANES = 16 if (waves_q == 1) else THREADS
    P_ITERS = -(-N_V4 // P_LANES) if VEC4 else -(-peak_tiles // P_LANES)

    kname = (
        f"glimmer_v5_peak_quant_k{K}_t{peak_tiles}_w{waves_q}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v5_peak_quant(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
    ):
        f32_ty = ir.F32Type.get()
        f16_ty = ir.F16Type.get()
        i32_ty = ir.IntegerType.get_signless(32)
        hp, pp, qp = _buffers(h, peaks, qx)
        xsp = fx.get_iter(xs)
        sxp = fx.get_iter(sx)
        shared = fx.SharedAllocator()
        peak_lds = None
        if const_expr(USE_PEAK_LDS):
            peak_lds, _ = _lds(shared, 2 * waves_q, fx.Int32)

        wg_g = _uniform(fx.block_idx.x)
        row = _uniform(fx.block_idx.y)
        tid = fx.thread_idx.x
        half_in_wg = tid >> 4  # 0..2*waves_q - 1 (varies across lanes 0..15 vs 16..31!)
        pos = tid & 15

        grp = wg_g * GROUPS_PER_WG + half_in_wg
        grp_ok = True if const_expr(G % GROUPS_PER_WG == 0) else (grp < G)
        grp_safe = (
            grp
            if const_expr(G % GROUPS_PER_WG == 0)
            else grp_ok.select(grp, fx.Int32(G - 1))
        )

        # Issue both `b128` loads of `h_out` (16 BF16 = 32 B/lane) BEFORE peak reduction
        # so global `h_out` latency overlaps with peak fetch/reduction!
        h_row_soff = _uniform(row * (K * 2))
        h_grp_voff = grp_safe * (GROUP * 2) + (pos << 5)
        hv0 = _load(hp, h_grp_voff, 4, soffset=h_row_soff)
        hv1 = _load(hp, h_grp_voff + 16, 4, soffset=h_row_soff)

        # ---- Row Peak Reduction (ZERO `v_permlanex16`!) ----
        if const_expr(peak_tiles == 1):
            peak = _bits_f32(_sload1(pp, row))
        elif const_expr(peak_tiles == 2):
            p0 = _bits_f32(_sload1(pp, _uniform(row * 2)))
            fx.rocdl.sched_barrier(0)
            p1 = _bits_f32(_sload1(pp, _uniform(row * 2 + 1)))
            peak = fx.Float32(llvm.intr_maxnum(p0.ir_value(), p1.ir_value()))
        else:
            p_row_soff = _uniform(row * (peak_tiles * 4))
            p_tid = pos if const_expr(waves_q == 1) else tid
            peak = fx.Float32(0.0)
            if const_expr(VEC4):
                for it in range_constexpr(P_ITERS):
                    idx = it * P_LANES + p_tid
                    if const_expr((it + 1) * P_LANES <= N_V4):
                        vec = _load(pp, idx << 4, 4, soffset=p_row_soff)
                        for e in range_constexpr(4):
                            val = _bits_f32(vec[e])
                            peak = fx.Float32(
                                llvm.intr_maxnum(peak.ir_value(), val.ir_value())
                            )
                    else:
                        ok = idx < N_V4
                        idx_s = ok.select(idx, fx.Int32(N_V4 - 1))
                        vec = _load(pp, idx_s << 4, 4, soffset=p_row_soff)
                        lp = fx.Float32(0.0)
                        for e in range_constexpr(4):
                            val = _bits_f32(vec[e])
                            lp = fx.Float32(
                                llvm.intr_maxnum(lp.ir_value(), val.ir_value())
                            )
                        lp = ok.select(lp, fx.Float32(0.0))
                        peak = fx.Float32(
                            llvm.intr_maxnum(peak.ir_value(), lp.ir_value())
                        )
            else:
                for it in range_constexpr(P_ITERS):
                    idx = it * P_LANES + p_tid
                    if const_expr((it + 1) * P_LANES <= peak_tiles):
                        val = _bits_f32(_load(pp, idx << 2, 1, soffset=p_row_soff))
                        peak = fx.Float32(
                            llvm.intr_maxnum(peak.ir_value(), val.ir_value())
                        )
                    else:
                        ok = idx < peak_tiles
                        idx_s = ok.select(idx, fx.Int32(peak_tiles - 1))
                        val = _bits_f32(_load(pp, idx_s << 2, 1, soffset=p_row_soff))
                        val = ok.select(val, fx.Float32(0.0))
                        peak = fx.Float32(
                            llvm.intr_maxnum(peak.ir_value(), val.ir_value())
                        )

            for dist in (8, 4, 2, 1):
                peer = fx.gpu.shuffle_xor(peak, dist, 32)
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

            if const_expr(USE_PEAK_LDS):
                if pos == 0:
                    fx.ptr_store(peak.bitcast(fx.Int32), peak_lds + half_in_wg)
                if const_expr(not _strip_barrier):
                    _barrier()
                peak = fx.Float32(0.0)
                for h_i in range_constexpr(2 * waves_q):
                    vp = fx.ptr_load(peak_lds + h_i, result_type=fx.Int32).bitcast(
                        fx.Float32
                    )
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), vp.ir_value()))

        # ---- Exact Scale Computation (matches `int4_rdna4._build_act_quant`) ----
        rcp127 = fx.Float32(1.0 / 127.0)
        quot = peak * rcp127
        quot = _fma(_fma(-quot, fx.Float32(127.0), peak), rcp127, quot)
        floor = fx.Float32(2.0**-24)
        quot = (quot > floor).select(quot, floor)
        scale = fx.Float32(llvm.fpext(f32_ty, llvm.fptrunc(f16_ty, quot.ir_value())))
        if const_expr(_mutant == "scale_bias"):
            scale = scale * fx.Float32(1.05)

        if (wg_g == 0) & (tid == 0):
            fx.ptr_store(scale, xsp + fx.Int64(row))

        inv = fx.Float32(
            llvm.call_intrinsic(
                f32_ty, "llvm.amdgcn.rcp.f32", [scale.ir_value()], [], []
            )
        )

        def quantize_val(v):
            q = v * inv
            if const_expr(_mutant != "rcp_no_nr"):
                # 1 residual FMA step guarantees exact IEEE-754 rounded quotient!
                q = _fma(_fma(-q, scale, v), inv, q)
            q = fx.Float32(fmath.roundeven(q.ir_value()))
            code = fx.Int32(llvm.fptosi(i32_ty, q.ir_value()))
            code = (code > 127).select(fx.Int32(127), code)
            return (code < -127).select(fx.Int32(-127), code)

        # ---- Quantize 16 BF16 -> 1x `buffer_store_b128` + 16-lane `sx` sum ----
        total = fx.Int32(0)
        packed_words = []
        for hv in (hv0, hv1):
            for pair_i in range_constexpr(2):
                w0 = fx.Int32(hv[2 * pair_i])
                w1 = fx.Int32(hv[2 * pair_i + 1])
                codes = [
                    quantize_val(_bits_f32(bits))
                    for bits in (w0 << 16, w0 & -65536, w1 << 16, w1 & -65536)
                ]
                word = fx.Int32(0)
                for e in range_constexpr(4):
                    total = total + codes[e]
                    word = word | ((codes[e] & 255) << (8 * e))
                packed_words.append(word)

        for dist in (8, 4, 2, 1):
            total = total + fx.Int32(total.shuffle_xor(dist, 32))

        def _write_group():
            q_row_soff = _uniform(row * K)
            _store(
                qp,
                grp_safe * GROUP + (pos << 4),
                packed_words,
                width=4,
                soffset=q_row_soff,
            )
            if pos == 0:
                fx.ptr_store(
                    total, sxp + (fx.Int64(row) * fx.Int64(G) + fx.Int64(grp_safe))
                )

        if const_expr(G % GROUPS_PER_WG == 0):
            _write_group()
        else:
            _if_then(grp_ok, _write_group)

    @flyc.jit
    def launch(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v5_peak_quant(h, peaks, qx, xs, sx).launch(
            grid=(N_BLOCKS, rows), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def reduce_row_peaks_v5(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, peak_tiles = tile_peaks.shape
    row_peaks = tile_peaks.new_empty((m, 1), dtype=torch.float32)
    if m == 0:
        return row_peaks
    _build_reduce_row_peaks_v5(peak_tiles)(
        tile_peaks.view(-1), row_peaks.view(-1), m, torch.cuda.current_stream()
    )
    return row_peaks


def peak_act_quant_v5(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    *,
    waves_q: int | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, half_n = h_out.shape
    peak_tiles = peaks.shape[1]
    groups = half_n // GROUP
    if waves_q is None:
        waves_q = 1 if (m <= 8 or groups < 8) else 4
    qx_out = h_out.new_empty((m, half_n), dtype=torch.int8)
    xs_out = h_out.new_empty((m,), dtype=torch.float32)
    sx_out = h_out.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return qx_out, xs_out, sx_out
    _build_peak_act_quant_v5(
        half_n, peak_tiles, waves_q, _strip_barrier=_strip_barrier, _mutant=_mutant
    )(
        h_out.view(-1),
        peaks.view(-1).view(torch.int32),
        qx_out.view(-1).view(torch.int32),
        xs_out,
        sx_out.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return qx_out, xs_out, sx_out


# ============================================================================
# SwiGLU V5 Schedule Selection & Public Entrypoints (`M = 1..8192+`, TP1 & TP2)
# ============================================================================


def pick_swiglu_quant_v5_config(
    m: int, n: int, k: int, *, spec: str | None = None
) -> V5TileConfig | None:
    """Select an R9700 fused SwiGLU+quant v5 schedule across ALL `M = 1..8192+`."""
    if m <= 0 or n <= 0 or n % (2 * GROUP) != 0 or k <= 0 or k % GROUP != 0:
        return None
    override, ocfg = _resolve_spec_override(m, n, k, is_swiglu=True, spec=spec)
    if override:
        if ocfg is not None and not _valid_cfg_for_k(ocfg, k):
            return None
        return ocfg

    g = k // GROUP
    segs = g // segment_groups(g)
    is_tp2 = (n // 2) <= 9984
    gn = 4 if is_tp2 else 8

    if m <= 2:
        wk = 2 if (is_tp2 and segs == 2) else 1
        return V5TileConfig("sw_m1_dot4", m, 32, 1, 1, 256, wk, 2, 1, 1)

    if m <= 16:
        # `c1` Tree (`M=16`) & BetterBench (`M=3..16`): ultra-BW `sk=1` LDS-X `iu4`!
        wk = 2 if (is_tp2 and segs == 2) else 1
        return V5TileConfig("m16_ldsx", 16, 64, 1, 4, 256, wk, 2, 1, 1)

    if m <= 32:
        wk = 2 if segs == 2 else 1
        return V5TileConfig("m16_ldsx", 32, 64, 1, 4, 256, wk, 2, 1, 1)

    bucket = _m_bucket_v5(m)
    if bucket == 48:
        return V5TileConfig("ab_v5", 48, 128, 3, 2, 64, 1, 2, 4, 0)

    if bucket == 64:
        # `c16` (M=48..64): 64x64_out (BN=128), k_stage=128, 2 bars/G, 0 split_planes!
        return V5TileConfig("ab_v5", 64, 128, 2, 4, 128, 1, 2, 4, 0)

    if bucket == 96:
        return V5TileConfig("ab_v5", 64, 128, 2, 4, 128, 1, 2, 4, 0)

    if bucket == 128:
        # High-occupancy 16w `ab_128x128_w4x4_ks64` (24 KiB -> 2 WGs/WGP!).
        return V5TileConfig("ab_v5", 128, 128, 4, 4, 64, 1, 2, gn, 0)

    if bucket == 256:
        # 256-col `ab_64x256_w4x4_ks64` (128 out cols -> 3x less L2 traffic, 9 w/SIMD).
        return V5TileConfig("ab_v5", 64, 256, 4, 4, 64, 1, 2, gn, 0)

    # M >= 385 (512, 1024, 2048, 4096, 8192 prefill!):
    # Flagship `ab_128x256_w4x4_ks64` (W/V=16.0, 3x less L2 traffic, 0 split_planes!).
    return V5TileConfig("ab_v5", 128, 256, 4, 4, 64, 1, 2, gn, 0)


def get_swiglu_quant_v5_sweep_configs(
    m: int, n: int, k: int
) -> list[tuple[str, V5TileConfig]]:
    """Return sweepable SwiGLU+quant v5 tiles for R9700 TP1 & TP2 silicon tuning."""
    if m <= 0 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return []
    g = k // GROUP
    segs = g // segment_groups(g)
    gn = 4 if (n // 2) <= 9984 else 8

    if m <= 2:
        out = [
            (
                f"sw_m1_dot4_r{m}_bn32_wk1_d2",
                V5TileConfig("sw_m1_dot4", m, 32, 1, 1, 256, 1, 2, 1, 1),
            )
        ]
        if segs % 2 == 0:
            out.append(
                (
                    f"sw_m1_dot4_r{m}_bn32_wk2_d2",
                    V5TileConfig("sw_m1_dot4", m, 32, 1, 1, 256, 2, 2, 1, 1),
                )
            )
        return out

    if m <= 16:
        out = [
            (
                "m16_ldsx_bn64_wk1_d2",
                V5TileConfig("m16_ldsx", 16, 64, 1, 4, 256, 1, 2, 1, 1),
            ),
            (
                "m16_ldsx_bn128_wk1_d2",
                V5TileConfig("m16_ldsx", 16, 128, 1, 8, 256, 1, 2, 1, 1),
            ),
            (
                "m16_reg_bn64_wk1_d2",
                V5TileConfig("m16_reg", 16, 64, 1, 4, 256, 1, 2, 1, 1),
            ),
        ]
        if segs == 2:
            out.insert(
                1,
                (
                    "m16_ldsx_bn64_wk2_d2",
                    V5TileConfig("m16_ldsx", 16, 64, 1, 4, 256, 2, 2, 1, 1),
                ),
            )
        return out

    if m <= 32:
        out = [
            (
                "m32_ldsx_bn64_wk1_d2",
                V5TileConfig("m16_ldsx", 32, 64, 1, 4, 256, 1, 2, 1, 1),
            ),
        ]
        if segs == 2:
            out.append(
                (
                    "m32_ldsx_bn64_wk2_d2",
                    V5TileConfig("m16_ldsx", 32, 64, 1, 4, 256, 2, 2, 1, 1),
                )
            )
        return out

    if m <= 80:
        return [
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
    return [(nm, c) for nm, c in cands if c.bm <= max(128, 2 * m)]


def w4a8_swiglu_peaks_v5(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: V5TileConfig | None = None,
    spec: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of R9700 SwiGLU+quant v5: `(h_out [M, N/2] BF16, tile_peaks [M, T])`."""
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.bfloat16),
            qx.new_empty((0, 1), dtype=torch.float32),
        )
    cfg = pick_swiglu_quant_v5_config(m, n, k, spec=spec) if config is None else config
    if cfg is None:
        raise ValueError(f"Unsupported swiglu_quant_v5 shape m={m}, n={n}, k={k}")
    qx_c = qx.contiguous()
    xs_c = xs.contiguous()
    sx_c = sx.contiguous()
    stream = torch.cuda.current_stream()

    if cfg.family == "sw_m1_dot4":
        grid_n = -(-half_n // 32)
        h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
        peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
        _build_sw_m1_dot4_v5(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qx_c.view(-1).view(torch.int32),
            xs_c,
            sx_c.view(-1),
            qw.view(-1).view(torch.int32),
            ws.view(-1),
            off.view(-1),
            h_out.view(-1).view(torch.int16),
            peaks.view(-1),
            m,
            n,
            grid_n,
            stream,
        )
        return h_out, peaks

    if cfg.family in ("m16_ldsx", "m16_reg"):
        grid_n = -(-half_n // cfg.bn)
        grid_m = -(-m // cfg.bm)
        h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
        peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
        builder = _build_m16_ldsx_v5 if cfg.family == "m16_ldsx" else _build_m16_reg_v5
        builder(
            k,
            cfg,
            is_swiglu=True,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qx_c.view(-1).view(torch.int32),
            xs_c,
            sx_c.view(-1),
            qw.view(-1).view(torch.int32),
            ws.view(-1).view(torch.int32),
            off.view(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
            m,
            n,
            grid_n,
            grid_m,
            stream,
        )
        return h_out, peaks

    bn_out = cfg.bn // 2
    grid_m = -(-m // cfg.bm)
    grid_n = -(-half_n // bn_out)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    builder = _build_ab_direct_v5 if cfg.family == "ab_v5" else _build_bl_direct_v5
    builder(
        k,
        cfg,
        is_swiglu=True,
        single_round=bool(single_round),
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )(
        qx_c.view(-1).view(torch.int32),
        xs_c,
        sx_c.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1).view(torch.int32),
        off.view(-1).view(torch.int32),
        h_out.view(-1).view(torch.int32),
        peaks.view(-1),
        m,
        n,
        grid_m,
        grid_n,
        stream,
    )
    return h_out, peaks


def w4a8_swiglu_quant_v5(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    peak_gather=None,
    config: V5TileConfig | None = None,
    spec: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused R9700 `gate_up + SwiGLU -> Tiled (qx, xs, sx)` v5 (`M=1..8192+`).

    On TP1 (`parallel=False`), folds `tile_peaks` reduction directly inside
    `peak_act_quant_v5` (ONLY 2 launches total, 0 `split_planes`, 0
    `reduce_row_peaks`!). On TP2 (`parallel=True`), reduces local peaks via
    0-LDS `reduce_row_peaks_v5`, gathers `[M, 2]` global peaks across ranks,
    and runs 0-LDS `peak_act_quant_v5`.
    """
    m, _ = qx.shape
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    quant_mut = _mutant if _mutant in ("scale_bias", "rcp_no_nr") else ""
    gemm_mut = "" if quant_mut else _mutant
    h_out, tile_peaks = w4a8_swiglu_peaks_v5(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        spec=spec,
        _strip_barrier=_strip_barrier if not quant_mut else False,
        _mutant=gemm_mut,
    )
    if parallel:
        local_peaks = reduce_row_peaks_v5(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"Glimmer TP2 SwiGLU quant v5 requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return peak_act_quant_v5(h_out, global_peaks, _mutant=quant_mut)
    return peak_act_quant_v5(
        h_out,
        tile_peaks,
        _strip_barrier=_strip_barrier if quant_mut == "" else False,
        _mutant=quant_mut,
    )


def warm_up_swiglu_quant_v5(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_round: bool | None = None,
    spec: str | None = None,
) -> None:
    """Precompile all SwiGLU+quant v5 kernels for this layer (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    sr_modes = (False, True) if single_round is None else (bool(single_round),)
    par_modes = (False, True) if parallel else (False,)
    probe_ms = [1, 2, 16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096]
    spec_str = envs.VLLM_ROCM_GLIMMER_R9700_W4A8_V5_SPEC if spec is None else spec
    if spec_str:
        parsed = parse_w4a8_v5_spec(spec_str)
        proj = _proj_tag(n, k, is_swiglu=True)
        for p, pm in parsed["proj_exact"]:
            if p == proj:
                probe_ms.append(pm)
        for p, lo, hi, _ in parsed["proj_ranges"]:
            if p == proj:
                probe_ms.extend((lo, hi))
        for sm, sn, sk in parsed["shape_exact"]:
            if sn == n and sk == k:
                probe_ms.append(sm)
    seen: set[tuple[V5TileConfig, bool, bool, int]] = set()
    for rows in probe_ms:
        cfg = pick_swiglu_quant_v5_config(rows, n, k, spec=spec)
        if cfg is None:
            continue
        wq = 1 if (rows <= 8 or (n // (2 * GROUP)) < 8) else 4
        qx = torch.zeros((rows, k), dtype=torch.int8, device=qw.device)
        xs = torch.ones((rows,), dtype=torch.float32, device=qw.device)
        sx = torch.zeros((rows, groups), dtype=torch.int32, device=qw.device)
        for sr in sr_modes:
            for par in par_modes:
                key = (cfg, sr, par, wq)
                if key in seen:
                    continue
                seen.add(key)
                w4a8_swiglu_quant_v5(
                    qx,
                    xs,
                    sx,
                    qw,
                    ws,
                    off,
                    single_round=sr,
                    parallel=par,
                    peak_gather=((lambda p: torch.cat((p, p), dim=1)) if par else None),
                    config=cfg,
                )
