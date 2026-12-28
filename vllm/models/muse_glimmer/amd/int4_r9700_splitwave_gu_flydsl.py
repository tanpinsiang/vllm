# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-wave fused W4A8 gate+up+SwiGLU for R9700 (`gfx1201`), `M=17..64`.

Opt-in behind `VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU=1` (with
`VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1=1`); tiles are chosen by
`VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC`.

Each workgroup pairs `wn` gate waves with `wn` up waves on the same 16-column
panels. A wave accumulates only its own projection, for all `mf` 16-row
fragments of its M slice, so every weight byte is loaded into registers once
per workgroup and reused `mf` times. The activation tile is staged once per
K group in LDS for both roles, and the up accumulators meet the gate
accumulators in LDS once, at the SiLU epilogue.

The work distribution follows Crssz/r4dx (MIT, several 16-row register
fragments per weight fragment) and Kith-Precision-Services/annul (Apache-2.0,
separate gate and up subgroups). The arithmetic is that of
`int4_r9700_bw_midm_flydsl` (`ldsx_sw`), so outputs are bitwise identical.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm import envs

from .int4_r9700_bw_midm_flydsl import (
    _C0_I32_SIGNED,
    _CODE_BYTES,
    _POW2_46,
    _POW2_M46,
    GROUP,
    _bf16_pair_raw,
    _buffers,
    _code_offset,
    _fabs,
    _fma,
    _i32,
    _lane_id,
    _lds,
    _lds_barrier,
    _load,
    _maxnum,
    _nibbles,
    _sched_barrier,
    _sload4,
    _swiglu_bf16,
    _uniform,
    _unpack_f16_pair,
    _wmma_iu4_ab,
    _wmma_iu4_ab_init,
    segment_groups,
)

_FRAG_Q = 256  # 16-byte LDS slots per 16-row fragment (hi + lo nibble planes)

_builders: dict[tuple, tuple[Callable, int]] = {}
_spec_cache: tuple[str, dict[str, str]] | None = None


@dataclass(frozen=True)
class R9700SplitWaveGuConfig:
    """Split-wave tile: `mh` M slices x (`wn` gate + `wn` up) waves."""

    mf: int  # 16-row fragments held by each wave
    mh: int  # M slices per workgroup
    wn: int  # gate/up panel pairs per M slice
    depth: int  # 1: in-place weight reload, 2: one K group ahead
    w_hint: int = 1  # 0 (RT) or 1 (NT streaming)
    family: str = "swg"

    @property
    def bm(self) -> int:
        return 16 * self.mf * self.mh

    @property
    def bn_out(self) -> int:
        return 16 * self.wn

    @property
    def waves(self) -> int:
        return 2 * self.wn * self.mh

    @property
    def name(self) -> str:
        return (
            f"swg_{self.bm}x{self.bn_out}_f{self.mf}m{self.mh}n{self.wn}"
            f"_d{self.depth}_h{self.w_hint}"
        )


def _build_catalog() -> dict[str, R9700SplitWaveGuConfig]:
    shapes = (
        (2, 1, 2, 2),
        (2, 1, 4, 1),
        (2, 1, 4, 2),
        (2, 1, 8, 1),
        (3, 1, 2, 2),
        (3, 1, 4, 1),
        (3, 1, 4, 2),
        (4, 1, 2, 2),
        (4, 1, 4, 1),
        (4, 1, 4, 2),
        (2, 2, 4, 2),
    )
    out = {}
    for mf, mh, wn, depth in shapes:
        for h in (0, 1):
            cfg = R9700SplitWaveGuConfig(mf, mh, wn, depth, h)
            out[cfg.name] = cfg
    return out


SPLITWAVE_GU_CONFIGS: dict[str, R9700SplitWaveGuConfig] = _build_catalog()


def _shl4(acc):
    v8_ty = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    sh = llvm.mlir_undef(v8_ty)
    for i in range_constexpr(8):
        sh = llvm.insertelement(sh, (fx.Int32(acc[i]) << 4).ir_value(), _i32(i))
    return fx.Vector(sh, shape=8, dtype=fx.Int32)


def get_splitwave_gu_launcher(
    K: int,
    cfg: R9700SplitWaveGuConfig,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    key = (K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1
    assert G % 2 == 0

    MF, MH, WN, depth, hint = cfg.mf, cfg.mh, cfg.wn, cfg.depth, cfg.w_hint
    assert MF in (1, 2, 3, 4) and MH in (1, 2) and depth in (1, 2)
    NF = MF * MH
    BM = cfg.bm
    WAVES = cfg.waves
    THREADS = 32 * WAVES
    assert THREADS <= 512
    # Activation staging: one 16-byte chunk per lane per (fragment, k32) unit.
    UNITS = NF * 8
    assert UNITS % WAVES == 0
    UPW = UNITS // WAVES
    FRAG_GROUPS = [list(range(i, min(i + 2, MF))) for i in range(0, MF, 2)]

    # Per K-group buffer: NF x (hi + lo nibble planes), then BM sx words.
    BUF_DW = NF * _FRAG_Q * 4 + BM
    X_BUF_Q = BUF_DW // 4
    X_DW = 2 * BUF_DW
    SXW = (BM + 31) // 32  # waves that stage sx
    assert SXW <= WAVES
    XCH_DW = NF * WN * 256
    PK_DW = BM * WN
    LDS_DW = max(X_DW, XCH_DW + PK_DW)
    LDS_BYTES = LDS_DW * 4
    assert LDS_BYTES <= 65536

    kname = (
        f"glimmer_r97swg_{BM}x{cfg.bn_out}_f{MF}m{MH}n{WN}_d{depth}_h{hint}"
        f"_k{K}_sr{int(single_round)}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pkp = fx.get_iter(tile_peaks)
        shared = fx.SharedAllocator()
        lds_i32 = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % WN)
        role = _uniform(wave // WN)
        is_up = _uniform(role & 1)
        mh = _uniform(role >> 1)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)
        tile_row0 = _uniform(m_block * BM)
        row0 = _uniform(tile_row0 + mh * (MF * 16))
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)

        p_idx = _uniform(n_block * WN + wn)
        p_ok = p_idx < half_panels
        p_safe = _uniform(p_ok.select(p_idx, fx.Int32(0)))
        proj = is_up
        if const_expr(_mutant == "swap_roles"):
            proj = _uniform(1 - is_up)
        tile = _uniform(p_safe + proj * half_panels)
        w_voff = _code_offset(tile, K, half, pos)
        f_dw_base = _uniform((tile >> 1) * (G * 16) + ((tile & 1) << 3))
        my_frag_q = _uniform(mh * (MF * _FRAG_Q))

        def safe_row(r):
            return (r < m).select(r, fx.Int32(0))

        sx_row = _uniform(wave * 32) + lane
        sx_voff = safe_row(tile_row0 + sx_row) * (G * 4)
        sx_lds_dw = NF * _FRAG_Q * 4 + sx_row
        sx_stage = (wave < SXW) & (sx_row < BM)
        sx_read_dw = NF * _FRAG_Q * 4 + _uniform(mh * (MF * 16)) + pos

        # Unit u = wave + i * WAVES stages fragment u >> 3, k32 chunk u & 7.
        units = [_uniform(wave + i * WAVES) for i in range(UPW)]
        x_voffs = [
            safe_row(tile_row0 + (u >> 3) * 16 + pos) * K + (half << 5) for u in units
        ]
        x_soffs = [_uniform(((u & 7) >> 1) * 64 + (u & 1) * 16) for u in units]
        x_lds_q = [_uniform((u >> 3) * _FRAG_Q + ((u & 7) >> 1) * 32) for u in units]
        x_lds_dw = [_uniform((u & 1) << 1) for u in units]

        x_hold = fx.make_rmem_tensor(UPW * 4 + 1, fx.Int32)

        def fetch_x(g_val):
            x_hold[UPW * 4] = _load(sp, sx_voff, width=1, soffset=_uniform(g_val * 4))
            g_soff = _uniform(g_val * GROUP)
            for i in range_constexpr(UPW):
                v = _load(
                    xp, x_voffs[i], width=4, soffset=_uniform(g_soff + x_soffs[i])
                )
                for e in range_constexpr(4):
                    x_hold[i * 4 + e] = v[e]

        def store_x(buf_q):
            l_id = _lane_id()
            for i in range_constexpr(UPW):
                words = [fx.Int32(x_hold[i * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                dw_hi = ((_uniform(buf_q + x_lds_q[i]) + l_id) << 2) + x_lds_dw[i]
                fx.ptr_store(fx.Vector.from_elements(hi2, fx.Int32), lds_i32 + dw_hi)
                fx.ptr_store(
                    fx.Vector.from_elements(lo2, fx.Int32), lds_i32 + (dw_hi + 512)
                )
            sx_v = fx.Int32(x_hold[UPW * 4])
            if sx_stage:
                fx.ptr_store(sx_v, lds_i32 + (sx_lds_dw + buf_q * 4))

        w_buf = fx.make_rmem_tensor(16 * depth, fx.Int32)

        def fetch_w(slot0: int, g_val, sub: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub * 1024)
            v = _load(wp, w_voff, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[slot0 + sub * 4 + e] = v[e]

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        p2_46 = fx.Float32(_POW2_46)
        p2_m46 = fx.Float32(_POW2_M46)

        def lds_x(buf_q, f: int, step: int):
            if const_expr(_mutant == "nibble_swap" and (step & 3) == 0):
                step = step ^ 4
            q = f * _FRAG_Q + (step >> 2) * 128 + (step & 3) * 32
            return fx.ptr_load(
                lds_i32 + ((_uniform(buf_q + q) + lane) << 2), result_type=v4i32
            )

        def mma_frags(frags, buf_q, w0: int, reload_g):
            """Exact `_C_INIT_I32` hi, `<< 4`, lo dot of `frags` (16 WMMAs each)."""
            accs = [None] * len(frags)
            cur = [lds_x(buf_q, f, 0) for f in frags]
            for step in range_constexpr(8):
                nxt = cur
                if const_expr(step < 7):
                    nxt = [lds_x(buf_q, f, step + 1) for f in frags]
                if const_expr(step == 4):
                    accs = [_shl4(a) for a in accs]
                s = step & 3
                for j in range_constexpr(2):
                    wv = [
                        fx.Int32(w_buf[w0 + s * 4 + 2 * j + e])
                        for e in range_constexpr(2)
                    ]
                    for i in range_constexpr(len(frags)):
                        xv = [fx.Int32(cur[i][2 * j + e]) for e in range_constexpr(2)]
                        if const_expr(step == 0 and j == 0):
                            accs[i] = _wmma_iu4_ab_init(wv, xv)
                        else:
                            accs[i] = _wmma_iu4_ab(wv, xv, accs[i], step < 4)
                if const_expr(step >= 4 and reload_g is not None):
                    _sched_barrier(0)
                    fetch_w(w0, reload_g, s)
                _sched_barrier(0)
                cur = nxt
            return [
                [
                    c0_f32 - fx.Int32(a[i]).bitcast(fx.Float32)
                    for i in range_constexpr(8)
                ]
                for a in accs
            ]

        part = fx.make_rmem_tensor(MF * 8, fx.Float32)
        part.fill(0)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(MF * 8, fx.Float32)
            total.fill(0)

        def fold():
            for e in range_constexpr(MF * 8):
                total[e] = fx.Float32(total[e]) + fx.Float32(part[e])
                part[e] = fx.Float32(0.0)

        def dequant(f: int, dots, fac, buf_q: int):
            ws_lo, ws_hi, off_lo, off_hi = fac
            is_h0 = (_lane_id() >> 4) == 0
            sx_raw = fx.ptr_load(lds_i32 + (sx_read_dw + (buf_q * 4 + f * 16)))
            sx_f = fx.Int32(sx_raw).to(fx.Float32)
            for e in range_constexpr(4):
                w0, w1 = _unpack_f16_pair(is_h0.select(ws_lo[e], ws_hi[e]))
                o0, o1 = _unpack_f16_pair(is_h0.select(off_lo[e], off_hi[e]))
                i0, i1 = f * 8 + 2 * e, f * 8 + 2 * e + 1
                pv0, pv1 = dots[2 * e], dots[2 * e + 1]
                if const_expr(_mutant != "drop_offset"):
                    pv0 = _fma(sx_f, o0 * p2_46, pv0)
                    pv1 = _fma(sx_f, o1 * p2_46, pv1)
                part[i0] = _fma(w0 * p2_m46, pv0, part[i0])
                part[i1] = _fma(w1 * p2_m46, pv1, part[i1])

        def run_group(g_val, hh: int):
            """K group `g_val`; parity `hh` picks the LDS buffer and depth-2 slot."""
            g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(G - 1)))
            fetch_x(g_nxt)
            f_dw = _uniform(f_dw_base + g_val * 16)
            ws_lo = _sload4(fp, f_dw)
            off_lo = _sload4(zp, f_dw)
            _sched_barrier(0)
            ws_hi = _sload4(fp, _uniform(f_dw + 4))
            off_hi = _sload4(zp, _uniform(f_dw + 4))
            fac = (ws_lo, ws_hi, off_lo, off_hi)

            w0 = 16 * hh * (depth - 1)
            for gi in range_constexpr(len(FRAG_GROUPS)):
                frags = FRAG_GROUPS[gi]
                reload_g = None
                if const_expr(depth == 1 and gi == len(FRAG_GROUPS) - 1):
                    reload_g = g_nxt
                dots = mma_frags(frags, my_frag_q + hh * X_BUF_Q, w0, reload_g)
                for i in range_constexpr(len(frags)):
                    dequant(frags[i], dots[i], fac, hh * X_BUF_Q)

            # Refill the consumed slot before waiting on the staged activations.
            if const_expr(depth == 2):
                g_nn = _uniform((g_val + 2 < G).select(g_val + 2, fx.Int32(G - 1)))
                for s in range_constexpr(4):
                    fetch_w(w0, g_nn, s)
                _sched_barrier(0)
            store_x((1 - hh) * X_BUF_Q)
            if const_expr(HAS_TOTAL):  # noqa: SIM102
                if (g_val + 1) % SEG == 0:
                    fold()
            _lds_barrier(_mutant == "strip_kbar")

        def prologue():
            fetch_x(fx.Int32(0))
            for s in range_constexpr(4 * depth):
                fetch_w(16 * (s // 4), fx.Int32(min(s // 4, G - 1)), s % 4)
            store_x(0)
            _lds_barrier(_mutant == "strip_kbar")

        prologue()
        for pair in range(G // 2):
            for hh in range_constexpr(2):
                run_group(_uniform(pair * 2 + hh), hh)

        # Epilogue: up waves hand their accumulators to the paired gate waves.
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        is_gate = is_up == 0
        xch_dw = _uniform((mh * WN + wn) * (MF * 256)) + ep_lane * 8
        for f in range_constexpr(MF):
            for hv in range_constexpr(2):
                vals = fx.Vector.from_elements(
                    [
                        fx.Float32(res[f * 8 + hv * 4 + e]).bitcast(fx.Int32)
                        for e in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                if is_up == 1:
                    fx.ptr_store(vals, lds_i32 + (xch_dw + (f * 256 + hv * 4)))
        _lds_barrier(_strip_barrier)

        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((p_safe * 16 + ep_half * 8) >> 1)
        for f in range_constexpr(MF):
            u_lo = fx.ptr_load(lds_i32 + (xch_dw + f * 256), result_type=v4i32)
            u_hi = fx.ptr_load(lds_i32 + (xch_dw + (f * 256 + 4)), result_type=v4i32)
            ep_row = row0 + f * 16 + ep_pos
            row_valid = ep_row < m
            scale = fx.Float32(xs[row_valid.select(ep_row, fx.Int32(0))])
            words = []
            w_pk = fx.Float32(0.0)
            for e in range_constexpr(4):
                u_vec = u_lo if const_expr(e < 2) else u_hi
                g0 = fx.Float32(res[f * 8 + 2 * e])
                g1 = fx.Float32(res[f * 8 + 2 * e + 1])
                u0 = fx.Int32(u_vec[(2 * e) % 4]).bitcast(fx.Float32)
                u1 = fx.Int32(u_vec[(2 * e + 1) % 4]).bitcast(fx.Float32)
                if const_expr(not HAS_TOTAL):
                    g0 = fx.Float32(0.0) + g0
                    g1 = fx.Float32(0.0) + g1
                    u0 = fx.Float32(0.0) + u0
                    u1 = fx.Float32(0.0) + u1
                h0_raw, h0_f = _swiglu_bf16(g0, u0, scale, single_round)
                h1_raw, h1_f = _swiglu_bf16(g1, u1, scale, single_round)
                words.append(_bf16_pair_raw(h0_raw, h1_raw))
                w_pk = _maxnum(w_pk, _maxnum(_fabs(h0_f), _fabs(h1_f)))
            if is_gate & row_valid & p_ok:
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    hp + (fx.Int64(ep_row) * half_n_dw + col0_dw),
                )
            w_pk = p_ok.select(w_pk, fx.Float32(0.0))
            w_pk = _maxnum(w_pk, fx.Float32(w_pk.shuffle_xor(16, 32)))
            lrow = mh * (MF * 16) + f * 16 + ep_pos
            if is_gate & (ep_half == 0):
                fx.ptr_store(
                    w_pk.bitcast(fx.Int32), lds_i32 + (XCH_DW + lrow * WN + wn)
                )

        _lds_barrier(False)
        for f in range_constexpr(MF):
            ep_row = row0 + f * 16 + ep_pos
            lrow = mh * (MF * 16) + f * 16 + ep_pos
            pk_acc = fx.Float32(0.0)
            for w_i in range_constexpr(WN):
                v_i32 = fx.Int32(fx.ptr_load(lds_i32 + (XCH_DW + lrow * WN + w_i)))
                pk_acc = _maxnum(pk_acc, v_i32.bitcast(fx.Float32))
            if is_gate & (wn == 0) & (ep_half == 0) & (ep_row < m):
                fx.ptr_store(pk_acc, pkp + (ep_row * grid_n + n_block))

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _parse_spec() -> dict[str, str]:
    global _spec_cache
    raw = (envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC or "auto").strip()
    if _spec_cache is not None and _spec_cache[0] == raw:
        return _spec_cache[1]
    out: dict[str, str] = {}
    if raw.lower() != "auto":
        for item in raw.split(","):
            if "=" in item:
                k_s, v_s = item.split("=", 1)
                out[k_s.strip().lower()] = v_s.strip()
    _spec_cache = (raw, out)
    return out


_AUTO = {
    32: "swg_32x64_f2m1n4_d2_h0",
    48: "swg_48x64_f3m1n4_d2_h0",
    64: "swg_64x64_f4m1n4_d2_h0",
}


def pick_r9700_splitwave_gu(m: int, n: int, k: int) -> R9700SplitWaveGuConfig | None:
    """Split-wave tile for fused gate+up (`17 <= M <= 64`), or None."""
    tp_s = {(39936, 6656): "tp1", (19968, 6656): "tp2"}.get((n, k))
    if tp_s is None or not 17 <= m <= 64:
        return None
    bkt = 32 if m <= 32 else (48 if m <= 48 else 64)
    spec = _parse_spec()
    for key in (f"{tp_s}_gu:{m}", f"gu:{m}", f"{tp_s}_gu:m{bkt}", f"gu:m{bkt}"):
        name = spec.get(key)
        if name is None:
            continue
        if name.lower() in ("off", "none", "0"):
            return None
        cfg = SPLITWAVE_GU_CONFIGS.get(name)
        if cfg is None or cfg.bm < m:
            raise ValueError(
                f"Invalid VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC tile {name!r} "
                f"for M={m}"
            )
        return cfg
    return SPLITWAVE_GU_CONFIGS[_AUTO[bkt]] if tp_s == "tp1" else None
