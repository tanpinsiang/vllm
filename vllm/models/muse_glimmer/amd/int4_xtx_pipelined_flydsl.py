# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL software-pipelined W4A8 kernels for 96-CU gfx1100 (RX 7900 XTX).

Implements three default-OFF, zero-repacking (`int4_rdna3.pack()` layout),
exact `fractional_q4` (`GROUP=256`, `seg_parts = 1 if N > 16384 else 4`,
`diff_elems == 0` vs baseline `int4_rdna3.w4a8()`) kernel suites tuned for
96-CU / 48-WGP `gfx1100` (1x TP1 and 2x TP2) with ZERO artificial LDS
residency caps:

1. Small-M (`1 <= M <= 32`) pipelined W4A8 (`VLLM_ROCM_GLIMMER_XTX_PIPELINED_W4A8`):
   - `lds_x`: double-buffered XOR-swizzled activation LDS + rolling cross-group
     weight prefetch (`s_load_b256`, `buffer_load_b128` + `v_permlanex16_b32`,
     0 `vmcnt(0)` in K-loop) + coalesced `buffer_store_b128` epilogue.
   - `reg_split`: barrier-free K-loop register-direct `qx` + cross-group weight
     prefetch with `SPLIT in {1, 2, 4}` and `BN in {16, 32, 64}` so narrow TP1
     and TP2 projections (`N in {2048, 2304, 4352, 6656, 8704}`) saturate all
     96 CUs at <= 120 VGPRs (12 waves/SIMD).
   - `lds_w`: double-buffered weight-only LDS for `17 <= M <= 32` (`WAVES_M=2`,
     `BN in {16, 32, 64}`, <= 116 VGPRs, 12 waves/SIMD).

2. Large-M (`M >= 64`) 2D wave-tiled pipelined W4A8 matmul
   (`VLLM_ROCM_GLIMMER_XTX_PREFILL_W4A8`):
   - Double-buffered `K_STEP = 64` X+W LDS staging (`12-24 KiB` LDS), rolling
     cross-stage VMEM prefetch (`0` `vmcnt(0)` in K-loop), M-band L2 swizzle,
     `<= 128` VGPRs (`12-16` waves/SIMD), `0` spills, exact `seg_parts` FP32
     accumulation order (`diff_elems == 0` vs baseline `int4_rdna3.w4a8()`).

3. Software-pipelined fused `gate_up` W4A8 + BF16 SwiGLU + multi-WG exact INT8
   activation quantizer (`VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU`):
   - Double-buffered XOR-swizzled activation LDS shared across both gate and up
     weights + rolling cross-group weight prefetch + coalesced BF16 `h_out` store
     + single-shuffle row-peak reduction + 0-LDS/0-barrier `_reduce_row_peaks`
     and `_peak_act_quant` (exact IEEE-754 FP32 `v / scale` + `rint`, never
     reciprocal multiply).
   - Respects `parallel` (`getattr(down_proj, "fractional_q4_tp_activations", False)`)
     so TP2 serving matches `ar`/`chain`/`arm1` bit-for-bit (`diff_bytes == 0`)
     in both per-card local-peak mode (`parallel=False`, zero 52x `all_gather`
     overhead) and global shared-peak mode (`parallel=True`, `[M, 1] -> [M, 2]`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

import vllm.envs as envs
from flydsl._mlir import ir

from .int4_rdna3_kernels import (
    GROUP,
    _at,
    _base,
    _constant_space,
    _f32,
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _min,
    _raw,
    _share,
    _stream,
    _ty,
    _uniform,
    _vec,
    llvm,
)

_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

_builders: dict[tuple, Callable] = {}
_compiled: dict[tuple, Callable[..., None]] = {}


def _seg_parts_for_n(n: int) -> int:
    """Exact baseline `int4_rdna3._split(n)` FP32 reduction partition count."""
    return 1 if n > 16384 else 4


def _segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    """Exact group end indices matching `_share(groups, part, seg_parts)`."""
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


def _buf_load_v4(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_i32(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _permlanex16_i32(val):
    """Exchange 32-bit value between lane l and lane (l ^ 16) in 1-2 VALU cycles."""
    return fx.rocdl.permlanex16(
        _ty("i32"),
        val,
        val,
        _raw(fx.Int32(_PERMLANE_LO)),
        _raw(fx.Int32(_PERMLANE_HI)),
        True,
        False,
    )


def _wmma_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 iu8 WMMA (16x16x16): unsigned A=W cols, signed B=X rows.

    Lane l (sub = l % 16, half = l // 16) holds activation row `sub` and, in
    slot v (0..7), output column `2 * v + half`.
    """
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _unpack_2words(w0, w1):
    """Two packed u4 words -> v4i32 of 16 u8 codes (K ascending)."""
    mask = fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> 4) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> 4) & mask), _raw(fx.Int32(3)))
    return out


def _zeros_v8_i32():
    """Zero vector<8xi32> via explicit DenseElementsAttr constant."""
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _select_f16_pair(v8_i32, idx, odd):
    """Extract f16 element (2*idx + odd) from v8i32 SMEM load and widen to f32."""
    pair = llvm.bitcast(_vec(2, "f16"), _at(v8_i32, idx))
    lo = _at(pair, 0)
    hi = _at(pair, 1)
    return _f32(llvm.select(odd, hi, lo))


def _save_v4_list(rmem, offset, vecs):
    for i, vec in enumerate(vecs):
        for j in fx.range_constexpr(4):
            rmem[offset + i * 4 + j] = fx.Int32(_at(vec, j))


def _load_v4_list(rmem, offset, count):
    vecs = []
    for i in fx.range_constexpr(count):
        vec = llvm.mlir_undef(_vec(4, "i32"))
        for j in fx.range_constexpr(4):
            w = fx.Int32(rmem[offset + i * 4 + j])
            vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
        vecs.append(vec)
    return vecs


def _save_v8(rmem, offset, vec8):
    for j in fx.range_constexpr(8):
        rmem[offset + j] = fx.Int32(_at(vec8, j))


def _load_v8(rmem, offset):
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for j in fx.range_constexpr(8):
        w = fx.Int32(rmem[offset + j])
        vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
    return vec


def _run_xtx(key, launch, tensors, runtime_args, dynamic_all=True, dynamic_idxs=None):
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    idxs = range(len(tensors)) if dynamic_all else (dynamic_idxs or ())
    for idx in idxs:
        wrapped[idx].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


# ===========================================================================
# Deliverable 1: 96-CU gfx1100 Small-M (1 <= M <= 32) Pipelined W4A8 Matmul
# ===========================================================================


@dataclass(frozen=True)
class XtxPipelinedConfig:
    """Schedule for 96-CU gfx1100 small-M (1 <= M <= 32) pipelined W4A8."""

    mode: str  # "lds_x" | "reg_split" | "lds_w"
    tiles_m: int  # 1 (M<=16) or 2 (M<=32); ignored for lds_w (fixed M=32)
    waves_n: int  # 16-col tiles per workgroup (BN = 16 * waves_n)
    split: int = 1  # K-split waves (reg_split only: 1, 2, or 4)
    lead: int = 1  # groups prefetched ahead (lds_x only: 1 or 2)
    w_hint: int = 0  # buffer_load aux cache hint (0=default, 2=SLC streaming)

    @property
    def bn(self) -> int:
        return 16 * self.waves_n

    @property
    def bm(self) -> int:
        return 32 if self.mode == "lds_w" else 16 * self.tiles_m

    @property
    def waves(self) -> int:
        if self.mode == "lds_w":
            return 2 * self.waves_n
        if self.mode == "reg_split":
            return self.waves_n * self.split
        return self.waves_n


XTX_M16_SWEEP: tuple[tuple[str, XtxPipelinedConfig], ...] = (
    ("ldsx_bn128_8w_l1_h0", XtxPipelinedConfig("lds_x", 1, 8, 1, 1, 0)),
    ("ldsx_bn128_8w_l1_h2", XtxPipelinedConfig("lds_x", 1, 8, 1, 1, 2)),
    ("ldsx_bn64_4w_l1_h0", XtxPipelinedConfig("lds_x", 1, 4, 1, 1, 0)),
    ("ldsx_bn64_4w_l1_h2", XtxPipelinedConfig("lds_x", 1, 4, 1, 1, 2)),
    ("reg_bn16_sp4_4w_h0", XtxPipelinedConfig("reg_split", 1, 1, 4, 1, 0)),
    ("reg_bn32_sp4_8w_h0", XtxPipelinedConfig("reg_split", 1, 2, 4, 1, 0)),
    ("reg_bn32_sp2_4w_h0", XtxPipelinedConfig("reg_split", 1, 2, 2, 1, 0)),
    ("reg_bn64_sp1_4w_h0", XtxPipelinedConfig("reg_split", 1, 4, 1, 1, 0)),
)

XTX_M32_SWEEP: tuple[tuple[str, XtxPipelinedConfig], ...] = (
    ("ldsx_m32_bn128_8w_l1_h0", XtxPipelinedConfig("lds_x", 2, 8, 1, 1, 0)),
    ("ldsw_m32_bn64_8w_h0", XtxPipelinedConfig("lds_w", 2, 4, 1, 1, 0)),
    ("ldsw_m32_bn32_4w_h0", XtxPipelinedConfig("lds_w", 2, 2, 1, 1, 0)),
    ("ldsw_m32_bn16_2w_h0", XtxPipelinedConfig("lds_w", 2, 1, 1, 1, 0)),
    ("reg_m16x2_bn32_sp4_8w_h0", XtxPipelinedConfig("reg_split", 1, 2, 4, 1, 0)),
)


def pick_xtx_pipelined(m: int, n: int, k: int) -> XtxPipelinedConfig | None:
    """Default 96-CU gfx1100 TP1 + TP2 schedule for 1 <= M <= 32.

    Every TP1 and TP2 Glimmer target shape targets >= 2 WGs/CU (or 100% CU fill
    on N in {2048, 2304}) at <= 120 VGPRs (12-16 waves/SIMD) with 0 LDS caps.
    """
    if m < 1 or m > 32:
        return None
    if m <= 16:
        if n >= 32768:
            # TP1 gate_up (39936 -> 312 WGs = 3.25/CU), lm_head TP1/TP2 (1579/790 WGs)
            return XtxPipelinedConfig("lds_x", 1, 8, 1, 1, 0)
        if n > 16384:
            # TP2 gate_up (19968 -> 312 WGs = 3.25/CU, 92 VGPRs, 16 w/SIMD)
            return XtxPipelinedConfig("lds_x", 1, 4, 1, 1, 0)
        if n <= 4352:
            # TP2 qkv packed (4352 -> 272 WGs = 2.83/CU), unpacked (2304 -> 144 WGs),
            # output_gate (2048 -> 128 WGs): BN=16 SPLIT=4 saturates all 96 CUs.
            return XtxPipelinedConfig("reg_split", 1, 1, 4, 1, 0)
        if k >= 9984:
            # TP1 down (6656x19968) & TP2 down (6656x9984): 208 WGs (2.17/CU), 8w/WG.
            return XtxPipelinedConfig("reg_split", 1, 2, 4, 1, 0)
        # TP1 qkv (8704x6656 -> 272 WGs), TP1 o (6656x4096 -> 208 WGs),
        # TP2 o (6656x2048 -> 208 WGs): barrier-free BN=32 SPLIT=2 (<=120 VGPRs).
        return XtxPipelinedConfig("reg_split", 1, 2, 2, 1, 0)
    # 17 <= M <= 32 (Tree-32 / batch-32 verify):
    if n >= 32768:
        return XtxPipelinedConfig("lds_x", 2, 8, 1, 1, 0)
    if n > 16384:
        # TP2 gate_up (19968 -> 312 WGs = 3.25/CU, 109 VGPRs, 12 w/SIMD)
        return XtxPipelinedConfig("lds_w", 2, 4, 1, 1, 0)
    if n <= 4352:
        return XtxPipelinedConfig("lds_w", 2, 1, 1, 1, 0)
    return XtxPipelinedConfig("lds_w", 2, 2, 1, 1, 0)


def _get_xtx_lds_x_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    lead: int,
    seg_parts: int,
    w_hint: int,
):
    key = ("xtx_lds_x", k, tiles_m, waves_n, lead, seg_parts, w_hint)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    N_X_CHUNKS = R * 16  # 16 uint4s per row per K=256 group
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    SX_BUF_BYTES = R * 256
    LDS_BYTES = max(2 * SX_BUF_BYTES, waves_n * R * 32)
    LDS_DW = LDS_BYTES // 4
    kname = (
        f"xtx_k2_ldsx_k{k}_m{R}_bn{16 * waves_n}"
        f"_w{waves_n}_l{lead}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        y_rsrc = _buf_rsrc(y)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave_n = _uniform(tid >> 5)

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16
        f_byte_base = strip32 * (groups * 64) + sub16 * 32
        ws_ptr = _gep(ws_base_c, f_byte_base)
        off_ptr = _gep(off_base_c, f_byte_base)

        x_voffs = []
        x_lds_offs = []
        x_guards = []
        for it in fx.range_constexpr(X_ITERS):
            idx = tid + it * THREADS
            if fx.const_expr(X_ITERS * THREADS == N_X_CHUNKS):
                valid = None
                c_idx = idx
            else:
                valid = idx < N_X_CHUNKS
                c_idx = _min(idx, fx.Uint32(N_X_CHUNKS - 1))
            xr = c_idx >> 4
            xk = c_idx & 15
            src_r = _min(row0 + xr, last_row)
            x_voffs.append(src_r * k + xk * 16)
            swiz_k = xk ^ (xr & 7)
            x_lds_offs.append((xr * 16 + swiz_k) * 16)
            x_guards.append(valid)

        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_x(g):
            soff = g * GROUP
            return [_buf_load_v4(qx_rsrc, vo, soff, 0) for vo in x_voffs]

        def commit_x(base_b, x_vecs):
            for it in fx.range_constexpr(X_ITERS):
                if fx.const_expr(x_guards[it] is None):
                    llvm.store(
                        x_vecs[it], _gep(lds_ptr, x_lds_offs[it] + base_b), alignment=16
                    )
                else:
                    if x_guards[it]:
                        llvm.store(
                            x_vecs[it],
                            _gep(lds_ptr, x_lds_offs[it] + base_b),
                            alignment=16,
                        )

        def fetch_w(g):
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f(g):
            off_b = g * 64
            ws_v = _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32)
            of_v = _load(_gep(off_ptr, off_b), _vec(8, "i32"), 32)
            return ws_v, of_v

        def fetch_sx(g):
            soff = g * 4
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        CELLS = tiles_m * 8
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0)
        total.fill(0)

        g_last = fx.Uint32(groups - 1)
        w_q = fx.make_rmem_tensor(lead * 16, fx.Int32)
        ws_q = fx.make_rmem_tensor(lead * 8, fx.Int32)
        of_q = fx.make_rmem_tensor(lead * 8, fx.Int32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        x0 = fetch_x(fx.Uint32(0))
        for s in fx.range_constexpr(lead):
            gs = _min(fx.Uint32(s), g_last)
            _save_v4_list(w_q, s * 16, fetch_w(gs))
            ws0, of0 = fetch_f(gs)
            _save_v8(ws_q, s * 8, ws0)
            _save_v8(of_q, s * 8, of0)
        sx0 = fetch_sx(fx.Uint32(0))
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])
        commit_x(fx.Uint32(0), x0)
        _save_v4_list(x_q, 0, fetch_x(_min(fx.Uint32(1), g_last)))
        _lds_barrier()

        sub_swiz = sub & 7
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * SX_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * SX_BUF_BYTES

            w_cur = _load_v4_list(w_q, 0, 4)
            ws_cur = _load_v8(ws_q, 0)
            of_cur = _load_v8(of_q, 0)
            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]
            x_pending = _load_v4_list(x_q, 0, X_ITERS)

            if fx.const_expr(lead == 2):
                for idx_w in fx.range_constexpr(16):
                    w_q[idx_w] = w_q[16 + idx_w]
                for idx_f in fx.range_constexpr(8):
                    ws_q[idx_f] = ws_q[8 + idx_f]
                    of_q[idx_f] = of_q[8 + idx_f]
            g_w_nxt = _min(g_u + lead, g_last)
            _save_v4_list(w_q, (lead - 1) * 16, fetch_w(g_w_nxt))
            ws_n, of_n = fetch_f(g_w_nxt)
            _save_v8(ws_q, (lead - 1) * 8, ws_n)
            _save_v8(of_q, (lead - 1) * 8, of_n)
            g_sx_nxt = _min(g_u + 1, g_last)
            sx_n = fetch_sx(g_sx_nxt)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])

            fx.rocdl.sched_barrier(0)

            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                w_pair = w_cur[p]
                for h in fx.range_constexpr(2):
                    m0 = _at(w_pair, 2 * h)
                    m1 = _at(w_pair, 2 * h + 1)
                    o0 = _permlanex16_i32(m0)
                    o1 = _permlanex16_i32(m1)
                    w_even = _unpack_2words(
                        llvm.select(is_half0, m0, o0),
                        llvm.select(is_half0, m1, o1),
                    )
                    k_even = 4 * p + h
                    sw_e = (fx.Uint32(k_even & 7) ^ sub_swiz) * 16
                    hi_e = 128 if (k_even & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_e + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_e), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_wx(w_even, xb, dots[rm])
                    w_odd = _unpack_2words(
                        llvm.select(is_half0, o0, m0),
                        llvm.select(is_half0, o1, m1),
                    )
                    k_odd = 4 * p + 2 + h
                    sw_o = (fx.Uint32(k_odd & 7) ^ sub_swiz) * 16
                    hi_o = 128 if (k_odd & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_o + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_o), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_wx(w_odd, xb, dots[rm])

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_pair(ws_cur, v, odd)
                z_of = _select_f16_pair(of_cur, v, odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    val = _fma(z_of, sx_f[rm], dot_f)
                    cell = rm * 8 + v
                    part[cell] = _fma(w_sc, val, fx.Float32(part[cell]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(CELLS):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(CELLS):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0)

            commit_x(nxt_b, x_pending)
            _save_v4_list(x_q, 0, fetch_x(_min(g_u + 2, g_last)))
            _lds_barrier()

        result = total if len(ends) > 1 else part
        wave_lds_base = wave_n * (R * 32)
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + sub
            xs_v = fx.Float32(
                _load(
                    _gep(xs_base_c, _min(row0 + r_in_wg, last_row) * 4), _ty("f32"), 4
                )
            )
            row_lds = wave_lds_base + r_in_wg * 32
            for v in fx.range_constexpr(8):
                val = fx.Float32(result[rm * 8 + v]) * xs_v
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                )
        _lds_barrier()

        ep_row_in_tile = lane >> 1
        ep_half_col = lane & 1
        col_byte_base = (tile16 * 16 + ep_half_col * 8) * 2
        row_stride_b = n_u * 2
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + ep_row_in_tile
            out_row = row0 + r_in_wg
            v4_bf16 = _load(
                _gep(lds_ptr, wave_lds_base + r_in_wg * 32 + ep_half_col * 16),
                _vec(4, "i32"),
                16,
            )
            if (out_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, out_row * row_stride_b + col_byte_base, fx.Int32(0)
                )

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def _get_xtx_reg_split_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    split: int,
    seg_parts: int,
    w_hint: int,
):
    """Barrier-free K-loop register-direct prefetch kernel with SPLIT in {1, 2, 4}.

    For `split == 2, seg_parts == 4`, spills `p0`/`p2` directly to LDS at
    `ends[0]`/`ends[2]` instead of keeping an extra `total` rmem array live in
    registers, cutting peak VGPRs to <= 120 (12 waves/SIMD on gfx1100).
    """
    key = ("xtx_reg_split", k, tiles_m, waves_n, split, seg_parts, w_hint)
    if key in _builders:
        return _builders[key]

    assert split in (1, 2, 4)
    assert seg_parts in (1, 4)
    assert not (split > 1 and seg_parts == 1), (
        "split > 1 would break exact seg_parts=1 sequential FP32 order"
    )
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n * split
    CELLS = tiles_m * 8
    # For split == 2, seg_parts == 4: 3 LDS slots per wave_n:
    #   slot 0: p0 (sp=0 at ends[0])
    #   slot 1: p2 (sp=1 at ends[2])
    #   slot 2: p3 (sp=1 at end)
    # No `total` rmem tensor needed in K-loop!
    REDUCE_SLOTS = 3 if (split == 2 and seg_parts == 4) else split
    LDS_BYTES = (waves_n * REDUCE_SLOTS * CELLS * 32 * 4) if split > 1 else 0
    LDS_DW = LDS_BYTES // 4
    kname = (
        f"xtx_k2_reg_k{k}_m{R}_bn{16 * waves_n}"
        f"_wn{waves_n}_sp{split}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))
        y_base = _base(y)

        if fx.const_expr(split > 1):
            shared = fx.SharedAllocator()
            lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
            lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave = _uniform(tid >> 5)
        sp = wave % split
        wave_n = wave // split

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16
        f_byte_base = strip32 * (groups * 64) + sub16 * 32
        ws_ptr = _gep(ws_base_c, f_byte_base)
        off_ptr = _gep(off_base_c, f_byte_base)

        qx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * k + half * 16
            for rm in fx.range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_w(g):
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f(g):
            off_b = g * 64
            ws_v = _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32)
            of_v = _load(_gep(off_ptr, off_b), _vec(8, "i32"), 32)
            return ws_v, of_v

        def fetch_sx(g):
            soff = g * 4
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        def fetch_qx_all(g):
            soff = g * GROUP
            return [
                [
                    _buf_load_v4(qx_rsrc, qx_voffs[rm] + c * 32, soff, 0)
                    for c in fx.range_constexpr(8)
                ]
                for rm in fx.range_constexpr(tiles_m)
            ]

        if fx.const_expr(split == 1):
            first = fx.Uint32(0)
            count = fx.Uint32(groups)
        elif fx.const_expr(split == 4):
            first, count = _share(groups, sp, 4)
        else:
            mid = ends[1] + 1
            first = fx.Uint32(
                llvm.select(_raw(sp == 0), _raw(fx.Uint32(0)), _raw(fx.Uint32(mid)))
            )
            count = fx.Uint32(
                llvm.select(
                    _raw(sp == 0),
                    _raw(fx.Uint32(mid)),
                    _raw(fx.Uint32(groups - mid)),
                )
            )

        g_end = first + count - 1
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(16, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        _save_v4_list(w_q, 0, fetch_w(first))
        ws0, of0 = fetch_f(first)
        _save_v8(ws_q, 0, ws0)
        _save_v8(of_q, 0, of0)
        sx0 = fetch_sx(first)
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])

        if fx.const_expr(split == 2 and seg_parts == 4):
            stride_sl = CELLS * 32 * 4
            stride_wn = REDUCE_SLOTS * stride_sl
            wn_base_s2 = wave_n * stride_wn + lane * 4
            # Slot 0 for sp=0 (p0), slot 1 for sp=1 (p2).
            mid_slot_base = wn_base_s2 + sp * stride_sl

        for step in range(fx.Int32(_raw(count))):
            g_u = first + fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_end)

            w_cur = _load_v4_list(w_q, 0, 4)
            ws_cur = _load_v8(ws_q, 0)
            of_cur = _load_v8(of_q, 0)
            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]

            qx_cur = fetch_qx_all(g_u)
            fx.rocdl.sched_barrier(0)
            w_n = fetch_w(g_nxt)
            ws_n, of_n = fetch_f(g_nxt)
            sx_n = fetch_sx(g_nxt)

            fx.rocdl.sched_barrier(0)

            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                w_pair = w_cur[p]
                m0, m1 = _at(w_pair, 0), _at(w_pair, 1)
                m2, m3 = _at(w_pair, 2), _at(w_pair, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)
                w_k0 = _unpack_2words(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                w_k1 = _unpack_2words(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                for rm in fx.range_constexpr(tiles_m):
                    qa = qx_cur[rm][2 * p]
                    xb0 = llvm.mlir_undef(_vec(4, "i32"))
                    xb1 = llvm.mlir_undef(_vec(4, "i32"))
                    for i in fx.range_constexpr(4):
                        xm = _at(qa, i)
                        xo = _permlanex16_i32(xm)
                        xb0 = llvm.insertelement(
                            xb0, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                        )
                        xb1 = llvm.insertelement(
                            xb1, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                        )
                    dots[rm] = _wmma_wx(w_k0, xb0, dots[rm])
                    dots[rm] = _wmma_wx(w_k1, xb1, dots[rm])

                w_k2 = _unpack_2words(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                w_k3 = _unpack_2words(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                for rm in fx.range_constexpr(tiles_m):
                    qb = qx_cur[rm][2 * p + 1]
                    xb2 = llvm.mlir_undef(_vec(4, "i32"))
                    xb3 = llvm.mlir_undef(_vec(4, "i32"))
                    for i in fx.range_constexpr(4):
                        xm = _at(qb, i)
                        xo = _permlanex16_i32(xm)
                        xb2 = llvm.insertelement(
                            xb2, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                        )
                        xb3 = llvm.insertelement(
                            xb3, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                        )
                    dots[rm] = _wmma_wx(w_k2, xb2, dots[rm])
                    dots[rm] = _wmma_wx(w_k3, xb3, dots[rm])

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_pair(ws_cur, v, odd)
                z_of = _select_f16_pair(of_cur, v, odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    val = _fma(z_of, sx_f[rm], dot_f)
                    cell = rm * 8 + v
                    part[cell] = _fma(w_sc, val, fx.Float32(part[cell]))

            fx.rocdl.sched_barrier(0)
            _save_v4_list(w_q, 0, w_n)
            _save_v8(ws_q, 0, ws_n)
            _save_v8(of_q, 0, of_n)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])

            if fx.const_expr(split == 1 and len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(CELLS):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(CELLS):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0)
            elif fx.const_expr(split == 2 and seg_parts == 4):  # noqa: SIM102
                if (g_u == ends[0]) | (g_u == ends[2]):
                    for cell in fx.range_constexpr(CELLS):
                        llvm.store(
                            _raw(fx.Float32(part[cell])),
                            _gep(lds_ptr, mid_slot_base + cell * 128),
                            alignment=4,
                        )
                        part[cell] = fx.Float32(0)

        def publish_direct(res_rmem):
            col0 = tile16 * 16 + half
            for rm in fx.range_constexpr(tiles_m):
                out_row = row0 + rm * 16 + sub
                xs_v = fx.Float32(
                    _load(_gep(xs_base_c, _min(out_row, last_row) * 4), _ty("f32"), 4)
                )
                if (out_row < m_u) & tile_ok:
                    row_ptr = _gep(y_base, (out_row * n_u + col0) * 2)
                    for v in fx.range_constexpr(8):
                        val = fx.Float32(res_rmem[rm * 8 + v]) * xs_v
                        llvm.store(
                            llvm.fptrunc(_ty("bf16"), _raw(val)),
                            _gep(row_ptr, v * 4),
                            alignment=2,
                        )

        if fx.const_expr(split == 1):
            publish_direct(total if len(ends) > 1 else part)
        elif fx.const_expr(split == 4):
            stride_sp = CELLS * 32 * 4
            stride_wn = 4 * stride_sp
            my_base = wave_n * stride_wn + sp * stride_sp + lane * 4
            for cell in fx.range_constexpr(CELLS):
                llvm.store(
                    _raw(fx.Float32(part[cell])),
                    _gep(lds_ptr, my_base + cell * 128),
                    alignment=4,
                )
            _lds_barrier()
            if sp == 0:
                wn_base_s4 = wave_n * stride_wn + lane * 4
                for cell in fx.range_constexpr(CELLS):
                    val = fx.Float32(part[cell])
                    for p_i in fx.range_constexpr(1, 4):
                        other = fx.Float32(
                            _load(
                                _gep(
                                    lds_ptr,
                                    wn_base_s4 + p_i * stride_sp + cell * 128,
                                ),
                                _ty("f32"),
                                4,
                            )
                        )
                        val = val + other
                    part[cell] = val
                publish_direct(part)
        else:
            # split == 2, seg_parts == 4:
            # sp=0 stored p0 in slot 0 and holds p1 in `part`.
            # sp=1 stored p2 in slot 1 and writes p3 to slot 2.
            if sp == 1:
                for cell in fx.range_constexpr(CELLS):
                    llvm.store(
                        _raw(fx.Float32(part[cell])),
                        _gep(lds_ptr, wn_base_s2 + 2 * stride_sl + cell * 128),
                        alignment=4,
                    )
            _lds_barrier()
            if sp == 0:
                for cell in fx.range_constexpr(CELLS):
                    p0 = fx.Float32(
                        _load(_gep(lds_ptr, wn_base_s2 + cell * 128), _ty("f32"), 4)
                    )
                    p2 = fx.Float32(
                        _load(
                            _gep(lds_ptr, wn_base_s2 + stride_sl + cell * 128),
                            _ty("f32"),
                            4,
                        )
                    )
                    p3 = fx.Float32(
                        _load(
                            _gep(lds_ptr, wn_base_s2 + 2 * stride_sl + cell * 128),
                            _ty("f32"),
                            4,
                        )
                    )
                    part[cell] = ((p0 + fx.Float32(part[cell])) + p2) + p3
                publish_direct(part)

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def _get_xtx_lds_w_launcher(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
):
    """Double-buffered weight-only LDS kernel for 17 <= M <= 32 (WAVES_M = 2)."""
    key = ("xtx_lds_w", k, waves_n, seg_parts, w_hint)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES_M = 2
    R = 32
    THREADS = 32 * WAVES_M * waves_n
    W_BUF_BYTES = waves_n * 2048
    LDS_BYTES = max(2 * W_BUF_BYTES, WAVES_M * waves_n * 512)
    LDS_DW = LDS_BYTES // 4
    kname = (
        f"xtx_k2_ldsw_k{k}_m32_bn{16 * waves_n}"
        f"_w{WAVES_M * waves_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        y_rsrc = _buf_rsrc(y)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave = _uniform(tid >> 5)
        wave_m = wave & 1
        wave_n = wave >> 1

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R + wave_m * 16

        w_soff_base = strip32 * (16 * k) + sub16 * 256 + wave_m * 2048
        w_voff = half * 512 + sub * 16
        f_byte_base = strip32 * (groups * 64) + sub16 * 32
        ws_ptr = _gep(ws_base_c, f_byte_base)
        off_ptr = _gep(off_base_c, f_byte_base)

        qx_voff = _min(row0 + sub, last_row) * k + half * 16
        sx_voff = _min(row0 + sub, last_row) * (groups * 4)

        w_store_base = wave_n * 2048 + wave_m * 1024 + lane * 16
        w_read_base = wave_n * 2048 + lane * 16

        def fetch_w_half(g):
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff, soff, w_hint),
                _buf_load_v4(qw_rsrc, w_voff + 1024, soff, w_hint),
            ]

        def commit_w_half(buf_b, w_vecs):
            base_b = buf_b + w_store_base
            llvm.store(w_vecs[0], _gep(lds_ptr, base_b), alignment=16)
            llvm.store(w_vecs[1], _gep(lds_ptr, base_b + 512), alignment=16)

        def fetch_f(g):
            off_b = g * 64
            return (
                _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32),
                _load(_gep(off_ptr, off_b), _vec(8, "i32"), 32),
            )

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8, fx.Float32)
        part.fill(0)
        total.fill(0)

        g_last = fx.Uint32(groups - 1)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)

        commit_w_half(fx.Uint32(0), fetch_w_half(fx.Uint32(0)))
        ws0, of0 = fetch_f(fx.Uint32(0))
        _save_v8(ws_q, 0, ws0)
        _save_v8(of_q, 0, of0)
        _lds_barrier()

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * W_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * W_BUF_BYTES
            g_nxt = _min(g_u + 1, g_last)
            ws_cur = _load_v8(ws_q, 0)
            of_cur = _load_v8(of_q, 0)

            soff_x = g_u * GROUP
            qx_cur = [
                _buf_load_v4(qx_rsrc, qx_voff + c * 32, soff_x, 0)
                for c in fx.range_constexpr(8)
            ]
            sx_cur = _buf_load_i32(sx_rsrc, sx_voff, g_u * 4, 0)
            fx.rocdl.sched_barrier(0)
            w_nxt = fetch_w_half(g_nxt)
            ws_n, of_n = fetch_f(g_nxt)
            _save_v8(ws_q, 0, ws_n)
            _save_v8(of_q, 0, of_n)

            fx.rocdl.sched_barrier(0)

            dots = _zeros_v8_i32()
            rbase = buf_b + w_read_base
            for p in fx.range_constexpr(4):
                w_pair = _load(_gep(lds_ptr, rbase + p * 512), _vec(4, "i32"), 16)
                m0, m1 = _at(w_pair, 0), _at(w_pair, 1)
                m2, m3 = _at(w_pair, 2), _at(w_pair, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)
                w_k0 = _unpack_2words(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                w_k1 = _unpack_2words(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                qa = qx_cur[2 * p]
                xb0 = llvm.mlir_undef(_vec(4, "i32"))
                xb1 = llvm.mlir_undef(_vec(4, "i32"))
                for i in fx.range_constexpr(4):
                    xm = _at(qa, i)
                    xo = _permlanex16_i32(xm)
                    xb0 = llvm.insertelement(
                        xb0, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                    )
                    xb1 = llvm.insertelement(
                        xb1, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                    )
                dots = _wmma_wx(w_k0, xb0, dots)
                dots = _wmma_wx(w_k1, xb1, dots)

                w_k2 = _unpack_2words(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                w_k3 = _unpack_2words(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                qb = qx_cur[2 * p + 1]
                xb2 = llvm.mlir_undef(_vec(4, "i32"))
                xb3 = llvm.mlir_undef(_vec(4, "i32"))
                for i in fx.range_constexpr(4):
                    xm = _at(qb, i)
                    xo = _permlanex16_i32(xm)
                    xb2 = llvm.insertelement(
                        xb2, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                    )
                    xb3 = llvm.insertelement(
                        xb3, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                    )
                dots = _wmma_wx(w_k2, xb2, dots)
                dots = _wmma_wx(w_k3, xb3, dots)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_pair(ws_cur, v, odd)
                z_of = _select_f16_pair(of_cur, v, odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                val = _fma(z_of, sx_f, dot_f)
                part[v] = _fma(w_sc, val, fx.Float32(part[v]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(8):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(8):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0)

            commit_w_half(nxt_b, w_nxt)
            _lds_barrier()

        result = total if len(ends) > 1 else part
        wave_lds_base = wave * 512
        xs_v = fx.Float32(
            _load(_gep(xs_base_c, _min(row0 + sub, last_row) * 4), _ty("f32"), 4)
        )
        row_lds = wave_lds_base + sub * 32
        for v in fx.range_constexpr(8):
            val = fx.Float32(result[v]) * xs_v
            bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
            col_in_tile = fx.Uint32(2 * v) + half
            llvm.store(bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2)
        _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        out_row = row0 + ep_row
        v4_bf16 = _load(
            _gep(lds_ptr, wave_lds_base + ep_row * 32 + ep_hc * 16), _vec(4, "i32"), 16
        )
        if (out_row < m_u) & tile_ok:
            _buf_store_v4(
                v4_bf16,
                y_rsrc,
                out_row * (n_u * 2) + (tile16 * 16 + ep_hc * 8) * 2,
                fx.Int32(0),
            )

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def xtx_pipelined_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: XtxPipelinedConfig | None = None,
) -> torch.Tensor:
    """Launch 96-CU gfx1100 small-M (1 <= M <= 32) software-pipelined W4A8."""
    (m, k), n = qx.shape, ws.shape[0]
    if config is None:
        config = pick_xtx_pipelined(m, n, k)
        assert config is not None, f"xtx_pipelined_w4a8 unsupported M={m}"
    seg_parts = _seg_parts_for_n(n)
    mode = config.mode
    split = 1 if (mode == "reg_split" and seg_parts == 1) else config.split
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    grid_n = (n + config.bn - 1) // config.bn
    grid_m = (m + config.bm - 1) // config.bm
    if mode == "lds_x":
        launch = _get_xtx_lds_x_launcher(
            k, config.tiles_m, config.waves_n, config.lead, seg_parts, config.w_hint
        )
        key = (
            "xtx_lds_x",
            qx.device,
            k,
            config.tiles_m,
            config.waves_n,
            config.lead,
            seg_parts,
            config.w_hint,
        )
    elif mode == "reg_split":
        launch = _get_xtx_reg_split_launcher(
            k, config.tiles_m, config.waves_n, split, seg_parts, config.w_hint
        )
        key = (
            "xtx_reg_split",
            qx.device,
            k,
            config.tiles_m,
            config.waves_n,
            split,
            seg_parts,
            config.w_hint,
        )
    elif mode == "lds_w":
        launch = _get_xtx_lds_w_launcher(k, config.waves_n, seg_parts, config.w_hint)
        key = ("xtx_lds_w", qx.device, k, config.waves_n, seg_parts, config.w_hint)
    else:
        raise ValueError(f"Unknown XtxPipelinedConfig.mode: {mode!r}")

    _run_xtx(
        key,
        launch,
        (qx, xs, sx, qw, ws, off, y),
        (m, n, grid_n, grid_m, _stream(qx)),
    )
    return y


# ===========================================================================
# Deliverable 2: 96-CU gfx1100 Large-M (M >= 64) 2D Wave-Tiled Prefill W4A8
# ===========================================================================


@dataclass(frozen=True)
class XtxPrefillConfig:
    """Schedule for 96-CU gfx1100 large-M (M >= 64) 2D wave-tiled W4A8."""

    bm: int  # 64 or 128
    bn: int  # 64 or 128
    waves_m: int  # wave tiles along M
    waves_n: int  # wave tiles along N
    w_hint: int = 0  # buffer_load aux hint (0=default, 2=SLC streaming)
    swizzle_m: int = 4  # M-band L2 swizzle width

    @property
    def waves(self) -> int:
        return self.waves_m * self.waves_n

    @property
    def tm(self) -> int:
        assert self.bm % (16 * self.waves_m) == 0
        return self.bm // (16 * self.waves_m)

    @property
    def tn(self) -> int:
        assert self.bn % (16 * self.waves_n) == 0
        return self.bn // (16 * self.waves_n)


# All sweep configs stay <= 128 VGPRs (10-16 waves/SIMD on gfx1100) with 0 spills!
XTX_PREFILL_SWEEP: tuple[tuple[str, XtxPrefillConfig], ...] = (
    ("pf_64x64_8w_h0", XtxPrefillConfig(64, 64, 2, 4, 0, 4)),
    ("pf_64x64_8w_h2", XtxPrefillConfig(64, 64, 2, 4, 2, 4)),
    ("pf_64x64_4w_h0", XtxPrefillConfig(64, 64, 2, 2, 0, 4)),
    ("pf_64x128_8w_h0", XtxPrefillConfig(64, 128, 2, 4, 0, 4)),
    ("pf_64x128_8w_h2", XtxPrefillConfig(64, 128, 2, 4, 2, 4)),
    ("pf_128x64_8w_h0", XtxPrefillConfig(128, 64, 4, 2, 0, 4)),
    ("pf_128x64_8w_h2", XtxPrefillConfig(128, 64, 4, 2, 2, 4)),
    ("pf_128x64_16w_h0", XtxPrefillConfig(128, 64, 4, 4, 0, 4)),
    ("pf_64x128_16w_h0", XtxPrefillConfig(64, 128, 4, 4, 0, 4)),
)

XTX_PREFILL_SWEEP_WIDE: tuple[tuple[str, XtxPrefillConfig], ...] = (
    *XTX_PREFILL_SWEEP,
    ("pf_128x128_16w_h0", XtxPrefillConfig(128, 128, 4, 4, 0, 4)),
)


def pick_xtx_prefill(m: int, n: int, k: int) -> XtxPrefillConfig | None:
    """Default 96-CU gfx1100 large-M (M >= 64) W4A8 schedule for TP1 & TP2.

    Every default lands at <= 120 VGPRs (12-16 waves/SIMD) and <= 24 KiB LDS
    so 2-4 WGs/CU stay resident concurrently across all 96 CUs.
    """
    if m < 64:
        return None
    if n > 16384:
        # seg_parts=1 (gate_up TP1/TP2, lm_head): 118 VGPRs (12 w/SIMD), 16-24 KiB LDS.
        if m >= 192:
            return XtxPrefillConfig(128, 128, 4, 4, 0, 4)
        return XtxPrefillConfig(64, 128, 2, 4, 0, 4)
    # seg_parts=4 (qkv, o, down TP1/TP2): 102 VGPRs (12 w/SIMD), 12-20 KiB LDS.
    if m >= 192:
        return XtxPrefillConfig(128, 64, 4, 4, 0, 4)
    return XtxPrefillConfig(64, 64, 2, 4, 0, 4)


def _get_xtx_prefill_launcher(
    k: int,
    bm: int,
    bn: int,
    waves_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    swizzle_m: int,
):
    """2D wave-tiled double-buffered K_STEP=64 X+W LDS pipelined W4A8 GEMM.

    - Zero separate `planes` kernel (consumes raw `qx`, `xs`, `sx`, `qw`, `ws`, `off`).
    - Zero `vmcnt(0)` stalls inside the K-loop (FIFO overlap: issue next stage
      `s+2` before committing `s+1` -> `s_waitcnt vmcnt(N_pref > 0)`).
    - Exact `seg_parts` FP32 order (`diff_elems == 0` vs baseline `int4_rdna3.w4a8`).
    - When `seg_parts > 1` and `tm * tn >= 4`, stores `total` in a compact LDS
      slice instead of 32 extra VGPRs so EVERY config stays <= 128 VGPRs
      (12-16 waves/SIMD) with 0 spills!
    """
    key = ("xtx_prefill", k, bm, bn, waves_m, waves_n, seg_parts, w_hint, swizzle_m)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    TN = bn // (16 * waves_n)
    CELLS = TM * TN * 8
    N_W_TILES = bn // 16

    N_X_CHUNKS = bm * 4  # 4 uint4s (64 B) per row per K_STEP=64
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    N_W_CHUNKS = N_W_TILES * 32  # 32 uint4s (512 B) per 16-col tile per K_STEP=64
    W_ITERS = (N_W_CHUNKS + THREADS - 1) // THREADS

    X_BUF_BYTES = bm * 64
    W_BUF_BYTES = N_W_TILES * 512
    STAGE_BYTES = X_BUF_BYTES + W_BUF_BYTES
    # Keep `total` in LDS when seg_parts > 1 and TM*TN >= 4 so even 4-tile/wave
    # seg_parts=4 sweep configs stay <= 128 VGPRs (12 waves/SIMD) with 0 spills!
    SPILL_TOTAL_LDS = (
        seg_parts > 1
        and (TM * TN >= 4)
        and (2 * STAGE_BYTES + WAVES * CELLS * 32 * 4 <= 60 * 1024)
    )
    TOTAL_LDS_OFF = 2 * STAGE_BYTES
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if SPILL_TOTAL_LDS else 0
    LDS_BYTES = max(2 * STAGE_BYTES + TOTAL_LDS_BYTES, WAVES * 512)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"xtx_k2_pf_k{k}_bm{bm}_bn{bn}_w{WAVES}_wm{waves_m}wn{waves_n}"
        f"_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        y_rsrc = _buf_rsrc(y)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        bm_cnt = fx.Uint32(_raw(blocks_m))
        bn_cnt = fx.Uint32(_raw(blocks_n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4

        # M-band L2 swizzle over 1D grid (blocks_m * blocks_n).
        blk = fx.Uint32(fx.block_idx.x)
        swiz = fx.Uint32(swizzle_m)
        band = blk // (swiz * bn_cnt)
        first_m = band * swiz
        width_m = _min(swiz, bm_cnt - first_m)
        rest = blk - first_m * bn_cnt
        bm_idx = first_m + rest % width_m
        bn_idx = rest // width_m

        row0 = bm_idx * bm
        col_tile0 = bn_idx * N_W_TILES

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave = _uniform(tid >> 5)
        wave_m = wave // waves_n
        wave_n = wave % waves_n

        # Cooperative X loader offsets (K_STEP = 64 -> 4 uint4 chunks per row).
        x_voffs = []
        x_lds_offs = []
        x_guards = []
        for it in fx.range_constexpr(X_ITERS):
            idx = tid + it * THREADS
            if fx.const_expr(X_ITERS * THREADS == N_X_CHUNKS):
                valid = None
                c_idx = idx
            else:
                valid = idx < N_X_CHUNKS
                c_idx = _min(idx, fx.Uint32(N_X_CHUNKS - 1))
            xr = c_idx >> 2
            xk = c_idx & 3
            src_r = _min(row0 + xr, last_row)
            x_voffs.append(src_r * k + xk * 16)
            swiz_k = xk ^ (xr & 3)
            x_lds_offs.append((xr * 4 + swiz_k) * 16)
            x_guards.append(valid)

        # Cooperative W loader offsets (K_STEP=64 -> 1 uint4/lane per 16-col tile).
        w_soffs = []
        w_voffs = []
        w_lds_offs = []
        w_guards = []
        for it in fx.range_constexpr(W_ITERS):
            idx = tid + it * THREADS
            if fx.const_expr(W_ITERS * THREADS == N_W_CHUNKS):
                valid = None
                c_idx = idx
            else:
                # Uniform per-wave guard since N_W_CHUNKS is a multiple of 32!
                valid = _uniform(idx >> 5) < N_W_TILES
                c_idx = _min(idx, fx.Uint32(N_W_CHUNKS - 1))
            wt16 = _uniform(c_idx >> 5)
            wl = c_idx & 31
            wsub = wl & 15
            whalf = wl >> 4
            gt16 = _min(col_tile0 + wt16, max_tiles16 - 1)
            gstrip32 = gt16 >> 1
            gsub16 = gt16 & 1
            w_soffs.append(gstrip32 * (16 * k) + gsub16 * 256)
            w_voffs.append(whalf * 512 + wsub * 16)
            w_lds_offs.append(X_BUF_BYTES + wt16 * 512 + wl * 16)
            w_guards.append(valid)

        # Per-wave factor SMEM pointers and sx offsets.
        ws_ptrs = []
        off_ptrs = []
        tile_oks = []
        out_tiles = []
        for tn_i in fx.range_constexpr(TN):
            raw_t16 = col_tile0 + wave_n * TN + tn_i
            tile_oks.append(raw_t16 < max_tiles16)
            safe_t16 = _min(raw_t16, max_tiles16 - 1)
            out_tiles.append(safe_t16)
            st32 = safe_t16 >> 1
            sb16 = safe_t16 & 1
            f_base = st32 * (groups * 64) + sb16 * 32
            ws_ptrs.append(_gep(ws_base_c, f_base))
            off_ptrs.append(_gep(off_base_c, f_base))

        sx_voffs = [
            _min(row0 + (wave_m * TM + rm_i) * 16 + sub, last_row) * (groups * 4)
            for rm_i in fx.range_constexpr(TM)
        ]

        def fetch_stage(g, s_const):
            x_soff = g * GROUP + s_const * 64
            w_add = g * 4096 + s_const * 1024
            xv = [_buf_load_v4(qx_rsrc, vo, x_soff, 0) for vo in x_voffs]
            wv = []
            for it in fx.range_constexpr(W_ITERS):
                wv.append(
                    _buf_load_v4(qw_rsrc, w_voffs[it], w_soffs[it] + w_add, w_hint)
                )
            return xv, wv

        def commit_stage(base_b, xv, wv):
            for it in fx.range_constexpr(X_ITERS):
                if fx.const_expr(x_guards[it] is None):
                    llvm.store(
                        xv[it], _gep(lds_ptr, x_lds_offs[it] + base_b), alignment=16
                    )
                else:
                    if x_guards[it]:
                        llvm.store(
                            xv[it],
                            _gep(lds_ptr, x_lds_offs[it] + base_b),
                            alignment=16,
                        )
            for it in fx.range_constexpr(W_ITERS):
                if fx.const_expr(w_guards[it] is None):
                    llvm.store(
                        wv[it], _gep(lds_ptr, w_lds_offs[it] + base_b), alignment=16
                    )
                else:
                    if w_guards[it]:
                        llvm.store(
                            wv[it],
                            _gep(lds_ptr, w_lds_offs[it] + base_b),
                            alignment=16,
                        )

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0)
        total.fill(0)
        tot_lds_base = fx.Uint32(TOTAL_LDS_OFF) + wave * (CELLS * 128) + lane * 4

        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)
        w_q = fx.make_rmem_tensor(W_ITERS * 4, fx.Int32)

        g_last = fx.Uint32(groups - 1)
        # Prologue: stage (g=0, s=0) -> LDS[0], prefetch (g=0, s=1) -> rmem, barrier.
        x0, w0 = fetch_stage(fx.Uint32(0), 0)
        commit_stage(fx.Uint32(0), x0, w0)
        x1, w1 = fetch_stage(fx.Uint32(0), 1)
        _save_v4_list(x_q, 0, x1)
        _save_v4_list(w_q, 0, w1)
        _lds_barrier()

        sub_swiz4 = sub & 3
        wave_m_row_base = wave_m * (TM * 16)
        wave_n_tile_base = wave_n * TN

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            dots = [
                [_zeros_v8_i32() for _ in fx.range_constexpr(TN)]
                for _ in fx.range_constexpr(TM)
            ]

            ws_cur = None
            of_cur = None
            sx_cur = None

            for s in fx.range_constexpr(4):
                cur_b = (s & 1) * STAGE_BYTES
                nxt_b = ((s & 1) ^ 1) * STAGE_BYTES

                # Pop pending prefetch for stage (s + 1) issued in previous sub-stage.
                x_pend = _load_v4_list(x_q, 0, X_ITERS)
                w_pend = _load_v4_list(w_q, 0, W_ITERS)

                # Compute 4 * TM * TN WMMAs reading LDS[cur_b] (0 VMEM waits!).
                # Throttle ds_load hoisting per (tn_i, h) via sched_barrier(0) so
                # peak live VGPRs stay <= 120-128 (12-16 waves/SIMD) with 0 spills!
                for tn_i in fx.range_constexpr(TN):
                    w_lds_off = (
                        cur_b
                        + X_BUF_BYTES
                        + (wave_n_tile_base + tn_i) * 512
                        + lane * 16
                    )
                    w_pair = _load(_gep(lds_ptr, w_lds_off), _vec(4, "i32"), 16)
                    for h in fx.range_constexpr(2):
                        m0 = _at(w_pair, 2 * h)
                        m1 = _at(w_pair, 2 * h + 1)
                        o0 = _permlanex16_i32(m0)
                        o1 = _permlanex16_i32(m1)
                        w_even = _unpack_2words(
                            llvm.select(is_half0, m0, o0),
                            llvm.select(is_half0, m1, o1),
                        )
                        k_even = h  # 0 or 1
                        sw_e = (fx.Uint32(k_even) ^ sub_swiz4) * 16
                        for rm_i in fx.range_constexpr(TM):
                            x_off = (
                                cur_b + (wave_m_row_base + rm_i * 16 + sub) * 64 + sw_e
                            )
                            xb = _load(_gep(lds_ptr, x_off), _vec(4, "i32"), 16)
                            dots[rm_i][tn_i] = _wmma_wx(w_even, xb, dots[rm_i][tn_i])
                        fx.rocdl.sched_barrier(0)
                        w_odd = _unpack_2words(
                            llvm.select(is_half0, o0, m0),
                            llvm.select(is_half0, o1, m1),
                        )
                        k_odd = 2 + h  # 2 or 3
                        sw_o = (fx.Uint32(k_odd) ^ sub_swiz4) * 16
                        for rm_i in fx.range_constexpr(TM):
                            x_off = (
                                cur_b + (wave_m_row_base + rm_i * 16 + sub) * 64 + sw_o
                            )
                            xb = _load(_gep(lds_ptr, x_off), _vec(4, "i32"), 16)
                            dots[rm_i][tn_i] = _wmma_wx(w_odd, xb, dots[rm_i][tn_i])
                        fx.rocdl.sched_barrier(0)

                fx.rocdl.sched_barrier(0)

                # At s == 2, issue group factors (SMEM) + sx (VMEM) ahead of s == 3.
                if fx.const_expr(s == 2):
                    f_off = g_u * 64
                    ws_cur = [
                        _load(_gep(ws_ptrs[t], f_off), _vec(8, "i32"), 32)
                        for t in fx.range_constexpr(TN)
                    ]
                    of_cur = [
                        _load(_gep(off_ptrs[t], f_off), _vec(8, "i32"), 32)
                        for t in fx.range_constexpr(TN)
                    ]
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[r], g_u * 4, 0)
                        for r in fx.range_constexpr(TM)
                    ]

                # Issue prefetch for stage (s + 2) BEFORE committing pending (s + 1)!
                # VMEM FIFO now holds [x_pend, w_pend, x_next, w_next], so committing
                # x_pend/w_pend emits `s_waitcnt vmcnt(N_next > 0)` — ZERO vmcnt(0)!
                if fx.const_expr(s < 2):
                    x_n, w_n = fetch_stage(g_u, s + 2)
                else:
                    x_n, w_n = fetch_stage(g_nxt, s - 2)

                fx.rocdl.sched_barrier(0)
                commit_stage(fx.Uint32(nxt_b), x_pend, w_pend)
                _save_v4_list(x_q, 0, x_n)
                _save_v4_list(w_q, 0, w_n)
                _lds_barrier()

            # End-of-group exact FP32 dequant + segmented reduction!
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in fx.range_constexpr(TM)
            ]
            for tn_i in fx.range_constexpr(TN):
                for v in fx.range_constexpr(8):
                    w_sc = _select_f16_pair(ws_cur[tn_i], v, odd)
                    z_of = _select_f16_pair(of_cur[tn_i], v, odd)
                    for rm_i in fx.range_constexpr(TM):
                        dot_f = fx.Float32(
                            llvm.sitofp(_ty("f32"), _at(dots[rm_i][tn_i], v))
                        )
                        val = _fma(z_of, sx_f[rm_i], dot_f)
                        cell = (rm_i * TN + tn_i) * 8 + v
                        part[cell] = _fma(w_sc, val, fx.Float32(part[cell]))

            if fx.const_expr(len(ends) > 1):
                if fx.const_expr(SPILL_TOTAL_LDS):
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + cell * 128),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + cell * 128),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_lds_base + cell * 128),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0)
                else:
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            total[cell] = fx.Float32(part[cell])
                            part[cell] = fx.Float32(0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                    part[cell]
                                )
                                part[cell] = fx.Float32(0)

        # Coalesced 16-byte BF16 epilogue via union LDS (one 16x16 tile/wave).
        # If SPILL_TOTAL_LDS, read final total into `part` BEFORE overwriting LDS!
        if fx.const_expr(SPILL_TOTAL_LDS):
            for cell in fx.range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + cell * 128), _ty("f32"), 4)
                )
            _lds_barrier()
            result = part
        else:
            result = total if len(ends) > 1 else part

        wave_ep_base = wave * 512
        ep_row = lane >> 1
        ep_hc = lane & 1
        row_stride_b = n_u * 2
        for rm_i in fx.range_constexpr(TM):
            r_base = row0 + (wave_m * TM + rm_i) * 16
            xs_v = fx.Float32(
                _load(_gep(xs_base_c, _min(r_base + sub, last_row) * 4), _ty("f32"), 4)
            )
            for tn_i in fx.range_constexpr(TN):
                row_lds = wave_ep_base + sub * 32
                for v in fx.range_constexpr(8):
                    cell = (rm_i * TN + tn_i) * 8 + v
                    val = fx.Float32(result[cell]) * xs_v
                    bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                    )
                _lds_barrier()
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * 32 + ep_hc * 16),
                    _vec(4, "i32"),
                    16,
                )
                out_row = r_base + ep_row
                if (out_row < m_u) & tile_oks[tn_i]:
                    col_byte = (out_tiles[tn_i] * 16 + ep_hc * 8) * 2
                    _buf_store_v4(
                        v4_bf16, y_rsrc, out_row * row_stride_b + col_byte, fx.Int32(0)
                    )
                _lds_barrier()

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n, blocks_m, blocks_n).launch(
            grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def xtx_prefill_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: XtxPrefillConfig | None = None,
) -> torch.Tensor:
    """Launch 96-CU gfx1100 large-M (M >= 64) 2D wave-tiled pipelined W4A8."""
    (m, k), n = qx.shape, ws.shape[0]
    if config is None:
        config = pick_xtx_prefill(m, n, k)
        assert config is not None, f"xtx_prefill_w4a8 unsupported M={m}"
    seg_parts = _seg_parts_for_n(n)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    blocks_m = (m + config.bm - 1) // config.bm
    blocks_n = (n + config.bn - 1) // config.bn
    grid_total = blocks_m * blocks_n
    launch = _get_xtx_prefill_launcher(
        k,
        config.bm,
        config.bn,
        config.waves_m,
        config.waves_n,
        seg_parts,
        config.w_hint,
        config.swizzle_m,
    )
    key = (
        "xtx_prefill",
        qx.device,
        k,
        config.bm,
        config.bn,
        config.waves_m,
        config.waves_n,
        seg_parts,
        config.w_hint,
        config.swizzle_m,
    )
    _run_xtx(
        key,
        launch,
        (qx, xs, sx, qw, ws, off, y),
        (m, n, blocks_m, blocks_n, grid_total, _stream(qx)),
    )
    return y


# ===========================================================================
# Deliverable 3: Software-Pipelined Fused gate_up W4A8 + SwiGLU + Exact Quant
# ===========================================================================


def _get_xtx_pipelined_swiglu_launcher(
    k: int,
    waves_n: int,
    seg_parts: int,
    single_round: bool,
    w_hint: int,
):
    """K2 software-pipelined gate+up W4A8 + exact BF16 SwiGLU + tile row-peaks.

    Uses double-buffered XOR-swizzled activation LDS (`8192 B` for R=16) shared
    across BOTH gate and up 16-col tiles + rolling next-group weight prefetch
    (0 `vmcnt(0)` in K-loop) + coalesced `buffer_store_b128` BF16 `h_out` +
    single-shuffle (`shuffle_xor(16)`) per-row peak reduction!
    """
    key = ("xtx_swiglu", k, waves_n, seg_parts, single_round, w_hint)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16
    THREADS = 32 * waves_n
    N_X_CHUNKS = R * 16  # 256 uint4 chunks per K=256 group
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    SX_BUF_BYTES = R * 256  # 4096 B
    EP_BF16_BYTES = waves_n * R * 32  # waves_n * 512 B
    EP_PEAK_OFF = EP_BF16_BYTES
    EP_TOTAL_BYTES = EP_BF16_BYTES + waves_n * R * 4
    LDS_BYTES = max(2 * SX_BUF_BYTES, EP_TOTAL_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"xtx_k2_swiglu_k{k}_m16_bn{16 * waves_n}_w{waves_n}"
        f"_s{seg_parts}_sr{int(single_round)}_h{w_hint}"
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        h_rsrc = _buf_rsrc(h_out)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))
        peaks_base = _base(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        gn_u = fx.Uint32(_raw(grid_n))
        half_n = n_u >> 1
        half_tiles16 = half_n >> 4
        half_tiles32 = half_n >> 5
        last_row = m_u - 1

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave_n = _uniform(tid >> 5)

        bn_idx = fx.Uint32(fx.block_idx.x)
        raw_t16 = bn_idx * waves_n + wave_n
        tile_ok = raw_t16 < half_tiles16
        g_tile16 = _min(raw_t16, half_tiles16 - 1)
        g_strip32 = g_tile16 >> 1
        sub16 = g_tile16 & 1
        u_strip32 = g_strip32 + half_tiles32
        row0 = fx.Uint32(fx.block_idx.y) * R

        gw_soff_base = g_strip32 * (16 * k) + sub16 * 256
        uw_soff_base = u_strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16

        gf_base = g_strip32 * (groups * 64) + sub16 * 32
        uf_base = u_strip32 * (groups * 64) + sub16 * 32
        g_ws_ptr = _gep(ws_base_c, gf_base)
        g_of_ptr = _gep(off_base_c, gf_base)
        u_ws_ptr = _gep(ws_base_c, uf_base)
        u_of_ptr = _gep(off_base_c, uf_base)

        x_voffs = []
        x_lds_offs = []
        for it in fx.range_constexpr(X_ITERS):
            c_idx = tid + it * THREADS
            xr = c_idx >> 4
            xk = c_idx & 15
            src_r = _min(row0 + xr, last_row)
            x_voffs.append(src_r * k + xk * 16)
            swiz_k = xk ^ (xr & 7)
            x_lds_offs.append((xr * 16 + swiz_k) * 16)

        sx_voff = _min(row0 + sub, last_row) * (groups * 4)

        def fetch_x(g):
            soff = g * GROUP
            return [_buf_load_v4(qx_rsrc, vo, soff, 0) for vo in x_voffs]

        def commit_x(base_b, x_vecs):
            for it in fx.range_constexpr(X_ITERS):
                llvm.store(
                    x_vecs[it], _gep(lds_ptr, x_lds_offs[it] + base_b), alignment=16
                )

        def fetch_w_pair_p(g, p_const):
            g_off = g * 4096
            vo = w_voff + p_const * 1024
            gw = _buf_load_v4(qw_rsrc, vo, gw_soff_base + g_off, w_hint)
            uw = _buf_load_v4(qw_rsrc, vo, uw_soff_base + g_off, w_hint)
            return gw, uw

        def fetch_f_pair(g):
            off_b = g * 64
            return (
                _load(_gep(g_ws_ptr, off_b), _vec(8, "i32"), 32),
                _load(_gep(g_of_ptr, off_b), _vec(8, "i32"), 32),
                _load(_gep(u_ws_ptr, off_b), _vec(8, "i32"), 32),
                _load(_gep(u_of_ptr, off_b), _vec(8, "i32"), 32),
            )

        g_part = fx.make_rmem_tensor(8, fx.Float32)
        u_part = fx.make_rmem_tensor(8, fx.Float32)
        g_total = fx.make_rmem_tensor(8, fx.Float32)
        u_total = fx.make_rmem_tensor(8, fx.Float32)
        g_part.fill(0)
        u_part.fill(0)
        g_total.fill(0)
        u_total.fill(0)

        # Sub-step (K64) weight prefetch queue: ONLY 8 VGPRs total (4 gate + 4 up)
        # and ZERO double-buffered SMEM factors -> ~92 VGPRs, ~64 SGPRs, 0/0 spills!
        g_last = fx.Uint32(groups - 1)
        gw_q = fx.make_rmem_tensor(4, fx.Int32)
        uw_q = fx.make_rmem_tensor(4, fx.Int32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)
        sx_q = fx.make_rmem_tensor(1, fx.Int32)

        x0 = fetch_x(fx.Uint32(0))
        gw0, uw0 = fetch_w_pair_p(fx.Uint32(0), 0)
        _save_v4_list(gw_q, 0, [gw0])
        _save_v4_list(uw_q, 0, [uw0])
        sx_q[0] = fx.Int32(_buf_load_i32(sx_rsrc, sx_voff, fx.Uint32(0), 0))
        commit_x(fx.Uint32(0), x0)
        _save_v4_list(x_q, 0, fetch_x(_min(fx.Uint32(1), g_last)))
        _lds_barrier()

        sub_swiz = sub & 7
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * SX_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * SX_BUF_BYTES
            g_nxt = _min(g_u + 1, g_last)

            sx_cur = _raw(fx.Int32(sx_q[0]))
            x_pending = _load_v4_list(x_q, 0, X_ITERS)

            # Issue current group's SMEM factors (hides behind all 32 WMMAs!)
            # and next group's sx (hides behind all 32 WMMAs!).
            gws_cur, gof_cur, uws_cur, uof_cur = fetch_f_pair(g_u)
            sx_q[0] = fx.Int32(_buf_load_i32(sx_rsrc, sx_voff, g_nxt * 4, 0))

            g_dots = _zeros_v8_i32()
            u_dots = _zeros_v8_i32()
            for p in fx.range_constexpr(4):
                g_pair = _load_v4_list(gw_q, 0, 1)[0]
                u_pair = _load_v4_list(uw_q, 0, 1)[0]
                # Issue next K64 sub-step's gate+up weights BEFORE these 8 WMMAs!
                if fx.const_expr(p < 3):
                    gw_n, uw_n = fetch_w_pair_p(g_u, p + 1)
                else:
                    gw_n, uw_n = fetch_w_pair_p(g_nxt, 0)
                fx.rocdl.sched_barrier(0)
                for h in fx.range_constexpr(2):
                    k_even = 4 * p + h
                    sw_e = (fx.Uint32(k_even & 7) ^ sub_swiz) * 16
                    hi_e = 128 if (k_even & 8) else 0
                    xb_e = _load(
                        _gep(_gep(lds_ptr, sub * 256 + sw_e + buf_b), hi_e),
                        _vec(4, "i32"),
                        16,
                    )
                    gm0, gm1 = _at(g_pair, 2 * h), _at(g_pair, 2 * h + 1)
                    go0, go1 = _permlanex16_i32(gm0), _permlanex16_i32(gm1)
                    gw_e = _unpack_2words(
                        llvm.select(is_half0, gm0, go0),
                        llvm.select(is_half0, gm1, go1),
                    )
                    g_dots = _wmma_wx(gw_e, xb_e, g_dots)

                    um0, um1 = _at(u_pair, 2 * h), _at(u_pair, 2 * h + 1)
                    uo0, uo1 = _permlanex16_i32(um0), _permlanex16_i32(um1)
                    uw_e = _unpack_2words(
                        llvm.select(is_half0, um0, uo0),
                        llvm.select(is_half0, um1, uo1),
                    )
                    u_dots = _wmma_wx(uw_e, xb_e, u_dots)

                    k_odd = 4 * p + 2 + h
                    sw_o = (fx.Uint32(k_odd & 7) ^ sub_swiz) * 16
                    hi_o = 128 if (k_odd & 8) else 0
                    xb_o = _load(
                        _gep(_gep(lds_ptr, sub * 256 + sw_o + buf_b), hi_o),
                        _vec(4, "i32"),
                        16,
                    )
                    gw_o = _unpack_2words(
                        llvm.select(is_half0, go0, gm0),
                        llvm.select(is_half0, go1, gm1),
                    )
                    g_dots = _wmma_wx(gw_o, xb_o, g_dots)
                    uw_o = _unpack_2words(
                        llvm.select(is_half0, uo0, um0),
                        llvm.select(is_half0, uo1, um1),
                    )
                    u_dots = _wmma_wx(uw_o, xb_o, u_dots)
                fx.rocdl.sched_barrier(0)
                _save_v4_list(gw_q, 0, [gw_n])
                _save_v4_list(uw_q, 0, [uw_n])

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for v in fx.range_constexpr(8):
                gw_sc = _select_f16_pair(gws_cur, v, odd)
                gz_of = _select_f16_pair(gof_cur, v, odd)
                g_val = _fma(
                    gz_of, sx_f, fx.Float32(llvm.sitofp(_ty("f32"), _at(g_dots, v)))
                )
                g_part[v] = _fma(gw_sc, g_val, fx.Float32(g_part[v]))

                uw_sc = _select_f16_pair(uws_cur, v, odd)
                uz_of = _select_f16_pair(uof_cur, v, odd)
                u_val = _fma(
                    uz_of, sx_f, fx.Float32(llvm.sitofp(_ty("f32"), _at(u_dots, v)))
                )
                u_part[v] = _fma(uw_sc, u_val, fx.Float32(u_part[v]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(8):
                        g_total[cell] = fx.Float32(g_part[cell])
                        u_total[cell] = fx.Float32(u_part[cell])
                        g_part[cell] = fx.Float32(0)
                        u_part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(8):
                            g_total[cell] = fx.Float32(g_total[cell]) + fx.Float32(
                                g_part[cell]
                            )
                            u_total[cell] = fx.Float32(u_total[cell]) + fx.Float32(
                                u_part[cell]
                            )
                            g_part[cell] = fx.Float32(0)
                            u_part[cell] = fx.Float32(0)

            commit_x(nxt_b, x_pending)
            _save_v4_list(x_q, 0, fetch_x(_min(g_u + 2, g_last)))
            _lds_barrier()

        # Epilogue: exact BF16 SwiGLU + coalesced h_out store + 1-shuffle row peak!
        g_res = g_total if len(ends) > 1 else g_part
        u_res = u_total if len(ends) > 1 else u_part
        xs_v = fx.Float32(
            _load(_gep(xs_base_c, _min(row0 + sub, last_row) * 4), _ty("f32"), 4)
        )
        wave_lds_base = wave_n * 512
        row_lds = wave_lds_base + sub * 32
        row_peak = fx.Float32(0.0)
        for v in fx.range_constexpr(8):
            g_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(g_res[v]) * xs_v)))
            u_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(u_res[v]) * xs_v)))
            exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf16)))
            act = g_bf16 / (fx.Float32(1.0) + exp_v)
            if fx.const_expr(not single_round):
                act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
            h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf16))
            h_f32 = _f32(h_raw)
            col_in_tile = fx.Uint32(2 * v) + half
            llvm.store(h_raw, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2)
            row_peak = fx.Float32(
                llvm.intr_maxnum(_raw(row_peak), llvm.intr_fabs(_raw(h_f32)))
            )

        # Lane `sub` and lane `sub + 16` own the SAME row `sub` (even vs odd cols):
        # ONE single shuffle_xor(16) completes the 16-column row-peak reduction!
        peer_p = fx.gpu.shuffle_xor(row_peak, 16, 32)
        row_peak = fx.Float32(llvm.intr_maxnum(_raw(row_peak), _raw(peer_p)))
        row_peak = fx.Float32(
            llvm.select(_raw(tile_ok), _raw(row_peak), _raw(fx.Float32(0.0)))
        )
        if half == 0:
            llvm.store(
                _raw(row_peak),
                _gep(lds_ptr, EP_PEAK_OFF + (wave_n * 16 + sub) * 4),
                alignment=4,
            )
        _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        out_row = row0 + ep_row
        v4_bf16 = _load(
            _gep(lds_ptr, wave_lds_base + ep_row * 32 + ep_hc * 16), _vec(4, "i32"), 16
        )
        if (out_row < m_u) & tile_ok:
            _buf_store_v4(
                v4_bf16,
                h_rsrc,
                out_row * (half_n * 2) + (g_tile16 * 16 + ep_hc * 8) * 2,
                fx.Int32(0),
            )
        if (wave_n == 0) & (half == 0):
            p_acc = fx.Float32(
                _load(_gep(lds_ptr, EP_PEAK_OFF + sub * 4), _ty("f32"), 4)
            )
            for wn_j in fx.range_constexpr(1, waves_n):
                p_other = fx.Float32(
                    _load(
                        _gep(lds_ptr, EP_PEAK_OFF + (wn_j * 16 + sub) * 4),
                        _ty("f32"),
                        4,
                    )
                )
                p_acc = fx.Float32(llvm.intr_maxnum(_raw(p_acc), _raw(p_other)))
            pk_row = row0 + sub
            if pk_row < m_u:
                llvm.store(
                    _raw(p_acc),
                    _gep(peaks_base, (pk_row * gn_u + bn_idx) * 4),
                    alignment=4,
                )

    @flyc.jit
    def _launch(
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
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


@flyc.kernel(name="xtx_k2_reduce_row_peaks", known_block_size=[32, 1, 1])
def _xtx_reduce_row_peaks(
    tile_peaks,
    row_peaks,
    peak_tiles: fx.Constexpr,
):
    """Single-wave32 per-row tile-peak reducer (`[M, T] -> [M, 1]` FP32)."""
    row = fx.Uint32(fx.block_idx.x)
    lane = fx.Uint32(fx.thread_idx.x)
    vec4 = peak_tiles % 4 == 0
    peaks_row = _gep(_base(tile_peaks), row * (peak_tiles * 4))
    p_loads = []
    if fx.const_expr(vec4):
        n_v4 = peak_tiles // 4
        p_iters = fx.ceildiv(n_v4, 32).value
        for it in fx.range_constexpr(p_iters):
            idx = fx.Uint32(it * 32) + lane
            if fx.const_expr((it + 1) * 32 <= n_v4):
                p_loads.append(
                    (True, _load(_gep(peaks_row, idx * 16), _vec(4, "f32"), 4))
                )
            else:
                idx_safe = _min(idx, fx.Uint32(n_v4 - 1))
                p_loads.append(
                    (
                        idx < n_v4,
                        _load(_gep(peaks_row, idx_safe * 16), _vec(4, "f32"), 4),
                    )
                )
    else:
        p_iters = fx.ceildiv(peak_tiles, 32).value
        for it in fx.range_constexpr(p_iters):
            idx = fx.Uint32(it * 32) + lane
            if fx.const_expr((it + 1) * 32 <= peak_tiles):
                p_loads.append((True, _load(_gep(peaks_row, idx * 4), _ty("f32"), 4)))
            else:
                idx_safe = _min(idx, fx.Uint32(peak_tiles - 1))
                p_loads.append(
                    (
                        idx < peak_tiles,
                        _load(_gep(peaks_row, idx_safe * 4), _ty("f32"), 4),
                    )
                )

    peak = fx.Float32(0.0)
    if fx.const_expr(vec4):
        for cond, v4 in p_loads:
            local_p = fx.Float32(0.0)
            for e in fx.range_constexpr(4):
                local_p = fx.Float32(llvm.intr_maxnum(_raw(local_p), _at(v4, e)))
            if not isinstance(cond, bool):
                local_p = fx.Float32(
                    llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                )
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))
    else:
        for cond, val in p_loads:
            local_p = fx.Float32(val)
            if not isinstance(cond, bool):
                local_p = fx.Float32(
                    llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                )
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))

    for shift in fx.range_constexpr(5):
        peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
        peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(peer)))

    if lane == 0:
        llvm.store(_raw(peak), _gep(_base(row_peaks), row * 4), alignment=4)


@flyc.jit
def _launch_xtx_reduce_row_peaks(
    tile_peaks,
    row_peaks,
    m: fx.Int32,
    peak_tiles: fx.Constexpr,
    stream: fx.Stream,
):
    _xtx_reduce_row_peaks(tile_peaks, row_peaks, peak_tiles).launch(
        grid=(m, 1, 1), block=(32, 1, 1), stream=stream
    )


@flyc.kernel(name="xtx_k2_peak_act_quant", known_block_size=[32, 1, 1])
def _xtx_peak_act_quant(
    h,
    peaks,
    qx,
    xs,
    sx,
    k: fx.Constexpr,
    peak_tiles: fx.Constexpr,
    GROUPS_PER_WG: fx.Constexpr,
):
    """Single-wave32 multi-WG exact INT8 quantizer using precomputed peaks.

    Supports both local tile peaks (`peak_tiles == T`) and TP2 global gathered
    rank peaks (`peak_tiles == 2`, scalar 0-shuffle fast path). Uses exact
    IEEE-754 FP32 division (`v / scale`) + `rint` (never reciprocal multiply).
    """
    groups = k // GROUP
    wg_g = fx.Uint32(fx.block_idx.x)
    row = fx.Uint32(fx.block_idx.y)
    lane = fx.Uint32(fx.thread_idx.x)

    h_chunks = []
    for j in fx.range_constexpr(GROUPS_PER_WG):
        g = wg_g * GROUPS_PER_WG + j
        if fx.const_expr(groups % GROUPS_PER_WG == 0):
            g_safe = g
        else:
            g_safe = _min(g, fx.Uint32(groups - 1))
        h_chunks.append(
            _load(
                _gep(_base(h), (row * k + g_safe * GROUP + lane * 8) * 2),
                _vec(8, "bf16"),
                2,
            )
        )

    if fx.const_expr(peak_tiles == 2):
        peaks_c = _constant_space(_base(peaks))
        p0 = _load(_gep(peaks_c, row * 8), _ty("f32"), 4)
        p1 = _load(_gep(peaks_c, row * 8 + 4), _ty("f32"), 4)
        peak = fx.Float32(llvm.intr_maxnum(p0, p1))
    else:
        vec4 = peak_tiles % 4 == 0
        peaks_row = _gep(_base(peaks), row * (peak_tiles * 4))
        p_loads = []
        if fx.const_expr(vec4):
            n_v4 = peak_tiles // 4
            p_iters = fx.ceildiv(n_v4, 32).value
            for it in fx.range_constexpr(p_iters):
                idx = fx.Uint32(it * 32) + lane
                if fx.const_expr((it + 1) * 32 <= n_v4):
                    p_loads.append(
                        (True, _load(_gep(peaks_row, idx * 16), _vec(4, "f32"), 4))
                    )
                else:
                    idx_safe = _min(idx, fx.Uint32(n_v4 - 1))
                    p_loads.append(
                        (
                            idx < n_v4,
                            _load(_gep(peaks_row, idx_safe * 16), _vec(4, "f32"), 4),
                        )
                    )
        else:
            p_iters = fx.ceildiv(peak_tiles, 32).value
            for it in fx.range_constexpr(p_iters):
                idx = fx.Uint32(it * 32) + lane
                if fx.const_expr((it + 1) * 32 <= peak_tiles):
                    p_loads.append(
                        (True, _load(_gep(peaks_row, idx * 4), _ty("f32"), 4))
                    )
                else:
                    idx_safe = _min(idx, fx.Uint32(peak_tiles - 1))
                    p_loads.append(
                        (
                            idx < peak_tiles,
                            _load(_gep(peaks_row, idx_safe * 4), _ty("f32"), 4),
                        )
                    )

        peak = fx.Float32(0.0)
        if fx.const_expr(vec4):
            for cond, v4 in p_loads:
                local_p = fx.Float32(0.0)
                for e in fx.range_constexpr(4):
                    local_p = fx.Float32(llvm.intr_maxnum(_raw(local_p), _at(v4, e)))
                if not isinstance(cond, bool):
                    local_p = fx.Float32(
                        llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                    )
                peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))
        else:
            for cond, val in p_loads:
                local_p = fx.Float32(val)
                if not isinstance(cond, bool):
                    local_p = fx.Float32(
                        llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                    )
                peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))

        for shift in fx.range_constexpr(5):
            peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(peer)))

    scale = fx.Float32(
        llvm.intr_maxnum(_raw(peak / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24)))
    )
    scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
    if (wg_g == 0) & (lane == 0):
        llvm.store(_raw(scale), _gep(_base(xs), row * 4), alignment=4)

    for j in fx.range_constexpr(GROUPS_PER_WG):
        g = wg_g * GROUPS_PER_WG + j

        def _quant_group(hv, grp):
            total = fx.Int32(0)
            words = []
            for e in fx.range_constexpr(8):
                v = _f32(_at(hv, e))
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
            llvm.store(
                packed, _gep(_base(qx), row * k + grp * GROUP + lane * 8), alignment=4
            )
            for shift in fx.range_constexpr(5):
                total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
            if lane == 0:
                llvm.store(
                    _raw(total), _gep(_base(sx), (row * groups + grp) * 4), alignment=4
                )

        if fx.const_expr(groups % GROUPS_PER_WG == 0):
            _quant_group(h_chunks[j], g)
        else:
            if g < groups:
                _quant_group(h_chunks[j], g)


@flyc.jit
def _launch_xtx_peak_act_quant(
    h,
    peaks,
    qx,
    xs,
    sx,
    m: fx.Int32,
    k: fx.Constexpr,
    peak_tiles: fx.Constexpr,
    GROUPS_PER_WG: fx.Constexpr,
    stream: fx.Stream,
):
    n_blocks = fx.ceildiv(k // GROUP, GROUPS_PER_WG).value
    _xtx_peak_act_quant(h, peaks, qx, xs, sx, k, peak_tiles, GROUPS_PER_WG).launch(
        grid=(n_blocks, m, 1), block=(32, 1, 1), stream=stream
    )


def xtx_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    waves_n: int = 4,
    w_hint: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of K2 pipelined fused SwiGLU -> (h_out [M, N/2], tile_peaks [M, T])."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    half_tiles16 = half_n // 16
    grid_n = (half_tiles16 + waves_n - 1) // waves_n
    grid_m = (m + 15) // 16
    seg_parts = _seg_parts_for_n(n)
    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    peaks = torch.empty((m, grid_n), dtype=torch.float32, device=qx.device)
    launch = _get_xtx_pipelined_swiglu_launcher(
        k, waves_n, seg_parts, bool(single_round), w_hint
    )
    key = (
        "xtx_swiglu",
        qx.device,
        k,
        waves_n,
        seg_parts,
        bool(single_round),
        w_hint,
    )
    _run_xtx(
        key,
        launch,
        (qx, xs, sx, qw, ws, off, h_out, peaks),
        (m, n, grid_n, grid_m, _stream(qx)),
    )
    return h_out, peaks


def xtx_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, peak_tiles = tile_peaks.shape
    row_peaks = torch.empty((m, 1), dtype=torch.float32, device=tile_peaks.device)
    key = ("xtx_reduce_row_peaks", tile_peaks.device, peak_tiles)
    _run_xtx(
        key,
        _launch_xtx_reduce_row_peaks,
        (tile_peaks, row_peaks),
        (m, peak_tiles, _stream(tile_peaks)),
        dynamic_all=False,
        dynamic_idxs=(0, 1),
    )
    return row_peaks


def xtx_peak_act_quant(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    groups_per_wg: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = h_out.shape
    peak_tiles = peaks.shape[1]
    groups = k // GROUP
    if groups_per_wg is None:
        groups_per_wg = 2 if (groups >= 64 and groups % 2 == 0) else 1
    qx = torch.empty((m, k), dtype=torch.int8, device=h_out.device)
    xs = torch.empty((m,), dtype=torch.float32, device=h_out.device)
    sx = torch.empty((m, groups), dtype=torch.int32, device=h_out.device)
    h_out = h_out.as_strided((m, k), (k, 1))
    key = ("xtx_peak_act_quant", h_out.device, k, peak_tiles, groups_per_wg)
    _run_xtx(
        key,
        _launch_xtx_peak_act_quant,
        (h_out, peaks, qx, xs, sx),
        (m, k, peak_tiles, groups_per_wg, _stream(h_out)),
        dynamic_all=False,
        dynamic_idxs=(0, 1, 2, 3, 4),
    )
    return qx, xs, sx


def xtx_w4a8_swiglu_quant(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """K2 software-pipelined fused W4A8 gate+up + BF16 SwiGLU + exact INT8 quant.

    Matches unfused `w4a8 + silu_input(parallel=parallel, single_round=single_round)`
    with `diff_bytes == 0` for BOTH `parallel=False` (per-card local peak, zero
    52x all_gather overhead) and `parallel=True` (TP2 global shared peak gather
    `[M, 1] -> [M, 2]`).
    """
    (m, _), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    if m < 2 or m > 32 or n % (2 * GROUP) != 0:
        from . import int4_rdna3
        from .fuse_mlp import fused_silu_and_mul_int8_quant

        gate_up = int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)
        return tuple(
            fused_silu_and_mul_int8_quant(
                gate_up, "flydsl", parallel=parallel, single_round=single_round
            )
        )
    h_out, tile_peaks = xtx_swiglu_peaks(
        qx, xs, sx, qw, ws, off, single_round=single_round
    )
    if parallel:
        if peak_gather is None and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
            from .rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_reduce_peak_quant,
            )

            fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
            if fused_res is not None:
                return fused_res
        local_peaks = xtx_reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"XTX TP2 fused SwiGLU requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return xtx_peak_act_quant(h_out, global_peaks)
    return xtx_peak_act_quant(h_out, tile_peaks)


def warm_up_xtx(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    pipelined_small: bool = False,
    pipelined_prefill: bool = False,
) -> None:
    """Precompile reachable 96-CU gfx1100 W4A8 kernels for (N, K) -> 0 late JIT."""
    from . import int4_rdna3_kernels as base_k

    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    ms: list[int] = []
    if pipelined_small:
        ms.extend((1, 16, 32))
    if pipelined_prefill:
        ms.extend((64, 256))
    for m in ms:
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        qx, xs, sx = base_k.act_quant(x)
        if m <= 32:
            xtx_pipelined_w4a8(qx, xs, sx, qw, ws, off)
        else:
            xtx_prefill_w4a8(qx, xs, sx, qw, ws, off)


def warm_up_xtx_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_rounds: tuple[bool, ...] = (False, True),
    warm_parallel_both: bool = True,
) -> None:
    """Precompile K2 fused SwiGLU + both local-peak and global-peak quant paths."""
    from . import int4_rdna3_kernels as base_k

    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    device = qw.device
    m = 16
    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    qx, xs, sx = base_k.act_quant(x)
    for sr in single_rounds:
        h_out, tile_peaks = xtx_swiglu_peaks(qx, xs, sx, qw, ws, off, single_round=sr)
        xtx_peak_act_quant(h_out, tile_peaks)
        if warm_parallel_both:
            xtx_reduce_row_peaks(tile_peaks)
            dummy_global = torch.zeros((m, 2), dtype=torch.float32, device=device)
            xtx_peak_act_quant(h_out, dummy_global)
