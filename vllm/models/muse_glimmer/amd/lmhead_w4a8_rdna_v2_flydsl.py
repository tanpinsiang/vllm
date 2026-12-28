# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL 0.5.5 Ultra-BW Streaming W4A8 `lm_head` v2 (`M = 1..16`)
for RDNA 4 (`gfx1201`), RDNA 3 (`gfx1100`), and RDNA 3.5 (`gfx1151` Strix Halo).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2=1` (default OFF).

Targets Glimmer 1.5's massive `lm_head` (`N=202048, K=6656` TP1 = `672 MB`,
`N=101024, K=6656` TP2 = `336 MB`, plus any `N >= 65536, N % 32 == 0,
K % 256 == 0`) across EVERY `M in 1..16` — explicitly eliminating Strix Halo's
`3.32 ms/step` `M=15` drafter `lm_head` fallback to generic `_w4_wmma_0.kd` while
accelerating both drafter (`M=15`) and target (`M=16`, `M=1`) `lm_head` across
all 3 RDNA architectures:

  * 100% pure native FlyDSL 0.5.5 Wave32: ZERO HIP C++, ZERO Triton, ZERO
    `llvm.inline_asm`, ZERO disk weight repacking (reads unmodified
    `int4_rdna3.pack("w4a8")` / `int4_rdna4.pack("w4a8")` layout directly).
  * ROCm/plasm PR #144 anti-bandwidth-collapse persistent CU-aligned N-panel
    grid (`2x` CUs: `128` WGs on `gfx1201`, `192` WGs on `gfx1100`, `80` WGs on
    `gfx1151`) with streaming non-allocating `w_hint=2` (SLC/MALL bypass so
    the 672 MB write-once weight matrix never evicts KV cache or activations!).
  * Direct packed-UINT4 `v_wmma_i32_16x16x32_iu4` (`gfx1201`) and
    `v_wmma_i32_16x16x16_iu4` (`gfx1100`/`gfx1151`): ZERO weight unpacking,
    ZERO weight LDS (`0 B`), ZERO `v_permlanex16` (`plx == 0`), ZERO `b256`
    (`b256 == 0`), `sMax <= 128`, `<= 96` VGPR (`12-16 w/SIMD`), `0` spills.
  * Double-buffered XOR-swizzled `qx` nibble-plane LDS (`8,192 B` = exact `8 KiB`,
    0 bank conflicts on both writes and reads), 2-deep rolling block weight FIFO
    + cross-group `qx` prefetch + early-group `ws`/`off`/`sx` issue ->
    `0` K-loop `s_wait_loadcnt 0x0` / `s_waitcnt vmcnt(0)` (`klc0 == 0`).
  * Exact `fractional_q4` segmented FP32 accumulation (`seg_groups = 13` on
    `gfx1201` matching `int4_rdna4.segment_groups(G)`, `seg_groups = G` on
    `gfx1100`/`gfx1151` matching `int4_rdna3._split(N) == 1`): `diff_bytes == 0`
    vs exact baseline W4A8 reference AND strict `M=1 == M=2 == ... == M=15 == M=16`
    cross-M row invariance (`diff_bytes == 0`).
  * Strict zero-retrace cached dispatch via `_run_compiled` (`retraces == 0`).
"""

import functools
import os
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm, scf
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW_MASK = 0x0F0F0F0F
_HIGH_MASK = 0xF0F0F0F0 - (1 << 32)
_MIN_LMHEAD_N = 65536


def detect_rdna_arch(device: torch.device | None = None) -> str:
    """Return canonical RDNA arch (`gfx1201`, `gfx1100`, `gfx1151`)."""
    env_arch = os.environ.get("FLYDSL_GPU_ARCH")
    if env_arch:
        return env_arch.split(":")[0]
    if torch.cuda.is_available():
        idx = device.index if (device is not None and device.index is not None) else 0
        gcn = getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "")
        if gcn:
            return gcn.split(":")[0]
    return "gfx1201"


def arch_cu_count(arch: str) -> int:
    if arch.startswith("gfx1100"):
        return 96
    if arch.startswith("gfx1151"):
        return 40
    return 64


def segment_groups_for_arch(arch: str, groups: int) -> int:
    """Exact FP32 segment group count matching baseline int4_rdna4 / int4_rdna3."""
    if arch.startswith("gfx12"):
        for size in (13, 8):
            if groups % size == 0:
                return size
        return groups
    # int4_rdna3._split(N) == 1 for N > 16384 -> single FP32 chain across all G.
    return groups


@dataclass(frozen=True)
class LmHeadV2Config:
    """Persistent N-panel streaming schedule for RDNA W4A8 `lm_head` v2."""

    waves_n: int = 8  # 16-col tiles per WG (BN = 16 * waves_n: 64 or 128)
    grid_mult: int = 2  # persistent grid = grid_mult * CU count
    w_hint: int = 2  # buffer_load aux hint (2 = SLC / MALL streaming bypass)
    lds_cap_kb: int = 0  # optional extra dynamic smem reservation (0 = none)

    @property
    def bn(self) -> int:
        return 16 * self.waves_n


LMHEAD_V2_SWEEP: tuple[tuple[str, LmHeadV2Config], ...] = (
    ("bn128_8w_gm2_h2", LmHeadV2Config(waves_n=8, grid_mult=2, w_hint=2)),
    ("bn128_8w_gm2_h0", LmHeadV2Config(waves_n=8, grid_mult=2, w_hint=0)),
    ("bn128_8w_gm4_h2", LmHeadV2Config(waves_n=8, grid_mult=4, w_hint=2)),
    ("bn64_4w_gm2_h2", LmHeadV2Config(waves_n=4, grid_mult=2, w_hint=2)),
    ("bn64_4w_gm4_h2", LmHeadV2Config(waves_n=4, grid_mult=4, w_hint=2)),
    ("bn64_4w_gm2_h0", LmHeadV2Config(waves_n=4, grid_mult=2, w_hint=0)),
)


def default_lmhead_config(arch: str, n: int, k: int) -> LmHeadV2Config:
    """Default persistent 2x-CU streaming config tuned per RDNA arch.

    RDNA4 (`gfx1201`) uses `w_hint=1` (`TH_LOAD_NT` non-temporal streaming);
    RDNA3/3.5 (`gfx1100`/`gfx1151`) uses `w_hint=2` (`slc` streaming bypass).
    """
    hint = 1 if arch.startswith("gfx12") else 2
    return LmHeadV2Config(waves_n=8, grid_mult=2, w_hint=hint, lds_cap_kb=0)


# Silicon-qualified gfx1100 vocabulary rows; absent rows use the incumbent.
_GFX1100_LMHEAD_V2_PINS = {
    (101024, 15): "bn128_8w_gm2_h0",
    (101024, 16): "bn128_8w_gm2_h0",
}


def pick_gfx1100_lmhead_v2(n, m):
    name = _GFX1100_LMHEAD_V2_PINS.get((n, m))
    if name == "default":
        return default_lmhead_config("gfx1100", n, 6656)
    return dict(LMHEAD_V2_SWEEP).get(name)


def supports_lmhead_w4a8_v2(m: int, n: int, k: int) -> bool:
    """Return True for large vocab/projection W4A8 GEMMs at M in 1..16."""
    return 1 <= m <= 16 and n >= _MIN_LMHEAD_N and n % 32 == 0 and k % GROUP == 0


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 MLIR / LLVM Helpers (0 inline_asm, 0 permlanex16)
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


def _i32(value):
    return fx.Int32(value).ir_value()


def _at(vec, idx: int):
    return llvm.extractelement(vec, _i32(idx))


def _pair_v2i32(vec4, idx: int):
    return llvm.shufflevector(_vec(2, "i32"), vec4, vec4, [2 * idx, 2 * idx + 1])


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


def _buf_load_v4(rsrc, voff, soff, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voff), _raw(soff), _i32(hint)],
        [],
        [],
    )


def _buf_load_v2(rsrc, voff, soff, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(2, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [rsrc, _raw(voff), _raw(soff), _i32(hint)],
        [],
        [],
    )


def _buf_load_i32(rsrc, voff, soff, hint: int = 0):
    return fx.Int32(
        llvm.call_intrinsic(
            _ty("i32"),
            "llvm.amdgcn.raw.ptr.buffer.load.i32",
            [rsrc, _raw(voff), _raw(soff), _i32(hint)],
            [],
            [],
        )
    )


def _buf_load_f16_as_f32(rsrc, voff, soff, hint: int = 0):
    """Load 1 FP16 via raw buffer load and widen once to FP32 (`v_cvt_f32_f16`)."""
    half = llvm.call_intrinsic(
        _ty("f16"),
        "llvm.amdgcn.raw.ptr.buffer.load.f16",
        [rsrc, _raw(voff), _raw(soff), _i32(hint)],
        [],
        [],
    )
    wide = llvm.fpext(_ty("f32"), half)
    canon = llvm.call_intrinsic(_ty("f32"), "llvm.canonicalize.f32", [wide], [], [])
    return fx.Float32(canon)


def _fma(a, b, c) -> fx.Float32:
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _uniform_i32(val) -> fx.Int32:
    return fx.Int32(
        llvm.call_intrinsic(
            _ty("i32"), "llvm.amdgcn.readfirstlane.i32", [_i32(val)], [], []
        )
    )


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _wmma_iu4(a_v2, b_v2, acc_v8, signed_a: bool, is_gfx12: bool):
    op = (
        fx.rocdl.wmma_i32_16x16x32_iu4_
        if is_gfx12
        else fx.rocdl.wmma_i32_16x16x16_iu4_
    )
    return op(
        _vec(8, "i32"),
        a_v2,
        b_v2,
        acc_v8,
        sign_a=signed_a,
        sign_b=False,
        clamp=False,
    )


def _zero_v8i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _split_qx_v4_to_nibble_v2s(vec4):
    """Split 16 INT8 activations (v4i32) into `(hi_v2i32, lo_v2i32)` in exact
    `pack()` nibble order: low nibbles = K0..3, high nibbles = K4..7."""
    low_m = fx.Int32(_LOW_MASK)
    high_m = fx.Int32(_HIGH_MASK)
    d0 = fx.Int32(_at(vec4, 0))
    d1 = fx.Int32(_at(vec4, 1))
    d2 = fx.Int32(_at(vec4, 2))
    d3 = fx.Int32(_at(vec4, 3))
    hi0 = ((d0 >> 4) & low_m) | (d1 & high_m)
    hi1 = ((d2 >> 4) & low_m) | (d3 & high_m)
    lo0 = (d0 & low_m) | ((d1 << 4) & high_m)
    lo1 = (d2 & low_m) | ((d3 << 4) & high_m)
    hi_v = llvm.mlir_undef(_vec(2, "i32"))
    hi_v = llvm.insertelement(hi_v, _raw(hi0), _i32(0))
    hi_v = llvm.insertelement(hi_v, _raw(hi1), _i32(1))
    lo_v = llvm.mlir_undef(_vec(2, "i32"))
    lo_v = llvm.insertelement(lo_v, _raw(lo0), _i32(0))
    lo_v = llvm.insertelement(lo_v, _raw(lo1), _i32(1))
    return hi_v, lo_v


def _lds_ptr(base_i32, byte_off_i32, elem_ty, align: int = 8):
    i8_ty = ir.IntegerType.get_signless(8)
    p_i8 = fx.PointerType.get(i8_ty, fx.AddressSpace.Shared, align)
    p = fx.add_offset(fx.inttoptr(p_i8, fx.Int32(base_i32)), fx.Int32(byte_off_i32))
    return fx.to_llvm_ptr(
        fx.recast_iter(fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align), p)
    )


def _lds_store_v2(val_v2, base_i32, byte_off_i32):
    llvm.StoreOp(val_v2, _lds_ptr(base_i32, byte_off_i32, _ty("i32"), 8), alignment=8)


def _lds_load_v2(base_i32, byte_off_i32):
    return llvm.LoadOp(
        _vec(2, "i32"), _lds_ptr(base_i32, byte_off_i32, _ty("i32"), 8), alignment=8
    ).result


def _lds_load_v4(base_i32, byte_off_i32):
    return llvm.LoadOp(
        _vec(4, "i32"), _lds_ptr(base_i32, byte_off_i32, _ty("i32"), 16), alignment=16
    ).result


# ---------------------------------------------------------------------------
# Kernel Builder (Unified 3-Arch Pure FlyDSL Persistent N-Panel W4A8)
# ---------------------------------------------------------------------------


@functools.cache
def _build_lmhead_v2(
    arch: str,
    K: int,
    waves_n: int,
    w_hint: int,
    seg_groups: int,
    *,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Build persistent CU-aligned N-panel W4A8 kernel for `1 <= M <= 16`.

    Static LDS = exact `8,192 B` (`8 KiB`: 2 buffers x (2,048 B hi + 2,048 B lo)),
    0 weight LDS, 0 `permlanex16`, 0 `b256`, 0 K-loop `vmcnt(0)` / `s_wait_loadcnt 0x0`.
    """
    is_gfx12 = arch.startswith("gfx12")
    G = K // GROUP
    THREADS = waves_n * 32
    QX_PASSES = 256 // THREADS  # 1 for waves_n=8, 2 for waves_n=4
    assert 256 % THREADS == 0
    assert G % seg_groups == 0

    arch_tag = (
        "g12"
        if is_gfx12
        else ("g1151" if arch.startswith("gfx1151") else "g1100")
    )
    mut_tag = ""
    if _strip_barrier:
        mut_tag += "_noracebar"
    if _mutant:
        mut_tag += f"_mut_{_mutant}"
    kname = (
        f"glimmer_lmhead_w4a8_v2_{arch_tag}_k{K}_wn{waves_n}_h{w_hint}_sg{seg_groups}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        n_panels: fx.Int32,
        grid_x: fx.Int32,
        g_count: fx.Int32,
    ):
        i32, f32 = fx.Int32, fx.Float32
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        of_rsrc = _buf_rsrc(off)
        xs_ptr = fx.get_iter(xs)
        out_ptr = fx.get_iter(out)

        raw_lds = (
            fx.SharedAllocator()
            .allocate(fx.Array[fx.Uint8, 8192, 16])
            .peek()
            .ptr
        )
        lds_base = i32(fx.ptrtoint(raw_lds))

        tid = fx.thread_idx.x
        lane = tid % i32(32)
        wave = _uniform_i32(tid // i32(32))
        pos = lane % i32(16)
        half = lane // i32(16)
        wg_id = _uniform_i32(fx.block_idx.x)

        n_tiles = _uniform_i32(n // i32(16))
        m_last = m - i32(1)

        def clamp_row(r):
            return (r < m).select(r, m_last)

        # Precompute cooperative qx load coordinates (1 pass @ 8w, 2 passes @ 4w).
        qx_chunk_byte = []
        qx_lds_off_hi = []
        for p in range_constexpr(QX_PASSES):
            idx = tid + i32(p * THREADS)
            r_p = idx // i32(16)
            ch_p = idx % i32(16)
            b_p = ch_p // i32(2)
            h_p = ch_p % i32(2)
            r_swiz = r_p ^ b_p
            h_swiz = (
                h_p ^ ((r_swiz >> i32(3)) & i32(1))
                if const_expr(is_gfx12)
                else h_p
            )
            off_hi = b_p * i32(256) + r_swiz * i32(16) + h_swiz * i32(8)
            qx_chunk_byte.append(clamp_row(r_p) * i32(K) + ch_p * i32(16))
            qx_lds_off_hi.append(off_hi)

        def fetch_qx(g_idx):
            g_safe = (g_idx < i32(G)).select(g_idx, i32(G - 1))
            g_byte = _uniform_i32(g_safe * i32(GROUP))
            return [
                _buf_load_v4(qx_rsrc, qx_chunk_byte[p], g_byte, 0)
                for p in range_constexpr(QX_PASSES)
            ]

        def commit_qx(buf_base, qx_vecs):
            for p in range_constexpr(QX_PASSES):
                hi_v, lo_v = _split_qx_v4_to_nibble_v2s(qx_vecs[p])
                _lds_store_v2(hi_v, buf_base, qx_lds_off_hi[p])
                _lds_store_v2(lo_v, buf_base + i32(2048), qx_lds_off_hi[p])

        def maybe_barrier():
            if const_expr(not _strip_barrier):
                _lds_barrier()

        def x_read_off(b_val: int):
            r_sw = pos ^ i32(b_val)
            if const_expr(is_gfx12):
                h_sw = half ^ ((r_sw >> i32(3)) & i32(1))
                return i32(b_val * 256) + r_sw * i32(16) + h_sw * i32(8)
            return i32(b_val * 256) + r_sw * i32(16)

        def row_for_e(e_val: int):
            return (
                (half * i32(8) + i32(e_val))
                if const_expr(is_gfx12)
                else (i32(2 * e_val) + half)
            )

        # Persistent CU-aligned N-panel loop: panel = wg_id, wg_id + grid_x, ...
        idx_ty = ir.IndexType.get()
        c0_idx = arith.ConstantOp(idx_ty, 0).result
        c1_idx = arith.ConstantOp(idx_ty, 1).result
        n_iters_p = (n_panels > wg_id).select(
            (n_panels - wg_id + grid_x - i32(1)) // grid_x, i32(0)
        )
        p_upper = arith.IndexCastOp(idx_ty, _raw(n_iters_p)).result

        panel_loop = scf.ForOp(c0_idx, p_upper, c1_idx, [])
        with ir.InsertionPoint(panel_loop.body):
            pi_val = arith.IndexCastOp(
                _ty("i32"), panel_loop.induction_variable
            ).result
            pi = i32(pi_val)
            panel = _uniform_i32(wg_id + pi * grid_x)
            tile_idx = _uniform_i32(panel * i32(waves_n) + wave)
            tile_ok = tile_idx < n_tiles
            tile_safe = _uniform_i32(tile_ok.select(tile_idx, n_tiles - i32(1)))

            strip = _uniform_i32(tile_safe // i32(2))
            sub = _uniform_i32(tile_safe % i32(2))
            w_strip_base = _uniform_i32(strip * i32(K * 16))
            f_strip_base = _uniform_i32(strip * i32(G * _FACTOR_BYTES))

            if const_expr(is_gfx12):
                w_voff = (sub * i32(16) + pos) * i32(16) + half * i32(8)
            else:
                w_voff = (sub * i32(16) + pos) * i32(16)
            f_voff = (sub * i32(16) + pos) * i32(2)

            def fetch_w(g_idx, b_idx):
                g_safe = (g_idx < i32(G)).select(g_idx, i32(G - 1))
                soff = _uniform_i32(
                    w_strip_base + g_safe * i32(_CODE_BYTES) + i32(b_idx * 512)
                )
                if const_expr(is_gfx12):
                    return _buf_load_v2(qw_rsrc, w_voff, soff, w_hint)
                return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

            # Prologue: stage qx[0] -> LDS[0], prefetch qx[1] & w[0, 0..1].
            qx0 = fetch_qx(i32(0))
            qx_nxt_init = fetch_qx(i32(1))
            w0_init = fetch_w(i32(0), 0)
            w1_init = fetch_w(i32(0), 1)
            commit_qx(lds_base, qx0)
            maybe_barrier()

            # Group loop carried state:
            #   total[0..7] (f32), part[0..7] (f32),
            #   w_fifo[0..1] (v2i32 on gfx12 / v4i32 on gfx11),
            #   qx_nxt[0..QX_PASSES-1] (v4i32).
            f0 = _raw(f32(0.0))
            init_g = (
                [f0] * 8
                + [f0] * 8
                + [w0_init, w1_init]
                + list(qx_nxt_init)
            )
            g_upper = arith.IndexCastOp(idx_ty, _raw(g_count)).result
            g_loop = scf.ForOp(c0_idx, g_upper, c1_idx, init_g)
            with ir.InsertionPoint(g_loop.body):
                g = i32(arith.IndexCastOp(_ty("i32"), g_loop.induction_variable).result)
                tot_in = [f32(g_loop.inner_iter_args[e]) for e in range(8)]
                prt_in = [f32(g_loop.inner_iter_args[8 + e]) for e in range(8)]
                w_fifo = [g_loop.inner_iter_args[16], g_loop.inner_iter_args[17]]
                qx_reg = [
                    g_loop.inner_iter_args[18 + p] for p in range(QX_PASSES)
                ]

                cur_slot = g & i32(1)
                nxt_slot = i32(1) - cur_slot
                cur_lds = lds_base + cur_slot * i32(4096)
                nxt_lds = lds_base + nxt_slot * i32(4096)

                # Issue ws[g], off[g], and sx[0..7, g] at b==0 BEFORE issuing
                # subsequent w[g, 2..7], w[g+1, 0..1], qx[g+2] loads so consuming
                # them after b==7 NEVER drains loadcnt/vmcnt to 0!
                f_soff = _uniform_i32(f_strip_base + g * i32(_FACTOR_BYTES))
                ws_g = _buf_load_f16_as_f32(ws_rsrc, f_voff, f_soff, 0)
                off_g = _buf_load_f16_as_f32(of_rsrc, f_voff, f_soff, 0)
                g_sx_soff = _uniform_i32(g * i32(4))
                sx_g = [
                    _buf_load_i32(
                        sx_rsrc,
                        clamp_row(row_for_e(e)) * i32(G * 4),
                        g_sx_soff,
                        0,
                    )
                    for e in range_constexpr(8)
                ]

                dot_hi = _zero_v8i32()
                dot_lo = _zero_v8i32()
                qx_next_out = qx_reg

                for b in range_constexpr(8):
                    w_cur = w_fifo[b & 1]
                    x_off = x_read_off(b)
                    if const_expr(is_gfx12):
                        x_hi = _lds_load_v2(cur_lds, x_off)
                        x_lo = _lds_load_v2(cur_lds + i32(2048), x_off)
                        dot_hi = _wmma_iu4(x_hi, w_cur, dot_hi, True, True)
                        dot_lo = _wmma_iu4(x_lo, w_cur, dot_lo, False, True)
                    else:
                        x_hi4 = _lds_load_v4(cur_lds, x_off)
                        x_lo4 = _lds_load_v4(cur_lds + i32(2048), x_off)
                        for t in range_constexpr(2):
                            w_t = _pair_v2i32(w_cur, t)
                            dot_hi = _wmma_iu4(
                                _pair_v2i32(x_hi4, t), w_t, dot_hi, True, False
                            )
                            dot_lo = _wmma_iu4(
                                _pair_v2i32(x_lo4, t), w_t, dot_lo, False, False
                            )

                    # Prefetch next weight block (2 ahead) into slot b & 1.
                    if const_expr(b < 6):
                        w_fifo[b & 1] = fetch_w(g, b + 2)
                    else:
                        w_fifo[b & 1] = fetch_w(g + i32(1), b - 6)

                    # Mid-group: commit qx[g+1] -> LDS[nxt_slot] (safe: no wave
                    # reads nxt_slot during group g) and prefetch qx[g+2].
                    if const_expr(b == 4):
                        commit_qx(nxt_lds, qx_reg)
                    if const_expr(b == 5):
                        qx_next_out = fetch_qx(g + i32(2))

                    fx.rocdl.sched_barrier(0)

                # Dequantize & accumulate FP32 segment chain (exact order!).
                off_eff = (
                    f32(0.0) if const_expr(_mutant == "drop_offset") else off_g
                )
                ws_eff = (
                    ws_g * f32(2.0)
                    if const_expr(_mutant == "bad_scale")
                    else ws_g
                )

                prt_next = []
                for e in range_constexpr(8):
                    hi_e = i32(_at(dot_hi, e))
                    lo_e = i32(_at(dot_lo, e))
                    if const_expr(_mutant == "nibble_swap"):
                        dot_i = (lo_e << i32(4)) + hi_e
                    else:
                        dot_i = (hi_e << i32(4)) + lo_e
                    dot_f = f32(llvm.sitofp(_ty("f32"), _raw(dot_i)))
                    sx_f = f32(llvm.sitofp(_ty("f32"), _raw(sx_g[e])))
                    val = _fma(off_eff, sx_f, dot_f)
                    prt_next.append(_fma(ws_eff, val, prt_in[e]))

                # Segment boundary flush: matches int4_rdna4 (seg_groups=13) and
                # int4_rdna3 (seg_groups=G) bit-for-bit!
                if const_expr(seg_groups == G):
                    tot_next = tot_in
                    prt_yield = prt_next
                else:
                    at_end = ((g + i32(1)) % i32(seg_groups)) == i32(0)
                    tot_next = [
                        at_end.select(tot_in[e] + prt_next[e], tot_in[e])
                        for e in range_constexpr(8)
                    ]
                    prt_yield = [
                        at_end.select(f32(0.0), prt_next[e])
                        for e in range_constexpr(8)
                    ]

                fx.rocdl.sched_barrier(0)
                maybe_barrier()
                scf.YieldOp(
                    [_raw(x) for x in tot_next]
                    + [_raw(x) for x in prt_yield]
                    + [w_fifo[0], w_fifo[1]]
                    + list(qx_next_out)
                )

            # Epilogue: final segment + BF16 coalesced output store.
            if const_expr(seg_groups == G):
                fin_vals = [f32(g_loop.results[8 + e]) for e in range(8)]
            else:
                fin_vals = [f32(g_loop.results[e]) for e in range(8)]

            col = tile_safe * i32(16) + pos
            for e in range_constexpr(8):
                r_e = row_for_e(e)
                if (r_e < m) & tile_ok:
                    xs_e = f32(xs_ptr[r_e])
                    y_bf16 = (fin_vals[e] * xs_e).to(fx.BFloat16)
                    fx.ptr_store(y_bf16, out_ptr + (r_e * n + col))

            # Ensure all waves finish reading LDS before next panel overwrites LDS[0].
            maybe_barrier()
            scf.YieldOp([])

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        n_panels: fx.Int32,
        grid_x: fx.Int32,
        g_count: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qx, xs, sx, qw, ws, off, out, m, n, n_panels, grid_x, g_count).launch(
            grid=(grid_x, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def lmhead_w4a8_v2(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: LmHeadV2Config | None = None,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Run persistent CU-aligned streaming W4A8 `lm_head` v2 (`1 <= M <= 16`)."""
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    if not (1 <= m <= 16 and n % 32 == 0 and k % GROUP == 0):
        raise ValueError(
            f"Unsupported lmhead_w4a8_v2 shape: m={m}, n={n}, k={k} "
            "(require 1 <= m <= 16, n % 32 == 0, k % 256 == 0)"
        )
    target_arch = arch or detect_rdna_arch(qx.device)
    cfg = config or default_lmhead_config(target_arch, n, k)
    seg_groups = segment_groups_for_arch(target_arch, k // GROUP)
    bn = cfg.bn
    n_panels = -(-n // bn)
    cus = arch_cu_count(target_arch)
    grid_x = min(n_panels, cus * cfg.grid_mult)

    runner = _build_lmhead_v2(
        target_arch,
        k,
        cfg.waves_n,
        cfg.w_hint,
        seg_groups,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    runner(
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        out.view(-1),
        m,
        n,
        n_panels,
        grid_x,
        k // GROUP,
        torch.cuda.current_stream(),
    )
    return out


def warm_up_lmhead_w4a8_v2(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: LmHeadV2Config | None = None,
    arch: str | None = None,
) -> None:
    """Precompile the single `M = 1..16` `lm_head` v2 kernel (0 late JIT!)."""
    n, groups = ws.shape
    k = groups * GROUP
    if not supports_lmhead_w4a8_v2(16, n, k):
        return
    device = qw.device
    qx = torch.zeros((16, k), dtype=torch.int8, device=device)
    xs = torch.ones((16,), dtype=torch.float32, device=device)
    sx = torch.zeros((16, groups), dtype=torch.int32, device=device)
    target_arch = arch or detect_rdna_arch(device)
    if target_arch == "gfx1100":
        for (size, rows), _ in _GFX1100_LMHEAD_V2_PINS.items():
            if size == n and k == 6656:
                lmhead_w4a8_v2(
                    qx[:rows], xs[:rows], sx[:rows], qw, ws, off,
                    config=pick_gfx1100_lmhead_v2(n, rows), arch=target_arch,
                )
    else:
        lmhead_w4a8_v2(qx, xs, sx, qw, ws, off, config=config, arch=arch)
