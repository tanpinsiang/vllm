# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-TOPS Native FlyDSL R9700 (`gfx1201`) Mid-M (`17 <= M <= 255`) W4A8 &
Fused Gate+Up SwiGLU v1 suite covering BOTH `1x R9700` (TP1) and `2x R9700`
(TP2) across `M in {32, 48, 64, 96, 128, 192}`.

Opt-in behind `VLLM_ROCM_GLIMMER_R9700_MIDM_V1=0` (default OFF) and
`VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC="auto"`.

Forensic motivation (from `r97-g1-30`, `cr97-g0-23`, `cr97-g0-59`):
1. Ancient `BASE_STAGED_V1` (`LDS=65,536 B` -> 1 WG/WGP, `V=235..251`,
   `VALU=868` per 64 WMMAs!) STILL executes on 11 live mid-M cells:
   TP1 `down` (`M=32, 48, 64, 128, 192`), TP1 `qkv` (`M=32, 128, 192`),
   TP1 `o` (`M=32, 48, 64, 192`), TP2 `down` (`M=48, 64`), TP2 `qkv`
   (`M=192`), TP2 `o` (`M=32`).
2. `bl_iu4_v4` / `bl_iu4` (`BM=96/128, BN=128`) starves the 64-CU R9700 grid
   (`52` WGs on `down`/`o` at `M=96/128` -> 12 CUs idle; `68` WGs on TP2 `qkv`
   -> 4-WG tail wave!) and wastes 25% of rows at `M=192` (`BM=128`).
3. Legacy `v3`/`v4` epilogues spend `~308` VALU per group on `v_mov 0` +
   `v_cvt_f32_i32` on `gfx1201`'s 8-cycle `K=32` `iu4` WMMA.

Two genuinely distinct single-load paired-plane FlyDSL designs (0 `qw` weight
duplication, 0 extra VRAM factor sidecar, pointer-only ABI with 0
`mark_shape_dynamic`, 0 inline asm, 0 `s_load_b256`, 0 `v_permlanex16`,
0 register spills, literal `diff_bytes == 0`):
- **Design 1 (`alds` / `alds_sw`):** Reads raw `qx [M, K]` via 100% coalesced
  256-byte row loads (`buffer_load_b128`), splits nibbles inline into double-
  buffered `A`-LDS (`ds_store_b64`, **ZERO `split_planes` launch**!), 1 barrier
  per `K=256` group, direct-register `1x` weight streaming (`buffer_load_b64`),
  inline `0x3E22F983` (`1/(2*pi)`) WMMA start + exact `2^+-46` FP32 scaling,
  compact `BM in {32, 48, 64}` x `BN in {32, 64, 128, 256}` saturating all 64
  CUs with 0 wasted rows at `M=32, 48, 64, 96, 128, 192`.
- **Design 2 (`qp` / `qp_sw`):** Offloads nibble splitting to a lean 0-LDS
  `b128` pre-pass (`qx -> qp`), leaving the hot K-loop with ZERO nibble-split
  VALU (`buffer_load_b128 -> ds_store_b128`) to chase `205-218 TOPS` on
  compute-bound `M=96, 128, 192`!
- Preserves TP2 1-launch P2P scale AR (`try_rdna_tp2_p2p_reduce_peak_quant`)
  at `M <= 128` and exact shared-peak quant at `M > 128`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)
# Exact 1-cycle RDNA4 inline FP32 constant 0.15915494 (0x3E22F983); << 4 = 0xE22F9830.
# bitcast_f32(0xE22F9830) - bitcast_f32(0xE22F9830 + dot) == dot * 2^46 (EXACT
# for all |dot| <= 487,680 over K=256 of INT8[-127..127] * UINT4[0..15]!).
_C_INIT_I32 = 0x3E22F983
_C0_I32_SIGNED = 0xE22F9830 - (1 << 32)
_POW2_46 = float(2**46)
_POW2_M46 = float(2**-46)

_builders: dict[tuple, tuple[Callable, int]] = {}
_compiled: dict[tuple, object] = {}
_compile_counter = [0]
_spec_cache: tuple[str, dict[str, str]] | None = None


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


def reset_cache() -> None:
    global _spec_cache
    _spec_cache = None


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


# ---------------------------------------------------------------------------
# Pure Native FlyDSL Primitives (0 inline asm, 0 b256, 0 permlanex16)
# ---------------------------------------------------------------------------


def _i16(v: int):
    return llvm.mlir_constant(
        ir.IntegerAttr.get(ir.IntegerType.get_signless(16), v)
    )


def _i32(v):
    return fx.Int32(v).ir_value()


def _uniform(v):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.readfirstlane.i32", [_i32(v)], [], []
        )
    )


def _lane_id():
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], []
        )
    )


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device).cuda_stream)


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(hint),
    ]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _store(ptr, offset, words, width: int = 4, soffset=0) -> None:
    vec = fx.Vector.from_elements(words, fx.Int32)
    name = f"v{width}i32"
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(0),
    ]
    llvm.call_intrinsic(
        None, f"llvm.amdgcn.raw.ptr.buffer.store.{name}", args, [], []
    )


def _lds_barrier(_strip: bool = False) -> None:
    if const_expr(not _strip):
        spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _sched_barrier(mask: int = 0) -> None:
    fx.rocdl.sched_barrier(mask)


def _lds_load_v4(lds_i32, v4_idx):
    return fx.Vector(
        fx.ptr_load(lds_i32 + (v4_idx << 2), fx.Vector[fx.Int32, 4]),
        shape=4,
        dtype=fx.Int32,
    )


def _lds_store_v4(lds_i32, v4_idx, vec4) -> None:
    fx.ptr_store(vec4, lds_i32 + (v4_idx << 2))


def _lds_store_v2(lds_i32, dw_idx, d0, d1) -> None:
    v2 = fx.Vector.from_elements([fx.Int32(d0), fx.Int32(d1)], fx.Int32)
    fx.ptr_store(v2, lds_i32 + dw_idx)


def _wmma_iu4_init(w_v2, a_v2):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    init = llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            v8, ir.IntegerAttr.get(ir.IntegerType.get_signless(32), _C_INIT_I32)
        )
    )
    a_ir = fx.Vector.from_elements(w_v2, fx.Int32).ir_value()
    b_ir = fx.Vector.from_elements(a_v2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_ir, b_ir, init, sign_a=False, sign_b=True, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _wmma_iu4(w_v2, a_v2, acc, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_ir = fx.Vector.from_elements(w_v2, fx.Int32).ir_value()
    b_ir = fx.Vector.from_elements(a_v2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_ir, b_ir, acc.ir_value(), sign_a=False, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _nibbles_v2(words):
    """Split 16 contiguous INT8 bytes (`v4i32`) -> `(hi0, hi1, lo0, lo1)`."""
    d0 = fx.Int32(words[0])
    d1 = fx.Int32(words[1])
    d2 = fx.Int32(words[2])
    d3 = fx.Int32(words[3])
    hi0 = ((d0 >> 4) & _LOW) | (d1 & _HIGH)
    hi1 = ((d2 >> 4) & _LOW) | (d3 & _HIGH)
    lo0 = (d0 & _LOW) | ((d1 << 4) & _HIGH)
    lo1 = (d2 & _LOW) | ((d3 << 4) & _HIGH)
    return hi0, hi1, lo0, lo1


def _unpack_f16v8_scaled(v4_i32, scale_f32: float) -> list[fx.Float32]:
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    f32_ty = ir.F32Type.get()
    sc = fx.Float32(scale_f32)
    out: list[fx.Float32] = []
    for w_i in range_constexpr(4):
        pair = llvm.bitcast(v2f16, fx.Int32(v4_i32[w_i]).ir_value())
        h0 = llvm.extractelement(pair, _i32(0))
        h1 = llvm.extractelement(pair, _i32(1))
        out.append(fx.Float32(llvm.fpext(f32_ty, h0)) * sc)
        out.append(fx.Float32(llvm.fpext(f32_ty, h1)) * sc)
    return out


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _maxnum(a, b):
    return fx.Float32(
        llvm.intr_maxnum(fx.Float32(a).ir_value(), fx.Float32(b).ir_value())
    )


def _fabs(a):
    return fx.Float32(llvm.intr_fabs(fx.Float32(a).ir_value()))


def _bf16_pair_f32(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v0).to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v1).to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _swiglu_bf16(g_acc, u_acc, scale, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna4.w4a8()` + `fuse_mlp_flydsl`."""
    bf16_ty = ir.BF16Type.get()
    f32_ty = ir.F32Type.get()
    g_bf = fx.Float32(
        llvm.fpext(f32_ty, llvm.fptrunc(bf16_ty, (fx.Float32(g_acc) * scale).ir_value()))
    )
    u_bf = fx.Float32(
        llvm.fpext(f32_ty, llvm.fptrunc(bf16_ty, (fx.Float32(u_acc) * scale).ir_value()))
    )
    exp_v = fx.Float32(llvm.intr_exp((-g_bf).ir_value()))
    act = g_bf / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = fx.Float32(llvm.fpext(f32_ty, llvm.fptrunc(bf16_ty, act.ir_value())))
    h_raw = llvm.fptrunc(bf16_ty, (act * u_bf).ir_value())
    h_f32 = fx.Float32(llvm.fpext(f32_ty, h_raw))
    return h_raw, h_f32


def _bf16_pair_raw(h0_raw, h1_raw):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, h0_raw))
    b1 = llvm.zext(i32, llvm.bitcast(i16, h1_raw))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _run_compiled(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
    *,
    waves_per_eu: int | None = None,
) -> None:
    """Pointer-only FlyDSL ABI (`dynamic_layout=False`, 0 `mark_shape_dynamic`)."""
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t) for t in tensors]
    if waves_per_eu is not None and waves_per_eu > 0:
        with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
            compiled = flyc.compile(launch, *wrapped, *runtime_args)
    else:
        compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled


# ---------------------------------------------------------------------------
# Schedule Descriptors (Design 1: `alds`, Design 2: `qp`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class R9700MidmGemmConfig:
    """Schedule for 64-CU `gfx1201` mid-M W4A8 linear (`17 <= M <= 255`)."""

    family: str  # "alds" | "qp"
    tiles_m: int  # 2 (BM=32), 3 (BM=48), 4 (BM=64)
    waves: int  # 2, 4, or 8
    panels_per_wave: int  # 1 (16 cols/w) or 2 (32 cols/w)
    group_n: int = 4
    w_hint: int = 0
    waves_per_eu: int = 0

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m

    @property
    def bn(self) -> int:
        return 16 * self.waves * self.panels_per_wave


@dataclass(frozen=True)
class R9700MidmSwiGluConfig:
    """Schedule for 64-CU `gfx1201` mid-M Fused `gate+up+SwiGLU+peaks`."""

    family: str  # "alds_sw" | "qp_sw"
    tiles_m: int  # 2 (BM=32), 3 (BM=48), 4 (BM=64)
    waves: int  # 4 (BN_out=64) or 8 (BN_out=128)
    group_n: int = 4
    w_hint: int = 0
    waves_per_eu: int = 0

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m

    @property
    def bn_out(self) -> int:
        return 16 * self.waves


GEMM_CONFIGS: dict[str, R9700MidmGemmConfig] = {
    # --- Design 1: `alds` (0 split_planes launch, 100% coalesced raw qx -> A-LDS) ---
    "alds_32x32_w2_p1_gn4": R9700MidmGemmConfig("alds", 2, 2, 1, 4, 0, 0),
    "alds_32x64_w4_p1_gn4": R9700MidmGemmConfig("alds", 2, 4, 1, 4, 0, 0),
    "alds_32x128_w4_p2_gn4": R9700MidmGemmConfig("alds", 2, 4, 2, 4, 0, 0),
    "alds_32x128_w8_p1_gn4": R9700MidmGemmConfig("alds", 2, 8, 1, 4, 0, 0),
    "alds_32x256_w8_p2_gn4": R9700MidmGemmConfig("alds", 2, 8, 2, 4, 0, 0),
    "alds_48x64_w4_p1_gn4": R9700MidmGemmConfig("alds", 3, 4, 1, 4, 0, 0),
    "alds_48x128_w4_p2_gn4": R9700MidmGemmConfig("alds", 3, 4, 2, 4, 0, 0),
    "alds_48x128_w8_p1_gn4": R9700MidmGemmConfig("alds", 3, 8, 1, 4, 0, 0),
    "alds_64x64_w4_p1_gn4": R9700MidmGemmConfig("alds", 4, 4, 1, 4, 0, 0),
    "alds_64x128_w8_p1_gn4": R9700MidmGemmConfig("alds", 4, 8, 1, 4, 0, 0),
    # --- Design 2: `qp` (pre-split qp -> A-LDS, 0 inner nibble-split VALU) ---
    "qp_32x64_w4_p1_gn4": R9700MidmGemmConfig("qp", 2, 4, 1, 4, 0, 0),
    "qp_32x128_w4_p2_gn4": R9700MidmGemmConfig("qp", 2, 4, 2, 4, 0, 0),
    "qp_32x128_w8_p1_gn4": R9700MidmGemmConfig("qp", 2, 8, 1, 4, 0, 0),
    "qp_32x256_w8_p2_gn4": R9700MidmGemmConfig("qp", 2, 8, 2, 4, 0, 0),
    "qp_48x64_w4_p1_gn4": R9700MidmGemmConfig("qp", 3, 4, 1, 4, 0, 0),
    "qp_48x128_w4_p2_gn4": R9700MidmGemmConfig("qp", 3, 4, 2, 4, 0, 0),
    "qp_48x128_w8_p1_gn4": R9700MidmGemmConfig("qp", 3, 8, 1, 4, 0, 0),
    "qp_64x128_w8_p1_gn4": R9700MidmGemmConfig("qp", 4, 8, 1, 4, 0, 0),
    "qp_64x256_w8_p2_gn4": R9700MidmGemmConfig("qp", 4, 8, 2, 4, 0, 0),
}

SWIGLU_CONFIGS: dict[str, R9700MidmSwiGluConfig] = {
    # --- Design 1: `alds_sw` (0 split_planes launch, 0 epilogue h_out LDS) ---
    "alds_sw_32x64_w4_gn4": R9700MidmSwiGluConfig("alds_sw", 2, 4, 4, 0, 0),
    "alds_sw_32x128_w8_gn4": R9700MidmSwiGluConfig("alds_sw", 2, 8, 4, 0, 0),
    "alds_sw_32x128_w8_gn8": R9700MidmSwiGluConfig("alds_sw", 2, 8, 8, 0, 0),
    "alds_sw_48x64_w4_gn4": R9700MidmSwiGluConfig("alds_sw", 3, 4, 4, 0, 0),
    "alds_sw_48x128_w8_gn4": R9700MidmSwiGluConfig("alds_sw", 3, 8, 4, 0, 0),
    # --- Design 2: `qp_sw` (pre-split qp, 0 inner nibble-split VALU) ---
    "qp_sw_32x64_w4_gn4": R9700MidmSwiGluConfig("qp_sw", 2, 4, 4, 0, 0),
    "qp_sw_32x128_w8_gn4": R9700MidmSwiGluConfig("qp_sw", 2, 8, 4, 0, 0),
    "qp_sw_32x128_w8_gn8": R9700MidmSwiGluConfig("qp_sw", 2, 8, 8, 0, 0),
    "qp_sw_48x64_w4_gn4": R9700MidmSwiGluConfig("qp_sw", 3, 4, 4, 0, 0),
    "qp_sw_48x128_w8_gn4": R9700MidmSwiGluConfig("qp_sw", 3, 8, 4, 0, 0),
}


# ---------------------------------------------------------------------------
# Design 2 Helper: 0-LDS, 0-Barrier `b128` Nibble-Plane Splitter (`qx -> qp`)
# ---------------------------------------------------------------------------


def _get_split_planes_launcher(K: int) -> Callable:
    """Split INT8 `qx [M, K]` -> `qp [M_tiles16, G, 8 chunks, 32 lanes, 4 dw]`."""
    key = ("r97m_split_planes", K)
    if key in _builders:
        return _builders[key][0]

    G = K // GROUP
    THREADS = 128
    kname = f"glimmer_r97m_split_planes_k{K}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(qx: fx.Tensor, qp: fx.Tensor, m: fx.Int32):
        xp, qpp = _buffers(qx, qp)
        m_tile = _uniform(fx.block_idx.x)
        g = _uniform(fx.block_idx.y)
        tid = fx.thread_idx.x
        c = _uniform(tid >> 5)  # 0..3 (k64 pair)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        row = m_tile * 16 + pos
        row_safe = (row < m).select(row, fx.Int32(0))
        x_base = row_safe * K + g * GROUP + c * 64 + half * 16
        v0 = _load(xp, x_base, width=4)
        v1 = _load(xp, x_base + 32, width=4)
        h0, h1, l0, l1 = _nibbles_v2(v0)
        h2, h3, l2, l3 = _nibbles_v2(v1)

        out_base = (m_tile * G + g) * 4096 + c * 512 + lane * 16
        _store(qpp, out_base, [h0, h1, h2, h3], width=4)
        _store(qpp, out_base + 2048, [l0, l1, l2, l3], width=4)

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        qp: fx.Tensor,
        m: fx.Int32,
        grid_mt: fx.Int32,
        grid_g: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, qp, m).launch(
            grid=(grid_mt, grid_g, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def _make_qp(qx: torch.Tensor) -> torch.Tensor:
    m, k = qx.shape
    g = k // GROUP
    mt = (m + 15) // 16
    qp = torch.empty((mt, g, 8, 32, 4), dtype=torch.int32, device=qx.device)
    launch = _get_split_planes_launcher(k)
    _run_compiled(
        ("r97m_split_planes", qx.device, k),
        launch,
        (qx.reshape(-1).view(torch.int32), qp.reshape(-1)),
        (int(m), int(mt), int(g), _stream(qx)),
    )
    return qp


# ---------------------------------------------------------------------------
# Standalone W4A8 Linear Builder (Design 1 `alds` + Design 2 `qp`)
# ---------------------------------------------------------------------------


def _get_midm_gemm_launcher(
    K: int,
    cfg: R9700MidmGemmConfig,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    key = ("r97m_gemm", K, cfg, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    USE_QP = cfg.family == "qp"
    TILES = cfg.tiles_m
    WAVES = cfg.waves
    PPW = cfg.panels_per_wave
    BM = cfg.bm
    BN = cfg.bn
    THREADS = 32 * WAVES
    HALF_V4 = TILES * 256  # 16 rows x 256B = 4096B = 256 v4i32 per M-tile
    LDS_BYTES = 2 * HALF_V4 * 16

    if USE_QP:
        A_CHUNKS = (8 * TILES) // WAVES
        CHUNKS_PER_T = 8 // WAVES
        assert (8 * TILES) % WAVES == 0 and 8 % WAVES == 0
    else:
        ROW_PAIRS = (BM // 2) // WAVES
        PAIRS_PER_T = 8 // WAVES
        assert (BM // 2) % WAVES == 0 and 8 % WAVES == 0

    bar_tag = "_nobar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_r97m_{cfg.family}_{BM}x{BN}_w{WAVES}_p{PPW}"
        f"_gn{cfg.group_n}_k{K}{bar_tag}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        a_in: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        ap, sp, qwp, wsp, ofp = _buffers(a_in, sx, qw, ws, off)
        op = fx.get_iter(out)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, 2 * HALF_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        pid = _uniform(fx.block_idx.x)
        if const_expr(cfg.group_n == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * cfg.group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * cfg.group_n)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform(
                (rem_n < cfg.group_n).select(rem_n, fx.Int32(cfg.group_n))
            )
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        row0 = _uniform(m_block * BM)
        panels_total = _uniform(n >> 4)
        panel0 = _uniform(n_block * (WAVES * PPW) + wave * PPW)

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        # Per-panel weight & factor static bases (0 extra VRAM sidecar!)
        p_ok = []
        w_panel_base = []
        f_panel_base = []
        p_col0 = []
        for p_idx in range_constexpr(PPW):
            raw_p = _uniform(panel0 + p_idx)
            ok = raw_p < panels_total
            safe_p = _uniform(ok.select(raw_p, fx.Int32(0)))
            s32 = _uniform(safe_p >> 1)
            sub = _uniform(safe_p & 1)
            p_ok.append(ok)
            w_panel_base.append(_uniform(s32 * (G * _CODE_BYTES) + sub * 256))
            f_panel_base.append(_uniform(s32 * (G * _FACTOR_BYTES) + sub * 32))
            p_col0.append(_uniform(safe_p * 16))

        voff_w = ((pos << 1) | half) << 3
        voff_f = half << 4
        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        if const_expr(USE_QP):
            last_mt = _uniform(((m + 15) >> 4) - 1)
            m_tile0 = _uniform(m_block * TILES)
            a_qp_base = []
            a_lds_off = []
            for ci in range_constexpr(A_CHUNKS):
                u = _uniform(wave * A_CHUNKS + ci)
                u_t = _uniform(u >> 3)
                u_c8 = _uniform(u & 7)
                mt_c = _uniform(
                    (m_tile0 + u_t < last_mt).select(m_tile0 + u_t, last_mt)
                )
                a_qp_base.append(_uniform(mt_c * (G * 4096) + u_c8 * 512))
                a_lds_off.append(_uniform(u_t * 256 + u_c8 * 32))

            def _fetch_a_tile(g_val, t_i: int):
                return [
                    _load(
                        ap,
                        lane << 4,
                        width=4,
                        soffset=_uniform(
                            a_qp_base[t_i * CHUNKS_PER_T + j] + g_val * 4096
                        ),
                    )
                    for j in range_constexpr(CHUNKS_PER_T)
                ]

            def _store_a_tile(vecs, buf_v4, t_i: int) -> None:
                for j in range_constexpr(CHUNKS_PER_T):
                    ci = t_i * CHUNKS_PER_T + j
                    _lds_store_v4(
                        lds_i32, _uniform(buf_v4 + a_lds_off[ci]) + lane, vecs[j]
                    )
        else:
            # Design 1: 100% coalesced 256B row loads -> inline split -> ds_store_b64
            lane_row = lane >> 4  # 0 or 1
            lane_k16 = lane & 15  # 0..15
            c_idx = lane_k16 >> 2  # 0..3
            sub_b32 = (lane_k16 >> 1) & 1  # 0 or 1
            half_k = lane_k16 & 1  # 0 or 1
            a_row_off = []
            a_dw_hi = []
            for pi in range_constexpr(ROW_PAIRS):
                pair_idx = _uniform(wave * ROW_PAIRS + pi)
                lrow = pair_idx * 2 + lane_row
                t_i = lrow >> 4
                pos_t = lrow & 15
                wm_lane = (half_k << 4) | pos_t
                a_row_off.append(_clamp_m(row0 + lrow) * K + (lane_k16 << 4))
                a_dw_hi.append(
                    ((t_i * 256 + c_idx * 32 + wm_lane) << 2) + (sub_b32 << 1)
                )

            def _fetch_a_tile(g_val, t_i: int):
                so = _uniform(g_val * GROUP)
                return [
                    _load(ap, a_row_off[t_i * PAIRS_PER_T + j], width=4, soffset=so)
                    for j in range_constexpr(PAIRS_PER_T)
                ]

            def _store_a_tile(vecs, buf_v4, t_i: int) -> None:
                base_dw = _uniform(buf_v4 << 2)
                for j in range_constexpr(PAIRS_PER_T):
                    pi = t_i * PAIRS_PER_T + j
                    h0, h1, l0, l1 = _nibbles_v2(vecs[j])
                    dw = base_dw + a_dw_hi[pi]
                    _lds_store_v2(lds_i32, dw, h0, h1)
                    _lds_store_v2(lds_i32, dw + 512, l0, l1)

        def _fetch_w_panel(p_idx: int, g_val):
            so0 = _uniform(w_panel_base[p_idx] + g_val * _CODE_BYTES)
            return [
                _load(
                    qwp,
                    voff_w,
                    width=2,
                    hint=cfg.w_hint,
                    soffset=_uniform(so0 + b32 * 512),
                )
                for b32 in range_constexpr(8)
            ]

        def _fetch_f_raw(g_val):
            ws_list, of_list = [], []
            for p_idx in range_constexpr(PPW):
                so = _uniform(f_panel_base[p_idx] + g_val * _FACTOR_BYTES)
                ws_list.append(_load(wsp, voff_f, width=4, soffset=so))
                of_list.append(_load(ofp, voff_f, width=4, soffset=so))
            return ws_list, of_list

        sx_row_off = [_clamp_m(row0 + t * 16 + pos) * (G * 4) for t in range_constexpr(TILES)]

        def _fetch_sx1(g_val, t: int):
            return _load(sp, sx_row_off[t], width=1, soffset=_uniform(g_val * 4))

        CELLS_P = TILES * 8
        part = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(PPW)]
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(PPW)
            ]
            for p_idx in range_constexpr(PPW):
                total[p_idx].fill(0)

        w_reg = [
            [fx.make_rmem_tensor(2, fx.Int32) for _ in range_constexpr(8)]
            for _ in range_constexpr(PPW)
        ]

        def _put_w_p(p_loc: int, w_p):
            for b in range_constexpr(8):
                w_reg[p_loc][b][0] = w_p[b][0]
                w_reg[p_loc][b][1] = w_p[b][1]

        def _get_w_p(p_loc: int):
            return [
                [fx.Int32(w_reg[p_loc][b][0]), fx.Int32(w_reg[p_loc][b][1])]
                for b in range_constexpr(8)
            ]

        # Prologue: load group 0 into buf 0 + weight 0
        for t_i in range_constexpr(TILES):
            _store_a_tile(_fetch_a_tile(fx.Int32(0), t_i), fx.Int32(0), t_i)
        w0 = [_fetch_w_panel(p_i, fx.Int32(0)) for p_i in range_constexpr(PPW)]
        _lds_barrier(_strip_barrier)
        for p_i in range_constexpr(PPW):
            _put_w_p(p_i, w0[p_i])
        _sched_barrier(0)

        for seg_i in range(SEGS):
            for p_idx in range_constexpr(PPW):
                part[p_idx].fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                bb = _uniform(g_val & 1)
                cur_v4 = _uniform(bb * HALF_V4)
                nxt_v4 = _uniform((1 - bb) * HALF_V4)

                ws_raw, of_raw = _fetch_f_raw(g_val)
                sx_cur = _fetch_sx1(g_val, 0)
                _sched_barrier(0)

                prev_dot = None
                prev_p = 0
                prev_t = 0
                prev_sx = None
                a_pf = None

                for k in range_constexpr(PPW * TILES):
                    t = k // PPW
                    p = k % PPW
                    bhi = cur_v4 + t * 256 + lane
                    blo = bhi + 128
                    wp = _get_w_p(p)

                    # High-plane: strict 2-chunk (8-VGPR) streaming window
                    a0_v = _lds_load_v4(lds_i32, bhi)
                    a1_v = _lds_load_v4(lds_i32, bhi + 32)
                    acc = _wmma_iu4_init(
                        wp[0], [fx.Int32(a0_v[0]), fx.Int32(a0_v[1])]
                    )
                    acc = _wmma_iu4(
                        wp[1], [fx.Int32(a0_v[2]), fx.Int32(a0_v[3])], acc, True
                    )
                    a2_v = _lds_load_v4(lds_i32, bhi + 64)
                    acc = _wmma_iu4(
                        wp[2], [fx.Int32(a1_v[0]), fx.Int32(a1_v[1])], acc, True
                    )
                    acc = _wmma_iu4(
                        wp[3], [fx.Int32(a1_v[2]), fx.Int32(a1_v[3])], acc, True
                    )
                    a3_v = _lds_load_v4(lds_i32, bhi + 96)
                    acc = _wmma_iu4(
                        wp[4], [fx.Int32(a2_v[0]), fx.Int32(a2_v[1])], acc, True
                    )
                    acc = _wmma_iu4(
                        wp[5], [fx.Int32(a2_v[2]), fx.Int32(a2_v[3])], acc, True
                    )
                    al0_v = _lds_load_v4(lds_i32, blo)
                    acc = _wmma_iu4(
                        wp[6], [fx.Int32(a3_v[0]), fx.Int32(a3_v[1])], acc, True
                    )
                    acc = _wmma_iu4(
                        wp[7], [fx.Int32(a3_v[2]), fx.Int32(a3_v[3])], acc, True
                    )

                    _sched_barrier(0)
                    if const_expr(p == PPW - 1):
                        a_pf = _fetch_a_tile(g_nxt, t)
                        _sched_barrier(0)
                    sh_el = [None] * 8
                    prev_val = [None] * 8
                    if const_expr(k > 0):
                        z_prev = _unpack_f16v8_scaled(of_raw[prev_p], _POW2_46)
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                        if const_expr(k > 0):
                            if const_expr(_mutant == "drop_offset"):
                                prev_val[i] = prev_dot[i]
                            else:
                                prev_val[i] = _fma(prev_sx, z_prev[i], prev_dot[i])
                    sh = llvm.mlir_undef(v8)
                    for i in range_constexpr(8):
                        sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                    acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                    _sched_barrier(0)

                    # Low-plane: strict 2-chunk (8-VGPR) streaming window
                    al1_v = _lds_load_v4(lds_i32, blo + 32)
                    acc = _wmma_iu4(
                        wp[0], [fx.Int32(al0_v[0]), fx.Int32(al0_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[1], [fx.Int32(al0_v[2]), fx.Int32(al0_v[3])], acc, False
                    )
                    al2_v = _lds_load_v4(lds_i32, blo + 64)
                    acc = _wmma_iu4(
                        wp[2], [fx.Int32(al1_v[0]), fx.Int32(al1_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[3], [fx.Int32(al1_v[2]), fx.Int32(al1_v[3])], acc, False
                    )
                    al3_v = _lds_load_v4(lds_i32, blo + 96)
                    acc = _wmma_iu4(
                        wp[4], [fx.Int32(al2_v[0]), fx.Int32(al2_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[5], [fx.Int32(al2_v[2]), fx.Int32(al2_v[3])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[6], [fx.Int32(al3_v[0]), fx.Int32(al3_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[7], [fx.Int32(al3_v[2]), fx.Int32(al3_v[3])], acc, False
                    )

                    # Reload next-group weights in-place as soon as panel p is done!
                    if const_expr(t == TILES - 1):
                        _sched_barrier(0)
                        _put_w_p(p, _fetch_w_panel(p, g_nxt))

                    _sched_barrier(0)
                    cur_dot = [None] * 8
                    if const_expr(k > 0):
                        d_prev = _unpack_f16v8_scaled(ws_raw[prev_p], _POW2_M46)
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                        if const_expr(k > 0):
                            part[prev_p][prev_t * 8 + i] = _fma(
                                d_prev[i],
                                prev_val[i],
                                part[prev_p][prev_t * 8 + i],
                            )
                    _sched_barrier(0)

                    prev_dot = cur_dot
                    prev_p = p
                    prev_t = t
                    if const_expr(p == 0):
                        prev_sx = fx.Int32(sx_cur).to(fx.Float32)
                    if const_expr(p == PPW - 1):
                        if const_expr(t + 1 < TILES):
                            sx_cur = _fetch_sx1(g_val, t + 1)
                        _store_a_tile(a_pf, nxt_v4, t)

                z_last = _unpack_f16v8_scaled(of_raw[prev_p], _POW2_46)
                d_last = _unpack_f16v8_scaled(ws_raw[prev_p], _POW2_M46)
                for i in range_constexpr(8):
                    pv = (
                        prev_dot[i]
                        if const_expr(_mutant == "drop_offset")
                        else _fma(prev_sx, z_last[i], prev_dot[i])
                    )
                    if const_expr(_mutant == "drop_k_tail"):
                        pv = (g_val + 1 < G).select(pv, fx.Float32(0.0))
                    part[prev_p][prev_t * 8 + i] = _fma(
                        d_last[i], pv, part[prev_p][prev_t * 8 + i]
                    )

                _lds_barrier(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(PPW):
                    for c_i in range_constexpr(CELLS_P):
                        total[p_idx][c_i] = fx.Float32(total[p_idx][c_i]) + fx.Float32(
                            part[p_idx][c_i]
                        )

        # Direct coalesced `global_store_b128` BF16 epilogue (0 epilogue LDS!)
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n >> 1)

        for t in range_constexpr(TILES):
            row = row0 + t * 16 + ep_pos
            row_valid = row < m
            row_safe = row_valid.select(row, fx.Int32(0))
            scale = fx.Float32(xs[row_safe])
            row_base_dw = fx.Int64(row) * n_dw
            for p_idx in range_constexpr(PPW):
                col0_dw = fx.Int64((p_col0[p_idx] + ep_half * 8) >> 1)
                words = []
                for e in range_constexpr(4):
                    v0 = fx.Float32(res[p_idx][t * 8 + 2 * e])
                    v1 = fx.Float32(res[p_idx][t * 8 + 2 * e + 1])
                    if const_expr(not HAS_TOTAL):
                        v0 = fx.Float32(0.0) + v0
                        v1 = fx.Float32(0.0) + v1
                    words.append(_bf16_pair_f32(v0 * scale, v1 * scale))
                if row_valid & p_ok[p_idx]:
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (row_base_dw + col0_dw),
                    )

    @flyc.jit
    def _launch(
        a_in: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            a_in, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n
        ).launch(grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Fused Gate+Up+SwiGLU+Peaks Builder (Design 1 `alds_sw` + Design 2 `qp_sw`)
# ---------------------------------------------------------------------------


def _get_midm_swiglu_launcher(
    K: int,
    cfg: R9700MidmSwiGluConfig,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    key = ("r97m_swiglu", K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    USE_QP = cfg.family == "qp_sw"
    TILES = cfg.tiles_m
    WAVES = cfg.waves
    BM = cfg.bm
    BN_OUT = cfg.bn_out
    THREADS = 32 * WAVES
    HALF_V4 = TILES * 256
    # Reuse A-LDS for tiny epilogue wave-peak reduction (`WAVES * BM * 4` <= 2 KiB)
    LDS_BYTES = 2 * HALF_V4 * 16
    assert WAVES * BM * 4 <= LDS_BYTES

    if USE_QP:
        A_CHUNKS = (8 * TILES) // WAVES
        CHUNKS_PER_T = 8 // WAVES
        assert (8 * TILES) % WAVES == 0 and 8 % WAVES == 0
    else:
        ROW_PAIRS = (BM // 2) // WAVES
        PAIRS_PER_T = 8 // WAVES
        assert (BM // 2) % WAVES == 0 and 8 % WAVES == 0

    bar_tag = "_nobar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"glimmer_r97m_{cfg.family}_{BM}x{BN_OUT}_w{WAVES}"
        f"_gn{cfg.group_n}_k{K}_{sr_tag}{bar_tag}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        a_in: fx.Tensor,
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
        ap, sp, qwp, wsp, ofp = _buffers(a_in, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pkp = fx.get_iter(tile_peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, 2 * HALF_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        pid = _uniform(fx.block_idx.x)
        if const_expr(cfg.group_n == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * cfg.group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * cfg.group_n)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform(
                (rem_n < cfg.group_n).select(rem_n, fx.Int32(cfg.group_n))
            )
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        row0 = _uniform(m_block * BM)
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)
        half_strips = _uniform(half_n >> 5)

        raw_p = _uniform(n_block * WAVES + wave)
        p_ok = raw_p < half_panels
        safe_p = _uniform(p_ok.select(raw_p, fx.Int32(0)))
        s32_g = _uniform(safe_p >> 1)
        sub = _uniform(safe_p & 1)
        s32_u = _uniform(s32_g + half_strips)

        w_base = (
            _uniform(s32_g * (G * _CODE_BYTES) + sub * 256),
            _uniform(s32_u * (G * _CODE_BYTES) + sub * 256),
        )
        f_base = (
            _uniform(s32_g * (G * _FACTOR_BYTES) + sub * 32),
            _uniform(s32_u * (G * _FACTOR_BYTES) + sub * 32),
        )
        out_col0 = _uniform(safe_p * 16)

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        voff_w = ((pos << 1) | half) << 3
        voff_f = half << 4
        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        if const_expr(USE_QP):
            last_mt = _uniform(((m + 15) >> 4) - 1)
            m_tile0 = _uniform(m_block * TILES)
            a_qp_base = []
            a_lds_off = []
            for ci in range_constexpr(A_CHUNKS):
                u = _uniform(wave * A_CHUNKS + ci)
                u_t = _uniform(u >> 3)
                u_c8 = _uniform(u & 7)
                mt_c = _uniform(
                    (m_tile0 + u_t < last_mt).select(m_tile0 + u_t, last_mt)
                )
                a_qp_base.append(_uniform(mt_c * (G * 4096) + u_c8 * 512))
                a_lds_off.append(_uniform(u_t * 256 + u_c8 * 32))

            def _fetch_a_tile(g_val, t_i: int):
                return [
                    _load(
                        ap,
                        lane << 4,
                        width=4,
                        soffset=_uniform(
                            a_qp_base[t_i * CHUNKS_PER_T + j] + g_val * 4096
                        ),
                    )
                    for j in range_constexpr(CHUNKS_PER_T)
                ]

            def _store_a_tile(vecs, buf_v4, t_i: int) -> None:
                for j in range_constexpr(CHUNKS_PER_T):
                    ci = t_i * CHUNKS_PER_T + j
                    _lds_store_v4(
                        lds_i32, _uniform(buf_v4 + a_lds_off[ci]) + lane, vecs[j]
                    )
        else:
            lane_row = lane >> 4
            lane_k16 = lane & 15
            c_idx = lane_k16 >> 2
            sub_b32 = (lane_k16 >> 1) & 1
            half_k = lane_k16 & 1
            a_row_off = []
            a_dw_hi = []
            for pi in range_constexpr(ROW_PAIRS):
                pair_idx = _uniform(wave * ROW_PAIRS + pi)
                lrow = pair_idx * 2 + lane_row
                t_i = lrow >> 4
                pos_t = lrow & 15
                wm_lane = (half_k << 4) | pos_t
                a_row_off.append(_clamp_m(row0 + lrow) * K + (lane_k16 << 4))
                a_dw_hi.append(
                    ((t_i * 256 + c_idx * 32 + wm_lane) << 2) + (sub_b32 << 1)
                )

            def _fetch_a_tile(g_val, t_i: int):
                so = _uniform(g_val * GROUP)
                return [
                    _load(ap, a_row_off[t_i * PAIRS_PER_T + j], width=4, soffset=so)
                    for j in range_constexpr(PAIRS_PER_T)
                ]

            def _store_a_tile(vecs, buf_v4, t_i: int) -> None:
                base_dw = _uniform(buf_v4 << 2)
                for j in range_constexpr(PAIRS_PER_T):
                    pi = t_i * PAIRS_PER_T + j
                    h0, h1, l0, l1 = _nibbles_v2(vecs[j])
                    dw = base_dw + a_dw_hi[pi]
                    _lds_store_v2(lds_i32, dw, h0, h1)
                    _lds_store_v2(lds_i32, dw + 512, l0, l1)

        def _fetch_w_panel(p_idx: int, g_val):
            so0 = _uniform(w_base[p_idx] + g_val * _CODE_BYTES)
            return [
                _load(
                    qwp,
                    voff_w,
                    width=2,
                    hint=cfg.w_hint,
                    soffset=_uniform(so0 + b32 * 512),
                )
                for b32 in range_constexpr(8)
            ]

        def _fetch_f_raw(g_val):
            ws_list, of_list = [], []
            for p_idx in range_constexpr(2):
                so = _uniform(f_base[p_idx] + g_val * _FACTOR_BYTES)
                ws_list.append(_load(wsp, voff_f, width=4, soffset=so))
                of_list.append(_load(ofp, voff_f, width=4, soffset=so))
            return ws_list, of_list

        sx_row_off = [_clamp_m(row0 + t * 16 + pos) * (G * 4) for t in range_constexpr(TILES)]

        def _fetch_sx1(g_val, t: int):
            return _load(sp, sx_row_off[t], width=1, soffset=_uniform(g_val * 4))

        CELLS_P = TILES * 8
        part = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)]
        if const_expr(HAS_TOTAL):
            total = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)]
            for p_idx in range_constexpr(2):
                total[p_idx].fill(0)

        w_reg = [
            [fx.make_rmem_tensor(2, fx.Int32) for _ in range_constexpr(8)]
            for _ in range_constexpr(2)
        ]

        def _put_w_p(p_loc: int, w_p):
            for b in range_constexpr(8):
                w_reg[p_loc][b][0] = w_p[b][0]
                w_reg[p_loc][b][1] = w_p[b][1]

        def _get_w_p(p_loc: int):
            return [
                [fx.Int32(w_reg[p_loc][b][0]), fx.Int32(w_reg[p_loc][b][1])]
                for b in range_constexpr(8)
            ]

        # Prologue
        for t_i in range_constexpr(TILES):
            _store_a_tile(_fetch_a_tile(fx.Int32(0), t_i), fx.Int32(0), t_i)
        w0i = _fetch_w_panel(0, fx.Int32(0))
        w1i = _fetch_w_panel(1, fx.Int32(0))
        _lds_barrier(_strip_barrier)
        _put_w_p(0, w0i)
        _put_w_p(1, w1i)
        _sched_barrier(0)

        for seg_i in range(SEGS):
            for p_idx in range_constexpr(2):
                part[p_idx].fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                bb = _uniform(g_val & 1)
                cur_v4 = _uniform(bb * HALF_V4)
                nxt_v4 = _uniform((1 - bb) * HALF_V4)

                ws_raw, of_raw = _fetch_f_raw(g_val)
                sx_cur = _fetch_sx1(g_val, 0)
                _sched_barrier(0)

                prev_dot = None
                prev_p = 0
                prev_t = 0
                prev_sx = None
                a_pf = None

                for k in range_constexpr(2 * TILES):
                    t = k // 2
                    p = k % 2
                    bhi = cur_v4 + t * 256 + lane
                    blo = bhi + 128
                    wp = _get_w_p(p)

                    # High-plane: strict 2-chunk (8-VGPR) streaming window
                    a0_v = _lds_load_v4(lds_i32, bhi)
                    a1_v = _lds_load_v4(lds_i32, bhi + 32)
                    acc = _wmma_iu4_init(
                        wp[0], [fx.Int32(a0_v[0]), fx.Int32(a0_v[1])]
                    )
                    acc = _wmma_iu4(
                        wp[1], [fx.Int32(a0_v[2]), fx.Int32(a0_v[3])], acc, True
                    )
                    a2_v = _lds_load_v4(lds_i32, bhi + 64)
                    acc = _wmma_iu4(
                        wp[2], [fx.Int32(a1_v[0]), fx.Int32(a1_v[1])], acc, True
                    )
                    acc = _wmma_iu4(
                        wp[3], [fx.Int32(a1_v[2]), fx.Int32(a1_v[3])], acc, True
                    )
                    a3_v = _lds_load_v4(lds_i32, bhi + 96)
                    acc = _wmma_iu4(
                        wp[4], [fx.Int32(a2_v[0]), fx.Int32(a2_v[1])], acc, True
                    )
                    acc = _wmma_iu4(
                        wp[5], [fx.Int32(a2_v[2]), fx.Int32(a2_v[3])], acc, True
                    )
                    al0_v = _lds_load_v4(lds_i32, blo)
                    acc = _wmma_iu4(
                        wp[6], [fx.Int32(a3_v[0]), fx.Int32(a3_v[1])], acc, True
                    )
                    acc = _wmma_iu4(
                        wp[7], [fx.Int32(a3_v[2]), fx.Int32(a3_v[3])], acc, True
                    )

                    _sched_barrier(0)
                    if const_expr(p == 1):
                        a_pf = _fetch_a_tile(g_nxt, t)
                        _sched_barrier(0)
                    sh_el = [None] * 8
                    prev_val = [None] * 8
                    if const_expr(k > 0):
                        z_prev = _unpack_f16v8_scaled(of_raw[prev_p], _POW2_46)
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                        if const_expr(k > 0):
                            prev_val[i] = _fma(prev_sx, z_prev[i], prev_dot[i])
                    sh = llvm.mlir_undef(v8)
                    for i in range_constexpr(8):
                        sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                    acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                    _sched_barrier(0)

                    # Low-plane: strict 2-chunk (8-VGPR) streaming window
                    al1_v = _lds_load_v4(lds_i32, blo + 32)
                    acc = _wmma_iu4(
                        wp[0], [fx.Int32(al0_v[0]), fx.Int32(al0_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[1], [fx.Int32(al0_v[2]), fx.Int32(al0_v[3])], acc, False
                    )
                    al2_v = _lds_load_v4(lds_i32, blo + 64)
                    acc = _wmma_iu4(
                        wp[2], [fx.Int32(al1_v[0]), fx.Int32(al1_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[3], [fx.Int32(al1_v[2]), fx.Int32(al1_v[3])], acc, False
                    )
                    al3_v = _lds_load_v4(lds_i32, blo + 96)
                    acc = _wmma_iu4(
                        wp[4], [fx.Int32(al2_v[0]), fx.Int32(al2_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[5], [fx.Int32(al2_v[2]), fx.Int32(al2_v[3])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[6], [fx.Int32(al3_v[0]), fx.Int32(al3_v[1])], acc, False
                    )
                    acc = _wmma_iu4(
                        wp[7], [fx.Int32(al3_v[2]), fx.Int32(al3_v[3])], acc, False
                    )

                    if const_expr(t == TILES - 1):
                        _sched_barrier(0)
                        _put_w_p(p, _fetch_w_panel(p, g_nxt))

                    _sched_barrier(0)
                    cur_dot = [None] * 8
                    if const_expr(k > 0):
                        d_prev = _unpack_f16v8_scaled(ws_raw[prev_p], _POW2_M46)
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                        if const_expr(k > 0):
                            part[prev_p][prev_t * 8 + i] = _fma(
                                d_prev[i],
                                prev_val[i],
                                part[prev_p][prev_t * 8 + i],
                            )
                    _sched_barrier(0)

                    prev_dot = cur_dot
                    prev_p = p
                    prev_t = t
                    if const_expr(p == 0):
                        prev_sx = fx.Int32(sx_cur).to(fx.Float32)
                    if const_expr(p == 1):
                        if const_expr(t + 1 < TILES):
                            sx_cur = _fetch_sx1(g_val, t + 1)
                        _store_a_tile(a_pf, nxt_v4, t)

                z_last = _unpack_f16v8_scaled(of_raw[prev_p], _POW2_46)
                d_last = _unpack_f16v8_scaled(ws_raw[prev_p], _POW2_M46)
                for i in range_constexpr(8):
                    pv = _fma(prev_sx, z_last[i], prev_dot[i])
                    part[prev_p][prev_t * 8 + i] = _fma(
                        d_last[i], pv, part[prev_p][prev_t * 8 + i]
                    )

                _lds_barrier(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(2):
                    for c_i in range_constexpr(CELLS_P):
                        total[p_idx][c_i] = fx.Float32(total[p_idx][c_i]) + fx.Float32(
                            part[p_idx][c_i]
                        )

        # Direct coalesced BF16 `h_out` store + exact tile_peaks via LDS reuse
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((out_col0 + ep_half * 8) >> 1)

        # Barrier before reusing A-LDS for wave-peak scratch
        _lds_barrier(_strip_barrier)
        for t in range_constexpr(TILES):
            row = row0 + t * 16 + ep_pos
            row_valid = row < m
            row_safe = row_valid.select(row, fx.Int32(0))
            scale = fx.Float32(xs[row_safe])
            row_base_dw = fx.Int64(row) * half_n_dw

            words = []
            w_pk = fx.Float32(0.0)
            for e in range_constexpr(4):
                g0 = fx.Float32(res[0][t * 8 + 2 * e])
                u0 = fx.Float32(res[1][t * 8 + 2 * e])
                g1 = fx.Float32(res[0][t * 8 + 2 * e + 1])
                u1 = fx.Float32(res[1][t * 8 + 2 * e + 1])
                if const_expr(not HAS_TOTAL):
                    g0 = fx.Float32(0.0) + g0
                    u0 = fx.Float32(0.0) + u0
                    g1 = fx.Float32(0.0) + g1
                    u1 = fx.Float32(0.0) + u1
                h0_raw, h0_f = _swiglu_bf16(g0, u0, scale, single_round)
                h1_raw, h1_f = _swiglu_bf16(g1, u1, scale, single_round)
                words.append(_bf16_pair_raw(h0_raw, h1_raw))
                w_pk = _maxnum(w_pk, _maxnum(_fabs(h0_f), _fabs(h1_f)))

            if row_valid & p_ok:
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    hp + (row_base_dw + col0_dw),
                )
            w_pk = p_ok.select(w_pk, fx.Float32(0.0))
            peer_pk = fx.Float32(w_pk.shuffle_xor(16, 32))
            w_pk = _maxnum(w_pk, peer_pk)
            if ep_half == 0:
                lrow = t * 16 + ep_pos
                fx.ptr_store(w_pk.bitcast(fx.Int32), lds_i32 + (lrow * WAVES + wave))

        _lds_barrier(_strip_barrier)
        if wave == 0:
            for r_pass in range_constexpr((BM + 31) // 32):
                lr = ep_lane + r_pass * 32
                if lr < BM:
                    pk_acc = fx.Float32(0.0)
                    for w_i in range_constexpr(WAVES):
                        v_i32 = fx.Int32(fx.ptr_load(lds_i32 + (lr * WAVES + w_i)))
                        pk_acc = _maxnum(pk_acc, v_i32.bitcast(fx.Float32))
                    out_row = row0 + lr
                    if out_row < m:
                        fx.ptr_store(pk_acc, pkp + (out_row * grid_n + n_block))

    @flyc.jit
    def _launch(
        a_in: fx.Tensor,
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
            a_in, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Routing & Per-Op Spec Parsing (`VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC`)
# ---------------------------------------------------------------------------


def _op_tag(n: int, k: int) -> tuple[str, str] | None:
    if (n, k) == (39936, 6656):
        return ("tp1", "gu")
    if (n, k) == (6656, 19968):
        return ("tp1", "down")
    if (n, k) == (8704, 6656):
        return ("tp1", "qkv")
    if (n, k) == (6656, 4096):
        return ("tp1", "o")
    if (n, k) == (19968, 6656):
        return ("tp2", "gu")
    if (n, k) == (6656, 9984):
        return ("tp2", "down")
    if (n, k) == (4352, 6656):
        return ("tp2", "qkv")
    if (n, k) == (6656, 2048):
        return ("tp2", "o")
    return None


def _parse_spec() -> dict[str, str]:
    global _spec_cache
    raw = (
        getattr(envs, "VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC", "auto") or "auto"
    ).strip()
    if _spec_cache is not None and _spec_cache[0] == raw:
        return _spec_cache[1]
    out: dict[str, str] = {}
    if raw and raw.lower() != "auto":
        for item in raw.split(","):
            item = item.strip()
            if "=" in item:
                k_s, v_s = item.split("=", 1)
                out[k_s.strip().lower()] = v_s.strip()
    _spec_cache = (raw, out)
    return out


def pick_r9700_midm_w4a8(m: int, n: int, k: int) -> R9700MidmGemmConfig | None:
    """Select 64-CU `gfx1201` mid-M W4A8 linear config (`17 <= M <= 255`)."""
    if m < 17 or m > 255 or n % 32 != 0 or k % GROUP != 0:
        return None
    tag = _op_tag(n, k)
    if tag is None:
        return None
    tp_s, op = tag
    if op == "gu":
        return None
    spec = _parse_spec()
    for key in (
        f"{tp_s}_{op}:{m}",
        f"{n}x{k}:{m}",
        f"{op}:{m}",
        f"{tp_s}_{op}",
        f"{n}x{k}",
        op,
    ):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = GEMM_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC gemm: {name!r}"
                )
            return cfg
    # Balanced initial auto policy targeting 64 CUs with 0 wasted rows
    if m <= 32:
        if op in ("qkv", "o") and tp_s == "tp2":
            return GEMM_CONFIGS["alds_32x32_w2_p1_gn4"]
        return GEMM_CONFIGS["alds_32x64_w4_p1_gn4"]
    if m <= 48:
        return GEMM_CONFIGS["alds_48x64_w4_p1_gn4"]
    if m <= 64:
        return GEMM_CONFIGS["alds_32x64_w4_p1_gn4"]
    if m <= 96:
        return GEMM_CONFIGS["qp_32x128_w4_p2_gn4"]
    if m <= 128:
        return GEMM_CONFIGS["qp_32x128_w8_p1_gn4"]
    return GEMM_CONFIGS["qp_32x256_w8_p2_gn4"]


def pick_r9700_midm_swiglu(m: int, n: int, k: int) -> R9700MidmSwiGluConfig | None:
    """Select 64-CU `gfx1201` mid-M fused SwiGLU config (`17 <= M <= 255`)."""
    if m < 17 or m > 255 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    tag = _op_tag(n, k)
    if tag is None or tag[1] != "gu":
        return None
    tp_s, op = tag
    spec = _parse_spec()
    for key in (
        f"{tp_s}_{op}:{m}",
        f"{n}x{k}:{m}",
        f"{op}:{m}",
        f"swiglu:{m}",
        f"{tp_s}_{op}",
        f"{n}x{k}",
        op,
        "swiglu",
    ):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = SWIGLU_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC swiglu: {name!r}"
                )
            return cfg
    if m <= 32:
        return SWIGLU_CONFIGS["alds_sw_32x64_w4_gn4"]
    if m <= 48:
        return SWIGLU_CONFIGS["alds_sw_48x64_w4_gn4"]
    if m <= 64:
        return SWIGLU_CONFIGS["alds_sw_32x128_w8_gn4"]
    if m <= 96:
        return SWIGLU_CONFIGS["qp_sw_48x128_w8_gn4"]
    return SWIGLU_CONFIGS["qp_sw_32x128_w8_gn4"]


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def r9700_midm_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: R9700MidmGemmConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> torch.Tensor:
    """Execute 64-CU `gfx1201` mid-M single-load paired-plane W4A8 GEMM."""
    (m, k), n = qx.shape, ws.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    cfg = config or pick_r9700_midm_w4a8(m, n, k)
    if cfg is None:
        raise ValueError(f"No R9700 mid-M W4A8 config for ({m}, {n}, {k})")
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (n + cfg.bn - 1) // cfg.bn
    grid_total = grid_m * grid_n

    logger.info_once("Glimmer R9700 mid-M v1 (%s) is active.", cfg.family)

    a_in = _make_qp(qx).reshape(-1) if cfg.family == "qp" else qx.reshape(-1).view(torch.int32)
    launch, _ = _get_midm_gemm_launcher(
        k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant
    )
    ckey = ("r97m_gemm", qx.device, k, cfg, _strip_barrier, _mutant)
    _run_compiled(
        ckey,
        launch,
        (
            a_in,
            xs.reshape(-1),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            y.reshape(-1).view(torch.int32),
        ),
        (int(m), int(n), int(grid_m), int(grid_n), int(grid_total), _stream(qx)),
        waves_per_eu=cfg.waves_per_eu if cfg.waves_per_eu > 0 else None,
    )
    return y


def r9700_midm_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: R9700MidmSwiGluConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of R9700 mid-M fused SwiGLU -> `(h_out [M, N/2] BF16, tile_peaks)`."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config or pick_r9700_midm_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(f"No R9700 mid-M SwiGLU config for ({m}, {n}, {k})")
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    grid_total = grid_m * grid_n

    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    tile_peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, tile_peaks

    logger.info_once("Glimmer R9700 mid-M v1 (%s) is active.", cfg.family)

    a_in = (
        _make_qp(qx).reshape(-1)
        if cfg.family == "qp_sw"
        else qx.reshape(-1).view(torch.int32)
    )
    launch, _ = _get_midm_swiglu_launcher(
        k, cfg, single_round, _strip_barrier=_strip_barrier, _mutant=_mutant
    )
    ckey = ("r97m_swiglu", qx.device, k, cfg, single_round, _strip_barrier, _mutant)
    _run_compiled(
        ckey,
        launch,
        (
            a_in,
            xs.reshape(-1),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.reshape(-1).view(torch.int32),
            tile_peaks.reshape(-1),
        ),
        (int(m), int(n), int(grid_m), int(grid_n), int(grid_total), _stream(qx)),
        waves_per_eu=cfg.waves_per_eu if cfg.waves_per_eu > 0 else None,
    )
    return h_out, tile_peaks


def r9700_midm_swiglu_quant(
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
    config: R9700MidmSwiGluConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full fused W4A8 `gate+up` + BF16 SwiGLU + exact TP1/TP2 INT8 quant."""
    from . import int4_rdna4

    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = r9700_midm_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    if parallel:
        # Preserve 1-launch P2P fused scale path at M <= 128 on TP2!
        if (
            peak_gather is None
            and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR
            and m <= 128
        ):
            from .rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_reduce_peak_quant,
            )

            fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
            if fused_res is not None:
                return fused_res
        local_peaks = int4_rdna4.reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"R9700 mid-M TP2 fused SwiGLU requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return int4_rdna4.peak_act_quant(h_out, global_peaks)
    return int4_rdna4.peak_act_quant(h_out, tile_peaks)


def warm_up_r9700_midm_w4a8(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile reachable `gfx1201` mid-M W4A8 kernels for `(N, K)` (0 late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    seen: set[R9700MidmGemmConfig] = set()
    # Scan every M in [17, 255] (deduplicated by config) so both exact-M SPEC
    # overrides and non-bucket auto-default fallbacks compile at startup.
    for m in range(17, 256):
        cfg = pick_r9700_midm_w4a8(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        r9700_midm_w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_r9700_midm_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_rounds: tuple[bool, ...] = (False, True),
) -> None:
    """Precompile reachable `gfx1201` mid-M SwiGLU kernels (0 late JIT)."""
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    seen: set[R9700MidmSwiGluConfig] = set()
    # Scan every M in [17, 255] (deduplicated by config) so both exact-M SPEC
    # overrides and non-bucket auto-default fallbacks compile at startup.
    for m in range(17, 256):
        cfg = pick_r9700_midm_swiglu(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        for sr in single_rounds:
            h_out, tile_peaks = r9700_midm_swiglu_peaks(
                qx, xs, sx, qw, ws, off, single_round=sr, config=cfg
            )
            int4_rdna4.peak_act_quant(h_out, tile_peaks)
            if parallel:
                int4_rdna4.reduce_row_peaks(tile_peaks)
                dummy_global = torch.zeros((m, 2), dtype=torch.float32, device=device)
                int4_rdna4.peak_act_quant(h_out, dummy_global)
