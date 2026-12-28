# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL 0.5.5 RDNA4 (`gfx1201`) Large-M W4A8 & Fused SwiGLU v6b
(`v6b_pipe` + `v6b_occ2` + fused `Gufo PR #2583` coalesced `sx_c`).

Opt-in behind `VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B=0` (default OFF) and
`VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC="auto"`.

Forensic ISA motivation (from `llvm-objdump --mcpu=gfx1201` of live `R9700_LARGEM_V6`
`alds_nodup_64x128_gn4` & `lin_nodup_64x256_gn4` at `194-203 TOPS` vs `284 TOPS`
pure WMMA+VALU ceiling):
1. Live `v6` already has **0** `v_mov_b32` loop-carried copies, BUT hits **4 real
   `gfx1201` hardware stalls** every `K=256` group:
   - **Occupancy wall (`V=255..256`):** `LDS=32,768 B` fits `2` 8-wave WGs/CU
     (`16` waves/CU), yet `V=255..256` forces `1` WG/CU (`8` waves/CU)!
   - **Late weight prefetch:** `wn[0]` is issued only `8` WMMAs before the next
     group's `s_wait_loadcnt_dscnt 0x1407`, and `wn[1]` has **0** WMMAs before
     the barrier -> all 8 waves of the sole WG/CU stall together on L2/GDDR6!
   - **4× `s_wait_loadcnt 0x0` full VMEM drains/group + scattered `sx`:**
     `sx_cur` is issued AFTER `d, z` and AFTER `a_pf`, forcing `4` full VMEM
     drains per group (`312` drains on `down_proj` `K=19968`) while reading
     `sx[row, g]` at `312 B` stride (`16x` cache-line amplification!).
   - **Runtime `step` overhead + cold LDS bubbles:** `g & 1`, `g + 1 < G`,
     `cur_v4`/`nxt_v4`, and `ds_load_b128` after tile completion add `52` SALUs,
     `10` `s_wait_alu`, and `~24`-cycle cold LDS stalls 4× per group.

Two genuinely orthogonal zero-duplication designs (reuses exact `int4_rdna4.pack()`
`qw` + `get_f32_factor_sidecar(ws, off)`, pointer-only FlyDSL ABI with `0`
`mark_shape_dynamic`, `0` inline asm, `0` `s_load_b256`, `0` `v_permlanex16`,
`0` spills, exact `SEG=13/8` FP32 order -> literal `diff_bytes == 0`):
- **Design 1 (`pipe_gu` / `pipe_lin`):** Preserves `32 ds_load_b128/grp` lowest-LDS
  traffic, fuses `Gufo PR #2583` `[g, m_tile16, pos]` coalesced `sx_c` right into
  `split_act_planes_sxc` (**0 extra launch**, `16x` less `sx` cache traffic on
  `down_proj`, `-3` VGPRs), hoists all `TILES` `sx` loads BEFORE `d, z` (**0**
  `s_wait_loadcnt 0x0` drains!), issues `wn[0]` immediately after `(t=TILES-1, p=0)`
  (`+16` WMMAs hiding!) and `wn[1]` in two halves during `(t=TILES-1, p=1)` low-
  plane, and applies `Citri PR 13` 2× static unroll of the `SEG` loop (compile-
  time `bb`, zero `s_cmp_lt`/`s_cselect` on pairs).
- **Design 2 (`occ2_gu` / `occ2_lin`):** Breaks the `V=256` occupancy wall on
  `BM=64` (and `BM=48`) to reach **`V <= 192` (`waves_per_eu=8`) + `LDS <= 32 KiB`
  = `2` WGs/CU (`16` waves/CU — 2× occupancy!!)** using panel-major `p=0 -> p=1`
  execution with 1-panel `buffer_load_b128` `d, z` (`16` VGPRs vs `32`, `0`
  `v_cndmask`), 2-chunk streaming `A`-LDS, coalesced `sx_c`, full 48-WMMA DB
  `w_nxt` on `BM=48`, and immediate VOPD-paired dequant + in-place `w` overwrite
  at `t=3` on `BM=64` (`V=189..190, sp=0, LDS=32 KiB, 2 WGs/CU`)!
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import math as fmath
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.logger import init_logger

from .int4_r9700_largem_gu_v6_flydsl import (
    GROUP,
    get_f32_factor_sidecar,
    segment_groups,
)

logger = init_logger(__name__)

_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)
_C_INIT_I32 = 0x3E22F983
_C0_I32_SIGNED = 0xE22F9830 - (1 << 32)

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


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 `gfx1201` Primitives (0 inline asm, 0 b256, 0 plx)
# ---------------------------------------------------------------------------


def _i16(v: int):
    return llvm.mlir_constant(ir.IntegerAttr.get(ir.IntegerType.get_signless(16), v))


def _i32(v):
    return fx.Int32(v).ir_value()


def _uniform(v):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(v)], [], [])
    )


def _lane_id():
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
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


def _load_f32v4(ptr, offset, soffset=0):
    v4 = ir.VectorType.get([4], ir.F32Type.get())
    res = llvm.call_intrinsic(
        v4,
        "llvm.amdgcn.raw.ptr.buffer.load.v4f32",
        [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Float32)


def _sload4_f32(ptr, dw_offset) -> list[fx.Float32]:
    """Load four FP32 SGPRs with native s_buffer_load_b128."""
    vec = fx.rocdl.s_buffer_load(ptr, _uniform(dw_offset), count=4)
    return [fx.Int32(vec[i]).bitcast(fx.Float32) for i in range_constexpr(4)]


def _store(ptr, offset, words, width: int = 4, soffset=0) -> None:
    if const_expr(width == 1):
        args = [
            _i32(words),
            fx.rocdl.get_buffer_rsrc(ptr),
            _i32(offset),
            _i32(soffset),
            _i32(0),
        ]
        llvm.call_intrinsic(None, "llvm.amdgcn.raw.ptr.buffer.store.i32", args, [], [])
        return
    vec = fx.Vector.from_elements(words, fx.Int32)
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(0),
    ]
    llvm.call_intrinsic(
        None, f"llvm.amdgcn.raw.ptr.buffer.store.v{width}i32", args, [], []
    )


def _split_barrier_arrive(_strip: bool) -> None:
    if const_expr(not _strip):
        llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.dscnt", [_i16(0)], [], [])
        llvm.call_intrinsic(None, "llvm.amdgcn.s.barrier.signal", [_i32(-1)], [], [])


def _split_barrier_wait(_strip: bool) -> None:
    if const_expr(not _strip):
        llvm.call_intrinsic(None, "llvm.amdgcn.s.barrier.wait", [_i16(-1)], [], [])


def _sched_barrier(mask: int = 0) -> None:
    llvm.call_intrinsic(None, "llvm.amdgcn.sched.barrier", [_i32(mask)], [], [])


def _lds_load_v4(lds_i32, v4_idx):
    v4 = fx.Vector.make_type(4, fx.Int32)
    return fx.ptr_load(lds_i32 + (v4_idx << 2), result_type=v4)


def _wmma_iu4_init(a2, b2):
    i32_ty = ir.IntegerType.get_signless(32)
    v8 = ir.VectorType.get([8], i32_ty)
    a_v = fx.Vector.from_elements(a2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(b2, fx.Int32).ir_value()
    c_init = llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(v8, ir.IntegerAttr.get(i32_ty, _C_INIT_I32))
    )
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, c_init, sign_a=False, sign_b=True, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _wmma_iu4(a2, b2, acc, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v = fx.Vector.from_elements(a2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(b2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=False, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _nibbles(words):
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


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


def _bf16_f32(val):
    bf = llvm.fptrunc(ir.BF16Type.get(), fx.Float32(val).ir_value())
    return fx.Float32(llvm.fpext(ir.F32Type.get(), bf))


def _swiglu_bf16(g_acc, u_acc, scale, single_round: bool):
    g_bf16 = _bf16_f32(fx.Float32(g_acc) * scale)
    u_bf16 = _bf16_f32(fx.Float32(u_acc) * scale)
    exp_v = fx.Float32(llvm.intr_exp((-g_bf16).ir_value()))
    act = g_bf16 / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = _bf16_f32(act)
    h_raw = llvm.fptrunc(ir.BF16Type.get(), (act * u_bf16).ir_value())
    h_f32 = fx.Float32(llvm.fpext(ir.F32Type.get(), h_raw))
    return h_raw, h_f32


def _bf16_pair_raw(h0_raw, h1_raw):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, h0_raw))
    b1 = llvm.zext(i32, llvm.bitcast(i16, h1_raw))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _bf16_pair_f32(v0, v1):
    h0 = llvm.fptrunc(ir.BF16Type.get(), fx.Float32(v0).ir_value())
    h1 = llvm.fptrunc(ir.BF16Type.get(), fx.Float32(v1).ir_value())
    return _bf16_pair_raw(h0, h1)


def _if_then(cond, fn) -> None:
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([])


def _run_compiled(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
    *,
    waves_per_eu: int | None = None,
) -> None:
    """Pointer-only FlyDSL ABI (`use_32bit_stride=True`, 0 `mark_shape_dynamic`)."""
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        if waves_per_eu is not None and waves_per_eu > 0:
            with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
                flyc.compile(launch, *wrapped, *runtime_args)
        else:
            flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    # flyc.compile executes once; do not launch its result again on this call.
    if waves_per_eu is not None and waves_per_eu > 0:
        with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
            compiled = flyc.compile(launch, *wrapped, *runtime_args)
    else:
        compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled


# ---------------------------------------------------------------------------
# Schedule Descriptors (Design 1: `pipe_*`, Design 2: `occ2_*`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class R9700LargeMV6bConfig:
    name: str
    family: str  # "pipe" | "occ2"
    is_gu: bool
    tiles_m: int  # 2 (BM=32), 3 (BM=48), 4 (BM=64)
    group_n: int = 4
    unroll2: bool = True  # Citri PR 13 2x static inner-loop unroll
    sx_coalesced: bool = True  # Gufo PR #2583 [g, m_tile16, pos] sx layout
    wpe: int | None = None  # 8 -> <=192 VGPRs (2 WGs/CU = 16 w/CU!)

    @property
    def bm(self) -> int:
        return self.tiles_m * 16

    @property
    def bn_out(self) -> int:
        return 128 if self.is_gu else 256


V6B_GU_CONFIGS: dict[str, R9700LargeMV6bConfig] = {
    # Design 1 (`pipe`): 32 ds_load/grp, early wn[0]+wn[1], 0 loadcnt(0) sx drains, 2x
    # unroll
    "pipe_gu_64x128_u2_sxc_gn4": R9700LargeMV6bConfig(
        "pipe_gu_64x128_u2_sxc_gn4", "pipe", True, 4, 4, True, True, None
    ),
    "pipe_gu_64x128_u2_sxc_gn8": R9700LargeMV6bConfig(
        "pipe_gu_64x128_u2_sxc_gn8", "pipe", True, 4, 8, True, True, None
    ),
    "pipe_gu_64x128_u1_sxc_gn4": R9700LargeMV6bConfig(
        "pipe_gu_64x128_u1_sxc_gn4", "pipe", True, 4, 4, False, True, None
    ),
    "pipe_gu_64x128_u1_row_gn4": R9700LargeMV6bConfig(
        "pipe_gu_64x128_u1_row_gn4", "pipe", True, 4, 4, False, False, None
    ),
    "pipe_gu_32x128_u2_sxc_gn4": R9700LargeMV6bConfig(
        "pipe_gu_32x128_u2_sxc_gn4", "pipe", True, 2, 4, True, True, 8
    ),
    # Design 2 (`occ2`): V <= 192 (2 WGs/CU = 16 w/CU!), 1-panel d/z, streaming A-LDS
    "occ2_gu_64x128_u1_sxc_gn4": R9700LargeMV6bConfig(
        "occ2_gu_64x128_u1_sxc_gn4", "occ2", True, 4, 4, False, True, 8
    ),
    "occ2_gu_64x128_u1_sxc_gn8": R9700LargeMV6bConfig(
        "occ2_gu_64x128_u1_sxc_gn8", "occ2", True, 4, 8, False, True, 8
    ),
    "occ2_gu_48x128_u2_sxc_gn4": R9700LargeMV6bConfig(
        "occ2_gu_48x128_u2_sxc_gn4", "occ2", True, 3, 4, True, True, 8
    ),
    "occ2_gu_48x128_u1_sxc_gn4": R9700LargeMV6bConfig(
        "occ2_gu_48x128_u1_sxc_gn4", "occ2", True, 3, 4, False, True, 8
    ),
}

V6B_LIN_CONFIGS: dict[str, R9700LargeMV6bConfig] = {
    # Design 1 (`pipe`)
    "pipe_lin_64x256_u2_sxc_gn4": R9700LargeMV6bConfig(
        "pipe_lin_64x256_u2_sxc_gn4", "pipe", False, 4, 4, True, True, None
    ),
    "pipe_lin_64x256_u2_sxc_gn8": R9700LargeMV6bConfig(
        "pipe_lin_64x256_u2_sxc_gn8", "pipe", False, 4, 8, True, True, None
    ),
    "pipe_lin_64x256_u1_sxc_gn4": R9700LargeMV6bConfig(
        "pipe_lin_64x256_u1_sxc_gn4", "pipe", False, 4, 4, False, True, None
    ),
    "pipe_lin_64x256_u1_row_gn4": R9700LargeMV6bConfig(
        "pipe_lin_64x256_u1_row_gn4", "pipe", False, 4, 4, False, False, None
    ),
    "pipe_lin_32x256_u2_sxc_gn4": R9700LargeMV6bConfig(
        "pipe_lin_32x256_u2_sxc_gn4", "pipe", False, 2, 4, True, True, 8
    ),
    # Design 2 (`occ2`): V <= 192 (2 WGs/CU = 16 w/CU!), 1-panel d/z, streaming A-LDS
    "occ2_lin_64x256_u1_sxc_gn4": R9700LargeMV6bConfig(
        "occ2_lin_64x256_u1_sxc_gn4", "occ2", False, 4, 4, False, True, 8
    ),
    "occ2_lin_64x256_u1_sxc_gn8": R9700LargeMV6bConfig(
        "occ2_lin_64x256_u1_sxc_gn8", "occ2", False, 4, 8, False, True, 8
    ),
    "occ2_lin_48x256_u2_sxc_gn4": R9700LargeMV6bConfig(
        "occ2_lin_48x256_u2_sxc_gn4", "occ2", False, 3, 4, True, True, 8
    ),
    "occ2_lin_48x256_u1_sxc_gn4": R9700LargeMV6bConfig(
        "occ2_lin_48x256_u1_sxc_gn4", "occ2", False, 3, 4, False, True, 8
    ),
}


# ---------------------------------------------------------------------------
# Fused Producer: `split_act_planes_sxc` (qx -> qp AND sx -> sx_c[g, mt, pos])
# ZERO extra kernel launch! 0 LDS, 0 barriers, tail-clamped 64B cache-line sx_c!
# ---------------------------------------------------------------------------


def _get_split_planes_sxc_launcher(K: int) -> Callable:
    key = ("r97_v6b_split_sxc", K)
    if key in _builders:
        return _builders[key][0]

    G = K // GROUP
    THREADS = 128
    kname = f"glimmer_r97_v6b_split_sxc_k{K}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        sx: fx.Tensor,
        qp: fx.Tensor,
        sx_c: fx.Tensor,
        m: fx.Int32,
        m_tiles: fx.Int32,
    ):
        xp, sp, qpp, sxc_p = _buffers(qx, sx, qp, sx_c)
        m_tile = _uniform(fx.block_idx.x)
        g = _uniform(fx.block_idx.y)
        tid = fx.thread_idx.x
        p = _uniform(tid >> 5)  # 0..3
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        row = m_tile * 16 + pos
        row_safe = (row < m).select(row, fx.Int32(0))
        src_voff = row_safe * K + (half << 4)
        src_soff0 = _uniform(g * GROUP + p * 64)
        src_soff1 = _uniform(src_soff0 + 32)

        v0 = _load(xp, src_voff, width=4, soffset=src_soff0)
        v1 = _load(xp, src_voff, width=4, soffset=src_soff1)

        # Piggyback Gufo PR #2583 [g, m_tile, pos] sx pack onto wave 0 half 0 (16 lanes
        # = 64B!)
        def _pack_sx():
            s_val = _load(sp, row_safe * (G * 4), width=1, soffset=_uniform(g * 4))
            dst_so = _uniform((g * m_tiles + m_tile) * 64)
            _store(sxc_p, pos << 2, s_val, width=1, soffset=dst_so)

        _if_then(tid < 16, _pack_sx)

        hi0, lo0 = _nibbles([fx.Int32(v0[i]) for i in range_constexpr(4)])
        hi1, lo1 = _nibbles([fx.Int32(v1[i]) for i in range_constexpr(4)])

        dst_voff = lane << 4
        base_soff = _uniform((m_tile * G + g) * 4096)
        _store(qpp, dst_voff, hi0 + hi1, width=4, soffset=_uniform(base_soff + p * 512))
        _store(
            qpp,
            dst_voff,
            lo0 + lo1,
            width=4,
            soffset=_uniform(base_soff + (4 + p) * 512),
        )

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        sx: fx.Tensor,
        qp: fx.Tensor,
        sx_c: fx.Tensor,
        m: fx.Int32,
        m_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, sx, qp, sx_c, m, m_tiles).launch(
            grid=(m_tiles, G, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def split_act_planes_sxc(
    qx: torch.Tensor, sx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse activation plane splitting and coalesced sx output."""
    m, k = qx.shape
    g = k // GROUP
    m_tiles = (m + 15) // 16
    qp = qx.new_empty((m_tiles, 16 * k), dtype=torch.int8)
    sx_c = sx.new_empty((g, m_tiles, 16), dtype=torch.int32)
    if m == 0:
        return qp, sx_c
    launch = _get_split_planes_sxc_launcher(k)
    _run_compiled(
        ("r97_v6b_split_sxc", qx.device, k),
        launch,
        (
            qx.reshape(-1).view(torch.int32),
            sx.reshape(-1),
            qp.reshape(-1).view(torch.int32),
            sx_c.reshape(-1),
        ),
        (int(m), int(m_tiles), _stream(qx)),
    )
    return qp, sx_c


# ---------------------------------------------------------------------------
# Shared Helpers for Swizzled Grid, Weight/Factor Addressing, and Epilogues
# ---------------------------------------------------------------------------


def _emit_swizzled_mn(pid, grid_m, grid_n, group_n: int):
    if const_expr(group_n == 1):
        return _uniform(pid % grid_m), _uniform(pid // grid_m)
    strip_size = _uniform(grid_m * group_n)
    strip = _uniform(pid // strip_size)
    first_n = _uniform(strip * group_n)
    rem_n = _uniform(grid_n - first_n)
    gsz_n = _uniform((rem_n < group_n).select(rem_n, fx.Int32(group_n)))
    in_strip = _uniform(pid % strip_size)
    return _uniform(in_strip // gsz_n), _uniform(first_n + in_strip % gsz_n)


def _emit_epilogue_gu(
    res,
    xs,
    hp,
    peak_p,
    lds_i32,
    row0,
    out_tile0,
    wave,
    tile_ok,
    m,
    half_n,
    grid_n,
    TILES: int,
    HAS_TOTAL: bool,
    single_round: bool,
    _strip_barrier: bool,
) -> None:
    WAVES = 8
    BM = TILES * 16
    ep_lane = _lane_id()
    ep_pos = ep_lane & 15
    ep_half = ep_lane >> 4
    n_half_dw = fx.Int64(half_n >> 1)
    grid_n_i64 = fx.Int64(grid_n)
    col0 = (out_tile0 + wave) * 16 + ep_half * 8
    col0_dw = fx.Int64(col0 >> 1)

    for t in range_constexpr(TILES):
        _sched_barrier(0)
        r_in_wg = t * 16 + ep_pos
        row = row0 + r_in_wg
        row_valid = row < m
        row_safe = row_valid.select(row, fx.Int32(0))
        scale = fx.Float32(xs[row_safe])
        row_peak = fx.Float32(0.0)
        words = []
        for e in range_constexpr(4):
            g0 = fx.Float32(res[0][t * 8 + 2 * e])
            g1 = fx.Float32(res[0][t * 8 + 2 * e + 1])
            u0 = fx.Float32(res[1][t * 8 + 2 * e])
            u1 = fx.Float32(res[1][t * 8 + 2 * e + 1])
            if const_expr(not HAS_TOTAL):
                g0 = fx.Float32(0.0) + g0
                g1 = fx.Float32(0.0) + g1
                u0 = fx.Float32(0.0) + u0
                u1 = fx.Float32(0.0) + u1
            h0_raw, h0_f32 = _swiglu_bf16(g0, u0, scale, single_round)
            h1_raw, h1_f32 = _swiglu_bf16(g1, u1, scale, single_round)
            p_loc = _maxnum(_fabs(h0_f32), _fabs(h1_f32))
            row_peak = _maxnum(row_peak, tile_ok.select(p_loc, fx.Float32(0.0)))
            words.append(_bf16_pair_raw(h0_raw, h1_raw))

        def _do_store(row=row, words=words):
            fx.ptr_store(
                fx.Vector.from_elements(words, fx.Int32),
                hp + (fx.Int64(row) * n_half_dw + col0_dw),
            )

        _if_then(row_valid & tile_ok, _do_store)

        peer = fx.gpu.shuffle_xor(row_peak, 16, 32)
        row_peak = _maxnum(row_peak, peer)

        def _store_pk(r_in_wg=r_in_wg, row_peak=row_peak):
            fx.ptr_store(row_peak.bitcast(fx.Int32), lds_i32 + (r_in_wg * WAVES + wave))

        _if_then(ep_half == 0, _store_pk)

    _split_barrier_arrive(_strip_barrier)
    _split_barrier_wait(_strip_barrier)

    def _reduce_peaks():
        for r_pass in range_constexpr((BM + 31) // 32):
            lr = ep_lane + r_pass * 32

            def _do_lr(lr=lr):
                out_row = row0 + lr

                def _do_row(out_row=out_row, lr=lr):
                    base_idx = lr * WAVES
                    p_val = fx.Int32(
                        fx.ptr_load(lds_i32 + base_idx, result_type=fx.Int32)
                    ).bitcast(fx.Float32)
                    for w_i in range_constexpr(1, WAVES):
                        other = fx.Int32(
                            fx.ptr_load(
                                lds_i32 + (base_idx + w_i), result_type=fx.Int32
                            )
                        ).bitcast(fx.Float32)
                        p_val = _maxnum(p_val, other)
                    fx.ptr_store(
                        p_val,
                        peak_p
                        + (fx.Int64(out_row) * grid_n_i64 + fx.Int64(n_block_g[0])),
                    )

                _if_then(out_row < m, _do_row)

            if const_expr((r_pass + 1) * 32 <= BM):
                _do_lr()
            else:
                _if_then(lr < BM, _do_lr)

    n_block_g = [None]
    return _reduce_peaks, n_block_g


def _emit_epilogue_lin(
    res,
    xs,
    op,
    row0,
    safe_strip,
    strip_ok,
    m,
    n,
    TILES: int,
    HAS_TOTAL: bool,
) -> None:
    ep_lane = _lane_id()
    ep_pos = ep_lane & 15
    ep_half = ep_lane >> 4
    n_dw = fx.Int64(n >> 1)

    for t in range_constexpr(TILES):
        _sched_barrier(0)
        row = row0 + t * 16 + ep_pos
        row_valid = row < m
        row_safe = row_valid.select(row, fx.Int32(0))
        scale = fx.Float32(xs[row_safe])
        row_base_dw = fx.Int64(row) * n_dw

        for p_idx in range_constexpr(2):
            col0_dw = fx.Int64((safe_strip * 32 + p_idx * 16 + ep_half * 8) >> 1)
            words = []
            for e in range_constexpr(4):
                v0 = fx.Float32(res[p_idx][t * 8 + 2 * e])
                v1 = fx.Float32(res[p_idx][t * 8 + 2 * e + 1])
                if const_expr(not HAS_TOTAL):
                    v0 = fx.Float32(0.0) + v0
                    v1 = fx.Float32(0.0) + v1
                words.append(_bf16_pair_f32(v0 * scale, v1 * scale))

            def _do_store(row_base_dw=row_base_dw, col0_dw=col0_dw, words=words):
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    op + (row_base_dw + col0_dw),
                )

            _if_then(row_valid & strip_ok, _do_store)


# ---------------------------------------------------------------------------
# Design 1 (`pipe`): 32 `ds_load_b128`/grp + Early `wn[0]`/`wn[1]` + Zero
#                    `sx` `s_wait_loadcnt 0x0` Drains + Coalesced `sx_c` +
#                    `Citri PR 13` 2× Static Inner-Loop Unroll
# ---------------------------------------------------------------------------


def _get_v6b_pipe_launcher(
    K: int,
    cfg: R9700LargeMV6bConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    key = ("r97_v6b_pipe", K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "pipe"
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    TILES = cfg.tiles_m
    BM = TILES * 16
    WAVES = 8
    THREADS = 256
    A_CHUNKS = TILES
    HALF_V4 = TILES * 256
    PEAK_DW = BM * WAVES if cfg.is_gu else 0
    LDS_V4 = max(2 * HALF_V4, (PEAK_DW + 3) // 4)
    LDS_BYTES = LDS_V4 * 16

    sr_tag = f"_sr{int(single_round)}" if cfg.is_gu else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_v6b_{cfg.name}_k{K}{sr_tag}{bar_tag}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx_in: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n_dim: fx.Int32,  # half_n for GU, n for LIN
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, qwp, fp = _buffers(qp, sx_in, qw, fac)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _emit_swizzled_mn(pid, grid_m, grid_n, cfg.group_n)

        row0 = _uniform(m_block * BM)
        m_tiles = _uniform((m + 15) >> 4)
        last_mt = _uniform(m_tiles - 1)
        m_tile0 = _uniform(m_block * TILES)

        def _clamp_mt(mt):
            return _uniform((mt < last_mt).select(mt, last_mt))

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        # Precompute per-tile clamped m_tile index (SGPRs!)
        mt_clamped = [_clamp_mt(m_tile0 + t) for t in range_constexpr(TILES)]

        a_qp_base = []
        a_lds_off = []
        for ci in range_constexpr(A_CHUNKS):
            u = _uniform(wave * A_CHUNKS + ci)
            u_t = _uniform(u >> 3)
            u_c8 = _uniform(u & 7)
            a_qp_base.append(
                _uniform(_clamp_mt(m_tile0 + u_t) * (G * 4096) + u_c8 * 512)
            )
            a_lds_off.append(_uniform(u_t * 256 + u_c8 * 32))

        if const_expr(cfg.is_gu):
            out_tile0 = _uniform(n_block * 8)
            half_tiles16 = _uniform(n_dim >> 4)
            half_strips32 = _uniform(n_dim >> 5)
            raw_ot = _uniform(out_tile0 + wave)
            tile_ok = raw_ot < half_tiles16
            safe_ot = _uniform(tile_ok.select(raw_ot, fx.Int32(0)))
            gs = _uniform(safe_ot >> 1)
            sub16 = _uniform(safe_ot & 1)
            us = _uniform(gs + half_strips32)
            if const_expr(_mutant == "swap_panels"):
                wb = [
                    _uniform(us * (G * 4096) + sub16 * 256),
                    _uniform(gs * (G * 4096) + sub16 * 256),
                ]
                fb = [
                    _uniform(us * (G * 256) + sub16 * 128),
                    _uniform(gs * (G * 256) + sub16 * 128),
                ]
            else:
                wb = [
                    _uniform(gs * (G * 4096) + sub16 * 256),
                    _uniform(us * (G * 4096) + sub16 * 256),
                ]
                fb = [
                    _uniform(gs * (G * 256) + sub16 * 128),
                    _uniform(us * (G * 256) + sub16 * 128),
                ]
        else:
            strip0 = _uniform(n_block * 8)
            strips32_total = _uniform(n_dim >> 5)
            raw_strip = _uniform(strip0 + wave)
            tile_ok = raw_strip < strips32_total
            safe_strip = _uniform(tile_ok.select(raw_strip, fx.Int32(0)))
            w_strip_base = _uniform(safe_strip * (G * 4096))
            f_strip_base = _uniform(safe_strip * (G * 256))
            p0_s = 1 if const_expr(_mutant == "swap_panels") else 0
            p1_s = 1 - p0_s
            wb = [
                _uniform(w_strip_base + p0_s * 256),
                _uniform(w_strip_base + p1_s * 256),
            ]
            fb = [
                _uniform(f_strip_base + p0_s * 128),
                _uniform(f_strip_base + p1_s * 128),
            ]

        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        def _fetch_a1(g_val, ci: int):
            return _load(
                qpp, lane << 4, width=4, soffset=_uniform(a_qp_base[ci] + g_val * 4096)
            )

        def _store_a1(val, buf_v4, ci: int):
            fx.ptr_store(
                val, lds_i32 + ((_uniform(buf_v4 + a_lds_off[ci]) + lane) << 2)
            )

        def _fetch_w_part(p_idx: int, g_val, b_start: int, b_end: int):
            voff_w = (((lane & 15) << 1) | (lane >> 4)) << 3
            so0 = _uniform(wb[p_idx] + g_val * 4096)
            return [
                _load(qwp, voff_w, width=2, soffset=_uniform(so0 + b32 * 512))
                for b32 in range_constexpr(b_start, b_end)
            ]

        def _fetch_dz(g_val):
            voff_d0 = (lane >> 4) << 5
            gb = _uniform(g_val * 256)
            d_list, z_list = [], []
            for p_idx in range_constexpr(2):
                so = _uniform(fb[p_idx] + gb)
                dv0 = _load_f32v4(fp, voff_d0, soffset=so)
                dv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 16))
                zv0 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 64))
                zv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 80))
                d_list.append(
                    [
                        fx.Float32(dv0[0]),
                        fx.Float32(dv0[1]),
                        fx.Float32(dv0[2]),
                        fx.Float32(dv0[3]),
                        fx.Float32(dv1[0]),
                        fx.Float32(dv1[1]),
                        fx.Float32(dv1[2]),
                        fx.Float32(dv1[3]),
                    ]
                )
                z_list.append(
                    [
                        fx.Float32(zv0[0]),
                        fx.Float32(zv0[1]),
                        fx.Float32(zv0[2]),
                        fx.Float32(zv0[3]),
                        fx.Float32(zv1[0]),
                        fx.Float32(zv1[1]),
                        fx.Float32(zv1[2]),
                        fx.Float32(zv1[3]),
                    ]
                )
            return d_list, z_list

        def _fetch_sx1(g_val, t: int):
            """Single-VGPR coalesced (`Gufo PR #2583`) or row-major `sx` load."""
            if const_expr(cfg.sx_coalesced):
                return _load(
                    sp,
                    (lane & 15) << 2,
                    width=1,
                    soffset=_uniform((g_val * m_tiles + mt_clamped[t]) * 64),
                )
            return _load(
                sp,
                _clamp_m(row0 + t * 16 + (lane & 15)) * (G * 4),
                width=1,
                soffset=_uniform(g_val * 4),
            )

        CELLS_P = TILES * 8
        part = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)]
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)
            ]
            for p_idx in range_constexpr(2):
                total[p_idx].fill(0)

        w_reg = [
            [fx.make_rmem_tensor(2, fx.Int32) for _ in range_constexpr(8)]
            for _ in range_constexpr(2)
        ]

        def _put_w2(w0, w1):
            for b in range_constexpr(8):
                for j in range_constexpr(2):
                    w_reg[0][b][j] = w0[b][j]
                    w_reg[1][b][j] = w1[b][j]

        def _get_w2():
            return [
                [
                    fx.Vector.from_elements(
                        [fx.Int32(w_reg[p_loc][b][0]), fx.Int32(w_reg[p_loc][b][1])],
                        fx.Int32,
                    )
                    for b in range_constexpr(8)
                ]
                for p_loc in range_constexpr(2)
            ]

        def _run_group(g_val, g_nxt, cur_v4, nxt_v4):
            # Strict FIFO VMEM order: `sx_cur(0)` FIRST (before `d, z` -> 0
            # loadcnt(0)!),
            # keeping only 1 live `sx` VGPR (`-6` VGPRs -> 0 spills on u2!).
            sx_cur = _fetch_sx1(g_val, 0)
            d, z = _fetch_dz(g_val)
            _sched_barrier(0)

            w = _get_w2()
            wn0 = None
            wn1_lo = None
            wn1_hi = None
            prev_dot = None
            prev_p = 0
            prev_t = 0
            prev_sx = None
            ah = None
            al = None
            a_pf = None

            for k in range_constexpr(2 * TILES):
                t = k // 2
                p = k % 2
                bhi = cur_v4 + t * 256 + lane
                blo = bhi + 128
                if const_expr(p == 0):
                    ah = [
                        _lds_load_v4(lds_i32, bhi + c * 32) for c in range_constexpr(4)
                    ]
                wp = w[p]
                acc = _wmma_iu4_init(
                    [fx.Int32(wp[0][0]), fx.Int32(wp[0][1])],
                    [fx.Int32(ah[0][0]), fx.Int32(ah[0][1])],
                )
                acc = _wmma_iu4(
                    [fx.Int32(wp[1][0]), fx.Int32(wp[1][1])],
                    [fx.Int32(ah[0][2]), fx.Int32(ah[0][3])],
                    acc,
                    True,
                )
                for c in range_constexpr(1, 4):
                    acc = _wmma_iu4(
                        [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                        [fx.Int32(ah[c][0]), fx.Int32(ah[c][1])],
                        acc,
                        True,
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                        [fx.Int32(ah[c][2]), fx.Int32(ah[c][3])],
                        acc,
                        True,
                    )
                if const_expr(p == 0):
                    al = [
                        _lds_load_v4(lds_i32, blo + c * 32) for c in range_constexpr(4)
                    ]

                _sched_barrier(0)
                if const_expr(p == 1):
                    # When `sx_coalesced`, issue `sx_cur(t+1)` BEFORE `a_pf(t)` (1 VGPR
                    # addr).
                    # For non-coalesced row ablation, issue after `p=1` low-plane (-1
                    # VGPR -> 0 spills).
                    if const_expr(cfg.sx_coalesced and t + 1 < TILES):
                        sx_cur = _fetch_sx1(g_val, t + 1)
                    a_pf = _fetch_a1(g_nxt, t)
                    _sched_barrier(0)

                sh_el = [None] * 8
                prev_val = [None] * 8
                for i in range_constexpr(8):
                    m_i = (i + 1) & 7
                    sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                    if const_expr(k > 0):
                        if const_expr(_mutant == "drop_offset"):
                            prev_val[i] = prev_dot[i]
                        else:
                            prev_val[i] = _fma(prev_sx, z[prev_p][i], prev_dot[i])
                sh = llvm.mlir_undef(v8)
                for i in range_constexpr(8):
                    sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                _sched_barrier(0)

                if const_expr(t == TILES - 1 and p == 1):
                    # Split low-plane so `wn1[0..3]` issues HALFWAY through `p=1` (+4
                    # WMMAs hiding!)
                    for c in range_constexpr(2):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(al[c][0]), fx.Int32(al[c][1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(al[c][2]), fx.Int32(al[c][3])],
                            acc,
                            False,
                        )
                    _sched_barrier(0)
                    wn1_lo = _fetch_w_part(1, g_nxt, 0, 4)
                    _sched_barrier(0)
                    for c in range_constexpr(2, 4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(al[c][0]), fx.Int32(al[c][1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(al[c][2]), fx.Int32(al[c][3])],
                            acc,
                            False,
                        )
                    _sched_barrier(0)
                    wn1_hi = _fetch_w_part(1, g_nxt, 4, 8)
                else:
                    for c in range_constexpr(4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(al[c][0]), fx.Int32(al[c][1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(al[c][2]), fx.Int32(al[c][3])],
                            acc,
                            False,
                        )
                    if const_expr(t == TILES - 1 and p == 0):
                        # `w[0]` is 100% DEAD right here -> issue ALL 8 `wn[0]` loads
                        # 16 WMMAs (~150 cycles) EARLIER than live v6!
                        _sched_barrier(0)
                        wn0 = _fetch_w_part(0, g_nxt, 0, 8)

                _sched_barrier(0)
                cur_dot = [None] * 8
                for i in range_constexpr(8):
                    m_i = (i + 1) & 7
                    cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                    if const_expr(k > 0):
                        part[prev_p][prev_t * 8 + i] = _fma(
                            d[prev_p][i], prev_val[i], part[prev_p][prev_t * 8 + i]
                        )
                _sched_barrier(0)

                prev_dot = cur_dot
                prev_p = p
                prev_t = t
                if const_expr(p == 0):
                    prev_sx = fx.Int32(sx_cur).to(fx.Float32)
                if const_expr(p == 1 and t + 1 < TILES):
                    if const_expr(not cfg.sx_coalesced):
                        sx_cur = _fetch_sx1(g_val, t + 1)
                        _sched_barrier(0)
                    _store_a1(a_pf, nxt_v4, t)
                    _sched_barrier(0)

            for i in range_constexpr(8):
                pv = (
                    prev_dot[i]
                    if const_expr(_mutant == "drop_offset")
                    else _fma(prev_sx, z[prev_p][i], prev_dot[i])
                )
                part[prev_p][prev_t * 8 + i] = _fma(
                    d[prev_p][i], pv, part[prev_p][prev_t * 8 + i]
                )

            _put_w2(wn0, wn1_lo + wn1_hi)
            _store_a1(a_pf, nxt_v4, A_CHUNKS - 1)
            _split_barrier_arrive(_strip_barrier)
            _split_barrier_wait(_strip_barrier)
            _sched_barrier(0)

        # ---- Prologue ----
        for ci in range_constexpr(A_CHUNKS):
            _store_a1(_fetch_a1(fx.Int32(0), ci), fx.Int32(0), ci)
        w0i = _fetch_w_part(0, fx.Int32(0), 0, 8)
        w1i = _fetch_w_part(1, fx.Int32(0), 0, 8)
        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)
        _put_w2(w0i, w1i)
        _sched_barrier(0)

        # ---- Exact `SEG` Segmented K-Loop (1× or Citri PR 13 2× static unroll) ----
        for seg_i in range(SEGS):
            for p_idx in range_constexpr(2):
                part[p_idx].fill(0)
            seg_base = _uniform(seg_i * SEG)
            if const_expr(cfg.unroll2 and SEG >= 2):
                # `bb0 = seg_base & 1` is LOOP-INVARIANT across all `SEG // 2` pairs!
                bb0 = _uniform(seg_base & 1)
                v4_0 = _uniform(bb0 * HALF_V4)
                v4_1 = _uniform((1 - bb0) * HALF_V4)
                for pair_i in range(SEG // 2):
                    g0 = _uniform(seg_base + (pair_i << 1))
                    g1 = _uniform(g0 + 1)
                    if const_expr((SEG % 2) == 1):
                        g2 = _uniform(g1 + 1)
                    else:
                        g2 = _uniform((g1 + 1 < G).select(g1 + 1, fx.Int32(0)))
                    _run_group(g0, g1, v4_0, v4_1)
                    _run_group(g1, g2, v4_1, v4_0)
                if const_expr((SEG % 2) == 1):
                    g_last = _uniform(seg_base + (SEG - 1))
                    g_after = _uniform((g_last + 1 < G).select(g_last + 1, fx.Int32(0)))
                    _run_group(g_last, g_after, v4_0, v4_1)
            else:
                for step in range(SEG):
                    g_val = _uniform(seg_base + step)
                    g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                    bb = _uniform(g_val & 1)
                    cur_v4 = _uniform(bb * HALF_V4)
                    nxt_v4 = _uniform((1 - bb) * HALF_V4)
                    _run_group(g_val, g_nxt, cur_v4, nxt_v4)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(2):
                    for c in range_constexpr(CELLS_P):
                        total[p_idx][c] = fx.Float32(total[p_idx][c]) + fx.Float32(
                            part[p_idx][c]
                        )

        res = total if const_expr(HAS_TOTAL) else part
        if const_expr(cfg.is_gu):
            _reduce_peaks, n_block_g = _emit_epilogue_gu(
                res,
                xs,
                op,
                peak_p,
                lds_i32,
                row0,
                out_tile0,
                wave,
                tile_ok,
                m,
                n_dim,
                grid_n,
                TILES,
                HAS_TOTAL,
                single_round,
                _strip_barrier,
            )
            n_block_g[0] = n_block
            _if_then(wave == 0, _reduce_peaks)
        else:
            _emit_epilogue_lin(
                res, xs, op, row0, safe_strip, tile_ok, m, n_dim, TILES, HAS_TOTAL
            )

    @flyc.jit
    def _launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx_in: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n_dim: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx_in, qw, fac, out, peaks, m, n_dim, grid_m, grid_n).launch(
            grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 2 (`occ2`): `V <= 192` (`2` WGs/CU = `16` waves/CU — 2× Occupancy!)
#                    Panel-major 1-panel `d, z` + 2-Chunk Streaming `A`-LDS
#                    + Immediate VOPD Dequant (`BM=64`) / 48-WMMA DB (`BM=48`)!
# ---------------------------------------------------------------------------


def _get_v6b_occ2_launcher(
    K: int,
    cfg: R9700LargeMV6bConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    key = ("r97_v6b_occ2", K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "occ2"
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    TILES = cfg.tiles_m  # 3 (BM=48) or 4 (BM=64)
    BM = TILES * 16
    WAVES = 8
    THREADS = 256
    A_CHUNKS = TILES
    HALF_V4 = TILES * 256
    PEAK_DW = BM * WAVES if cfg.is_gu else 0
    LDS_V4 = max(2 * HALF_V4, (PEAK_DW + 3) // 4)
    LDS_BYTES = LDS_V4 * 16

    sr_tag = f"_sr{int(single_round)}" if cfg.is_gu else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_v6b_{cfg.name}_k{K}{sr_tag}{bar_tag}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx_in: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n_dim: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, qwp, fp = _buffers(qp, sx_in, qw, fac)
        op = fx.get_iter(out)
        peak_p = fx.get_iter(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _emit_swizzled_mn(pid, grid_m, grid_n, cfg.group_n)

        row0 = _uniform(m_block * BM)
        m_tiles = _uniform((m + 15) >> 4)
        last_mt = _uniform(m_tiles - 1)
        m_tile0 = _uniform(m_block * TILES)

        def _clamp_mt(mt):
            return _uniform((mt < last_mt).select(mt, last_mt))

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        mt_clamped = [_clamp_mt(m_tile0 + t) for t in range_constexpr(TILES)]

        a_qp_base = []
        a_lds_off = []
        for ci in range_constexpr(A_CHUNKS):
            u = _uniform(wave * A_CHUNKS + ci)
            u_t = _uniform(u >> 3)
            u_c8 = _uniform(u & 7)
            a_qp_base.append(
                _uniform(_clamp_mt(m_tile0 + u_t) * (G * 4096) + u_c8 * 512)
            )
            a_lds_off.append(_uniform(u_t * 256 + u_c8 * 32))

        if const_expr(cfg.is_gu):
            out_tile0 = _uniform(n_block * 8)
            half_tiles16 = _uniform(n_dim >> 4)
            half_strips32 = _uniform(n_dim >> 5)
            raw_ot = _uniform(out_tile0 + wave)
            tile_ok = raw_ot < half_tiles16
            safe_ot = _uniform(tile_ok.select(raw_ot, fx.Int32(0)))
            gs = _uniform(safe_ot >> 1)
            sub16 = _uniform(safe_ot & 1)
            us = _uniform(gs + half_strips32)
            if const_expr(_mutant == "swap_panels"):
                wb = [
                    _uniform(us * (G * 4096) + sub16 * 256),
                    _uniform(gs * (G * 4096) + sub16 * 256),
                ]
                fb = [
                    _uniform(us * (G * 256) + sub16 * 128),
                    _uniform(gs * (G * 256) + sub16 * 128),
                ]
            else:
                wb = [
                    _uniform(gs * (G * 4096) + sub16 * 256),
                    _uniform(us * (G * 4096) + sub16 * 256),
                ]
                fb = [
                    _uniform(gs * (G * 256) + sub16 * 128),
                    _uniform(us * (G * 256) + sub16 * 128),
                ]
        else:
            strip0 = _uniform(n_block * 8)
            strips32_total = _uniform(n_dim >> 5)
            raw_strip = _uniform(strip0 + wave)
            tile_ok = raw_strip < strips32_total
            safe_strip = _uniform(tile_ok.select(raw_strip, fx.Int32(0)))
            w_strip_base = _uniform(safe_strip * (G * 4096))
            f_strip_base = _uniform(safe_strip * (G * 256))
            p0_s = 1 if const_expr(_mutant == "swap_panels") else 0
            p1_s = 1 - p0_s
            wb = [
                _uniform(w_strip_base + p0_s * 256),
                _uniform(w_strip_base + p1_s * 256),
            ]
            fb = [
                _uniform(f_strip_base + p0_s * 128),
                _uniform(f_strip_base + p1_s * 128),
            ]

        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        def _fetch_a1(g_val, ci: int):
            return _load(
                qpp, lane << 4, width=4, soffset=_uniform(a_qp_base[ci] + g_val * 4096)
            )

        def _store_a1(val, buf_v4, ci: int):
            fx.ptr_store(
                val, lds_i32 + ((_uniform(buf_v4 + a_lds_off[ci]) + lane) << 2)
            )

        def _fetch_w_part(p_idx: int, g_val, b_start: int, b_end: int):
            voff_w = (((lane & 15) << 1) | (lane >> 4)) << 3
            so0 = _uniform(wb[p_idx] + g_val * 4096)
            return [
                _load(qwp, voff_w, width=2, soffset=_uniform(so0 + b32 * 512))
                for b32 in range_constexpr(b_start, b_end)
            ]

        def _fetch_dz_panel(p_idx: int, g_val):
            """Load one panel using buffer_load_b128."""
            voff_d0 = (lane >> 4) << 5
            so = _uniform(fb[p_idx] + g_val * 256)
            dv0 = _load_f32v4(fp, voff_d0, soffset=so)
            dv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 16))
            zv0 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 64))
            zv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 80))
            d_p = [
                fx.Float32(dv0[0]),
                fx.Float32(dv0[1]),
                fx.Float32(dv0[2]),
                fx.Float32(dv0[3]),
                fx.Float32(dv1[0]),
                fx.Float32(dv1[1]),
                fx.Float32(dv1[2]),
                fx.Float32(dv1[3]),
            ]
            z_p = [
                fx.Float32(zv0[0]),
                fx.Float32(zv0[1]),
                fx.Float32(zv0[2]),
                fx.Float32(zv0[3]),
                fx.Float32(zv1[0]),
                fx.Float32(zv1[1]),
                fx.Float32(zv1[2]),
                fx.Float32(zv1[3]),
            ]
            return d_p, z_p

        def _fetch_sx1(g_val, t: int):
            if const_expr(cfg.sx_coalesced):
                return _load(
                    sp,
                    (lane & 15) << 2,
                    width=1,
                    soffset=_uniform((g_val * m_tiles + mt_clamped[t]) * 64),
                )
            return _load(
                sp,
                _clamp_m(row0 + t * 16 + (lane & 15)) * (G * 4),
                width=1,
                soffset=_uniform(g_val * 4),
            )

        CELLS_P = TILES * 8
        part = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)]
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)
            ]
            for p_idx in range_constexpr(2):
                total[p_idx].fill(0)

        w_cur_reg = [fx.make_rmem_tensor(2, fx.Int32) for _ in range_constexpr(8)]

        def _put_w1(w_p):
            for b in range_constexpr(8):
                w_cur_reg[b][0] = w_p[b][0]
                w_cur_reg[b][1] = w_p[b][1]

        def _get_w1():
            return [
                fx.Vector.from_elements(
                    [fx.Int32(w_cur_reg[b][0]), fx.Int32(w_cur_reg[b][1])], fx.Int32
                )
                for b in range_constexpr(8)
            ]

        # `TILES <= 3` (BM=48): plenty of VGPRs (`96` acc) for full 48-WMMA DB `w_nxt`!
        # `TILES == 4` (BM=64): `128` acc VGPRs -> overwrite `w` in-place at `t=3`
        # low-plane
        #   so peak stays `<= 192` VGPRs (`0` spills, `2` WGs/CU = `16` waves/CU!).
        DB_W_PANEL = TILES <= 3

        def _run_panel(
            p: int,
            g_val,
            g_nxt,
            cur_v4,
            nxt_v4,
            wp,
            issue_a_pf: bool,
        ):
            sx_cur = _fetch_sx1(g_val, 0)
            d_p, z_p = _fetch_dz_panel(p, g_val)
            _sched_barrier(0)

            w_nxt_lo = None
            w_nxt_hi = None
            w_nxt_full = None
            prev_dot = None
            prev_t = 0
            prev_sx = None
            a_pf = None
            nxt_p = 1 - p
            nxt_g_w = g_val if const_expr(p == 0) else g_nxt

            for t in range_constexpr(TILES):
                bhi = cur_v4 + t * 256 + lane
                blo = bhi + 128

                # Full 2-chunk (`8`-VGPR) streaming `ah` works cleanly for BOTH BM=48
                # and BM=64 (`BM=64` finishes dequant per-tile -> kills `prev_dot` 8
                # VGPRs!)
                a0 = _lds_load_v4(lds_i32, bhi)
                a1 = _lds_load_v4(lds_i32, bhi + 32)
                acc = _wmma_iu4_init(
                    [fx.Int32(wp[0][0]), fx.Int32(wp[0][1])],
                    [fx.Int32(a0[0]), fx.Int32(a0[1])],
                )
                acc = _wmma_iu4(
                    [fx.Int32(wp[1][0]), fx.Int32(wp[1][1])],
                    [fx.Int32(a0[2]), fx.Int32(a0[3])],
                    acc,
                    True,
                )
                a2 = _lds_load_v4(lds_i32, bhi + 64)
                acc = _wmma_iu4(
                    [fx.Int32(wp[2][0]), fx.Int32(wp[2][1])],
                    [fx.Int32(a1[0]), fx.Int32(a1[1])],
                    acc,
                    True,
                )
                acc = _wmma_iu4(
                    [fx.Int32(wp[3][0]), fx.Int32(wp[3][1])],
                    [fx.Int32(a1[2]), fx.Int32(a1[3])],
                    acc,
                    True,
                )
                a3 = _lds_load_v4(lds_i32, bhi + 96)
                acc = _wmma_iu4(
                    [fx.Int32(wp[4][0]), fx.Int32(wp[4][1])],
                    [fx.Int32(a2[0]), fx.Int32(a2[1])],
                    acc,
                    True,
                )
                acc = _wmma_iu4(
                    [fx.Int32(wp[5][0]), fx.Int32(wp[5][1])],
                    [fx.Int32(a2[2]), fx.Int32(a2[3])],
                    acc,
                    True,
                )
                acc = _wmma_iu4(
                    [fx.Int32(wp[6][0]), fx.Int32(wp[6][1])],
                    [fx.Int32(a3[0]), fx.Int32(a3[1])],
                    acc,
                    True,
                )
                acc = _wmma_iu4(
                    [fx.Int32(wp[7][0]), fx.Int32(wp[7][1])],
                    [fx.Int32(a3[2]), fx.Int32(a3[3])],
                    acc,
                    True,
                )

                _sched_barrier(0)
                if const_expr(DB_W_PANEL and t == 0):
                    w_nxt_full = _fetch_w_part(nxt_p, nxt_g_w, 0, 8)
                    _sched_barrier(0)

                sh_el = [None] * 8
                prev_val = [None] * 8
                for i in range_constexpr(8):
                    m_i = (i + 1) & 7
                    sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                    if const_expr(DB_W_PANEL and t > 0):
                        if const_expr(_mutant == "drop_offset"):
                            prev_val[i] = prev_dot[i]
                        else:
                            prev_val[i] = _fma(prev_sx, z_p[i], prev_dot[i])
                sh = llvm.mlir_undef(v8)
                for i in range_constexpr(8):
                    sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                if const_expr(DB_W_PANEL and t > 0):
                    for i in range_constexpr(8):
                        part[p][prev_t * 8 + i] = _fma(
                            d_p[i], prev_val[i], part[p][prev_t * 8 + i]
                        )
                _sched_barrier(0)
                if const_expr(issue_a_pf):
                    a_pf = _fetch_a1(g_nxt, t)
                    _sched_barrier(0)

                if const_expr((not DB_W_PANEL) and issue_a_pf):
                    # 1-chunk (`4`-VGPR) `al` stream while `a_pf` (`4` VGPRs) is live
                    # -> `-4` VGPRs -> `occ2_64` hits `V <= 190, sp = 0, wg/CU = 2`!
                    for c in range_constexpr(4):
                        al_c = _lds_load_v4(lds_i32, blo + c * 32)
                        _sched_barrier(0)
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(al_c[0]), fx.Int32(al_c[1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(al_c[2]), fx.Int32(al_c[3])],
                            acc,
                            False,
                        )
                        _sched_barrier(0)
                        if const_expr(t == TILES - 1 and c == 1):
                            w_nxt_lo = _fetch_w_part(nxt_p, nxt_g_w, 0, 4)
                            _sched_barrier(0)
                        if const_expr(t == TILES - 1 and c == 3):
                            w_nxt_hi = _fetch_w_part(nxt_p, nxt_g_w, 4, 8)
                else:
                    al0 = _lds_load_v4(lds_i32, blo)
                    al1 = _lds_load_v4(lds_i32, blo + 32)
                    acc = _wmma_iu4(
                        [fx.Int32(wp[0][0]), fx.Int32(wp[0][1])],
                        [fx.Int32(al0[0]), fx.Int32(al0[1])],
                        acc,
                        False,
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[1][0]), fx.Int32(wp[1][1])],
                        [fx.Int32(al0[2]), fx.Int32(al0[3])],
                        acc,
                        False,
                    )
                    al2 = _lds_load_v4(lds_i32, blo + 64)
                    acc = _wmma_iu4(
                        [fx.Int32(wp[2][0]), fx.Int32(wp[2][1])],
                        [fx.Int32(al1[0]), fx.Int32(al1[1])],
                        acc,
                        False,
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[3][0]), fx.Int32(wp[3][1])],
                        [fx.Int32(al1[2]), fx.Int32(al1[3])],
                        acc,
                        False,
                    )
                    if const_expr((not DB_W_PANEL) and t == TILES - 1):
                        _sched_barrier(0)
                        w_nxt_lo = _fetch_w_part(nxt_p, nxt_g_w, 0, 4)
                        _sched_barrier(0)
                    al3 = _lds_load_v4(lds_i32, blo + 96)
                    acc = _wmma_iu4(
                        [fx.Int32(wp[4][0]), fx.Int32(wp[4][1])],
                        [fx.Int32(al2[0]), fx.Int32(al2[1])],
                        acc,
                        False,
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[5][0]), fx.Int32(wp[5][1])],
                        [fx.Int32(al2[2]), fx.Int32(al2[3])],
                        acc,
                        False,
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[6][0]), fx.Int32(wp[6][1])],
                        [fx.Int32(al3[0]), fx.Int32(al3[1])],
                        acc,
                        False,
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[7][0]), fx.Int32(wp[7][1])],
                        [fx.Int32(al3[2]), fx.Int32(al3[3])],
                        acc,
                        False,
                    )
                    if const_expr((not DB_W_PANEL) and t == TILES - 1):
                        _sched_barrier(0)
                        w_nxt_hi = _fetch_w_part(nxt_p, nxt_g_w, 4, 8)

                _sched_barrier(0)
                if const_expr(DB_W_PANEL):
                    cur_dot = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                    _sched_barrier(0)
                    prev_dot = cur_dot
                    prev_t = t
                    prev_sx = fx.Int32(sx_cur).to(fx.Float32)
                else:
                    # Immediate VOPD-paired dequant (`4x dual_sub + 4x dual_fmac + 4x
                    # dual_fmac`)
                    # -> ZERO `prev_dot` carryover (`-8` VGPRs) AND full dual-issue!
                    sx_f = fx.Int32(sx_cur).to(fx.Float32)
                    dots = [
                        c0_f32 - fx.Int32(acc[i]).bitcast(fx.Float32)
                        for i in range_constexpr(8)
                    ]
                    if const_expr(_mutant == "drop_offset"):
                        pvs = dots
                    else:
                        pvs = [_fma(sx_f, z_p[i], dots[i]) for i in range_constexpr(8)]
                    for i in range_constexpr(8):
                        part[p][t * 8 + i] = _fma(d_p[i], pvs[i], part[p][t * 8 + i])
                    _sched_barrier(0)

                if const_expr(t + 1 < TILES):
                    sx_cur = _fetch_sx1(g_val, t + 1)
                if const_expr(issue_a_pf):
                    _store_a1(a_pf, nxt_v4, t)
                    _sched_barrier(0)

            if const_expr(DB_W_PANEL):
                for i in range_constexpr(8):
                    pv = (
                        prev_dot[i]
                        if const_expr(_mutant == "drop_offset")
                        else _fma(prev_sx, z_p[i], prev_dot[i])
                    )
                    part[p][prev_t * 8 + i] = _fma(d_p[i], pv, part[p][prev_t * 8 + i])

            return w_nxt_full if const_expr(DB_W_PANEL) else (w_nxt_lo + w_nxt_hi)

        def _run_group(g_val, g_nxt, cur_v4, nxt_v4):
            w1 = _run_panel(0, g_val, g_nxt, cur_v4, nxt_v4, _get_w1(), False)
            _sched_barrier(0)
            w0_nxt = _run_panel(1, g_val, g_nxt, cur_v4, nxt_v4, w1, True)
            _put_w1(w0_nxt)
            _split_barrier_arrive(_strip_barrier)
            _split_barrier_wait(_strip_barrier)
            _sched_barrier(0)

        # ---- Prologue ----
        for ci in range_constexpr(A_CHUNKS):
            _store_a1(_fetch_a1(fx.Int32(0), ci), fx.Int32(0), ci)
        w0i = _fetch_w_part(0, fx.Int32(0), 0, 8)
        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)
        _put_w1(w0i)
        _sched_barrier(0)

        for seg_i in range(SEGS):
            for p_idx in range_constexpr(2):
                part[p_idx].fill(0)
            seg_base = _uniform(seg_i * SEG)
            if const_expr(cfg.unroll2 and SEG >= 2):
                bb0 = _uniform(seg_base & 1)
                v4_0 = _uniform(bb0 * HALF_V4)
                v4_1 = _uniform((1 - bb0) * HALF_V4)
                for pair_i in range(SEG // 2):
                    g0 = _uniform(seg_base + (pair_i << 1))
                    g1 = _uniform(g0 + 1)
                    if const_expr((SEG % 2) == 1):
                        g2 = _uniform(g1 + 1)
                    else:
                        g2 = _uniform((g1 + 1 < G).select(g1 + 1, fx.Int32(0)))
                    _run_group(g0, g1, v4_0, v4_1)
                    _run_group(g1, g2, v4_1, v4_0)
                if const_expr((SEG % 2) == 1):
                    g_last = _uniform(seg_base + (SEG - 1))
                    g_after = _uniform((g_last + 1 < G).select(g_last + 1, fx.Int32(0)))
                    _run_group(g_last, g_after, v4_0, v4_1)
            else:
                for step in range(SEG):
                    g_val = _uniform(seg_base + step)
                    g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                    bb = _uniform(g_val & 1)
                    cur_v4 = _uniform(bb * HALF_V4)
                    nxt_v4 = _uniform((1 - bb) * HALF_V4)
                    _run_group(g_val, g_nxt, cur_v4, nxt_v4)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(2):
                    for c in range_constexpr(CELLS_P):
                        total[p_idx][c] = fx.Float32(total[p_idx][c]) + fx.Float32(
                            part[p_idx][c]
                        )

        res = total if const_expr(HAS_TOTAL) else part
        if const_expr(cfg.is_gu):
            _reduce_peaks, n_block_g = _emit_epilogue_gu(
                res,
                xs,
                op,
                peak_p,
                lds_i32,
                row0,
                out_tile0,
                wave,
                tile_ok,
                m,
                n_dim,
                grid_n,
                TILES,
                HAS_TOTAL,
                single_round,
                _strip_barrier,
            )
            n_block_g[0] = n_block
            _if_then(wave == 0, _reduce_peaks)
        else:
            _emit_epilogue_lin(
                res, xs, op, row0, safe_strip, tile_ok, m, n_dim, TILES, HAS_TOTAL
            )

    @flyc.jit
    def _launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx_in: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n_dim: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx_in, qw, fac, out, peaks, m, n_dim, grid_m, grid_n).launch(
            grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Spec Parsing & Dispatch Routing (`VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC`)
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
        getattr(envs, "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC", "auto") or "auto"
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


def pick_r9700_largem_v6b_gu(m: int, n: int, k: int) -> R9700LargeMV6bConfig | None:
    if m < 128 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    spec = _parse_spec()
    tag = _op_tag(n, k)
    keys = [f"{n}x{k}:{m}", f"gu:{m}", f"{n}x{k}", "gu"]
    if tag is not None:
        tp_s, op = tag
        keys = [f"{tp_s}_{op}:{m}", f"{tp_s}_{op}"] + keys
    for key in keys:
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = V6B_GU_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC gu: {name!r}"
                )
            return cfg
    use_32 = (m < 384) or (1 <= (m % 64) <= 32)
    return V6B_GU_CONFIGS[
        "pipe_gu_32x128_u2_sxc_gn4" if use_32 else "pipe_gu_64x128_u2_sxc_gn4"
    ]


def pick_r9700_largem_v6b_lin(m: int, n: int, k: int) -> R9700LargeMV6bConfig | None:
    if m < 128 or n < 256 or n > 65536 or n % 32 != 0 or k % GROUP != 0:
        return None
    spec = _parse_spec()
    tag = _op_tag(n, k)
    keys = [f"{n}x{k}:{m}", f"{n}x{k}", "lin"]
    if tag is not None:
        tp_s, op = tag
        keys = [f"{tp_s}_{op}:{m}", f"{op}:{m}", f"{tp_s}_{op}", op] + keys
    for key in keys:
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = V6B_LIN_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC lin: {name!r}"
                )
            return cfg
    use_32 = (m < 384) or (1 <= (m % 64) <= 32)
    return V6B_LIN_CONFIGS[
        "pipe_lin_32x256_u2_sxc_gn4" if use_32 else "pipe_lin_64x256_u2_sxc_gn4"
    ]


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def _get_launcher(
    k: int,
    cfg: R9700LargeMV6bConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    if cfg.family == "pipe":
        return _get_v6b_pipe_launcher(
            k,
            cfg,
            single_round=single_round,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    return _get_v6b_occ2_launcher(
        k,
        cfg,
        single_round=single_round,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )


def w4a8_largem_lin_v6b(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    fac: torch.Tensor | None = None,
    config: R9700LargeMV6bConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Large-M `gfx1201` v6b standalone W4A8 (`down`, `qkv`, `o`) -> BF16 `[M, N]`."""
    m, k = qx.shape
    n = ws.shape[0]
    cfg = config if config is not None else pick_r9700_largem_v6b_lin(m, n, k)
    if cfg is None or cfg.is_gu:
        raise ValueError(
            f"Unsupported R9700 v6b lin config/shape: {cfg}, ({m},{n},{k})"
        )
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    grid_m = -(-m // cfg.bm)
    grid_n = -(-n // cfg.bn_out)
    if cfg.sx_coalesced:
        qp, sx_in = split_act_planes_sxc(qx, sx)
    else:
        from .int4_rdna4_iu4_swiglu_flydsl import split_act_planes

        qp = split_act_planes(qx)
        sx_in = sx
    sidecar = fac if fac is not None else get_f32_factor_sidecar(ws, off)
    dummy_peaks = xs  # never written by lin epilogue
    launch, _ = _get_launcher(k, cfg, False, _strip_barrier, _mutant)
    logger.info_once("Glimmer R9700 large-M v6b (%s) is active.", cfg.name)
    _run_compiled(
        ("r97_v6b_lin", qx.device, k, cfg, _strip_barrier, _mutant),
        launch,
        (
            qp.reshape(-1).view(torch.int32),
            xs.reshape(-1),
            sx_in.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            sidecar.reshape(-1).view(torch.int32),
            out.reshape(-1).view(torch.int32),
            dummy_peaks.reshape(-1),
        ),
        (int(m), int(n), int(grid_m), int(grid_n), int(grid_m * grid_n), _stream(qx)),
        waves_per_eu=cfg.wpe,
    )
    return out


def w4a8_largem_gu_v6b_bf16(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    fac: torch.Tensor | None = None,
    single_round: bool = False,
    config: R9700LargeMV6bConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of R9700 large-M v6b fused SwiGLU -> `(h_out, tile_peaks)`."""
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    cfg = config if config is not None else pick_r9700_largem_v6b_gu(m, n, k)
    if cfg is None or not cfg.is_gu:
        raise ValueError(f"Unsupported R9700 v6b gu config/shape: {cfg}, ({m},{n},{k})")
    grid_m = -(-m // cfg.bm)
    grid_n = -(-half_n // cfg.bn_out)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, peaks
    if cfg.sx_coalesced:
        qp, sx_in = split_act_planes_sxc(qx, sx)
    else:
        from .int4_rdna4_iu4_swiglu_flydsl import split_act_planes

        qp = split_act_planes(qx)
        sx_in = sx
    sidecar = fac if fac is not None else get_f32_factor_sidecar(ws, off)
    launch, _ = _get_launcher(k, cfg, bool(single_round), _strip_barrier, _mutant)
    logger.info_once("Glimmer R9700 large-M v6b (%s) is active.", cfg.name)
    _run_compiled(
        ("r97_v6b_gu", qx.device, k, cfg, bool(single_round), _strip_barrier, _mutant),
        launch,
        (
            qp.reshape(-1).view(torch.int32),
            xs.reshape(-1),
            sx_in.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            sidecar.reshape(-1).view(torch.int32),
            h_out.reshape(-1).view(torch.int32),
            peaks.reshape(-1),
        ),
        (
            int(m),
            int(half_n),
            int(grid_m),
            int(grid_n),
            int(grid_m * grid_n),
            _stream(qx),
        ),
        waves_per_eu=cfg.wpe,
    )
    return h_out, peaks


def w4a8_largem_gu_v6b_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    fac: torch.Tensor | None = None,
    single_round: bool = False,
    parallel: bool = False,
    peak_gather=None,
    config: R9700LargeMV6bConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full R9700 large-M v6b fused SwiGLU + exact TP1/TP2 INT8 quant."""
    from .int4_rdna4_iu4_swiglu_flydsl import _finish_swiglu_quant

    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = w4a8_largem_gu_v6b_bf16(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        fac=fac,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    return _finish_swiglu_quant(
        h_out, tile_peaks, parallel=parallel, peak_gather=peak_gather
    )


def warm_up_largem_lin_v6b(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    fac = get_f32_factor_sidecar(ws, off)
    seen: set[R9700LargeMV6bConfig] = set()
    qx = torch.zeros((64, k), dtype=torch.int8, device=device)
    xs = torch.ones((64,), dtype=torch.float32, device=device)
    sx = torch.zeros((64, groups), dtype=torch.int32, device=device)
    for m in (128, 256, 257, 384, 512, 1024, 2048):
        cfg = pick_r9700_largem_v6b_lin(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        w4a8_largem_lin_v6b(qx, xs, sx, qw, ws, off, fac=fac, config=cfg)


def warm_up_largem_gu_v6b(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_rounds: tuple[bool, ...] = (False, True),
) -> None:
    from .int4_rdna4_iu4_swiglu_flydsl import peak_act_quant, reduce_row_peaks

    n, groups = ws.shape
    k = groups * GROUP
    half_n = n // 2
    device = qw.device
    fac = get_f32_factor_sidecar(ws, off)
    seen: set[R9700LargeMV6bConfig] = set()
    seen_t: set[int] = set()
    qx = torch.zeros((64, k), dtype=torch.int8, device=device)
    xs = torch.ones((64,), dtype=torch.float32, device=device)
    sx = torch.zeros((64, groups), dtype=torch.int32, device=device)
    for m in (128, 256, 257, 384, 512, 1024, 2048):
        cfg = pick_r9700_largem_v6b_gu(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        h_out = tile_peaks = None
        for sr in single_rounds:
            h_out, tile_peaks = w4a8_largem_gu_v6b_bf16(
                qx, xs, sx, qw, ws, off, fac=fac, single_round=sr, config=cfg
            )
        t_val = tile_peaks.shape[1]
        if t_val not in seen_t:
            seen_t.add(t_val)
            row_p = tile_peaks if t_val == 1 else reduce_row_peaks(tile_peaks)
            peak_act_quant(h_out, row_p)
    if parallel:
        dummy_h = torch.zeros((32, half_n), dtype=torch.bfloat16, device=device)
        dummy_p2 = torch.zeros((32, 2), dtype=torch.float32, device=device)
        peak_act_quant(dummy_h, dummy_p2)
