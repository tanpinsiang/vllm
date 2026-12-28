# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) Mid-M (`M = 224..640`) Official
INT4 W4A8/INT8 GEMM & Fused SwiGLU Suite (Version 3 — Design 1 `v3_u4` + Design 2 `v3_i8`).

Built specifically for the `M = 224, 256, 384, 512, 640` decode wall measured in
`mi-g4-60` (`16.41 ms/step` = `57.2%` of the `c128` round across `gu + dn + qkv`,
plus `o` + `head`), attacking ALL 5 measured root causes simultaneously with
TWO genuinely distinct structural architectures:

  - **Design 1 (`v3_u4`): Native `v_mfma_i32_32x32x32_i8` Packed-U4 + Exact FP32
    `v_mfma_f32_32x32x2_f32` ExecuTorch Prologue + 3-Stage 1-Barrier/Panel Ring**
      * Reads EXISTING `int4_gfx950.pack()` `qw [N, K/2]` directly (`0.5 B/w`,
        ZERO weight sidecar VRAM, `gu` 137 MB fits 100% in MI355X's 256 MiB MALL,
        `head` 693 MB cuts HBM traffic in HALF vs expanded INT8!) via 100%
        coalesced 16-byte `buffer_load_dwordx4`!
      * Unpacks uncooked `[0, 15]` uint4 nibbles (`3` VALU ops/dword vs `7` in
        centered `s3u4`/`d4u4` — **2.33x fewer unpack ops**, ZERO centering!).
      * Hoists `sum_g sx[m,g] * (ws[n,g] * off[n,g])` OUT of the K-loop into an
        exact IEEE-754 FP32 `v_mfma_f32_32x32x2_f32` prologue overlapped behind
        the cold-L2 initial A/B fetches (ZERO `sx` loads, ZERO `off` unpack,
        ZERO `C_bf16x2` sidecar, `rel_l2 < 2e-5` on `gu`!).
      * Pre-converts `ws` FP16->FP32 ONCE per lane before wave-private LDS store
        (`1-2` `v_cvt_f32_f16`/group vs `32-64` in `s2` — **32x reduction**!).
      * Tile-by-tile interleaved `dequant` on `k32 == 0` reuses `dots` AGPRs in
        place (ZERO double-buffered `dots`, freeing 64-128 regs -> **3-4 WGs/CU**
        on 4-wave tiles, `8` waves/CU on `128x128h`, `192x128h`, `128x256`,
        `256x128`!).
      * 3-stage `BK=128` async-G2S A-LDS ring: ONLY **2 `s_barrier`s per 256-col
        group** (`1` per panel!) and **0 `vmcnt(0)`** in the K-loop!
      * Clean N-tail `num_records` support unlocks `BN=128/256` + `BM=256` on
        `lm_head` (`N = 202048`, `202048 % 128 == 64`), halving `head` HBM traffic!

  - **Design 2 (`v3_i8`): Low-Barrier `v_mfma_i32_16x16x64_i8` + Centered-INT8
    `B-LDS` (`0` Unpack VALU!) + Exact FP32 `v_mfma_f32_16x16x4_f32` Prologue +
    Full `sk in {1, 2, 3, 4}` + 3-Stage 1-Barrier/Panel Ring**
      * Fixes ALL 3 bottlenecks that held `d4i8` back at `M = 224..640`:
        (1) Adds `sk in {1, 2, 3, 4}` (unlocking full CU utilization on `dn`, `qkv`, `o`),
        (2) Cuts barriers from `8` -> **`2` per 256-col group** (`4x` fewer!),
        (3) Replaces BF16x2 offset (`rel_l2 = 2.9e-4` rejected on `gu`) with exact
            FP32 `v_mfma_f32_16x16x4_f32` (`rel_l2 < 2e-5`, `0` `C_bf16x2` sidecar!).
      * Pre-converted FP32 `ws` + interleaved `dequant` -> only **`25%` VALU/MFMA**
        ratio with `0` unpack VALU!
      * Supports exact `M = 224` (`BM = 224` single-block!) and `M = 640` (`BM = 160`!).

All kernels are gated behind default-OFF `VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3=0`,
use pointer-only FlyDSL ABI (`0` `mark_shape_dynamic`, `_run_compiled`, `KARG_PRELOAD`),
enforce `pk_bad == 0`, `pk_opsel == 0`, `0` spills, and exact W4A8 Official INT4 math.
"""

import functools
import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch

import vllm.envs as envs
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

GROUP = 256
_BLOCK_K = 128
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
_OOB_SENTINEL = 0x7FFFFF00

DEFAULT_MIN_M = 192
DEFAULT_MAX_M = 768


def _run(launcher, *args, device=None):
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    return _run_compiled(launcher, *args, torch.cuda.current_stream(device))


# ---------------------------------------------------------------------------
# Configs & Named Tile Catalogs (Design 1 `v3_u4` + Design 2 `v3_i8`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V3U4GemmConfig:
    """Design 1: Native `32x32x32_i8` packed-u4 + exact FP32 `32x32x2` prologue."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    sk: int = 1
    gm: int = 8
    weight_cache: int = 0
    wpe: int = 0  # 0 = default, 2/3/4 = waves_per_eu hint

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def wm(self) -> int:
        return self.bm // (self.mw * 32)

    @property
    def wn(self) -> int:
        return self.bn // (self.nw * 32)

    @property
    def tag(self) -> str:
        sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_u4{sk_s}_gm{self.gm}{wc_s}"
        )


@dataclass(frozen=True)
class V3U4SwigluConfig:
    """Design 1: Native `32x32x32_i8` packed-u4 fused `gate_up + SiLU*up + peaks`."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    gm: int = 8
    weight_cache: int = 0
    wpe: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def wm(self) -> int:
        return self.bm // (self.mw * 32)

    @property
    def wn_half(self) -> int:
        return self.bn_half // (self.nw * 32)

    @property
    def tag(self) -> str:
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_u4_gm{self.gm}{wc_s}"
        )


@dataclass(frozen=True)
class V3I8GemmConfig:
    """Design 2: Low-barrier `16x16x64_i8` + centered-i8 B-LDS + exact FP32 prologue."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    sk: int = 1
    gm: int = 8
    weight_cache: int = 0
    wpe: int = 2

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def wm16(self) -> int:
        return self.bm // (self.mw * 16)

    @property
    def wn16(self) -> int:
        return self.bn // (self.nw * 16)

    @property
    def tag(self) -> str:
        sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_i8lds{sk_s}_gm{self.gm}{wc_s}"
        )


@dataclass(frozen=True)
class V3I8SwigluConfig:
    """Design 2: Low-barrier `16x16x64_i8` + centered-i8 B-LDS fused SwiGLU."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    gm: int = 8
    weight_cache: int = 0
    wpe: int = 2

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def wm16(self) -> int:
        return self.bm // (self.mw * 16)

    @property
    def wn16_half(self) -> int:
        return self.bn_half // (self.nw * 16)

    @property
    def tag(self) -> str:
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_i8lds_gm{self.gm}{wc_s}"
        )


# Named standalone GEMM tiles:
#   name -> (family, bm, bn, mw, nw, sk, gm, wpe)
V3_STANDALONE_TILES: dict[str, tuple[str, int, int, int, int, int, int, int]] = {
    # --- Design 1 (`u4`): Native 32x32x32_i8 packed-u4, 0 sidecar VRAM ---
    "64x128_1x4w_u4_sk1": ("u4", 64, 128, 1, 4, 1, 8, 4),
    "64x128_1x4w_u4_sk2": ("u4", 64, 128, 1, 4, 2, 8, 4),
    "64x128_1x4w_u4_sk3": ("u4", 64, 128, 1, 4, 3, 8, 4),
    "64x128_1x4w_u4_sk4": ("u4", 64, 128, 1, 4, 4, 8, 4),
    "96x128_1x4w_u4_sk1": ("u4", 96, 128, 1, 4, 1, 8, 3),
    "96x128_1x4w_u4_sk2": ("u4", 96, 128, 1, 4, 2, 8, 3),
    "96x128_1x4w_u4_sk3": ("u4", 96, 128, 1, 4, 3, 8, 3),
    "128x128_1x4w_u4_sk1": ("u4", 128, 128, 1, 4, 1, 8, 2),
    "128x128_1x4w_u4_sk2": ("u4", 128, 128, 1, 4, 2, 8, 2),
    "128x128_1x4w_u4_sk3": ("u4", 128, 128, 1, 4, 3, 8, 2),
    "128x128_1x4w_u4_sk4": ("u4", 128, 128, 1, 4, 4, 8, 2),
    "128x64_2x2w_u4_sk1": ("u4", 128, 64, 2, 2, 1, 8, 4),
    "128x64_2x2w_u4_sk2": ("u4", 128, 64, 2, 2, 2, 8, 4),
    "64x256_1x4w_u4_sk1": ("u4", 64, 256, 1, 4, 1, 8, 2),
    "64x256_1x4w_u4_sk2": ("u4", 64, 256, 1, 4, 2, 8, 2),
    "64x256_1x4w_u4_sk3": ("u4", 64, 256, 1, 4, 3, 8, 2),
    "128x256_2x4w_u4_sk1": ("u4", 128, 256, 2, 4, 1, 8, 2),
    "128x256_2x4w_u4_sk2": ("u4", 128, 256, 2, 4, 2, 8, 2),
    "128x256_2x4w_u4_sk3": ("u4", 128, 256, 2, 4, 3, 8, 2),
    "256x128_2x4w_u4_sk1": ("u4", 256, 128, 2, 4, 1, 8, 2),
    "256x128_2x4w_u4_sk2": ("u4", 256, 128, 2, 4, 2, 8, 2),
    "256x128_2x4w_u4_sk3": ("u4", 256, 128, 2, 4, 3, 8, 2),
    "256x128_2x4w_u4_sk6": ("u4", 256, 128, 2, 4, 6, 8, 2),
    "192x128_2x4w_u4_sk1": ("u4", 192, 128, 2, 4, 1, 8, 2),
    "192x128_2x4w_u4_sk2": ("u4", 192, 128, 2, 4, 2, 8, 2),
    "192x128_2x4w_u4_sk3": ("u4", 192, 128, 2, 4, 3, 8, 2),
    # --- Design 2 (`i8`): Low-barrier 16x16x64_i8 + B-LDS + exact FP32 prologue ---
    "64x128_1x4w_i8lds_sk1": ("i8", 64, 128, 1, 4, 1, 8, 3),
    "64x128_1x4w_i8lds_sk2": ("i8", 64, 128, 1, 4, 2, 8, 3),
    "64x128_1x4w_i8lds_sk3": ("i8", 64, 128, 1, 4, 3, 8, 3),
    "64x128_1x4w_i8lds_sk4": ("i8", 64, 128, 1, 4, 4, 8, 3),
    "128x128_2x2w_i8lds_sk1": ("i8", 128, 128, 2, 2, 1, 8, 2),
    "128x128_2x2w_i8lds_sk2": ("i8", 128, 128, 2, 2, 2, 8, 2),
    "128x128_2x2w_i8lds_sk3": ("i8", 128, 128, 2, 2, 3, 8, 2),
    "128x128_2x4w_i8lds_sk1": ("i8", 128, 128, 2, 4, 1, 8, 2),
    "128x128_2x4w_i8lds_sk2": ("i8", 128, 128, 2, 4, 2, 8, 2),
    "128x128_2x4w_i8lds_sk3": ("i8", 128, 128, 2, 4, 3, 8, 2),
    "128x256_2x4w_i8lds_sk1": ("i8", 128, 256, 2, 4, 1, 8, 2),
    "128x256_2x4w_i8lds_sk2": ("i8", 128, 256, 2, 4, 2, 8, 2),
    "128x256_2x4w_i8lds_sk3": ("i8", 128, 256, 2, 4, 3, 8, 2),
    "256x128_4x2w_i8lds_sk1": ("i8", 256, 128, 4, 2, 1, 8, 2),
    "256x128_4x2w_i8lds_sk2": ("i8", 256, 128, 4, 2, 2, 8, 2),
    "256x128_4x2w_i8lds_sk3": ("i8", 256, 128, 4, 2, 3, 8, 2),
    "160x128_2x4w_i8lds_sk1": ("i8", 160, 128, 2, 4, 1, 8, 2),
    "160x128_2x4w_i8lds_sk2": ("i8", 160, 128, 2, 4, 2, 8, 2),
    "224x128_2x4w_i8lds_sk2": ("i8", 224, 128, 2, 4, 2, 8, 2),
    "224x128_2x4w_i8lds_sk3": ("i8", 224, 128, 2, 4, 3, 8, 2),
}

# Named fused SwiGLU tiles:
#   name -> (family, bm, bn_half, mw, nw, gm, wpe)
V3_FUSED_SWIGLU_TILES: dict[str, tuple[str, int, int, int, int, int, int]] = {
    # --- Design 1 (`u4`): Native 32x32x32_i8 packed-u4, 0 sidecar VRAM, fits 256 MiB MALL! ---
    "64x128h_1x4w_u4": ("u4", 64, 128, 1, 4, 8, 2),
    "96x128h_1x4w_u4": ("u4", 96, 128, 1, 4, 8, 2),
    "128x64h_2x2w_u4": ("u4", 128, 64, 2, 2, 8, 2),
    "128x128h_1x4w_u4": ("u4", 128, 128, 1, 4, 8, 1),
    "128x128h_2x4w_u4": ("u4", 128, 128, 2, 4, 8, 2),
    "192x128h_2x4w_u4": ("u4", 192, 128, 2, 4, 8, 2),
    # --- Design 2 (`i8`): Low-barrier 16x16x64_i8 + B-LDS + exact FP32 prologue ---
    "128x64h_2x2w_i8lds": ("i8", 128, 64, 2, 2, 8, 2),
    "64x128h_1x4w_i8lds": ("i8", 64, 128, 1, 4, 8, 2),
    "128x128h_2x4w_i8lds": ("i8", 128, 128, 2, 4, 8, 2),
    "192x64h_4x2w_i8lds": ("i8", 192, 64, 4, 2, 8, 2),
    "256x64h_4x2w_i8lds": ("i8", 256, 64, 4, 2, 8, 2),
}


# ---------------------------------------------------------------------------
# Pure Upstream FlyDSL / MLIR / ROCDL Primitives
# ---------------------------------------------------------------------------


@functools.cache
def _fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, rocdl, scf
    from flydsl._mlir.ir import Attribute, IndexType, InsertionPoint, Type
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    def uniform_i32(v):
        return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(v))))

    def uniform_i64(v):
        v64 = fx.Int64(v)
        lo = uniform_i32(v64.to(fx.Int32))
        hi = uniform_i32((v64 >> fx.Int64(32)).to(fx.Int32))
        return (hi.to(fx.Int64) << fx.Int64(32)) | (
            lo.to(fx.Int64) & fx.Int64(0xFFFFFFFF)
        )

    def make_rsrc(addr_i64, num_records_i32):
        u_addr = uniform_i64(addr_i64)
        u_nrec = uniform_i32(num_records_i32)
        base_ptr = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr"), fx.as_ir_value(u_addr)
        ).result
        stride = arith.ConstantOp(T.i16, 0).result
        flags = arith.ConstantOp(T.i32, _CDNA_BUF_FLAGS).result
        return rocdl.MakeBufferRsrcOp(
            Type.parse("!llvm.ptr<8>"),
            base_ptr,
            stride,
            fx.as_ir_value(u_nrec),
            flags,
        ).result

    def lds_ptr(base_i32, off_i32=None):
        addr = (
            fx.Int32(base_i32)
            if off_i32 is None
            else (fx.Int32(base_i32) + fx.Int32(off_i32))
        )
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def dma_g2s_async_b128(rsrc, lds_off_uniform_i32, voff_bytes, soff_bytes, cpol=0):
        lds_p = lds_ptr(uniform_i32(lds_off_uniform_i32))
        aux = ir.IntegerAttr.get(T.i32, cpol)
        rocdl.raw_ptr_buffer_load_async_lds(
            rsrc,
            lds_p,
            arith.ConstantOp(T.i32, 16).result,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            arith.ConstantOp(T.i32, 0).result,
            aux=aux,
        )

    def buf_load_v4i32(rsrc, voff_bytes, soff_bytes, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_i32(rsrc, voff_bytes, soff_bytes, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return fx.Int32(
            rocdl.RawPtrBufferLoadOp(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_load_f32(rsrc, voff_bytes, soff_bytes, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return fx.Float32(
            rocdl.RawPtrBufferLoadOp(
                T.f32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_store_v4i32(val_v4, rsrc, voff_bytes, soff_bytes=0):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(val_v4),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def buf_store_f32(val_f32, rsrc, voff_bytes, soff_bytes=0):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(fx.Float32(val_f32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def lds_store_i32(val_i32, base_i32, off_i32=None):
        llvm.StoreOp(
            fx.as_ir_value(fx.Int32(val_i32)), lds_ptr(base_i32, off_i32), alignment=4
        )

    def lds_store_v2i32(val_v2, base_i32, off_i32=None):
        llvm.StoreOp(fx.as_ir_value(val_v2), lds_ptr(base_i32, off_i32), alignment=8)

    def lds_store_v4i32(val_v4, base_i32, off_i32=None):
        llvm.StoreOp(fx.as_ir_value(val_v4), lds_ptr(base_i32, off_i32), alignment=16)

    def lds_load_v4i32(base_i32, off_i32=None):
        return llvm.LoadOp(
            T.vec(4, T.i32), lds_ptr(base_i32, off_i32), alignment=16
        ).result

    def lds_load_v4f32(base_i32, off_i32=None):
        return llvm.LoadOp(
            T.vec(4, T.f32), lds_ptr(base_i32, off_i32), alignment=16
        ).result

    def fma2(a, b, c):
        return llvm.call_intrinsic(
            T.vec(2, T.f32),
            "llvm.fma.v2f32",
            [fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(c)],
            [],
            [],
        )

    def fabs_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32, "llvm.fabs.f32", [fx.as_ir_value(fx.Float32(a))], [], []
            )
        )

    def maxnum_f32(a, b):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.maxnum.f32",
                [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
                [],
                [],
            )
        )

    def unpack_ws_f16_lo(word_i32):
        w = fx.as_ir_value(fx.Int32(word_i32))
        lo16 = arith.TruncIOp(T.i16, w).result
        return fx.Float32(
            arith.ExtFOp(T.f32, arith.BitcastOp(T.f16, lo16).result).result
        )

    def unpack_f16_pair(word_i32):
        w = fx.as_ir_value(fx.Int32(word_i32))
        lo16 = arith.TruncIOp(T.i16, w).result
        hi16 = arith.TruncIOp(
            T.i16, arith.ShRUIOp(w, arith.ConstantOp(T.i32, 16).result).result
        ).result
        lo_f = arith.ExtFOp(T.f32, arith.BitcastOp(T.f16, lo16).result).result
        hi_f = arith.ExtFOp(T.f32, arith.BitcastOp(T.f16, hi16).result).result
        return fx.Float32(lo_f), fx.Float32(hi_f)

    def pair_f32(a, b):
        return fx.as_ir_value(
            Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
        )

    def pk_bf16(a, b):
        return fx.Int32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
            )
        )

    def permlane16_swap_i32(val_i32, is_hi16):
        vi = fx.Int32(val_i32)
        sw = llvm.call_intrinsic(
            Type.parse("!llvm.struct<(i32, i32)>"),
            "llvm.amdgcn.permlane16.swap",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Boolean(False)),
                fx.as_ir_value(fx.Boolean(False)),
            ],
            [],
            [],
        )
        s0 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [0]).result)
        s1 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [1]).result)
        return is_hi16.select(s0, s1)

    def permlane32_swap_i32(val_i32, is_upper32):
        vi = fx.Int32(val_i32)
        sw = llvm.call_intrinsic(
            Type.parse("!llvm.struct<(i32, i32)>"),
            "llvm.amdgcn.permlane32.swap",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Boolean(False)),
                fx.as_ir_value(fx.Boolean(False)),
            ],
            [],
            [],
        )
        s0 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [0]).result)
        s1 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [1]).result)
        return is_upper32.select(s0, s1)

    def mfma32_i8(src0_v4i32, src1_v4i32, acc_v16i32):
        return rocdl.mfma_i32_32x32x32_i8_(
            T.vec(16, T.i32),
            fx.as_ir_value(src0_v4i32),
            fx.as_ir_value(src1_v4i32),
            fx.as_ir_value(acc_v16i32),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
        )

    def mfma32_f32(src0_f32, src1_f32, acc_v16f32):
        return rocdl.mfma_f32_32x32x2f32_(
            T.vec(16, T.f32),
            fx.as_ir_value(fx.Float32(src0_f32)),
            fx.as_ir_value(fx.Float32(src1_f32)),
            fx.as_ir_value(acc_v16f32),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
        )

    def mfma16_i8(src0_v4i32, src1_v4i32, acc_v4i32):
        return rocdl.mfma_i32_16x16x64_i8_(
            T.vec(4, T.i32),
            fx.as_ir_value(src0_v4i32),
            fx.as_ir_value(src1_v4i32),
            fx.as_ir_value(acc_v4i32),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
        )

    def mfma16_f32(src0_f32, src1_f32, acc_v4f32):
        return rocdl.mfma_f32_16x16x4f32_(
            T.vec(4, T.f32),
            fx.as_ir_value(fx.Float32(src0_f32)),
            fx.as_ir_value(fx.Float32(src1_f32)),
            fx.as_ir_value(acc_v4f32),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
        )

    def i32_to_f32(val):
        return fx.Float32(arith.SIToFPOp(T.f32, fx.as_ir_value(fx.Int32(val))).result)

    def opt_barrier_v4f32(v4):
        return llvm.InlineAsmOp(
            T.vec(4, T.f32), [fx.as_ir_value(v4)], "", "=v,0", has_side_effects=True
        ).res

    def opt_barrier_v16f32(v16):
        return llvm.InlineAsmOp(
            T.vec(16, T.f32), [fx.as_ir_value(v16)], "", "=v,0", has_side_effects=True
        ).res

    def unpack_u4_pair(w0_i32, w1_i32):
        """Uncooked `[0, 15]` uint4 -> signed int8 (`3` ops/dword, 2.33x fewer than centered!)."""
        i32 = fx.Int32
        mask = i32(0x0F0F0F0F)
        a = i32(w0_i32)
        b = i32(w1_i32)
        return fx.as_ir_value(
            Vec.from_elements(
                [a & mask, a.shrui(i32(4)) & mask, b & mask, b.shrui(i32(4)) & mask],
                i32,
            )
        )

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        T=T,
        Vec=Vec,
        arith=arith,
        llvm=llvm,
        rocdl=rocdl,
        scf=scf,
        IndexType=IndexType,
        InsertionPoint=InsertionPoint,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        dma_g2s_async_b128=dma_g2s_async_b128,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_i32=buf_load_i32,
        buf_load_f32=buf_load_f32,
        buf_store_v4i32=buf_store_v4i32,
        buf_store_f32=buf_store_f32,
        lds_store_i32=lds_store_i32,
        lds_store_v2i32=lds_store_v2i32,
        lds_store_v4i32=lds_store_v4i32,
        lds_load_v4i32=lds_load_v4i32,
        lds_load_v4f32=lds_load_v4f32,
        fma2=fma2,
        fabs_f32=fabs_f32,
        maxnum_f32=maxnum_f32,
        unpack_ws_f16_lo=unpack_ws_f16_lo,
        unpack_f16_pair=unpack_f16_pair,
        pair_f32=pair_f32,
        pk_bf16=pk_bf16,
        permlane16_swap_i32=permlane16_swap_i32,
        permlane32_swap_i32=permlane32_swap_i32,
        mfma32_i8=mfma32_i8,
        mfma32_f32=mfma32_f32,
        mfma16_i8=mfma16_i8,
        mfma16_f32=mfma16_f32,
        i32_to_f32=i32_to_f32,
        opt_barrier_v4f32=opt_barrier_v4f32,
        opt_barrier_v16f32=opt_barrier_v16f32,
        unpack_u4_pair=unpack_u4_pair,
    )


def _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, gm: int):
    """Bijective 8-XCD 2D macro-tile swizzle (`0` padded WGs)."""
    i32 = fx.Int32
    total = f.uniform_i32(m_blocks * n_blocks)
    xcd = f.uniform_i32(wg & i32(7))
    local = f.uniform_i32(wg.shrui(i32(3)))
    base = f.uniform_i32(total.shrui(i32(3)))
    rem = f.uniform_i32(total & i32(7))
    lt_rem = xcd < rem
    xcd_start = f.uniform_i32(xcd * base + lt_rem.select(xcd, rem))
    pid = f.uniform_i32(xcd_start + local)

    group_size = f.uniform_i32(i32(gm) * n_blocks)
    group_id = f.uniform_i32(pid // group_size)
    first_m = f.uniform_i32(group_id * i32(gm))
    rem_m = f.uniform_i32(m_blocks - first_m)
    cur_gm = f.uniform_i32((rem_m < i32(gm)).select(rem_m, i32(gm)))
    in_grp = f.uniform_i32(pid - group_id * group_size)
    m_block = f.uniform_i32(first_m + (in_grp % cur_gm))
    n_block = f.uniform_i32(in_grp // cur_gm)
    return m_block, n_block


# ===========================================================================
# DESIGN 1 (`v3_u4`): Native `32x32x32_i8` Packed-U4 + Exact FP32 `32x32x2`
#                     ExecuTorch Prologue + Pre-Converted FP32 `ws` +
#                     3-Stage 1-Barrier/Panel Async-G2S A-LDS Ring
# ===========================================================================


def _offset_corr_32x32_f32_init(
    f,
    fx,
    *,
    wm: int,
    wn: int,
    groups_total: int,
    groups_local: int,
    g_base,
    sx_buf,
    ws_buf,
    wave_m,
    rem_m,
    l32,
    h,
    lane_x4,
    ws_n32_soffs,
    wrong_offset: bool = False,
):
    """Exact IEEE-754 FP32 ExecuTorch offset prologue for `32x32x32_i8` (uncooked `[0,15]`):
      `acc[mi, ni] = sum_{g=g_base}^{g_base+groups_local-1} sx[m, g] * (ws[n, g] * off[n, g])`
    via software-pipelined `v_mfma_f32_32x32x2_f32` (`2` groups/MFMA, 0 sidecar,
    0 `vmcnt(0)`, identical B-first `(row=l32, col=q*8+h*4+0..3)` layout!)."""
    i32, f32 = fx.Int32, fx.Float32
    Vec = f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob = i32(_OOB_SENTINEL)
    n_acc = wm * wn
    zero_v16f = fx.as_ir_value(Vec.filled(16, 0.0, f32))
    if const_expr(wrong_offset):
        return [zero_v16f] * n_acc

    sx_voffs, sx_counts = [], []
    for mi in range_constexpr(wm):
        m32_g = f.uniform_i32(wave_m * i32(wm) + i32(mi))
        sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
        cnt = f.uniform_i32(
            (sub_rem < i32(32)).select(
                (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
            )
        )
        valid_r = (sub_rem > i32(0)) & (l32 < cnt)
        voff = (m32_g * i32(32 * groups_total) + h * cnt + l32) * i32(4)
        sx_voffs.append(valid_r.select(voff, oob))
        sx_counts.append(cnt)

    def _load_g2(g2_idx):
        g_abs0 = f.uniform_i32(g_base + (g2_idx << i32(1)))
        valid_g = ((g2_idx << i32(1)) + h) < i32(groups_local)
        sx_l = [
            f.buf_load_f32(
                sx_buf,
                valid_g.select(sx_voffs[mi], oob),
                f.uniform_i32(g_abs0 * sx_counts[mi] * i32(4)),
                0,
            )
            for mi in range_constexpr(wm)
        ]
        g_w0 = f.uniform_i32(g_abs0 * i32(128))
        vo_w = valid_g.select(lane_x4, oob)
        w_l = [
            f.buf_load_i32(ws_buf, vo_w, f.uniform_i32(ws_n32_soffs[ni] + g_w0), 0)
            for ni in range_constexpr(wn)
        ]
        return sx_l, w_l

    def _mfma_g2(sx_l, w_l, cur_acc, is_first: bool):
        c_l = []
        for ni in range_constexpr(wn):
            sc, of = f.unpack_f16_pair(w_l[ni])
            c_l.append(sc * of)
        out = list(cur_acc)
        for ni in range_constexpr(wn):
            for mi in range_constexpr(wm):
                idx = mi * wn + ni
                c_in = zero_v16f if const_expr(is_first) else out[idx]
                out[idx] = f.mfma32_f32(c_l[ni], sx_l[mi], c_in)
        return out

    n_g2 = (groups_local + 1) // 2
    acc = [zero_v16f] * n_acc
    if const_expr(n_g2 == 1):
        s0, w0 = _load_g2(i32(0))
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g2(s0, w0, acc, True)
    elif const_expr(n_g2 == 2):
        s0, w0 = _load_g2(i32(0))
        s1, w1 = _load_g2(i32(1))
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g2(s0, w0, acc, True)
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g2(s1, w1, acc, False)
    else:
        s0, w0 = _load_g2(i32(0))
        s1, w1 = _load_g2(i32(1))
        s2, w2 = _load_g2(i32(2))
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g2(s0, w0, acc, True)

        rem_loads = n_g2 - 3
        n_pairs = rem_loads // 2
        has_odd = rem_loads % 2

        if const_expr(n_pairs > 0):
            def _pk(a_l, s1_l, w1_l, s2_l, w2_l):
                return [fx.as_ir_value(v) for v in (*a_l, *s1_l, *w1_l, *s2_l, *w2_l)]

            def _upk(vals):
                o = 0
                a_l = vals[o : o + n_acc]; o += n_acc
                s1_l = [f32(v) for v in vals[o : o + wm]]; o += wm
                w1_l = [i32(v) for v in vals[o : o + wn]]; o += wn
                s2_l = [f32(v) for v in vals[o : o + wm]]; o += wm
                w2_l = [i32(v) for v in vals[o : o + wn]]
                return a_l, s1_l, w1_l, s2_l, w2_l

            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, n_pairs).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(acc, s1, w1, s2, w2),
            )
            with f.InsertionPoint(loop.body):
                piv = f.uniform_i32(
                    arith.IndexCastOp(f.T.i32, loop.induction_variable).result
                )
                ga = f.uniform_i32(i32(3) + (piv << i32(1)))
                a_i, s1_i, w1_i, s2_i, w2_i = _upk(list(loop.inner_iter_args))
                a_i = _mfma_g2(s1_i, w1_i, a_i, False)
                fx.rocdl.sched_barrier(0)
                s1_n, w1_n = _load_g2(ga)
                fx.rocdl.sched_barrier(0)
                a_i = _mfma_g2(s2_i, w2_i, a_i, False)
                fx.rocdl.sched_barrier(0)
                s2_n, w2_n = _load_g2(f.uniform_i32(ga + i32(1)))
                fx.rocdl.sched_barrier(0)
                scf.YieldOp(_pk(a_i, s1_n, w1_n, s2_n, w2_n))
            acc, s1, w1, s2, w2 = _upk(list(loop.results))

        if const_expr(has_odd > 0):
            s3, w3 = _load_g2(i32(n_g2 - 1))
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g2(s1, w1, acc, False)
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g2(s2, w2, acc, False)
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g2(s3, w3, acc, False)
        else:
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g2(s1, w1, acc, False)
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g2(s2, w2, acc, False)

    fx.rocdl.sched_barrier(0)
    return acc


def _dequant_32x32_all_f32ws(
    f, fx, Vec, dots, acc_in, lds_ws_wave, h_x16, wm: int, wn: int, *, use_bias: bool
):
    """Stream 1 quad (4 floats) at a time from wave-private FP32 `ws` LDS across
    all `(wm x wn)` tiles BEFORE `read_a` so `dots` dies completely before `A`
    operands enter registers! Uses `opt_barrier_v16f32` to block `MachineSink`."""
    i32, f32 = fx.Int32, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    unbias2 = Vec.filled(2, -12582912.0, f32)
    out_acc = list(acc_in)
    fx.rocdl.sched_barrier(0)
    for ni in range_constexpr(wn):
        base_lds = ni * 256
        elems_mi = [[] for _ in range(wm)]
        for q in range_constexpr(4):
            scv = Vec(f.lds_load_v4f32(lds_ws_wave, i32(base_lds + q * 32) + h_x16))
            sc01 = f.pair_f32(f32(scv[0]), f32(scv[1]))
            sc23 = f.pair_f32(f32(scv[2]), f32(scv[3]))
            b = q * 4
            for mi in range_constexpr(wm):
                idx = mi * wn + ni
                dv = Vec(dots[idx])
                av = Vec(out_acc[idx])
                if const_expr(use_bias):
                    p0 = Vec(f.pair_f32(i32(dv[b + 0]).bitcast(f32), i32(dv[b + 1]).bitcast(f32))) + unbias2
                    p1 = Vec(f.pair_f32(i32(dv[b + 2]).bitcast(f32), i32(dv[b + 3]).bitcast(f32))) + unbias2
                else:
                    p0 = f.pair_f32(f.i32_to_f32(dv[b + 0]), f.i32_to_f32(dv[b + 1]))
                    p1 = f.pair_f32(f.i32_to_f32(dv[b + 2]), f.i32_to_f32(dv[b + 3]))
                n0 = Vec(f.fma2(sc01, p0, f.pair_f32(av[b + 0], av[b + 1])))
                n1 = Vec(f.fma2(sc23, p1, f.pair_f32(av[b + 2], av[b + 3])))
                elems_mi[mi].extend([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])])
        for mi in range_constexpr(wm):
            out_acc[mi * wn + ni] = f.opt_barrier_v16f32(
                Vec.from_elements(elems_mi[mi], f32)
            )
    fx.rocdl.sched_barrier(0)
    return out_acc


def _epilogue_cshuffle_32x32_gemm(
    f,
    fx,
    Vec,
    acc,
    *,
    sk: int,
    wm: int,
    wn: int,
    wave,
    wave_m,
    wave_n,
    lane,
    l32,
    h,
    smem,
    row0,
    col0,
    m_rows,
    n_cols,
    tile_m_live,
    split_id,
    p_xs,
    p_y,
):
    """Per-wave 32x32 CShuffle -> 16B coalesced BF16 (sk=1) or FP32 (sk>1) stores."""
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    if const_expr(sk == 1):
        xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
        y_buf = f.make_rsrc(
            p_y + i64(row0) * i64(n_cols) * i64(2), tile_m_live * n_cols * i32(2)
        )
        # 32 rows x 32 BF16 = 2048 B per wave (`smem_bytes >= waves * 2048`)
        lds_c = f.uniform_i32(smem + wave * i32(2048))
        l32_x64 = l32 * i32(64)
        l32_mod4 = l32 & i32(3)
        h_x8 = h * i32(8)
        c_r16 = lane.shrui(i32(2))
        c_q = lane & i32(3)

        for mi in range_constexpr(wm):
            m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
            row_scale = f.buf_load_f32(xs_buf, (m_base + l32) * i32(4), 0, 0)
            for ni in range_constexpr(wn):
                n_base = f.uniform_i32(col0 + (wave_n * i32(wn) + i32(ni)) * i32(32))
                av = Vec(acc[mi * wn + ni])
                for q in range_constexpr(4):
                    b = q * 4
                    w0 = f.pk_bf16(f32(av[b + 0]) * row_scale, f32(av[b + 1]) * row_scale)
                    w1 = f.pk_bf16(f32(av[b + 2]) * row_scale, f32(av[b + 3]) * row_scale)
                    q_swz = i32(q) ^ l32_mod4
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        lds_c,
                        l32_x64 + q_swz * i32(16) + h_x8,
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                for rh in range_constexpr(2):
                    r_in32 = i32(rh * 16) + c_r16
                    r_loc = m_base + r_in32
                    q_swz_r = c_q ^ (r_in32 & i32(3))
                    v4 = f.lds_load_v4i32(lds_c, r_in32 * i32(64) + q_swz_r * i32(16))
                    col_abs = n_base + c_q * i32(8)
                    st_voff = ((r_loc < tile_m_live) & (col_abs < n_cols)).select(
                        (r_loc * n_cols + col_abs) * i32(2), i32(_OOB_SENTINEL)
                    )
                    f.buf_store_v4i32(v4, y_buf, st_voff)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
    else:
        split_elem_off = i64(split_id) * i64(m_rows) * i64(n_cols)
        part_buf = f.make_rsrc(
            p_y + (split_elem_off + i64(row0) * i64(n_cols)) * i64(4),
            tile_m_live * n_cols * i32(4),
        )
        # 32 rows x 16 FP32 = 2048 B per wave (processed in 2 16-col halves)
        lds_c = f.uniform_i32(smem + wave * i32(2048))
        l32_x64 = l32 * i32(64)
        l32_mod4 = l32 & i32(3)
        c_r16 = lane.shrui(i32(2))
        c_q = lane & i32(3)

        for mi in range_constexpr(wm):
            m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
            for ni in range_constexpr(wn):
                n_base = f.uniform_i32(col0 + (wave_n * i32(wn) + i32(ni)) * i32(32))
                av = Vec(acc[mi * wn + ni])
                for qh in range_constexpr(2):
                    for qs in range_constexpr(2):
                        q = qh * 2 + qs
                        b = q * 4
                        v4_i = Vec.from_elements(
                            [f32(av[b + e]).bitcast(i32) for e in range_constexpr(4)], i32
                        )
                        q4_w = i32(qs * 2) + h
                        q4_swz = q4_w ^ l32_mod4
                        f.lds_store_v4i32(v4_i, lds_c, l32_x64 + q4_swz * i32(16))
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    for rh in range_constexpr(2):
                        r_in32 = i32(rh * 16) + c_r16
                        r_loc = m_base + r_in32
                        q4_swz_r = c_q ^ (r_in32 & i32(3))
                        v4 = f.lds_load_v4i32(lds_c, r_in32 * i32(64) + q4_swz_r * i32(16))
                        col_abs = n_base + i32(qh * 16) + c_q * i32(4)
                        st_voff = ((r_loc < tile_m_live) & (col_abs < n_cols)).select(
                            (r_loc * n_cols + col_abs) * i32(4), i32(_OOB_SENTINEL)
                        )
                        f.buf_store_v4i32(v4, part_buf, st_voff)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)


def _epilogue_cshuffle_32x32_swiglu(
    f,
    fx,
    Vec,
    ag,
    au,
    *,
    wm: int,
    wn_half: int,
    wave,
    wave_m,
    wave_n,
    lane,
    l32,
    h,
    smem,
    row0,
    col0,
    n_half,
    tile_m_live,
    p_xs,
    p_lut,
    p_h,
    p_peaks,
    drop_silu: bool = False,
):
    """Exact BF16 SiLU*up + 1-op `permlane32_swap` 32-col peak + CShuffle 16B stores."""
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
    lut_buf = f.make_rsrc(p_lut, i32(2 * 65536))
    h_buf = f.make_rsrc(
        p_h + i64(row0) * i64(n_half) * i64(2), tile_m_live * n_half * i32(2)
    )
    n_peaks = f.uniform_i32(n_half.shrui(i32(5)))
    peaks_buf = f.make_rsrc(
        p_peaks + i64(row0) * i64(n_peaks) * i64(4),
        tile_m_live * n_peaks * i32(4),
    )

    lds_c = f.uniform_i32(smem + wave * i32(2048))
    l32_x64 = l32 * i32(64)
    l32_mod4 = l32 & i32(3)
    h_x8 = h * i32(8)
    c_r16 = lane.shrui(i32(2))
    c_q = lane & i32(3)
    is_upper32 = lane >= i32(32)
    is_lo32 = lane < i32(32)

    for mi in range_constexpr(wm):
        m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
        row_scale = f.buf_load_f32(xs_buf, (m_base + l32) * i32(4), 0, 0)
        for ni in range_constexpr(wn_half):
            n_base = f.uniform_i32(col0 + (wave_n * i32(wn_half) + i32(ni)) * i32(32))
            peak_col = f.uniform_i32(n_base.shrui(i32(5)))
            gv = Vec(ag[mi * wn_half + ni])
            uv = Vec(au[mi * wn_half + ni])
            row_peak = f32(0.0)
            for q in range_constexpr(4):
                b = q * 4
                h_vals = []
                for e in range_constexpr(4):
                    g_f32 = f32(gv[b + e]) * row_scale
                    u_f32 = f32(uv[b + e]) * row_scale
                    gu_pk = f.pk_bf16(g_f32, u_f32)
                    g_code = gu_pk & i32(0xFFFF)
                    u_bf16_f32 = (gu_pk & i32(-65536)).bitcast(f32)
                    if const_expr(drop_silu):
                        silu_f32 = (g_code << i32(16)).bitcast(f32)
                    else:
                        lut_w = f.buf_load_i32(
                            lut_buf, (g_code & i32(-2)) * i32(2), 0, 0
                        )
                        silu_bits = ((g_code & i32(1)) == i32(0)).select(
                            lut_w << i32(16), lut_w & i32(-65536)
                        )
                        silu_f32 = silu_bits.bitcast(f32)
                    h_vals.append(silu_f32 * u_bf16_f32)
                w0 = f.pk_bf16(h_vals[0], h_vals[1])
                w1 = f.pk_bf16(h_vals[2], h_vals[3])
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w0 << i32(16)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w0 & i32(-65536)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w1 << i32(16)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w1 & i32(-65536)).bitcast(f32))
                )
                q_swz = i32(q) ^ l32_mod4
                f.lds_store_v2i32(
                    Vec.from_elements([w0, w1], i32),
                    lds_c,
                    l32_x64 + q_swz * i32(16) + h_x8,
                )

            pk_other = f.permlane32_swap_i32(
                row_peak.bitcast(i32), is_upper32
            ).bitcast(f32)
            pk_full = f.maxnum_f32(row_peak, pk_other)
            r_row = m_base + l32
            pk_voff = (is_lo32 & (r_row < tile_m_live)).select(
                (r_row * n_peaks + peak_col) * i32(4), i32(_OOB_SENTINEL)
            )
            f.buf_store_f32(pk_full, peaks_buf, pk_voff)

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            for rh in range_constexpr(2):
                r_in32 = i32(rh * 16) + c_r16
                r_loc = m_base + r_in32
                q_swz_r = c_q ^ (r_in32 & i32(3))
                v4 = f.lds_load_v4i32(lds_c, r_in32 * i32(64) + q_swz_r * i32(16))
                col_abs = n_base + c_q * i32(8)
                h_voff = ((r_loc < tile_m_live) & (col_abs < n_half)).select(
                    (r_loc * n_half + col_abs) * i32(2), i32(_OOB_SENTINEL)
                )
                f.buf_store_v4i32(v4, h_buf, h_voff)
            fx.rocdl.s_waitcnt(lgkmcnt=0)


@functools.cache
def build_v3_u4_gemm(
    c: V3U4GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """Design 1 Standalone GEMM (`v3_u4`):
      - Native `32x32x32_i8` on EXISTING `qw` (`0.5 B/w`, 0 sidecar VRAM, 16B coalesced)
      - Exact IEEE-754 FP32 `32x32x2_f32` ExecuTorch prologue overlapped behind initial DMA
      - Pre-converted FP32 `ws` + tile-by-tile interleaved `dequant` (0 double-buf `dots`)
      - 3-stage `BK=128` A-LDS ring: ONLY 2 `s_barrier`s/group & 0 `vmcnt(0)` in loop
      - Full `sk in {1,2,3,4,6}` + N-tail support (`head` `N=202048` with `BN=128/256`!)
    """
    assert c.waves in (4, 8) and c.k % GROUP == 0
    assert c.bm % (c.mw * 32) == 0 and c.bn % (c.nw * 32) == 0
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0
    groups_local = groups_total // c.sk
    assert groups_local >= 2
    m32_cnt = c.bm // 32
    n32_cnt = c.bn // 32
    if c.waves == 8:
        assert m32_cnt % 2 == 0

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = c.waves * 64
    wm, wn = c.wm, c.wn
    n_acc = wm * wn

    stage_bytes = m32_cnt * 4096
    ws_scratch_off = 3 * stage_bytes
    ws_wave_stride = max(256, wn * 256)
    smem_bytes = max(c.waves * 2048, ws_scratch_off + c.waves * ws_wave_stride)
    assert smem_bytes <= 163840

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v3_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "m_rows", "n_cols", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))
        if const_expr(c.waves == 8):
            wg_half = f.uniform_i32(wave.shrui(i32(2)))
            w_in4 = f.uniform_i32(wave & i32(3))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)
        h_x16 = h * i32(16)

        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)
        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
        g_base = (
            f.uniform_i32(split_id * i32(groups_local))
            if const_expr(c.sk > 1)
            else i32(0)
        )

        # Clean N-tail support (e.g. lm_head N=202048 -> last BN=128 block has n32_live=2!)
        n32_total = f.uniform_i32(n_cols.shrui(i32(5)))
        b_n32_base = f.uniform_i32(n_block * i32(n32_cnt))
        n32_rem = f.uniform_i32(n32_total - b_n32_base)
        n32_live = f.uniform_i32((n32_rem < i32(n32_cnt)).select(n32_rem, i32(n32_cnt)))

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        b_buf = f.make_rsrc(
            p_qw + i64(b_n32_base) * i64(16 * c.k), n32_live * i32(16 * c.k)
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            n32_live * i32(groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_wave = f.uniform_i32(
            smem + i32(ws_scratch_off) + wave * i32(ws_wave_stride)
        )
        oob = i32(_OOB_SENTINEL)

        # Collaborative A Async-G2S DMA addressing (`[m32][k16=0..7][row32][16B]`)
        a_voffs, a_counts = [], []
        if const_expr(c.waves == 4):
            for m32 in range_constexpr(m32_cnt):
                sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)
        else:
            for i in range_constexpr(m32_cnt // 2):
                m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)

        b_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(16 * c.k))
            for ni in range_constexpr(wn)
        ]
        ws_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(groups_total * 128))
            for ni in range_constexpr(wn)
        ]

        def dma_a_stage(st_idx: int, panel):
            st_base = f.uniform_i32(smem + i32(st_idx * stage_bytes))
            if const_expr(c.waves == 4):
                for m32 in range_constexpr(m32_cnt):
                    lds_off = f.uniform_i32(st_base + i32(m32 * 4096) + wave * i32(1024))
                    soff = f.uniform_i32(panel * a_counts[m32] * i32(128))
                    f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[m32], soff, 0)
            else:
                for i in range_constexpr(m32_cnt // 2):
                    m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                    lds_off = f.uniform_i32(st_base + m32_idx * i32(4096) + w_in4 * i32(1024))
                    soff = f.uniform_i32(panel * a_counts[i] * i32(128))
                    f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[i], soff, 0)
            rocdl.asyncmark()

        # Compact 1..3 VGPR LDS addressing for A
        if const_expr(3 * stage_bytes <= 65535):
            a_rd_st = [
                f.uniform_i32(smem + wave_m * i32(wm * 4096)) + lane_x16
            ]
            a_st_imm = [st * stage_bytes for st in range(3)]
        else:
            a_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(wm * 4096))
                + lane_x16
                for st in range_constexpr(3)
            ]
            a_st_imm = [0, 0, 0]

        def read_a_k32(st_idx: int, k32_in_p: int):
            base = a_rd_st[0 if const_expr(len(a_rd_st) == 1) else st_idx]
            ko = a_st_imm[st_idx] + k32_in_p * 1024
            return [
                f.lds_load_v4i32(base, i32(ko + mi * 4096))
                for mi in range_constexpr(wm)
            ]

        def load_b_k64(k64_abs):
            k_off = f.uniform_i32(k64_abs * i32(1024))
            return [
                f.buf_load_v4i32(
                    b_buf, lane_x16, f.uniform_i32(b_n32_soffs[ni] + k_off), c.weight_cache
                )
                for ni in range_constexpr(wn)
            ]

        def load_ws_group(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            return [
                f.buf_load_i32(
                    ws_buf, l32_x4, f.uniform_i32(ws_n32_soffs[ni] + g_off), 0
                )
                for ni in range_constexpr(wn)
            ]

        def stage_ws_f32(ws_l):
            for ni in range_constexpr(wn):
                ws_bits = f.unpack_ws_f16_lo(ws_l[ni]).bitcast(i32)
                f.lds_store_i32(ws_bits, lds_ws_wave, i32(ni * 256) + lane_x4)

        # Prime initial A stages (p0, p0+1) + first B/ws BEFORE exact FP32 prologue
        # so cold-L2 A/B HBM latency hides behind the `32x32x2_f32` MFMAs!
        p0 = f.uniform_i32(g_base << i32(1))
        k64_0 = f.uniform_i32(g_base << i32(2))
        dma_a_stage(0, p0)
        dma_a_stage(1, f.uniform_i32(p0 + i32(1)))
        vb0 = load_b_k64(k64_0)
        ws0 = load_ws_group(g_base)

        acc = _offset_corr_32x32_f32_init(
            f, fx, wm=wm, wn=wn, groups_total=groups_total, groups_local=groups_local,
            g_base=g_base, sx_buf=sx_buf, ws_buf=ws_buf, wave_m=wave_m, rem_m=rem_m,
            l32=l32, h=h, lane_x4=lane_x4, ws_n32_soffs=ws_n32_soffs,
            wrong_offset=wrong_offset,
        )

        rocdl.wait_asyncmark(1)  # S0 ready, S1 in flight!
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        # Inline literal 0 (`zero_v16i`) saves 16 VGPRs vs `bias_v16` only when n_acc > 4!
        use_bias = (n_acc <= 4)
        zero_v16i = fx.as_ir_value(Vec.filled(16, 0, i32))
        bias_v16 = fx.as_ir_value(Vec.filled(16, 0x4B400000, i32))
        init_dot = bias_v16 if const_expr(use_bias) else zero_v16i

        def mfma_k32_step(a_ops, vb_raw, step_in_k64: int, dots, rst: bool):
            out_d = list(dots)
            for ni in range_constexpr(wn):
                v = Vec(vb_raw[ni])
                b_op = f.unpack_u4_pair(v[2 * step_in_k64], v[2 * step_in_k64 + 1])
                for mi in range_constexpr(wm):
                    idx = mi * wn + ni
                    c_in = init_dot if const_expr(rst) else out_d[idx]
                    out_d[idx] = f.mfma32_i8(b_op, a_ops[mi], c_in)
            return out_d

        def panel_step(
            st_cur: int,
            panel_abs,
            k64_base,
            g_abs,
            *,
            is_p0: bool,
            is_first_grp: bool,
            has_fill: bool,
            has_next_panel: bool,
            has_next_grp: bool,
            dots,
            acc_in,
            vb_cur,
            ws_cur,
        ):
            st_fill = (st_cur + 2) % 3
            do_dq = is_p0 and (not is_first_grp)
            rst = is_p0

            # 1. Start filling FREE stage (st_cur + 2) % 3 + prefetch vb1/ws_nxt FIRST!
            if const_expr(has_fill):
                dma_a_stage(st_fill, f.uniform_i32(panel_abs + i32(2)))
            vb1 = load_b_k64(f.uniform_i32(k64_base + i32(1)))
            if const_expr(is_p0 and has_next_grp):
                ws_nxt = load_ws_group(f.uniform_i32(g_abs + i32(1)))
            else:
                ws_nxt = ws_cur

            # 2. Dequant BEFORE read_a so old `dots` DIE before A/B operands allocate!
            if const_expr(do_dq):
                acc_out = _dequant_32x32_all_f32ws(
                    f, fx, Vec, dots, acc_in, lds_ws_wave, h_x16, wm, wn, use_bias=use_bias
                )
            else:
                acc_out = acc_in

            # 3. Single-step A LDS streaming (`a0` dies before `a1` allocates -> minimal VGPRs!)
            a0 = read_a_k32(st_cur, 0)
            fx.rocdl.sched_barrier(0)
            dots = mfma_k32_step(a0, vb_cur, 0, dots, rst)

            a1 = read_a_k32(st_cur, 1)
            fx.rocdl.sched_barrier(0)
            dots = mfma_k32_step(a1, vb_cur, 1, dots, False)

            if const_expr(has_next_panel):
                vb_nxt = load_b_k64(f.uniform_i32(k64_base + i32(2)))
            else:
                vb_nxt = vb_cur
            a2 = read_a_k32(st_cur, 2)
            fx.rocdl.sched_barrier(0)
            dots = mfma_k32_step(a2, vb1, 0, dots, False)

            a3 = read_a_k32(st_cur, 3)
            if const_expr(not is_p0):
                stage_ws_f32(ws_cur)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.sched_barrier(0)
            dots = mfma_k32_step(a3, vb1, 1, dots, False)

            if const_expr(has_next_panel):
                rocdl.wait_asyncmark(1 if const_expr(has_fill) else 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
            return dots, acc_out, vb_nxt, ws_nxt

        def group_step_st(g_abs, st0: int, is_first: bool, has_next: bool, dots, acc_in, vb_c, ws_c):
            p_cur = f.uniform_i32(g_abs << i32(1))
            k64_cur = f.uniform_i32(g_abs << i32(2))
            st1 = (st0 + 1) % 3
            dots, acc_in, vb_c, ws_nxt = panel_step(
                st0, p_cur, k64_cur, g_abs,
                is_p0=True, is_first_grp=is_first, has_fill=has_next,
                has_next_panel=True, has_next_grp=has_next,
                dots=dots, acc_in=acc_in, vb_cur=vb_c, ws_cur=ws_c,
            )
            dots, acc_in, vb_c, _ = panel_step(
                st1, f.uniform_i32(p_cur + i32(1)), f.uniform_i32(k64_cur + i32(2)), g_abs,
                is_p0=False, is_first_grp=is_first, has_fill=has_next,
                has_next_panel=has_next, has_next_grp=has_next,
                dots=dots, acc_in=acc_in, vb_cur=vb_c, ws_cur=ws_c,
            )
            return dots, acc_in, vb_c, ws_nxt

        # Peel group 0 (st0 = 0)
        dots, acc, vb_cur, ws_cur = group_step_st(
            g_base, 0, True, True, [init_dot] * n_acc, acc, vb0, ws0
        )

        rem_g = groups_local - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(d_l, a_l, vb_l, ws_l):
            return [fx.as_ir_value(v) for v in (*d_l, *a_l, *vb_l, *ws_l)]

        def _upk(vals):
            o = 0
            d_l = vals[o : o + n_acc]; o += n_acc
            a_l = vals[o : o + n_acc]; o += n_acc
            vb_l = vals[o : o + wn]; o += wn
            ws_l = [i32(v) for v in vals[o : o + wn]]
            return d_l, a_l, vb_l, ws_l

        if const_expr(body_triples > 0):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, body_triples).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dots, acc, vb_cur, ws_cur),
            )
            with f.InsertionPoint(loop.body):
                tiv = f.uniform_i32(
                    arith.IndexCastOp(T.i32, loop.induction_variable).result
                )
                g0_t = f.uniform_i32(g_base + i32(1) + tiv * i32(3))
                st = _upk(list(loop.inner_iter_args))
                st = group_step_st(g0_t, 2, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dots, acc, vb_cur, ws_cur = _upk(list(loop.results))

        st_tail = 2
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            fx.rocdl.sched_barrier(0)
            is_last = ti == tail_g - 1
            dots, acc, vb_cur, ws_cur = group_step_st(
                f.uniform_i32(g_base + i32(g_tail_start + ti)),
                st_tail, False, not is_last, dots, acc, vb_cur, ws_cur,
            )
            st_tail = (st_tail + 2) % 3

        # Final group dequant
        out_acc = _dequant_32x32_all_f32ws(
            f, fx, Vec, dots, acc, lds_ws_wave, h_x16, wm, wn, use_bias=use_bias
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_32x32_gemm(
            f, fx, Vec, out_acc, sk=c.sk, wm=wm, wn=wn, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, l32=l32, h=h,
            smem=smem, row0=row0, col0=col0, m_rows=m_rows, n_cols=n_cols,
            tile_m_live=tile_m_live, split_id=split_id, p_xs=p_xs, p_y=p_y,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws,
            m_rows=m_rows, n_cols=n_cols, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_y=p_y,
        ).launch(grid=(grid_x, c.sk, 1), block=(threads, 1, 1), stream=stream)

    if c.wpe > 0:
        launch.compile_hints["waves_per_eu"] = c.wpe
    return preload_kernargs(launch, force=preload)


@functools.cache
def build_v3_u4_swiglu(
    c: V3U4SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
    wrong_offset: bool = False,
):
    """Design 1 Fused SwiGLU (`v3_u4`):
      - Native `32x32x32_i8` packed-u4 (`gu` 137 MB fits 100% in 256 MiB MALL!)
      - Exact IEEE-754 FP32 `32x32x2_f32` ExecuTorch prologue (gate + up)
      - Pre-converted FP32 `ws` (`2` `v_cvt`/group vs `64` in `s2`!)
      - Tile-by-tile interleaved `dequant` + 3-stage 1-barrier/panel A-LDS ring!
    """
    assert c.waves in (4, 8) and c.k % GROUP == 0
    assert c.bm % (c.mw * 32) == 0 and c.bn_half % (c.nw * 32) == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2
    m32_cnt = c.bm // 32
    n32_half_cnt = c.bn_half // 32
    if c.waves == 8:
        assert m32_cnt % 2 == 0

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = c.waves * 64
    wm, wn_h = c.wm, c.wn_half
    n_acc_h = wm * wn_h

    stage_bytes = m32_cnt * 4096
    ws_scratch_off = 3 * stage_bytes
    ws_half_stride = wn_h * 256
    ws_wave_stride = 2 * ws_half_stride
    smem_bytes = max(c.waves * 2048, ws_scratch_off + c.waves * ws_wave_stride)
    assert smem_bytes <= 163840

    mut = (
        ("_race" if inject_race else "")
        + ("_dropsilu" if drop_silu else "")
        + ("_badOff" if wrong_offset else "")
    )
    name = f"glimmer_mi355x_int4_v3_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "m_rows", "n_half", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))
        if const_expr(c.waves == 8):
            wg_half = f.uniform_i32(wave.shrui(i32(2)))
            w_in4 = f.uniform_i32(wave & i32(3))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)
        h_x16 = h * i32(16)

        wg = f.uniform_i32(fx.block_idx.x)
        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn_half))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))

        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        bg_n32_base = f.uniform_i32(n_block * i32(n32_half_cnt))
        bu_n32_base = f.uniform_i32(bg_n32_base + half_n32_total)

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        bg_buf = f.make_rsrc(
            p_qw + i64(bg_n32_base) * i64(16 * c.k), i32(n32_half_cnt * 16 * c.k)
        )
        bu_buf = f.make_rsrc(
            p_qw + i64(bu_n32_base) * i64(16 * c.k), i32(n32_half_cnt * 16 * c.k)
        )
        wsg_buf = f.make_rsrc(
            p_ws + i64(bg_n32_base) * i64(groups_total * 128),
            i32(n32_half_cnt * groups_total * 128),
        )
        wsu_buf = f.make_rsrc(
            p_ws + i64(bu_n32_base) * i64(groups_total * 128),
            i32(n32_half_cnt * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_g = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(ws_wave_stride))
        lds_ws_u = f.uniform_i32(lds_ws_g + i32(ws_half_stride))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_counts = [], []
        if const_expr(c.waves == 4):
            for m32 in range_constexpr(m32_cnt):
                sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)
        else:
            for i in range_constexpr(m32_cnt // 2):
                m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)

        b_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn_h) + i32(ni)) * i32(16 * c.k))
            for ni in range_constexpr(wn_h)
        ]
        ws_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn_h) + i32(ni)) * i32(groups_total * 128))
            for ni in range_constexpr(wn_h)
        ]

        def dma_a_stage(st_idx: int, panel):
            st_base = f.uniform_i32(smem + i32(st_idx * stage_bytes))
            if const_expr(c.waves == 4):
                for m32 in range_constexpr(m32_cnt):
                    lds_off = f.uniform_i32(st_base + i32(m32 * 4096) + wave * i32(1024))
                    soff = f.uniform_i32(panel * a_counts[m32] * i32(128))
                    f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[m32], soff, 0)
            else:
                for i in range_constexpr(m32_cnt // 2):
                    m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                    lds_off = f.uniform_i32(st_base + m32_idx * i32(4096) + w_in4 * i32(1024))
                    soff = f.uniform_i32(panel * a_counts[i] * i32(128))
                    f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[i], soff, 0)
            rocdl.asyncmark()

        if const_expr(3 * stage_bytes <= 65535):
            a_rd_st = [f.uniform_i32(smem + wave_m * i32(wm * 4096)) + lane_x16]
            a_st_imm = [st * stage_bytes for st in range(3)]
        else:
            a_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(wm * 4096))
                + lane_x16
                for st in range_constexpr(3)
            ]
            a_st_imm = [0, 0, 0]

        def read_a_k32(st_idx: int, k32_in_p: int):
            base = a_rd_st[0 if const_expr(len(a_rd_st) == 1) else st_idx]
            ko = a_st_imm[st_idx] + k32_in_p * 1024
            return [f.lds_load_v4i32(base, i32(ko + mi * 4096)) for mi in range_constexpr(wm)]

        def load_b_pair(k64_abs):
            k_off = f.uniform_i32(k64_abs * i32(1024))
            bg = [
                f.buf_load_v4i32(
                    bg_buf, lane_x16, f.uniform_i32(b_n32_soffs[ni] + k_off), c.weight_cache
                )
                for ni in range_constexpr(wn_h)
            ]
            bu = [
                f.buf_load_v4i32(
                    bu_buf, lane_x16, f.uniform_i32(b_n32_soffs[ni] + k_off), c.weight_cache
                )
                for ni in range_constexpr(wn_h)
            ]
            return bg, bu

        def load_ws_pair(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            wg_l = [
                f.buf_load_i32(wsg_buf, l32_x4, f.uniform_i32(ws_n32_soffs[ni] + g_off), 0)
                for ni in range_constexpr(wn_h)
            ]
            wu_l = [
                f.buf_load_i32(wsu_buf, l32_x4, f.uniform_i32(ws_n32_soffs[ni] + g_off), 0)
                for ni in range_constexpr(wn_h)
            ]
            return wg_l, wu_l

        def stage_ws_pair_f32(wg_l, wu_l):
            for ni in range_constexpr(wn_h):
                f.lds_store_i32(
                    f.unpack_ws_f16_lo(wg_l[ni]).bitcast(i32),
                    lds_ws_g,
                    i32(ni * 256) + lane_x4,
                )
                f.lds_store_i32(
                    f.unpack_ws_f16_lo(wu_l[ni]).bitcast(i32),
                    lds_ws_u,
                    i32(ni * 256) + lane_x4,
                )

        # Prime A (p=0,1) + B0 + ws0 BEFORE running exact FP32 gate & up prologues!
        dma_a_stage(0, i32(0))
        dma_a_stage(1, i32(1))
        vbg0, vbu0 = load_b_pair(i32(0))
        wsg0, wsu0 = load_ws_pair(i32(0))

        ag = _offset_corr_32x32_f32_init(
            f, fx, wm=wm, wn=wn_h, groups_total=groups_total, groups_local=groups_total,
            g_base=i32(0), sx_buf=sx_buf, ws_buf=wsg_buf, wave_m=wave_m, rem_m=rem_m,
            l32=l32, h=h, lane_x4=lane_x4, ws_n32_soffs=ws_n32_soffs,
            wrong_offset=wrong_offset,
        )
        au = _offset_corr_32x32_f32_init(
            f, fx, wm=wm, wn=wn_h, groups_total=groups_total, groups_local=groups_total,
            g_base=i32(0), sx_buf=sx_buf, ws_buf=wsu_buf, wave_m=wave_m, rem_m=rem_m,
            l32=l32, h=h, lane_x4=lane_x4, ws_n32_soffs=ws_n32_soffs,
            wrong_offset=wrong_offset,
        )

        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        use_bias = (n_acc_h <= 2)
        zero_v16i = fx.as_ir_value(Vec.filled(16, 0, i32))
        bias_v16 = fx.as_ir_value(Vec.filled(16, 0x4B400000, i32))
        init_dot = bias_v16 if const_expr(use_bias) else zero_v16i

        def mfma_k32_pair(a_ops, vbg, vbu, step_in_k64: int, dg, du, rst: bool):
            odg, odu = list(dg), list(du)
            for ni in range_constexpr(wn_h):
                vg = Vec(vbg[ni])
                bg_op = f.unpack_u4_pair(vg[2 * step_in_k64], vg[2 * step_in_k64 + 1])
                for mi in range_constexpr(wm):
                    idx = mi * wn_h + ni
                    odg[idx] = f.mfma32_i8(bg_op, a_ops[mi], init_dot if const_expr(rst) else odg[idx])
                vu = Vec(vbu[ni])
                bu_op = f.unpack_u4_pair(vu[2 * step_in_k64], vu[2 * step_in_k64 + 1])
                for mi in range_constexpr(wm):
                    idx = mi * wn_h + ni
                    odu[idx] = f.mfma32_i8(bu_op, a_ops[mi], init_dot if const_expr(rst) else odu[idx])
            return odg, odu

        def panel_step(
            st_cur: int, panel_abs, k64_base, g_abs,
            *, is_p0: bool, is_first_grp: bool, has_fill: bool, has_next_p: bool, has_next_g: bool,
            dg, du, ag_i, au_i, vbg_c, vbu_c, wsg_c, wsu_c,
        ):
            st_fill = (st_cur + 2) % 3
            do_dq = is_p0 and (not is_first_grp)
            rst = is_p0

            if const_expr(has_fill):
                dma_a_stage(st_fill, f.uniform_i32(panel_abs + i32(2)))
            vbg1, vbu1 = load_b_pair(f.uniform_i32(k64_base + i32(1)))
            if const_expr(is_p0 and has_next_g):
                wsg_n, wsu_n = load_ws_pair(f.uniform_i32(g_abs + i32(1)))
            else:
                wsg_n, wsu_n = wsg_c, wsu_c

            if const_expr(do_dq):
                ag_o = _dequant_32x32_all_f32ws(
                    f, fx, Vec, dg, ag_i, lds_ws_g, h_x16, wm, wn_h, use_bias=use_bias
                )
                au_o = _dequant_32x32_all_f32ws(
                    f, fx, Vec, du, au_i, lds_ws_u, h_x16, wm, wn_h, use_bias=use_bias
                )
            else:
                ag_o, au_o = ag_i, au_i

            a0 = read_a_k32(st_cur, 0)
            fx.rocdl.sched_barrier(0)
            dg, du = mfma_k32_pair(a0, vbg_c, vbu_c, 0, dg, du, rst)

            a1 = read_a_k32(st_cur, 1)
            fx.rocdl.sched_barrier(0)
            dg, du = mfma_k32_pair(a1, vbg_c, vbu_c, 1, dg, du, False)

            if const_expr(has_next_p):
                vbg_n, vbu_n = load_b_pair(f.uniform_i32(k64_base + i32(2)))
            else:
                vbg_n, vbu_n = vbg_c, vbu_c
            a2 = read_a_k32(st_cur, 2)
            fx.rocdl.sched_barrier(0)
            dg, du = mfma_k32_pair(a2, vbg1, vbu1, 0, dg, du, False)

            a3 = read_a_k32(st_cur, 3)
            if const_expr(not is_p0):
                stage_ws_pair_f32(wsg_c, wsu_c)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.sched_barrier(0)
            dg, du = mfma_k32_pair(a3, vbg1, vbu1, 1, dg, du, False)

            if const_expr(has_next_p):
                rocdl.wait_asyncmark(1 if const_expr(has_fill) else 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
            return dg, du, ag_o, au_o, vbg_n, vbu_n, wsg_n, wsu_n

        def group_step_st(g_abs, st0: int, is_first: bool, has_next: bool, dg, du, ag_i, au_i, vbg_c, vbu_c, wsg_c, wsu_c):
            p_cur = f.uniform_i32(g_abs << i32(1))
            k64_cur = f.uniform_i32(g_abs << i32(2))
            st1 = (st0 + 1) % 3
            dg, du, ag_i, au_i, vbg_c, vbu_c, wsg_n, wsu_n = panel_step(
                st0, p_cur, k64_cur, g_abs,
                is_p0=True, is_first_grp=is_first, has_fill=has_next, has_next_p=True, has_next_g=has_next,
                dg=dg, du=du, ag_i=ag_i, au_i=au_i, vbg_c=vbg_c, vbu_c=vbu_c, wsg_c=wsg_c, wsu_c=wsu_c,
            )
            dg, du, ag_i, au_i, vbg_c, vbu_c, _, _ = panel_step(
                st1, f.uniform_i32(p_cur + i32(1)), f.uniform_i32(k64_cur + i32(2)), g_abs,
                is_p0=False, is_first_grp=is_first, has_fill=has_next, has_next_p=has_next, has_next_g=has_next,
                dg=dg, du=du, ag_i=ag_i, au_i=au_i, vbg_c=vbg_c, vbu_c=vbu_c, wsg_c=wsg_c, wsu_c=wsu_c,
            )
            return dg, du, ag_i, au_i, vbg_c, vbu_c, wsg_n, wsu_n

        dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c = group_step_st(
            i32(0), 0, True, True, [init_dot] * n_acc_h, [init_dot] * n_acc_h,
            ag, au, vbg0, vbu0, wsg0, wsu0,
        )

        rem_g = groups_total - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(dg_l, du_l, ag_l, au_l, bg_l, bu_l, wg_l, wu_l):
            return [fx.as_ir_value(v) for v in (*dg_l, *du_l, *ag_l, *au_l, *bg_l, *bu_l, *wg_l, *wu_l)]

        def _upk(vals):
            o = 0
            dg_l = vals[o : o + n_acc_h]; o += n_acc_h
            du_l = vals[o : o + n_acc_h]; o += n_acc_h
            ag_l = vals[o : o + n_acc_h]; o += n_acc_h
            au_l = vals[o : o + n_acc_h]; o += n_acc_h
            bg_l = vals[o : o + wn_h]; o += wn_h
            bu_l = vals[o : o + wn_h]; o += wn_h
            wg_l = [i32(v) for v in vals[o : o + wn_h]]; o += wn_h
            wu_l = [i32(v) for v in vals[o : o + wn_h]]
            return dg_l, du_l, ag_l, au_l, bg_l, bu_l, wg_l, wu_l

        if const_expr(body_triples > 0):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, body_triples).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c),
            )
            with f.InsertionPoint(loop.body):
                tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                g0_t = f.uniform_i32(i32(1) + tiv * i32(3))
                st = _upk(list(loop.inner_iter_args))
                st = group_step_st(g0_t, 2, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c = _upk(list(loop.results))

        st_tail = 2
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            fx.rocdl.sched_barrier(0)
            is_last = ti == tail_g - 1
            dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c = group_step_st(
                i32(g_tail_start + ti), st_tail, False, not is_last,
                dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c,
            )
            st_tail = (st_tail + 2) % 3

        oag = _dequant_32x32_all_f32ws(
            f, fx, Vec, dg, ag, lds_ws_g, h_x16, wm, wn_h, use_bias=use_bias
        )
        oau = _dequant_32x32_all_f32ws(
            f, fx, Vec, du, au, lds_ws_u, h_x16, wm, wn_h, use_bias=use_bias
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_32x32_swiglu(
            f, fx, Vec, oag, oau, wm=wm, wn_half=wn_h, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, l32=l32, h=h,
            smem=smem, row0=row0, col0=col0, n_half=n_half,
            tile_m_live=tile_m_live, p_xs=p_xs, p_lut=p_lut, p_h=p_h,
            p_peaks=p_peaks, drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_lut: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64,
        grid_x: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws,
            m_rows=m_rows, n_half=n_half, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_lut=p_lut, p_h=p_h, p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    if c.wpe > 0:
        launch.compile_hints["waves_per_eu"] = c.wpe
    return preload_kernargs(launch, force=preload)


# ===========================================================================
# DESIGN 2 (`v3_i8`): Low-Barrier `16x16x64_i8` + Centered-INT8 `B-LDS`
#                     (`0` Unpack VALU!) + Exact FP32 `16x16x4_f32` Prologue +
#                     Full `sk in {1..4}` + 3-Stage 1-Barrier/Panel Ring
# ===========================================================================


def _offset_corr_16x16_f32_init(
    f,
    fx,
    *,
    wm16: int,
    wn16: int,
    groups_total: int,
    groups_local: int,
    g_base,
    sx_buf,
    ws_buf,
    wave_m,
    rem_m,
    r16,
    q4,
    ws_n32_soffs,
    wrong_offset: bool = False,
):
    """Exact IEEE-754 FP32 ExecuTorch offset prologue for centered `16x16x64_i8`:
      `acc[mi, ni] = sum_{g=g_base}^{g_base+groups_local-1} sx[m,g] * (ws[n,g] * (off[n,g] + 8))`
    via software-pipelined `v_mfma_f32_16x16x4_f32` (`4` groups/MFMA, 0 sidecar!)."""
    i32, f32 = fx.Int32, fx.Float32
    Vec = f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob = i32(_OOB_SENTINEL)
    n_acc = wm16 * wn16
    zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
    if const_expr(wrong_offset):
        return [zero_v4f] * n_acc

    sx_voffs, sx_counts = [], []
    for mi in range_constexpr(wm16):
        m16_g = f.uniform_i32(wave_m * i32(wm16) + i32(mi))
        m32_g = f.uniform_i32(m16_g.shrui(i32(1)))
        m16_hi = f.uniform_i32(m16_g & i32(1))
        sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
        cnt = f.uniform_i32(
            (sub_rem < i32(32)).select(
                (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
            )
        )
        r32 = m16_hi * i32(16) + r16
        valid_r = (sub_rem > i32(0)) & (r32 < cnt)
        voff = (m32_g * i32(32 * groups_total) + q4 * cnt + r32) * i32(4)
        sx_voffs.append(valid_r.select(voff, oob))
        sx_counts.append(cnt)

    ws_voffs_hi = [
        (q4 * i32(32) + i32(hi * 16) + r16) * i32(4) for hi in range_constexpr(2)
    ]

    def _load_g4(g4_idx):
        g_abs0 = f.uniform_i32(g_base + (g4_idx << i32(2)))
        valid_g = ((g4_idx << i32(2)) + q4) < i32(groups_local)
        sx_l = [
            f.buf_load_f32(
                sx_buf,
                valid_g.select(sx_voffs[mi], oob),
                f.uniform_i32(g_abs0 * sx_counts[mi] * i32(4)),
                0,
            )
            for mi in range_constexpr(wm16)
        ]
        g_w0 = f.uniform_i32(g_abs0 * i32(128))
        w_l = [
            f.buf_load_i32(
                ws_buf,
                valid_g.select(ws_voffs_hi[ni & 1], oob),
                f.uniform_i32(ws_n32_soffs[ni >> 1] + g_w0),
                0,
            )
            for ni in range_constexpr(wn16)
        ]
        return sx_l, w_l

    def _mfma_g4(sx_l, w_l, cur_acc, is_first: bool):
        c_l = []
        for ni in range_constexpr(wn16):
            sc, of = f.unpack_f16_pair(w_l[ni])
            c_l.append(sc * (of + f32(8.0)))
        out = list(cur_acc)
        for ni in range_constexpr(wn16):
            for mi in range_constexpr(wm16):
                idx = mi * wn16 + ni
                out[idx] = f.mfma16_f32(
                    c_l[ni], sx_l[mi], zero_v4f if const_expr(is_first) else out[idx]
                )
        return out

    n_g4 = (groups_local + 3) // 4
    acc = [zero_v4f] * n_acc
    if const_expr(n_g4 == 1):
        s0, w0 = _load_g4(i32(0))
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g4(s0, w0, acc, True)
    elif const_expr(n_g4 == 2):
        s0, w0 = _load_g4(i32(0))
        s1, w1 = _load_g4(i32(1))
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g4(s0, w0, acc, True)
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g4(s1, w1, acc, False)
    else:
        s0, w0 = _load_g4(i32(0))
        s1, w1 = _load_g4(i32(1))
        s2, w2 = _load_g4(i32(2))
        fx.rocdl.sched_barrier(0)
        acc = _mfma_g4(s0, w0, acc, True)

        rem_loads = n_g4 - 3
        n_pairs = rem_loads // 2
        has_odd = rem_loads % 2

        if const_expr(n_pairs > 0):
            def _pk(a_l, s1_l, w1_l, s2_l, w2_l):
                return [fx.as_ir_value(v) for v in (*a_l, *s1_l, *w1_l, *s2_l, *w2_l)]

            def _upk(vals):
                o = 0
                a_l = vals[o : o + n_acc]; o += n_acc
                s1_l = [f32(v) for v in vals[o : o + wm16]]; o += wm16
                w1_l = [i32(v) for v in vals[o : o + wn16]]; o += wn16
                s2_l = [f32(v) for v in vals[o : o + wm16]]; o += wm16
                w2_l = [i32(v) for v in vals[o : o + wn16]]
                return a_l, s1_l, w1_l, s2_l, w2_l

            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, n_pairs).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(acc, s1, w1, s2, w2),
            )
            with f.InsertionPoint(loop.body):
                piv = f.uniform_i32(
                    arith.IndexCastOp(f.T.i32, loop.induction_variable).result
                )
                ga = f.uniform_i32(i32(3) + (piv << i32(1)))
                a_i, s1_i, w1_i, s2_i, w2_i = _upk(list(loop.inner_iter_args))
                a_i = _mfma_g4(s1_i, w1_i, a_i, False)
                fx.rocdl.sched_barrier(0)
                s1_n, w1_n = _load_g4(ga)
                fx.rocdl.sched_barrier(0)
                a_i = _mfma_g4(s2_i, w2_i, a_i, False)
                fx.rocdl.sched_barrier(0)
                s2_n, w2_n = _load_g4(f.uniform_i32(ga + i32(1)))
                fx.rocdl.sched_barrier(0)
                scf.YieldOp(_pk(a_i, s1_n, w1_n, s2_n, w2_n))
            acc, s1, w1, s2, w2 = _upk(list(loop.results))

        if const_expr(has_odd > 0):
            s3, w3 = _load_g4(i32(n_g4 - 1))
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g4(s1, w1, acc, False)
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g4(s2, w2, acc, False)
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g4(s3, w3, acc, False)
        else:
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g4(s1, w1, acc, False)
            fx.rocdl.sched_barrier(0)
            acc = _mfma_g4(s2, w2, acc, False)

    fx.rocdl.sched_barrier(0)
    return acc


def _dequant_16x16_all_f32ws(f, fx, Vec, dots, acc_in, lds_ws_wave, q4_x16, wm16: int, wn16: int):
    i32, f32 = fx.Int32, fx.Float32
    range_constexpr = f.range_constexpr
    unbias2 = Vec.filled(2, -12582912.0, f32)
    out_acc = list(acc_in)
    fx.rocdl.sched_barrier(0)
    for ni in range_constexpr(wn16):
        scv = Vec(
            f.lds_load_v4f32(
                lds_ws_wave, i32((ni >> 1) * 256 + (ni & 1) * 64) + q4_x16
            )
        )
        sc01 = f.pair_f32(f32(scv[0]), f32(scv[1]))
        sc23 = f.pair_f32(f32(scv[2]), f32(scv[3]))
        for mi in range_constexpr(wm16):
            idx = mi * wn16 + ni
            dv, av = Vec(dots[idx]), Vec(out_acc[idx])
            p0 = Vec(f.pair_f32(i32(dv[0]).bitcast(f32), i32(dv[1]).bitcast(f32))) + unbias2
            p1 = Vec(f.pair_f32(i32(dv[2]).bitcast(f32), i32(dv[3]).bitcast(f32))) + unbias2
            n0 = Vec(f.fma2(sc01, p0, f.pair_f32(av[0], av[1])))
            n1 = Vec(f.fma2(sc23, p1, f.pair_f32(av[2], av[3])))
            out_acc[idx] = f.opt_barrier_v4f32(
                Vec.from_elements([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])], f32)
            )
    fx.rocdl.sched_barrier(0)
    return out_acc


def _epilogue_cshuffle_16x16_gemm(
    f, fx, Vec, acc,
    *, sk: int, wm16: int, wn16: int, wave, wave_m, wave_n, lane, r16, q4,
    smem, row0, col0, m_rows, n_cols, tile_m_live, split_id, p_xs, p_y,
):
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    if const_expr(sk == 1):
        xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
        y_buf = f.make_rsrc(
            p_y + i64(row0) * i64(n_cols) * i64(2), tile_m_live * n_cols * i32(2)
        )
        lds_c = f.uniform_i32(smem + wave * i32(1024))
        r16_x64 = r16 * i32(64)
        r16_mod4 = r16 & i32(3)
        q4_hi = q4.shrui(i32(1))
        sub8_x8 = (q4 & i32(1)) * i32(8)
        r_out = lane.shrui(i32(2))
        q16_out = lane & i32(3)
        r_out_x64 = r_out * i32(64)
        q16_out_swz = (q16_out ^ (r_out & i32(3))) * i32(16)
        q16_out_x8 = q16_out * i32(8)

        for mi in range_constexpr(wm16):
            m_base = f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
            row_scale = f.buf_load_f32(xs_buf, (m_base + r16) * i32(4), 0, 0)
            for np in range_constexpr(wn16 // 2):
                n_base = f.uniform_i32(col0 + (wave_n * i32(wn16) + i32(np * 2)) * i32(16))
                for nh in range_constexpr(2):
                    ni = np * 2 + nh
                    av = Vec(acc[mi * wn16 + ni])
                    w0 = f.pk_bf16(f32(av[0]) * row_scale, f32(av[1]) * row_scale)
                    w1 = f.pk_bf16(f32(av[2]) * row_scale, f32(av[3]) * row_scale)
                    q16_swz = (i32(nh * 2) + q4_hi) ^ r16_mod4
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        lds_c,
                        r16_x64 + q16_swz * i32(16) + sub8_x8,
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                v4 = f.lds_load_v4i32(lds_c, r_out_x64 + q16_out_swz)
                r_loc = m_base + r_out
                col_abs = n_base + q16_out_x8
                st_voff = ((r_loc < tile_m_live) & (col_abs < n_cols)).select(
                    (r_loc * n_cols + col_abs) * i32(2), i32(_OOB_SENTINEL)
                )
                f.buf_store_v4i32(v4, y_buf, st_voff)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
    else:
        split_elem_off = i64(split_id) * i64(m_rows) * i64(n_cols)
        part_buf = f.make_rsrc(
            p_y + (split_elem_off + i64(row0) * i64(n_cols)) * i64(4),
            tile_m_live * n_cols * i32(4),
        )
        lds_c = f.uniform_i32(smem + wave * i32(1024))
        r16_x64 = r16 * i32(64)
        q4_swz = (q4 ^ (r16 & i32(3))) * i32(16)
        r_out = lane.shrui(i32(2))
        q_out = lane & i32(3)
        r_out_x64 = r_out * i32(64)
        q_out_swz = (q_out ^ (r_out & i32(3))) * i32(16)
        q_out_x4 = q_out * i32(4)

        for mi in range_constexpr(wm16):
            m_base = f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
            r_loc = m_base + r_out
            for ni in range_constexpr(wn16):
                n_base = f.uniform_i32(col0 + (wave_n * i32(wn16) + i32(ni)) * i32(16))
                f.lds_store_v4i32(acc[mi * wn16 + ni], lds_c, r16_x64 + q4_swz)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                v4 = f.lds_load_v4f32(lds_c, r_out_x64 + q_out_swz)
                col_abs = n_base + q_out_x4
                st_voff = ((r_loc < tile_m_live) & (col_abs < n_cols)).select(
                    (r_loc * n_cols + col_abs) * i32(4), i32(_OOB_SENTINEL)
                )
                f.buf_store_v4i32(v4, part_buf, st_voff)
                fx.rocdl.s_waitcnt(lgkmcnt=0)


def _epilogue_cshuffle_16x16_swiglu(
    f, fx, Vec, ag, au,
    *, wm16: int, wn16_half: int, wave, wave_m, wave_n, lane, r16, q4,
    smem, row0, col0, n_half, tile_m_live, p_xs, p_lut, p_h, p_peaks,
    drop_silu: bool = False,
):
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
    lut_buf = f.make_rsrc(p_lut, i32(2 * 65536))
    h_buf = f.make_rsrc(
        p_h + i64(row0) * i64(n_half) * i64(2), tile_m_live * n_half * i32(2)
    )
    n_peaks = f.uniform_i32(n_half.shrui(i32(5)))
    peaks_buf = f.make_rsrc(
        p_peaks + i64(row0) * i64(n_peaks) * i64(4),
        tile_m_live * n_peaks * i32(4),
    )

    lds_c = f.uniform_i32(smem + wave * i32(1024))
    r16_x64 = r16 * i32(64)
    r16_mod4 = r16 & i32(3)
    q4_hi = q4.shrui(i32(1))
    sub8_x8 = (q4 & i32(1)) * i32(8)
    r_out = lane.shrui(i32(2))
    q16_out = lane & i32(3)
    r_out_x64 = r_out * i32(64)
    q16_out_swz = (q16_out ^ (r_out & i32(3))) * i32(16)
    q16_out_x8 = q16_out * i32(8)
    is_hi16 = (lane & i32(16)) != i32(0)
    is_upper32 = lane >= i32(32)
    is_q0 = q4 == i32(0)

    for mi in range_constexpr(wm16):
        m_base = f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
        row_scale = f.buf_load_f32(xs_buf, (m_base + r16) * i32(4), 0, 0)
        for np in range_constexpr(wn16_half // 2):
            n_base = f.uniform_i32(col0 + (wave_n * i32(wn16_half) + i32(np * 2)) * i32(16))
            peak_col = f.uniform_i32(n_base.shrui(i32(5)))
            row_peak = f32(0.0)
            for nh in range_constexpr(2):
                ni = np * 2 + nh
                gv = Vec(ag[mi * wn16_half + ni])
                uv = Vec(au[mi * wn16_half + ni])
                h_vals = []
                for e in range_constexpr(4):
                    g_f32 = f32(gv[e]) * row_scale
                    u_f32 = f32(uv[e]) * row_scale
                    gu_pk = f.pk_bf16(g_f32, u_f32)
                    g_code = gu_pk & i32(0xFFFF)
                    u_bf16_f32 = (gu_pk & i32(-65536)).bitcast(f32)
                    if const_expr(drop_silu):
                        silu_f32 = (g_code << i32(16)).bitcast(f32)
                    else:
                        lut_w = f.buf_load_i32(
                            lut_buf, (g_code & i32(-2)) * i32(2), 0, 0
                        )
                        silu_bits = ((g_code & i32(1)) == i32(0)).select(
                            lut_w << i32(16), lut_w & i32(-65536)
                        )
                        silu_f32 = silu_bits.bitcast(f32)
                    h_vals.append(silu_f32 * u_bf16_f32)
                w0 = f.pk_bf16(h_vals[0], h_vals[1])
                w1 = f.pk_bf16(h_vals[2], h_vals[3])
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w0 << i32(16)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w0 & i32(-65536)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w1 << i32(16)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w1 & i32(-65536)).bitcast(f32))
                )
                q16_swz = (i32(nh * 2) + q4_hi) ^ r16_mod4
                f.lds_store_v2i32(
                    Vec.from_elements([w0, w1], i32),
                    lds_c,
                    r16_x64 + q16_swz * i32(16) + sub8_x8,
                )

            pk1 = f.maxnum_f32(
                row_peak,
                f.permlane16_swap_i32(row_peak.bitcast(i32), is_hi16).bitcast(f32),
            )
            pk_full = f.maxnum_f32(
                pk1,
                f.permlane32_swap_i32(pk1.bitcast(i32), is_upper32).bitcast(f32),
            )
            r_row = m_base + r16
            pk_voff = (is_q0 & (r_row < tile_m_live)).select(
                (r_row * n_peaks + peak_col) * i32(4), i32(_OOB_SENTINEL)
            )
            f.buf_store_f32(pk_full, peaks_buf, pk_voff)

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            v4 = f.lds_load_v4i32(lds_c, r_out_x64 + q16_out_swz)
            r_loc = m_base + r_out
            col_abs = n_base + q16_out_x8
            h_voff = ((r_loc < tile_m_live) & (col_abs < n_half)).select(
                (r_loc * n_half + col_abs) * i32(2), i32(_OOB_SENTINEL)
            )
            f.buf_store_v4i32(v4, h_buf, h_voff)
            fx.rocdl.s_waitcnt(lgkmcnt=0)


@functools.cache
def build_v3_i8_gemm(
    c: V3I8GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """Design 2 Standalone GEMM (`v3_i8`):
      - `16x16x64_i8` + centered-INT8 `B-LDS` (0 unpack VALU, 25% VALU/MFMA!)
      - Exact FP32 `16x16x4_f32` ExecuTorch prologue (0 `C_bf16x2` sidecar, `rel_l2<2e-5`!)
      - 3-stage `BK=128` A+B LDS ring: ONLY 2 `s_barrier`s/group (`4x` fewer than `d4i8`!)
      - Full `sk in {1, 2, 3, 4}` + `BM in {64, 128, 160, 224, 256}` + N-tail support!
    """
    assert c.waves in (4, 8) and c.k % GROUP == 0
    assert c.bm % 32 == 0 and c.bn % 32 == 0
    assert c.bm % (c.mw * 16) == 0 and c.bn % (c.nw * 32) == 0
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0
    groups_local = groups_total // c.sk
    assert groups_local >= 2
    m32_cnt = c.bm // 32
    n32_cnt = c.bn // 32

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = c.waves * 64
    wm16, wn16 = c.wm16, c.wn16
    wn32 = wn16 // 2
    n_acc = wm16 * wn16

    a_stage_bytes = m32_cnt * 4096
    b_stage_bytes = n32_cnt * 4096
    stage_bytes = a_stage_bytes + b_stage_bytes
    ws_scratch_off = 3 * stage_bytes
    ws_wave_stride = max(256, wn32 * 256)
    smem_bytes = max(c.waves * 1024, ws_scratch_off + c.waves * ws_wave_stride)
    assert smem_bytes <= 163840, f"smem_bytes={smem_bytes} > 160 KiB for {c.tag}"

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v3_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "m_rows", "n_cols", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))
        if const_expr(c.waves == 8):
            wg_half = f.uniform_i32(wave.shrui(i32(2)))
            w_in4 = f.uniform_i32(wave & i32(3))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)
        q4_x16 = q4 * i32(16)
        a_rd_lane = q4 * i32(512) + r16 * i32(16)

        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)
        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
        g_base = (
            f.uniform_i32(split_id * i32(groups_local))
            if const_expr(c.sk > 1)
            else i32(0)
        )

        n32_total = f.uniform_i32(n_cols.shrui(i32(5)))
        b_n32_base = f.uniform_i32(n_block * i32(n32_cnt))
        n32_rem = f.uniform_i32(n32_total - b_n32_base)
        n32_live = f.uniform_i32((n32_rem < i32(n32_cnt)).select(n32_rem, i32(n32_cnt)))

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        b_buf = f.make_rsrc(
            p_qw + i64(b_n32_base) * i64(32 * c.k), n32_live * i32(32 * c.k)
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            n32_live * i32(groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_wave = f.uniform_i32(
            smem + i32(ws_scratch_off) + wave * i32(ws_wave_stride)
        )
        oob = i32(_OOB_SENTINEL)

        # Collaborative A & B Async-G2S DMA addressing (supports odd m32_cnt for BM=160/224!)
        a_voffs, a_counts, a_m32_idxs = [], [], []
        if const_expr(c.waves == 4):
            for m32 in range_constexpr(m32_cnt):
                sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)
                a_m32_idxs.append(i32(m32))
        else:
            n_pairs_a = m32_cnt // 2
            for i in range_constexpr(n_pairs_a):
                m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)
                a_m32_idxs.append(m32_idx)
            if const_expr(m32_cnt % 2 == 1):
                # Odd last m32 block (BM=160 -> m32=4, BM=224 -> m32=6): 8 waves each load 1 k16 chunk (512 B)!
                m32_last = m32_cnt - 1
                sub_rem = f.uniform_i32(rem_m - i32(m32_last * 32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32_last * 32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
                a_odd_voff = (sub_rem > i32(0)).select(voff, oob)
                a_odd_cnt = cnt

        if const_expr(c.waves == 4):
            b_dma_voffs = [
                i32(n32 * 32 * c.k) + ((wave * i32(2) + h) * i32(32) + l32) * i32(16)
                for n32 in range_constexpr(n32_cnt)
            ]
        else:
            assert n32_cnt % 2 == 0
            b_dma_voffs = [
                f.uniform_i32(i32(i * 2) + wg_half) * i32(32 * c.k)
                + ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
                for i in range_constexpr(n32_cnt // 2)
            ]

        ws_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn32) + i32(n32i)) * i32(groups_total * 128))
            for n32i in range_constexpr(wn32)
        ]

        def dma_stage(st_idx: int, panel):
            st_base = f.uniform_i32(smem + i32(st_idx * stage_bytes))
            if const_expr(c.waves == 4):
                for m32 in range_constexpr(m32_cnt):
                    f.dma_g2s_async_b128(
                        a_buf,
                        f.uniform_i32(st_base + i32(m32 * 4096) + wave * i32(1024)),
                        a_voffs[m32],
                        f.uniform_i32(panel * a_counts[m32] * i32(128)),
                        0,
                    )
                b_st = f.uniform_i32(st_base + i32(a_stage_bytes))
                soff_b = f.uniform_i32(panel * i32(4096))
                for n32 in range_constexpr(n32_cnt):
                    f.dma_g2s_async_b128(
                        b_buf,
                        f.uniform_i32(b_st + i32(n32 * 4096) + wave * i32(1024)),
                        b_dma_voffs[n32],
                        soff_b,
                        c.weight_cache,
                    )
            else:
                for i in range_constexpr(m32_cnt // 2):
                    m32_idx = a_m32_idxs[i]
                    f.dma_g2s_async_b128(
                        a_buf,
                        f.uniform_i32(st_base + m32_idx * i32(4096) + w_in4 * i32(1024)),
                        a_voffs[i],
                        f.uniform_i32(panel * a_counts[i] * i32(128)),
                        0,
                    )
                if const_expr(m32_cnt % 2 == 1):
                    # wg_half == 0 fills the odd last m32 block (4 waves x 1024 B = 4096 B!)
                    if_odd = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
                    with f.InsertionPoint(if_odd.then_block):
                        f.dma_g2s_async_b128(
                            a_buf,
                            f.uniform_i32(
                                st_base + i32((m32_cnt - 1) * 4096) + w_in4 * i32(1024)
                            ),
                            a_odd_voff,
                            f.uniform_i32(panel * a_odd_cnt * i32(128)),
                            0,
                        )
                        scf.YieldOp([])
                b_st = f.uniform_i32(st_base + i32(a_stage_bytes))
                soff_b = f.uniform_i32(panel * i32(4096))
                for i in range_constexpr(n32_cnt // 2):
                    n32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                    f.dma_g2s_async_b128(
                        b_buf,
                        f.uniform_i32(b_st + n32_idx * i32(4096) + w_in4 * i32(1024)),
                        b_dma_voffs[i],
                        soff_b,
                        c.weight_cache,
                    )
            rocdl.asyncmark()

        # Compact per-stage LDS base pointers (handles BOTH even & odd wm16!)
        a_wm_even = (wm16 % 2) == 0
        if const_expr(a_wm_even):
            a_rd_st = [
                f.uniform_i32(
                    smem + i32(st * stage_bytes) + wave_m * i32((wm16 // 2) * 4096)
                )
                + a_rd_lane
                for st in range_constexpr(3)
            ]
        else:
            # Odd wm16 (e.g., BM=160 -> wm16=5, BM=224 -> wm16=7): wave_m=0 starts at m16=0 (even),
            # wave_m=1 starts at m16=wm16 (odd!) -> compute exact per-mi offset once!
            a_rd_odd_m = []
            for st in range_constexpr(3):
                row_ptrs = []
                for mi in range_constexpr(wm16):
                    m16_g = f.uniform_i32(wave_m * i32(wm16) + i32(mi))
                    row_ptrs.append(
                        f.uniform_i32(
                            smem
                            + i32(st * stage_bytes)
                            + m16_g.shrui(i32(1)) * i32(4096)
                            + (m16_g & i32(1)) * i32(256)
                        )
                        + a_rd_lane
                    )
                a_rd_odd_m.append(row_ptrs)

        b_rd_st = [
            f.uniform_i32(
                smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(wn32 * 4096)
            )
            + a_rd_lane
            for st in range_constexpr(3)
        ]

        def read_a_k64(st_idx: int, k64_in_p: int):
            ko = k64_in_p * 2048
            if const_expr(a_wm_even):
                base = a_rd_st[st_idx]
                return [
                    f.lds_load_v4i32(base, i32(ko + (mi >> 1) * 4096 + (mi & 1) * 256))
                    for mi in range_constexpr(wm16)
                ]
            return [
                f.lds_load_v4i32(a_rd_odd_m[st_idx][mi], i32(ko))
                for mi in range_constexpr(wm16)
            ]

        def read_b_k64(st_idx: int, k64_in_p: int):
            base = b_rd_st[st_idx]
            ko = k64_in_p * 2048
            return [
                f.lds_load_v4i32(base, i32(ko + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(wn16)
            ]

        def load_ws_group(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            return [
                f.buf_load_i32(ws_buf, l32_x4, f.uniform_i32(ws_n32_soffs[n32i] + g_off), 0)
                for n32i in range_constexpr(wn32)
            ]

        def stage_ws_f32(ws_l):
            for n32i in range_constexpr(wn32):
                f.lds_store_i32(
                    f.unpack_ws_f16_lo(ws_l[n32i]).bitcast(i32),
                    lds_ws_wave,
                    i32(n32i * 256) + lane_x4,
                )

        # Prime A+B stages 0 & 1 + ws0 BEFORE exact FP32 offset prologue!
        p0 = f.uniform_i32(g_base << i32(1))
        dma_stage(0, p0)
        dma_stage(1, f.uniform_i32(p0 + i32(1)))
        ws0 = load_ws_group(g_base)

        acc = _offset_corr_16x16_f32_init(
            f, fx, wm16=wm16, wn16=wn16, groups_total=groups_total,
            groups_local=groups_local, g_base=g_base, sx_buf=sx_buf, ws_buf=ws_buf,
            wave_m=wave_m, rem_m=rem_m, r16=r16, q4=q4, ws_n32_soffs=ws_n32_soffs,
            wrong_offset=wrong_offset,
        )

        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        bias_v4i = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_k64_step(a_ops, b_ops, dots, rst: bool):
            out_d = list(dots)
            for ni in range_constexpr(wn16):
                for mi in range_constexpr(wm16):
                    idx = mi * wn16 + ni
                    out_d[idx] = f.mfma16_i8(
                        b_ops[ni], a_ops[mi], bias_v4i if const_expr(rst) else out_d[idx]
                    )
            return out_d

        def panel_step(
            st_cur: int, panel_abs, g_abs,
            *, is_p0: bool, is_first_grp: bool, has_fill: bool, has_next_p: bool, has_next_g: bool,
            dots, acc_in, ws_cur,
        ):
            st_fill = (st_cur + 2) % 3
            do_dq = is_p0 and (not is_first_grp)
            rst = is_p0

            if const_expr(has_fill):
                dma_stage(st_fill, f.uniform_i32(panel_abs + i32(2)))
            if const_expr(is_p0 and has_next_g):
                ws_nxt = load_ws_group(f.uniform_i32(g_abs + i32(1)))
            else:
                ws_nxt = ws_cur

            # Dequant BEFORE read_a/read_b so old `dots` DIE before A/B operands enter VGPRs!
            if const_expr(do_dq):
                acc_out = _dequant_16x16_all_f32ws(
                    f, fx, Vec, dots, acc_in, lds_ws_wave, q4_x16, wm16, wn16
                )
            else:
                acc_out = acc_in

            a0 = read_a_k64(st_cur, 0)
            b0 = read_b_k64(st_cur, 0)
            fx.rocdl.sched_barrier(0)
            dots = mfma_k64_step(a0, b0, dots, rst)

            a1 = read_a_k64(st_cur, 1)
            b1 = read_b_k64(st_cur, 1)
            if const_expr(not is_p0):
                stage_ws_f32(ws_cur)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.sched_barrier(0)
            dots = mfma_k64_step(a1, b1, dots, False)

            if const_expr(has_next_p):
                rocdl.wait_asyncmark(1 if const_expr(has_fill) else 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
            return dots, acc_out, ws_nxt

        def group_step_st(g_abs, st0: int, is_first: bool, has_next: bool, dots, acc_in, ws_c):
            p_cur = f.uniform_i32(g_abs << i32(1))
            st1 = (st0 + 1) % 3
            dots, acc_in, ws_nxt = panel_step(
                st0, p_cur, g_abs,
                is_p0=True, is_first_grp=is_first, has_fill=has_next, has_next_p=True, has_next_g=has_next,
                dots=dots, acc_in=acc_in, ws_cur=ws_c,
            )
            dots, acc_in, _ = panel_step(
                st1, f.uniform_i32(p_cur + i32(1)), g_abs,
                is_p0=False, is_first_grp=is_first, has_fill=has_next, has_next_p=has_next, has_next_g=has_next,
                dots=dots, acc_in=acc_in, ws_cur=ws_c,
            )
            return dots, acc_in, ws_nxt

        dots, acc, ws_cur = group_step_st(g_base, 0, True, True, [bias_v4i] * n_acc, acc, ws0)

        rem_g = groups_local - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(d_l, a_l, ws_l):
            return [fx.as_ir_value(v) for v in (*d_l, *a_l, *ws_l)]

        def _upk(vals):
            o = 0
            d_l = vals[o : o + n_acc]; o += n_acc
            a_l = vals[o : o + n_acc]; o += n_acc
            ws_l = [i32(v) for v in vals[o : o + wn32]]
            return d_l, a_l, ws_l

        if const_expr(body_triples > 0):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, body_triples).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dots, acc, ws_cur),
            )
            with f.InsertionPoint(loop.body):
                tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                g0_t = f.uniform_i32(g_base + i32(1) + tiv * i32(3))
                st = _upk(list(loop.inner_iter_args))
                st = group_step_st(g0_t, 2, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dots, acc, ws_cur = _upk(list(loop.results))

        st_tail = 2
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            fx.rocdl.sched_barrier(0)
            is_last = ti == tail_g - 1
            dots, acc, ws_cur = group_step_st(
                f.uniform_i32(g_base + i32(g_tail_start + ti)),
                st_tail, False, not is_last, dots, acc, ws_cur,
            )
            st_tail = (st_tail + 2) % 3

        out_acc = _dequant_16x16_all_f32ws(
            f, fx, Vec, dots, acc, lds_ws_wave, q4_x16, wm16, wn16
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_16x16_gemm(
            f, fx, Vec, out_acc, sk=c.sk, wm16=wm16, wn16=wn16, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, r16=r16, q4=q4,
            smem=smem, row0=row0, col0=col0, m_rows=m_rows, n_cols=n_cols,
            tile_m_live=tile_m_live, split_id=split_id, p_xs=p_xs, p_y=p_y,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64,
        m_rows: fx.Int32, n_cols: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_y: fx.Int64, grid_x: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws,
            m_rows=m_rows, n_cols=n_cols, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_y=p_y,
        ).launch(grid=(grid_x, c.sk, 1), block=(threads, 1, 1), stream=stream)

    if c.wpe > 0:
        launch.compile_hints["waves_per_eu"] = c.wpe
    return preload_kernargs(launch, force=preload)


@functools.cache
def build_v3_i8_swiglu(
    c: V3I8SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
    wrong_offset: bool = False,
):
    """Design 2 Fused SwiGLU (`v3_i8`):
      - Low-barrier `16x16x64_i8` + centered-i8 `B-LDS` (`0` unpack VALU!)
      - Exact IEEE-754 FP32 `16x16x4_f32` prologue (`rel_l2 < 2e-5`, fixes `d4i8` rejection!)
      - 3-stage `BK=128` A+Bg+Bu LDS ring: ONLY 2 `s_barrier`s/group (`4x` fewer than `d4i8`!)
    """
    assert c.waves in (4, 8) and c.k % GROUP == 0
    assert c.bm % 32 == 0 and c.bn_half % 32 == 0
    assert c.bm % (c.mw * 16) == 0 and c.bn_half % (c.nw * 32) == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2
    m32_cnt = c.bm // 32
    n32_half_cnt = c.bn_half // 32

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = c.waves * 64
    wm16, wn16_h = c.wm16, c.wn16_half
    wn32_h = wn16_h // 2
    n_acc_h = wm16 * wn16_h

    a_stage_bytes = m32_cnt * 4096
    b_half_bytes = n32_half_cnt * 4096
    stage_bytes = a_stage_bytes + 2 * b_half_bytes
    ws_scratch_off = 3 * stage_bytes
    ws_half_stride = max(256, wn32_h * 256)
    ws_wave_stride = 2 * ws_half_stride
    smem_bytes = max(c.waves * 1024, ws_scratch_off + c.waves * ws_wave_stride)
    assert smem_bytes <= 163840, f"smem_bytes={smem_bytes} > 160 KiB for {c.tag}"

    mut = (
        ("_race" if inject_race else "")
        + ("_dropsilu" if drop_silu else "")
        + ("_badOff" if wrong_offset else "")
    )
    name = f"glimmer_mi355x_int4_v3_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "m_rows", "n_half", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))
        if const_expr(c.waves == 8):
            wg_half = f.uniform_i32(wave.shrui(i32(2)))
            w_in4 = f.uniform_i32(wave & i32(3))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)
        q4_x16 = q4 * i32(16)
        a_rd_lane = q4 * i32(512) + r16 * i32(16)

        wg = f.uniform_i32(fx.block_idx.x)
        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn_half))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))

        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        bg_n32_base = f.uniform_i32(n_block * i32(n32_half_cnt))
        bu_n32_base = f.uniform_i32(bg_n32_base + half_n32_total)

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        bg_buf = f.make_rsrc(
            p_qw + i64(bg_n32_base) * i64(32 * c.k), i32(n32_half_cnt * 32 * c.k)
        )
        bu_buf = f.make_rsrc(
            p_qw + i64(bu_n32_base) * i64(32 * c.k), i32(n32_half_cnt * 32 * c.k)
        )
        wsg_buf = f.make_rsrc(
            p_ws + i64(bg_n32_base) * i64(groups_total * 128),
            i32(n32_half_cnt * groups_total * 128),
        )
        wsu_buf = f.make_rsrc(
            p_ws + i64(bu_n32_base) * i64(groups_total * 128),
            i32(n32_half_cnt * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_g = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(ws_wave_stride))
        lds_ws_u = f.uniform_i32(lds_ws_g + i32(ws_half_stride))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_counts, a_m32_idxs = [], [], []
        if const_expr(c.waves == 4):
            for m32 in range_constexpr(m32_cnt):
                sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)
                a_m32_idxs.append(i32(m32))
        else:
            for i in range_constexpr(m32_cnt // 2):
                m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_counts.append(cnt)
                a_m32_idxs.append(m32_idx)
            if const_expr(m32_cnt % 2 == 1):
                m32_last = m32_cnt - 1
                sub_rem = f.uniform_i32(rem_m - i32(m32_last * 32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32_last * 32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
                a_odd_voff = (sub_rem > i32(0)).select(voff, oob)
                a_odd_cnt = cnt

        if const_expr(c.waves == 4):
            b_dma_voffs = [
                i32(n32 * 32 * c.k) + ((wave * i32(2) + h) * i32(32) + l32) * i32(16)
                for n32 in range_constexpr(n32_half_cnt)
            ]
        else:
            assert n32_half_cnt % 2 == 0
            b_dma_voffs = [
                f.uniform_i32(i32(i * 2) + wg_half) * i32(32 * c.k)
                + ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
                for i in range_constexpr(n32_half_cnt // 2)
            ]

        ws_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn32_h) + i32(n32i)) * i32(groups_total * 128))
            for n32i in range_constexpr(wn32_h)
        ]

        def dma_stage(st_idx: int, panel):
            st_base = f.uniform_i32(smem + i32(st_idx * stage_bytes))
            bg_st = f.uniform_i32(st_base + i32(a_stage_bytes))
            bu_st = f.uniform_i32(bg_st + i32(b_half_bytes))
            soff_b = f.uniform_i32(panel * i32(4096))
            if const_expr(c.waves == 4):
                for m32 in range_constexpr(m32_cnt):
                    f.dma_g2s_async_b128(
                        a_buf,
                        f.uniform_i32(st_base + i32(m32 * 4096) + wave * i32(1024)),
                        a_voffs[m32],
                        f.uniform_i32(panel * a_counts[m32] * i32(128)),
                        0,
                    )
                for n32 in range_constexpr(n32_half_cnt):
                    f.dma_g2s_async_b128(
                        bg_buf,
                        f.uniform_i32(bg_st + i32(n32 * 4096) + wave * i32(1024)),
                        b_dma_voffs[n32], soff_b, c.weight_cache,
                    )
                    f.dma_g2s_async_b128(
                        bu_buf,
                        f.uniform_i32(bu_st + i32(n32 * 4096) + wave * i32(1024)),
                        b_dma_voffs[n32], soff_b, c.weight_cache,
                    )
            else:
                for i in range_constexpr(m32_cnt // 2):
                    m32_idx = a_m32_idxs[i]
                    f.dma_g2s_async_b128(
                        a_buf,
                        f.uniform_i32(st_base + m32_idx * i32(4096) + w_in4 * i32(1024)),
                        a_voffs[i],
                        f.uniform_i32(panel * a_counts[i] * i32(128)),
                        0,
                    )
                if const_expr(m32_cnt % 2 == 1):
                    if_odd = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
                    with f.InsertionPoint(if_odd.then_block):
                        f.dma_g2s_async_b128(
                            a_buf,
                            f.uniform_i32(
                                st_base + i32((m32_cnt - 1) * 4096) + w_in4 * i32(1024)
                            ),
                            a_odd_voff,
                            f.uniform_i32(panel * a_odd_cnt * i32(128)),
                            0,
                        )
                        scf.YieldOp([])
                for i in range_constexpr(n32_half_cnt // 2):
                    n32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                    f.dma_g2s_async_b128(
                        bg_buf,
                        f.uniform_i32(bg_st + n32_idx * i32(4096) + w_in4 * i32(1024)),
                        b_dma_voffs[i], soff_b, c.weight_cache,
                    )
                    f.dma_g2s_async_b128(
                        bu_buf,
                        f.uniform_i32(bu_st + n32_idx * i32(4096) + w_in4 * i32(1024)),
                        b_dma_voffs[i], soff_b, c.weight_cache,
                    )
            rocdl.asyncmark()

        a_wm_even = (wm16 % 2) == 0
        if const_expr(a_wm_even):
            a_rd_st = [
                f.uniform_i32(
                    smem + i32(st * stage_bytes) + wave_m * i32((wm16 // 2) * 4096)
                )
                + a_rd_lane
                for st in range_constexpr(3)
            ]
        else:
            a_rd_odd_m = []
            for st in range_constexpr(3):
                row_ptrs = []
                for mi in range_constexpr(wm16):
                    m16_g = f.uniform_i32(wave_m * i32(wm16) + i32(mi))
                    row_ptrs.append(
                        f.uniform_i32(
                            smem
                            + i32(st * stage_bytes)
                            + m16_g.shrui(i32(1)) * i32(4096)
                            + (m16_g & i32(1)) * i32(256)
                        )
                        + a_rd_lane
                    )
                a_rd_odd_m.append(row_ptrs)

        bg_rd_st = [
            f.uniform_i32(
                smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(wn32_h * 4096)
            )
            + a_rd_lane
            for st in range_constexpr(3)
        ]
        bu_rd_st = [
            f.uniform_i32(
                smem
                + i32(st * stage_bytes + a_stage_bytes + b_half_bytes)
                + wave_n * i32(wn32_h * 4096)
            )
            + a_rd_lane
            for st in range_constexpr(3)
        ]

        def read_a_k64(st_idx: int, k64_in_p: int):
            ko = k64_in_p * 2048
            if const_expr(a_wm_even):
                base = a_rd_st[st_idx]
                return [
                    f.lds_load_v4i32(base, i32(ko + (mi >> 1) * 4096 + (mi & 1) * 256))
                    for mi in range_constexpr(wm16)
                ]
            return [
                f.lds_load_v4i32(a_rd_odd_m[st_idx][mi], i32(ko))
                for mi in range_constexpr(wm16)
            ]

        def read_b_pair_k64(st_idx: int, k64_in_p: int):
            ko = k64_in_p * 2048
            bg_b, bu_b = bg_rd_st[st_idx], bu_rd_st[st_idx]
            bg = [
                f.lds_load_v4i32(bg_b, i32(ko + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(wn16_h)
            ]
            bu = [
                f.lds_load_v4i32(bu_b, i32(ko + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(wn16_h)
            ]
            return bg, bu

        def load_ws_pair(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            wg_l = [
                f.buf_load_i32(wsg_buf, l32_x4, f.uniform_i32(ws_n32_soffs[n32i] + g_off), 0)
                for n32i in range_constexpr(wn32_h)
            ]
            wu_l = [
                f.buf_load_i32(wsu_buf, l32_x4, f.uniform_i32(ws_n32_soffs[n32i] + g_off), 0)
                for n32i in range_constexpr(wn32_h)
            ]
            return wg_l, wu_l

        def stage_ws_pair_f32(wg_l, wu_l):
            for n32i in range_constexpr(wn32_h):
                f.lds_store_i32(
                    f.unpack_ws_f16_lo(wg_l[n32i]).bitcast(i32),
                    lds_ws_g,
                    i32(n32i * 256) + lane_x4,
                )
                f.lds_store_i32(
                    f.unpack_ws_f16_lo(wu_l[n32i]).bitcast(i32),
                    lds_ws_u,
                    i32(n32i * 256) + lane_x4,
                )

        dma_stage(0, i32(0))
        dma_stage(1, i32(1))
        wsg0, wsu0 = load_ws_pair(i32(0))

        ag = _offset_corr_16x16_f32_init(
            f, fx, wm16=wm16, wn16=wn16_h, groups_total=groups_total,
            groups_local=groups_total, g_base=i32(0), sx_buf=sx_buf, ws_buf=wsg_buf,
            wave_m=wave_m, rem_m=rem_m, r16=r16, q4=q4, ws_n32_soffs=ws_n32_soffs,
            wrong_offset=wrong_offset,
        )
        au = _offset_corr_16x16_f32_init(
            f, fx, wm16=wm16, wn16=wn16_h, groups_total=groups_total,
            groups_local=groups_total, g_base=i32(0), sx_buf=sx_buf, ws_buf=wsu_buf,
            wave_m=wave_m, rem_m=rem_m, r16=r16, q4=q4, ws_n32_soffs=ws_n32_soffs,
            wrong_offset=wrong_offset,
        )

        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        bias_v4i = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_k64_pair(a_ops, bg_ops, bu_ops, dg, du, rst: bool):
            odg, odu = list(dg), list(du)
            for ni in range_constexpr(wn16_h):
                for mi in range_constexpr(wm16):
                    idx = mi * wn16_h + ni
                    odg[idx] = f.mfma16_i8(
                        bg_ops[ni], a_ops[mi], bias_v4i if const_expr(rst) else odg[idx]
                    )
                    odu[idx] = f.mfma16_i8(
                        bu_ops[ni], a_ops[mi], bias_v4i if const_expr(rst) else odu[idx]
                    )
            return odg, odu

        def panel_step(
            st_cur: int, panel_abs, g_abs,
            *, is_p0: bool, is_first_grp: bool, has_fill: bool, has_next_p: bool, has_next_g: bool,
            dg, du, ag_i, au_i, wsg_c, wsu_c,
        ):
            st_fill = (st_cur + 2) % 3
            do_dq = is_p0 and (not is_first_grp)
            rst = is_p0

            if const_expr(has_fill):
                dma_stage(st_fill, f.uniform_i32(panel_abs + i32(2)))
            if const_expr(is_p0 and has_next_g):
                wsg_n, wsu_n = load_ws_pair(f.uniform_i32(g_abs + i32(1)))
            else:
                wsg_n, wsu_n = wsg_c, wsu_c

            if const_expr(do_dq):
                ag_o = _dequant_16x16_all_f32ws(
                    f, fx, Vec, dg, ag_i, lds_ws_g, q4_x16, wm16, wn16_h
                )
                au_o = _dequant_16x16_all_f32ws(
                    f, fx, Vec, du, au_i, lds_ws_u, q4_x16, wm16, wn16_h
                )
            else:
                ag_o, au_o = ag_i, au_i

            a0 = read_a_k64(st_cur, 0)
            bg0, bu0 = read_b_pair_k64(st_cur, 0)
            fx.rocdl.sched_barrier(0)
            dg, du = mfma_k64_pair(a0, bg0, bu0, dg, du, rst)

            a1 = read_a_k64(st_cur, 1)
            bg1, bu1 = read_b_pair_k64(st_cur, 1)
            if const_expr(not is_p0):
                stage_ws_pair_f32(wsg_c, wsu_c)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.sched_barrier(0)
            dg, du = mfma_k64_pair(a1, bg1, bu1, dg, du, False)

            if const_expr(has_next_p):
                rocdl.wait_asyncmark(1 if const_expr(has_fill) else 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
            return dg, du, ag_o, au_o, wsg_n, wsu_n

        def group_step_st(g_abs, st0: int, is_first: bool, has_next: bool, dg, du, ag_i, au_i, wsg_c, wsu_c):
            p_cur = f.uniform_i32(g_abs << i32(1))
            st1 = (st0 + 1) % 3
            dg, du, ag_i, au_i, wsg_n, wsu_n = panel_step(
                st0, p_cur, g_abs,
                is_p0=True, is_first_grp=is_first, has_fill=has_next, has_next_p=True, has_next_g=has_next,
                dg=dg, du=du, ag_i=ag_i, au_i=au_i, wsg_c=wsg_c, wsu_c=wsu_c,
            )
            dg, du, ag_i, au_i, _, _ = panel_step(
                st1, f.uniform_i32(p_cur + i32(1)), g_abs,
                is_p0=False, is_first_grp=is_first, has_fill=has_next, has_next_p=has_next, has_next_g=has_next,
                dg=dg, du=du, ag_i=ag_i, au_i=au_i, wsg_c=wsg_c, wsu_c=wsu_c,
            )
            return dg, du, ag_i, au_i, wsg_n, wsu_n

        dg, du, ag, au, wsg_c, wsu_c = group_step_st(
            i32(0), 0, True, True, [bias_v4i] * n_acc_h, [bias_v4i] * n_acc_h,
            ag, au, wsg0, wsu0,
        )

        rem_g = groups_total - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(dg_l, du_l, ag_l, au_l, wg_l, wu_l):
            return [fx.as_ir_value(v) for v in (*dg_l, *du_l, *ag_l, *au_l, *wg_l, *wu_l)]

        def _upk(vals):
            o = 0
            dg_l = vals[o : o + n_acc_h]; o += n_acc_h
            du_l = vals[o : o + n_acc_h]; o += n_acc_h
            ag_l = vals[o : o + n_acc_h]; o += n_acc_h
            au_l = vals[o : o + n_acc_h]; o += n_acc_h
            wg_l = [i32(v) for v in vals[o : o + wn32_h]]; o += wn32_h
            wu_l = [i32(v) for v in vals[o : o + wn32_h]]
            return dg_l, du_l, ag_l, au_l, wg_l, wu_l

        if const_expr(body_triples > 0):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, body_triples).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dg, du, ag, au, wsg_c, wsu_c),
            )
            with f.InsertionPoint(loop.body):
                tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                g0_t = f.uniform_i32(i32(1) + tiv * i32(3))
                st = _upk(list(loop.inner_iter_args))
                st = group_step_st(g0_t, 2, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, wsg_c, wsu_c = _upk(list(loop.results))

        st_tail = 2
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            fx.rocdl.sched_barrier(0)
            is_last = ti == tail_g - 1
            dg, du, ag, au, wsg_c, wsu_c = group_step_st(
                i32(g_tail_start + ti), st_tail, False, not is_last,
                dg, du, ag, au, wsg_c, wsu_c,
            )
            st_tail = (st_tail + 2) % 3

        oag = _dequant_16x16_all_f32ws(
            f, fx, Vec, dg, ag, lds_ws_g, q4_x16, wm16, wn16_h
        )
        oau = _dequant_16x16_all_f32ws(
            f, fx, Vec, du, au, lds_ws_u, q4_x16, wm16, wn16_h
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_16x16_swiglu(
            f, fx, Vec, oag, oau, wm16=wm16, wn16_half=wn16_h, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, r16=r16, q4=q4,
            smem=smem, row0=row0, col0=col0, n_half=n_half,
            tile_m_live=tile_m_live, p_xs=p_xs, p_lut=p_lut, p_h=p_h,
            p_peaks=p_peaks, drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_lut: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64,
        grid_x: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws,
            m_rows=m_rows, n_half=n_half, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_lut=p_lut, p_h=p_h, p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    if c.wpe > 0:
        launch.compile_hints["waves_per_eu"] = c.wpe
    return preload_kernargs(launch, force=preload)


# ===========================================================================
# Spec Parsing, Runtime Dispatch, Prebind & Warmup
# ===========================================================================

_PROJ_SHAPES = {
    (8704, 6656): "qkv",
    (6656, 4096): "o",
    (39936, 6656): "gu",
    (6656, 19968): "dn",
    (202048, 6656): "head",
}

# Initial default V3 spec (pure `v3_u4` -> 0 extra sidecar VRAM; will be updated
# to silicon-verified winners after our first 5-min MI355X sweep!).
_DEFAULT_V3_SPEC = (
    "min_m=192;max_m=768;head=on;"
    "gu:224=128x64h_2x2w_u4;gu:256=128x64h_2x2w_u4;gu:384=128x128h_2x4w_u4;"
    "gu:512=192x128h_2x4w_u4;gu:640=128x128h_2x4w_u4;"
    "dn:224=64x128_1x4w_u4_sk3;dn:256=64x128_1x4w_u4_sk3;dn:384=128x128_1x4w_u4_sk3;"
    "dn:512=128x128_1x4w_u4_sk2;dn:640=128x128_1x4w_u4_sk2;"
    "qkv:224=64x128_1x4w_u4_sk2;qkv:256=64x128_1x4w_u4_sk2;qkv:384=128x128_1x4w_u4_sk2;"
    "qkv:512=128x128_1x4w_u4_sk1;qkv:640=128x128_1x4w_u4_sk1;"
    "o:224=64x128_1x4w_u4_sk2;o:256=64x128_1x4w_u4_sk2;o:384=128x128_1x4w_u4_sk1;"
    "o:512=128x128_1x4w_u4_sk1;o:640=64x128_1x4w_u4_sk1;"
    "head:224=256x128_2x4w_u4_sk1;head:256=256x128_2x4w_u4_sk1;head:384=192x128_2x4w_u4_sk1;"
    "head:512=256x128_2x4w_u4_sk1;head:640=256x128_2x4w_u4_sk1"
)


def _spec_str() -> str:
    explicit = os.getenv(
        "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC", ""
    ) or getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC", "")
    return explicit if explicit else _DEFAULT_V3_SPEC


@functools.cache
def _parse_spec(spec: str):
    min_m = DEFAULT_MIN_M
    max_m = DEFAULT_MAX_M
    enabled: dict[str, bool] = {
        "qkv": True,
        "o": True,
        "dn": True,
        "gu": True,
        "head": True,
    }
    by_proj_m: dict[tuple[str, int], str] = {}
    for tok in (t.strip() for t in spec.split(";") if t.strip()):
        if "=" not in tok:
            continue
        k, v = (s.strip() for s in tok.split("=", 1))
        if k == "min_m":
            min_m = int(v)
        elif k == "max_m":
            max_m = int(v)
        elif k in enabled:
            enabled[k] = v.lower() in ("1", "on", "true", "yes")
        elif ":" in k:
            proj, ms = k.split(":", 1)
            by_proj_m[(proj.strip(), int(ms.strip()))] = v
    return min_m, max_m, enabled, by_proj_m


def _nearest_bucket(m: int, proj: str, by_proj_m: dict[tuple[str, int], str]) -> str | None:
    if (proj, m) in by_proj_m:
        return by_proj_m[(proj, m)]
    ms = sorted(mb for (p, mb) in by_proj_m if p == proj)
    if not ms:
        return None
    for mb in ms:
        if m <= mb:
            return by_proj_m[(proj, mb)]
    return by_proj_m[(proj, ms[-1])]


def supports_v3_int4_midm(n: int, k: int) -> bool:
    return (n, k) in _PROJ_SHAPES and k % GROUP == 0 and n % 32 == 0


def select_v3_gemm_tile(m: int, n: int, k: int) -> str | None:
    proj = _PROJ_SHAPES.get((n, k))
    if proj is None or proj == "gu":
        return None
    min_m, max_m, enabled, by_proj_m = _parse_spec(_spec_str())
    if m < min_m or m > max_m or not enabled.get(proj, False):
        return None
    tname = _nearest_bucket(m, proj, by_proj_m)
    if tname is None or tname == "off" or tname not in V3_STANDALONE_TILES:
        return None
    return tname


def select_v3_fused_swiglu_tile(m: int, n_half: int, k: int) -> str | None:
    if (2 * n_half, k) != (39936, 6656):
        return None
    min_m, max_m, enabled, by_proj_m = _parse_spec(_spec_str())
    if m < min_m or m > max_m or not enabled.get("gu", False):
        return None
    tname = _nearest_bucket(m, "gu", by_proj_m)
    if tname is None or tname == "off" or tname not in V3_FUSED_SWIGLU_TILES:
        return None
    return tname


def int4_midm_i8_v3_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    y: torch.Tensor | None = None,
    *,
    tile_name: str | None = None,
    qw_i8_override: torch.Tensor | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    wrong_offset: bool = False,
) -> torch.Tensor:
    """Run Version 3 Mid-M W4A8/I8 standalone GEMM (`v3_u4` or `v3_i8`)."""
    from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
        build_reduce_scale_bf16,
    )

    m, k = qx.shape
    n = ws.shape[0]
    if y is None:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    tname = tile_name or select_v3_gemm_tile(m, n, k)
    if tname is None:
        raise ValueError(f"No Int4MidM V3 GEMM tile for M={m}, N={n}, K={k}")
    family, bm, bn, mw, nw, sk, gm, wpe = V3_STANDALONE_TILES[tname]
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = -(-n // bn)  # Supports N-tail (e.g. lm_head N=202048 with BN=128/256!)
    grid_x = m_blocks * n_blocks

    if family == "u4":
        cfg = V3U4GemmConfig(k=k, bm=bm, bn=bn, mw=mw, nw=nw, sk=sk, gm=gm, wpe=wpe)
        launcher = build_v3_u4_gemm(
            cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
        )
        b_tensor = qw
    else:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            get_centered_i8_single,
        )

        cfg = V3I8GemmConfig(k=k, bm=bm, bn=bn, mw=mw, nw=nw, sk=sk, gm=gm, wpe=wpe)
        launcher = build_v3_i8_gemm(
            cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
        )
        b_tensor = (
            qw_i8_override
            if qw_i8_override is not None
            else get_centered_i8_single(qw, b_lds=True)
        )

    if sk == 1:
        _run(
            launcher,
            qx.data_ptr(), b_tensor.data_ptr(), sx.data_ptr(), ws.data_ptr(),
            m, n, m_blocks, n_blocks, xs.data_ptr(), y.data_ptr(), grid_x,
            device=qx.device,
        )
    else:
        part = qx.new_empty((sk, m, n), dtype=torch.float32)
        _run(
            launcher,
            qx.data_ptr(), b_tensor.data_ptr(), sx.data_ptr(), ws.data_ptr(),
            m, n, m_blocks, n_blocks, xs.data_ptr(), part.data_ptr(), grid_x,
            device=qx.device,
        )
        red_launcher = build_reduce_scale_bf16(sk, preload=use_pre)
        grid_r = -(-(n // 4) // 256)
        _run(
            red_launcher,
            part.data_ptr(), xs.data_ptr(), y.data_ptr(), m, n, grid_r,
            device=qx.device,
        )
    return y


def int4_midm_i8_v3_fused_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    *,
    tile_name: str | None = None,
    qw_i8_override: torch.Tensor | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
    wrong_offset: bool = False,
    pq_k_chunks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Version 3 Mid-M fused `gate_up + SiLU*up + peak_quant_v2`."""
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
        peak_quant_highm_v2,
    )
    from vllm.models.muse_glimmer.amd.int4_quant_fusion import silu_bf16_table

    m, k = qx.shape
    n = ws.shape[0]
    n_half = n // 2
    if m == 0:
        return (
            qx.new_empty((0, n_half), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, n_half // GROUP), dtype=torch.int32),
        )
    tname = tile_name or select_v3_fused_swiglu_tile(m, n_half, k)
    if tname is None:
        raise ValueError(f"No Int4MidM V3 fused SwiGLU tile for M={m}, N={n}, K={k}")
    family, bm, bn_h, mw, nw, gm, wpe = V3_FUSED_SWIGLU_TILES[tname]
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = n_half // bn_h
    grid_x = m_blocks * n_blocks

    if family == "u4":
        cfg = V3U4SwigluConfig(
            k=k, bm=bm, bn_half=bn_h, mw=mw, nw=nw, gm=gm, wpe=wpe
        )
        sw_launcher = build_v3_u4_swiglu(
            cfg, preload=use_pre, inject_race=inject_race,
            drop_silu=drop_silu, wrong_offset=wrong_offset,
        )
        b_tensor = qw
    else:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            get_centered_i8_single,
        )

        cfg = V3I8SwigluConfig(
            k=k, bm=bm, bn_half=bn_h, mw=mw, nw=nw, gm=gm, wpe=wpe
        )
        sw_launcher = build_v3_i8_swiglu(
            cfg, preload=use_pre, inject_race=inject_race,
            drop_silu=drop_silu, wrong_offset=wrong_offset,
        )
        b_tensor = (
            qw_i8_override
            if qw_i8_override is not None
            else get_centered_i8_single(qw, b_lds=True)
        )

    n_peaks = n_half // 32
    h = qx.new_empty((m, n_half), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, n_peaks), dtype=torch.float32)
    lut = silu_bf16_table(qx.device)

    _run(
        sw_launcher,
        qx.data_ptr(), b_tensor.data_ptr(), sx.data_ptr(), ws.data_ptr(),
        m, n_half, m_blocks, n_blocks, xs.data_ptr(), lut.data_ptr(),
        h.data_ptr(), peaks.data_ptr(), grid_x, device=qx.device,
    )
    return peak_quant_highm_v2(h, peaks, k_chunks=pq_k_chunks, preload=use_pre)


def prebind_v3_sidecars(qw: torch.Tensor, ws: torch.Tensor, n: int, k: int) -> None:
    """Pre-expand `qw_i8_lds` ONLY for shapes routed to Design 2 (`i8`) in the active spec."""
    if not supports_v3_int4_midm(n, k):
        return
    need_i8 = False
    for m in (224, 256, 384, 512, 640):
        t = select_v3_gemm_tile(m, n, k)
        if t is not None and V3_STANDALONE_TILES[t][0] == "i8":
            need_i8 = True
        if (n, k) == (39936, 6656):
            st = select_v3_fused_swiglu_tile(m, n // 2, k)
            if st is not None and V3_FUSED_SWIGLU_TILES[st][0] == "i8":
                need_i8 = True
    if need_i8:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            get_centered_i8_single,
        )

        get_centered_i8_single(qw, b_lds=True)


def warm_up_int4_midm_i8_v3(
    device: torch.device,
    shapes: tuple[tuple[int, int], ...] = (
        (8704, 6656),
        (6656, 4096),
        (39936, 6656),
        (6656, 19968),
        (202048, 6656),
    ),
    m_buckets: tuple[int, ...] = (224, 256, 384, 512, 640),
) -> int:
    """Precompile all reachable Mid-M V3 GEMM, fused SwiGLU, reduce, and peak_quant kernels."""
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
        peak_quant_highm_v2,
        select_peak_quant_v2_chunks,
    )

    use_pre = preload_enabled()
    compiled_gemm: set[tuple[str, int]] = set()
    compiled_sw: set[tuple[str, int]] = set()
    compiled_pq: set[tuple[int, int]] = set()

    for n, k in shapes:
        if not supports_v3_int4_midm(n, k):
            continue
        for m in m_buckets:
            tname = select_v3_gemm_tile(m, n, k)
            if tname is not None and (tname, k) not in compiled_gemm:
                family, bm, bn, mw, nw, sk, gm, wpe = V3_STANDALONE_TILES[tname]
                qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                xs = torch.ones((64,), dtype=torch.float32, device=device)
                sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                qw = torch.zeros((bn, k // 2), dtype=torch.uint8, device=device)
                ws = torch.zeros((bn, k // GROUP, 2), dtype=torch.float16, device=device)
                int4_midm_i8_v3_w4a8(qx, xs, sx, qw, ws, tile_name=tname, preload=use_pre)
                compiled_gemm.add((tname, k))
            if (n, k) == (39936, 6656):
                half_n = n // 2
                stname = select_v3_fused_swiglu_tile(m, half_n, k)
                if stname is not None and (stname, k) not in compiled_sw:
                    family, bm, bn_h, mw, nw, gm, wpe = V3_FUSED_SWIGLU_TILES[stname]
                    dummy_h = max(bn_h, GROUP)
                    qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                    xs = torch.ones((64,), dtype=torch.float32, device=device)
                    sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                    qw = torch.zeros((2 * dummy_h, k // 2), dtype=torch.uint8, device=device)
                    ws = torch.zeros((2 * dummy_h, k // GROUP, 2), dtype=torch.float16, device=device)
                    int4_midm_i8_v3_fused_swiglu_quant(
                        qx, xs, sx, qw, ws, tile_name=stname, preload=use_pre
                    )
                    compiled_sw.add((stname, k))
                kc = select_peak_quant_v2_chunks(m, half_n // GROUP)
                if (half_n, kc) not in compiled_pq:
                    h_b = torch.zeros((4, half_n), dtype=torch.bfloat16, device=device)
                    p_b = torch.zeros((4, half_n // 32), dtype=torch.float32, device=device)
                    peak_quant_highm_v2(h_b, p_b, k_chunks=kc, preload=use_pre)
                    compiled_pq.add((half_n, kc))
    return len(compiled_gemm) + len(compiled_sw) + len(compiled_pq)
