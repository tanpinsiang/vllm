# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Design 3 (`s3`): 100% Native FlyDSL CDNA4 (gfx950 / MI355X) 4-Wave
`v_mfma_i32_16x16x64_i8` + AGPR + ExecuTorch Centered-Code Separate FP32 Offset
GEMM & Fused SwiGLU Suite.

Synthesizes two complementary structural breakthroughs on top of `s2`:

  1. **ROCm/AITER PR #6828 4-Wave `16x16x64_i8` + AGPR + Async-G2S Architecture:**
     * `v_mfma_i32_16x16x64_i8` (16 cycles, 4 K=64 steps per 256-col group,
       4 regs/tile -> 4-VGPR `0x4B400000` bias, 4-col B-first lane ownership
       cutting `ws` FP16 unpacks by 4x!).
     * Explicit AGPR placement (`rocdl.sched_agpr`) for `dots` on large tiles
       (`128x256`, `256x128`, `256x256`, `128x128h`), unlocking 2x larger wave
       tiles (`2,048–4,096` MFMA cycles/group) with ZERO register spills.
     * `2x2w` wave layout halves redundant `A` LDS reads (`96 KiB` vs `176 KiB`
       on `128x128`, eliminating `s2`'s `1,408c` LDS-bandwidth wall!).
     * Supports BOTH `b_lds=True` (AITER #6828: both A & B through double-
       buffered async-G2S LDS, 0 bank conflicts) AND `b_lds=False` (Direct
       preshuffled INT8 or packed 4-bit B straight to VGPRs, 0 B LDS!).

  2. **ExecuTorch PR #26090 Centered-Code Separate FP32 Offset Algebra:**
     * Centers weights around 8 (`q_w^c = q_w - 8 in [-8, 7]`):
         `y / xs = sum_g ws[n,g] * D_c[m,n,g] + sum_g sx[m,g] * C[n,g]`,
         `C[n,g] = ws[n,g] * (off[n,g] + 8.0)`.
     * Strips `sx` loads, `off` FP16 unpacks, and HALF the FP32 FMAs out of the
       hot K-loop; interleaves `ws`-only dequant of group `g-1` IN-PLACE inside
       group `g`'s `k64=0` MFMAs (hiding dequant VALU behind MFMA!).
     * Computes the exact FP32 offset term `sum_g sx * C` ONCE post-loop using
       `v_mfma_f32_16x16x4_f32` directly into `acc` (exact FP32, ZERO extra
       kernel launch, ZERO extra `y` traffic, works for `sk >= 1` and fused
       SwiGLU!).

Supports the full 5-stage incremental diagnostic + production ladder:
  - Stage 1 (`st1`): Plain signed INT8 (`16x16x64_i8` + AGPR + async-G2S A/B)
  - Stage 2 (`st2`): + Group-256 reset & in-place overlapped `ws` scale fold
  - Stage 3 (`s3i8`): Full exact W4A8 (centered INT8 sidecar + ExecuTorch FP32 `C`)
  - Stage 4 (`s3u4`): Full exact W4A8 (packed 4-bit `qw`, 0 sidecar + ExecuTorch `C`)
  - Stage 5 (`swiglu`): Fused `gate + up + SiLU*up + peaks` (both `s3i8` & `s3u4`)
"""

import functools
import os
import weakref
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
    build_peak_quant_highm,
    build_reduce_scale_bf16,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_BLOCK_K = 128
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
_OOB_SENTINEL = 0x70000000


def _run(launcher, *args, device: torch.device) -> None:
    _run_compiled(launcher, *args, torch.cuda.current_stream(device))


@dataclass(frozen=True)
class S3GemmConfig:
    """One compiled Design 3 4-wave `16x16x64_i8` GEMM specialization."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    stage: int = 3  # 1=plain i8, 2=g256 ws-only, 3=exact W4A8 i8 sidecar, 4=exact W4A8 u4 packed
    b_lds: bool = True
    use_agpr: bool = True
    sk: int = 1
    swizzle: bool = True
    weight_cache: int = 0

    @property
    def wm16(self) -> int:
        return self.bm // (self.mw * 16)

    @property
    def wn16(self) -> int:
        return self.bn // (self.nw * 16)

    @property
    def tag(self) -> str:
        st_map = {1: "st1", 2: "st2", 3: "s3i8", 4: "s3u4"}
        st_s = st_map[self.stage]
        bl_s = "lds" if (self.stage < 4 and self.b_lds) else "dir"
        ag_s = "a" if self.use_agpr else "v"
        sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        sw_s = "_sw1" if self.swizzle else "_sw0"
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_"
            f"{st_s}_{bl_s}_{ag_s}{sk_s}{sw_s}"
        )


@dataclass(frozen=True)
class S3SwigluConfig:
    """One compiled Design 3 4-wave `16x16x64_i8` fused SwiGLU specialization."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    stage: int = 3  # 3=centered i8 sidecar, 4=packed u4
    b_lds: bool = False
    use_agpr: bool = True
    swizzle: bool = True
    weight_cache: int = 0

    @property
    def wm16(self) -> int:
        return self.bm // (self.mw * 16)

    @property
    def wn16_half(self) -> int:
        return self.bn_half // (self.nw * 16)

    @property
    def tag(self) -> str:
        st_s = "s3i8" if self.stage == 3 else "s3u4"
        bl_s = "lds" if (self.stage == 3 and self.b_lds) else "dir"
        ag_s = "a" if self.use_agpr else "v"
        sw_s = "_sw1" if self.swizzle else "_sw0"
        return (
            f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_"
            f"{st_s}_{bl_s}_{ag_s}{sw_s}"
        )


# Named S3 standalone tiles:
#   name -> (bm, bn, mw, nw, stage, b_lds, use_agpr, sk)
S3_STANDALONE_TILES: dict[str, tuple[int, int, int, int, int, bool, bool, int]] = {
    # --- Stage 1: Plain INT8 AITER #6828 roof check (diagnostic) ---
    "256x256_2x2w_st1_lds": (256, 256, 2, 2, 1, True, True, 1),
    "128x256_2x2w_st1_lds": (128, 256, 2, 2, 1, True, True, 1),
    "128x256_2x2w_st1_dir": (128, 256, 2, 2, 1, False, True, 1),
    "256x128_2x2w_st1_lds": (256, 128, 2, 2, 1, True, True, 1),
    "256x128_2x2w_st1_dir": (256, 128, 2, 2, 1, False, True, 1),
    "128x128_2x2w_st1_lds": (128, 128, 2, 2, 1, True, True, 1),
    "128x128_2x2w_st1_dir": (128, 128, 2, 2, 1, False, True, 1),
    # --- Stage 2: Group-256 ws-only scale fold (diagnostic) ---
    "128x256_2x2w_st2_lds": (128, 256, 2, 2, 2, True, True, 1),
    "128x256_2x2w_st2_dir": (128, 256, 2, 2, 2, False, True, 1),
    "256x128_2x2w_st2_lds": (256, 128, 2, 2, 2, True, True, 1),
    "256x128_2x2w_st2_dir": (256, 128, 2, 2, 2, False, True, 1),
    "128x128_2x2w_st2_lds": (128, 128, 2, 2, 2, True, True, 1),
    "128x128_2x2w_st2_dir": (128, 128, 2, 2, 2, False, True, 1),
    # --- Stage 3: Full Exact W4A8 (centered INT8 sidecar + ExecuTorch FP32 C) ---
    "128x256_2x2w_s3i8_lds_sk1": (128, 256, 2, 2, 3, True, True, 1),
    "128x256_2x2w_s3i8_dir_sk1": (128, 256, 2, 2, 3, False, True, 1),
    "256x128_2x2w_s3i8_lds_sk1": (256, 128, 2, 2, 3, True, True, 1),
    "256x128_2x2w_s3i8_dir_sk1": (256, 128, 2, 2, 3, False, True, 1),
    "128x128_2x2w_s3i8_lds_sk1": (128, 128, 2, 2, 3, True, True, 1),
    "128x128_2x2w_s3i8_dir_sk1": (128, 128, 2, 2, 3, False, True, 1),
    "128x128_2x2w_s3i8_dir_sk2": (128, 128, 2, 2, 3, False, True, 2),
    "128x128_2x2w_s3i8_dir_sk3": (128, 128, 2, 2, 3, False, True, 3),
    "64x256_1x4w_s3i8_lds_sk1": (64, 256, 1, 4, 3, True, True, 1),
    "64x256_1x4w_s3i8_dir_sk1": (64, 256, 1, 4, 3, False, True, 1),
    "64x128_1x4w_s3i8_dir_sk1": (64, 128, 1, 4, 3, False, False, 1),
    "64x128_1x4w_s3i8_dir_sk2": (64, 128, 1, 4, 3, False, False, 2),
    "64x128_1x4w_s3i8_dir_sk3": (64, 128, 1, 4, 3, False, False, 3),
    "128x64_2x2w_s3i8_dir_sk1": (128, 64, 2, 2, 3, False, False, 1),
    # --- Stage 4: Full Exact W4A8 (packed 4-bit qw, 0 sidecar + ExecuTorch FP32 C) ---
    "128x256_2x2w_s3u4_sk1": (128, 256, 2, 2, 4, False, True, 1),
    "256x128_2x2w_s3u4_sk1": (256, 128, 2, 2, 4, False, True, 1),
    "128x128_2x2w_s3u4_sk1": (128, 128, 2, 2, 4, False, True, 1),
    "128x128_2x2w_s3u4_sk2": (128, 128, 2, 2, 4, False, True, 2),
    "128x128_2x2w_s3u4_sk3": (128, 128, 2, 2, 4, False, True, 3),
    "64x256_1x4w_s3u4_sk1": (64, 256, 1, 4, 4, False, True, 1),
    "64x128_1x4w_s3u4_sk1": (64, 128, 1, 4, 4, False, False, 1),
    "64x128_1x4w_s3u4_sk2": (64, 128, 1, 4, 4, False, False, 2),
    "64x128_1x4w_s3u4_sk3": (64, 128, 1, 4, 4, False, False, 3),
    "128x64_2x2w_s3u4_sk1": (128, 64, 2, 2, 4, False, False, 1),
}

# Named S3 fused SwiGLU tiles (Stage 5):
#   name -> (bm, bn_half, mw, nw, stage, b_lds, use_agpr)
S3_FUSED_SWIGLU_TILES: dict[str, tuple[int, int, int, int, int, bool, bool]] = {
    "128x128h_2x2w_s3i8_lds": (128, 128, 2, 2, 3, True, True),
    "128x128h_2x2w_s3i8_dir": (128, 128, 2, 2, 3, False, True),
    "128x64h_2x2w_s3i8_lds": (128, 64, 2, 2, 3, True, True),
    "64x128h_1x4w_s3i8_dir": (64, 128, 1, 4, 3, False, True),
    "128x128h_2x2w_s3u4": (128, 128, 2, 2, 4, False, True),
    "64x128h_1x4w_s3u4": (64, 128, 1, 4, 4, False, True),
}


# ---------------------------------------------------------------------------
# Centered INT8 Weight Sidecar Expansion (Exact `q_w - 8` from packed `qw`)
# ---------------------------------------------------------------------------


def expand_qw_to_i8_layouts(
    qw_packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand packed W4A8 `qw` (`[N, K/2]`, layout `[N/32][K/64][half2][row32][step2][8B]`)
    into BOTH exact centered signed INT8 `(q_w - 8 in [-8, 7])` layouts:

      1. `qw_i8_lds`: `[N/32, K/16, row32, 16]` int8 (`[N, K]`, for async-G2S LDS DMA,
         identical tiling to `qx_tiled`!)
      2. `qw_i8_dir`: `[N/16, K/64, q4=4, r16=16, 16]` int8 (`[N, K]`, for coalesced
         16-byte Direct-B `buffer_load_dwordx4` straight into `16x16x64_i8`!)
    """
    n, half_k = qw_packed.shape
    k = half_k * 2
    assert n % 32 == 0 and k % 64 == 0
    # Chunk along N to keep peak temp memory small on huge N (e.g. lm_head 202048).
    lds_out = torch.empty((n, k), dtype=torch.int8, device=qw_packed.device)
    dir_out = torch.empty((n, k), dtype=torch.int8, device=qw_packed.device)
    chunk_n = 4096
    for i in range(0, n, chunk_n):
        j = min(n, i + chunk_n)
        cn = j - i
        q = qw_packed[i:j].view(cn // 32, k // 64, 2, 32, 2, 2, 4)
        # Reorder to [n32, k64, step2, half2, row32, dw2, 4B] -> [n32, k16, row32, dw2, 4B]
        q = q.permute(0, 1, 4, 2, 3, 5, 6).contiguous().view(cn // 32, k // 16, 32, 2, 4)
        lo = (q & 0x0F).to(torch.int8) - 8
        hi = (q >> 4).to(torch.int8) - 8
        t = torch.cat((lo, hi), dim=-1).reshape(cn // 32, k // 16, 32, 16)
        lds_out[i:j] = t.reshape(cn, k)
        # Direct-B layout: [n32, k64, q4, n16_hi, r16, 16] -> [n32, n16_hi, k64, q4, r16, 16]
        d = (
            t.view(cn // 32, k // 64, 4, 2, 16, 16)
            .permute(0, 3, 1, 2, 4, 5)
            .contiguous()
        )
        dir_out[i:j] = d.reshape(cn, k)
    return lds_out, dir_out


_SIDECAR_CACHE: dict[tuple[int, int, int, int], tuple[weakref.ref, torch.Tensor, torch.Tensor]] = {}


def get_centered_i8_sidecar(qw_packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lazily cache `(qw_i8_lds, qw_i8_dir)` keyed by `(data_ptr, shape, device)`."""
    key = (qw_packed.data_ptr(), qw_packed.shape[0], qw_packed.shape[1], qw_packed.device.index or 0)
    ent = _SIDECAR_CACHE.get(key)
    if ent is not None and ent[0]() is qw_packed:
        return ent[1], ent[2]
    lds_t, dir_t = expand_qw_to_i8_layouts(qw_packed)
    try:
        ref = weakref.ref(qw_packed, lambda _r, k=key: _SIDECAR_CACHE.pop(k, None))
        _SIDECAR_CACHE[key] = (ref, lds_t, dir_t)
    except TypeError:
        pass
    return lds_t, dir_t


# ---------------------------------------------------------------------------
# Pure FlyDSL / MLIR / ROCDL Primitives (0 HIP, 0 Triton, 0 inline asm)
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

    def buf_load_v2i32(rsrc, voff_bytes, soff_bytes, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(2, T.i32),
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
            llvm.call_intrinsic(T.f32, "llvm.fabs.f32", [fx.as_ir_value(fx.Float32(a))], [], [])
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
        """Extract ONLY low FP16 (`ws`) as FP32 (0 ops spent on `off`!)."""
        w = fx.as_ir_value(fx.Int32(word_i32))
        lo16 = arith.TruncIOp(T.i16, w).result
        return fx.Float32(arith.ExtFOp(T.f32, arith.BitcastOp(T.f16, lo16).result).result)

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
        return fx.as_ir_value(Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32))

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

    # Note: Do NOT use `rocdl.sched_agpr` (experimental non-upstream LLVM patch
    # absent/rejected in production ROCm containers). CDNA4 (`gfx950`) has a
    # unified 512-reg VGPR/AGPR file and LLVM's AMDGPU RA automatically places
    # `v_mfma_i32_16x16x64_i8` accumulators in AGPRs whenever VGPRs > 256!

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

    def unpack_u4_centered_v2(v2_packed):
        """Unpack `v2i32` (8 bytes = 16 uint4 nibbles) -> `v4i32` (16 signed int8
        bytes `q - 8 in [-8, 7]`) using the exact borrow-free byte-parallel trick:
          `i8(u - 8) == ((u & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080`.
        """
        vp = Vec(v2_packed)
        mask = fx.Int32(0x0F0F0F0F)
        add78 = fx.Int32(0x78787878)
        xor80 = fx.Int32(-2139062144)  # 0x80808080 signed i32
        w0 = fx.Int32(vp[0])
        w1 = fx.Int32(vp[1])
        lo0 = ((w0 & mask) + add78) ^ xor80
        hi0 = ((w0.shrui(fx.Int32(4)) & mask) + add78) ^ xor80
        lo1 = ((w1 & mask) + add78) ^ xor80
        hi1 = ((w1.shrui(fx.Int32(4)) & mask) + add78) ^ xor80
        return fx.as_ir_value(Vec.from_elements([lo0, hi0, lo1, hi1], fx.Int32))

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
        buf_load_v2i32=buf_load_v2i32,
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
        mfma16_i8=mfma16_i8,
        mfma16_f32=mfma16_f32,
        i32_to_f32=i32_to_f32,
        unpack_u4_centered_v2=unpack_u4_centered_v2,
    )


def _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, gm: int):
    """Bijective 2D XCD-aware macro-tile swizzle (`0` padded WGs)."""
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
    wave_n,
    rem_m,
    r16,
    q4,
    ws_n32_base_soffs,
    wrong_offset: bool = False,
):
    """Exact ExecuTorch PR #26090 FP32 offset initializer run in the PROLOGUE:
      `acc[mi, ni] = sum_{g=g_base}^{g_base+groups_local-1} sx[m,g] * (ws[n,g] * (off[n,g] + 8))`
    via software-pipelined `v_mfma_f32_16x16x4_f32` (`0 vmcnt(0)`!).

    Running in the prologue BEFORE the main loop means:
      1. `dots` AGPRs are not live yet -> ZERO register conflict / 0 spills!
      2. `sx_buf`/`sx_voffs`/`sx_counts` die before the main loop starts!
      3. Initial cold-L2 A/B DMA runs in parallel behind this FP32 MFMA!"""
    i32, f32 = fx.Int32, fx.Float32
    Vec = f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob = i32(_OOB_SENTINEL)
    n_acc = wm16 * wn16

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
        g_abs0 = f.uniform_i32(g_base + g4_idx * i32(4))
        valid_g = (g4_idx * i32(4) + q4) < i32(groups_local)
        sx_l = []
        for mi in range_constexpr(wm16):
            vo = valid_g.select(sx_voffs[mi], oob)
            sx_l.append(
                f.buf_load_f32(
                    sx_buf, vo, f.uniform_i32(g_abs0 * sx_counts[mi] * i32(4)), 0
                )
            )
        w_l = []
        g_w0 = f.uniform_i32(g_abs0 * i32(128))
        for ni in range_constexpr(wn16):
            vo_w = valid_g.select(ws_voffs_hi[ni & 1], oob)
            w_l.append(
                f.buf_load_i32(
                    ws_buf,
                    vo_w,
                    f.uniform_i32(ws_n32_base_soffs[ni >> 1] + g_w0),
                    0,
                )
            )
        return sx_l, w_l

    zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))

    def _mfma_g4(sx_l, w_l, cur_off, is_first: bool):
        c_l = []
        for ni in range_constexpr(wn16):
            sc, of = f.unpack_f16_pair(w_l[ni])
            if const_expr(wrong_offset):
                of = f32(0.0)
            c_l.append(sc * (of + f32(8.0)))
        out = list(cur_off)
        for ni in range_constexpr(wn16):
            for mi in range_constexpr(wm16):
                idx = mi * wn16 + ni
                c_in = zero_v4f if const_expr(is_first) else out[idx]
                out[idx] = f.mfma16_f32(c_l[ni], sx_l[mi], c_in)
        return out

    n_g4 = (groups_local + 3) // 4
    off_acc = [zero_v4f] * n_acc

    if const_expr(n_g4 == 1):
        sx0, w0 = _load_g4(i32(0))
        fx.rocdl.sched_barrier(0)
        off_acc = _mfma_g4(sx0, w0, off_acc, True)
    elif const_expr(n_g4 == 2):
        sx0, w0 = _load_g4(i32(0))
        sx1, w1 = _load_g4(i32(1))
        fx.rocdl.sched_barrier(0)
        off_acc = _mfma_g4(sx0, w0, off_acc, True)
        fx.rocdl.sched_barrier(0)
        off_acc = _mfma_g4(sx1, w1, off_acc, False)
    else:
        # 2-deep prefetch pipeline: keeps >= (wm16 + wn16) VMEM loads in flight
        # across the loop back-edge (`0 vmcnt(0)` in the loop body!).
        sx0, w0 = _load_g4(i32(0))
        sx1, w1 = _load_g4(i32(1))
        sx2, w2 = _load_g4(i32(2))
        fx.rocdl.sched_barrier(0)
        off_acc = _mfma_g4(sx0, w0, off_acc, True)

        rem_loads = n_g4 - 3
        n_pairs = rem_loads // 2
        has_odd = rem_loads % 2

        if const_expr(n_pairs > 0):
            def _pk_o(o_l, s1_l, w1_l, s2_l, w2_l):
                return [fx.as_ir_value(v) for v in (*o_l, *s1_l, *w1_l, *s2_l, *w2_l)]

            def _upk_o(vals):
                o = 0
                o_l = vals[o : o + n_acc]; o += n_acc
                s1_l = [f32(v) for v in vals[o : o + wm16]]; o += wm16
                w1_l = [i32(v) for v in vals[o : o + wn16]]; o += wn16
                s2_l = [f32(v) for v in vals[o : o + wm16]]; o += wm16
                w2_l = [i32(v) for v in vals[o : o + wn16]]
                return o_l, s1_l, w1_l, s2_l, w2_l

            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, n_pairs).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk_o(off_acc, sx1, w1, sx2, w2),
            )
            with f.InsertionPoint(loop.body):
                piv = f.uniform_i32(
                    arith.IndexCastOp(f.T.i32, loop.induction_variable).result
                )
                g_a = f.uniform_i32(i32(3) + (piv << i32(1)))
                o_i, s1_i, w1_i, s2_i, w2_i = _upk_o(list(loop.inner_iter_args))
                # Consume s1_i/w1_i FIRST (while s2_i/w2_i is in flight -> vmcnt(wm+wn)!),
                # killing s1_i/w1_i BEFORE reloading s1_n/w1_n into the EXACT same VGPRs (0 PHI copies!).
                o_i = _mfma_g4(s1_i, w1_i, o_i, False)
                fx.rocdl.sched_barrier(0)
                s1_n, w1_n = _load_g4(g_a)
                fx.rocdl.sched_barrier(0)
                # Consume s2_i/w2_i SECOND (while s1_n/w1_n is in flight -> vmcnt(wm+wn)!),
                # killing s2_i/w2_i BEFORE reloading s2_n/w2_n into the EXACT same VGPRs!
                o_i = _mfma_g4(s2_i, w2_i, o_i, False)
                fx.rocdl.sched_barrier(0)
                s2_n, w2_n = _load_g4(f.uniform_i32(g_a + i32(1)))
                fx.rocdl.sched_barrier(0)
                scf.YieldOp(_pk_o(o_i, s1_n, w1_n, s2_n, w2_n))
            off_acc, sx1, w1, sx2, w2 = _upk_o(list(loop.results))

        if const_expr(has_odd > 0):
            sx3, w3 = _load_g4(i32(n_g4 - 1))
            fx.rocdl.sched_barrier(0)
            off_acc = _mfma_g4(sx1, w1, off_acc, False)
            fx.rocdl.sched_barrier(0)
            off_acc = _mfma_g4(sx2, w2, off_acc, False)
            fx.rocdl.sched_barrier(0)
            off_acc = _mfma_g4(sx3, w3, off_acc, False)
        else:
            fx.rocdl.sched_barrier(0)
            off_acc = _mfma_g4(sx1, w1, off_acc, False)
            fx.rocdl.sched_barrier(0)
            off_acc = _mfma_g4(sx2, w2, off_acc, False)

    fx.rocdl.sched_barrier(0)
    return off_acc


def _epilogue_cshuffle_16x16_gemm(
    f,
    fx,
    Vec,
    acc,
    *,
    sk: int,
    wm16: int,
    wn16: int,
    wave,
    wave_m,
    wave_n,
    lane,
    r16,
    q4,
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
    """Per-wave 16x16 CShuffle -> 16B coalesced BF16 (sk=1) or FP32 (sk>1) stores."""
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    if const_expr(sk == 1):
        xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
        y_buf = f.make_rsrc(
            p_y + i64(row0) * i64(n_cols) * i64(2), tile_m_live * n_cols * i32(2)
        )
        # 16 x 32 BF16 tile = 1024 B per wave (4 KiB total, 0 extra barriers!)
        lds_c = f.uniform_i32(smem + wave * i32(1024))
        r16_x64 = r16 * i32(64)
        r16_mod4 = r16 & i32(3)
        q4_hi = q4.shrui(i32(1))  # 0 or 1
        sub8_x8 = (q4 & i32(1)) * i32(8)
        r_out = lane.shrui(i32(2))  # 0..15
        q16_out = lane & i32(3)  # 0..3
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
                    q16_w = i32(nh * 2) + q4_hi
                    q16_swz = q16_w ^ r16_mod4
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
        # 16 x 16 FP32 tile = 1024 B per wave (4 KiB total!)
        lds_c = f.uniform_i32(smem + wave * i32(1024))
        r16_x64 = r16 * i32(64)
        q4_swz = (q4 ^ (r16 & i32(3))) * i32(16)
        r_out = lane.shrui(i32(2))  # 0..15
        q_out = lane & i32(3)  # 0..3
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
    f,
    fx,
    Vec,
    ag,
    au,
    *,
    wm16: int,
    wn16_half: int,
    wave,
    wave_m,
    wave_n,
    lane,
    r16,
    q4,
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
    """Exact BF16 SiLU*up + 2-op permlane16/32 32-col peak + CShuffle 16B `h` stores."""
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
    lut_buf = f.make_rsrc(p_lut, i32(2 * 65536))
    h_buf = f.make_rsrc(
        p_h + i64(row0) * i64(n_half) * i64(2), tile_m_live * n_half * i32(2)
    )
    n_peaks = f.uniform_i32(n_half.shrui(i32(5)))  # N_half // 32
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
                q16_w = i32(nh * 2) + q4_hi
                q16_swz = q16_w ^ r16_mod4
                f.lds_store_v2i32(
                    Vec.from_elements([w0, w1], i32),
                    lds_c,
                    r16_x64 + q16_swz * i32(16) + sub8_x8,
                )

            # Reduce 32-col row peak across q4 = 0,1,2,3 in TWO 1-cycle ops!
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


# ---------------------------------------------------------------------------
# Builder 1: 4-Wave `16x16x64_i8` + AGPR + ExecuTorch Separate-Offset GEMM
# ---------------------------------------------------------------------------


@functools.cache
def build_s3_gemm_16x16x64(
    c: S3GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    assert c.mw * c.nw == 4 and c.k % GROUP == 0
    assert c.bm % (c.mw * 32) == 0 and c.bn % (c.nw * 32) == 0
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0
    groups_local = groups_total // c.sk
    assert groups_local >= 2
    use_b_lds = c.b_lds and (c.stage < 4)
    assert not (c.stage == 1 and c.sk > 1)

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm16, wn16 = c.wm16, c.wn16
    m32_cnt = c.bm // 32
    n32_cnt = c.bn // 32
    n16_cnt = c.bn // 16
    wn32 = wn16 // 2
    n_acc = wm16 * wn16
    gm = 4 if c.bm >= 128 else 8

    # 2-stage BK=128 LDS ring:
    #   A stage: m32_cnt * 4096 B (`[m32][k16=0..7][row32][16B]`)
    #   B stage (when use_b_lds): n32_cnt * 4096 B (`[n32][k16=0..7][row32][16B]`)
    #   ws scratch (stages 2/3/4): 4 waves * wn32 * 128 B
    a_stage_bytes = m32_cnt * 4096
    b_stage_bytes = (n32_cnt * 4096) if use_b_lds else 0
    stage_bytes = a_stage_bytes + b_stage_bytes
    ws_scratch_off = 2 * stage_bytes
    ws_wave_stride = max(256, wn32 * 256)
    smem_bytes = max(4096, ws_scratch_off + (4 * ws_wave_stride if c.stage >= 2 else 0))

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v2_s3_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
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
        wave = f.uniform_i32(tid.shrui(i32(6)))  # 0..3
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))  # 0..1 (for 4-wave collaborative DMA)
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))  # 0..3 (for 16x16x64 MFMA)
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)
        q4_x16 = q4 * i32(16)
        a_rd_lane = q4 * i32(512) + r16 * i32(16)

        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)

        if const_expr(c.swizzle):
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, gm)
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
        g_base = (
            f.uniform_i32(split_id * i32(groups_local))
            if const_expr(c.sk > 1)
            else i32(0)
        )

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        b_n32_base = f.uniform_i32(n_block * i32(n32_cnt))
        if const_expr(c.stage < 4):
            # Centered INT8 sidecar: [N, K] int8 -> 32 * K bytes per n32 strip!
            b_buf = f.make_rsrc(
                p_qw + i64(b_n32_base) * i64(32 * c.k), i32(n32_cnt * 32 * c.k)
            )
        else:
            # Packed uint4 qw: [N, K/2] -> 16 * K bytes per n32 strip!
            b_buf = f.make_rsrc(
                p_qw + i64(b_n32_base) * i64(16 * c.k), i32(n32_cnt * 16 * c.k)
            )
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            i32(n32_cnt * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_wave = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(ws_wave_stride))
        oob = i32(_OOB_SENTINEL)

        # --- A Async-G2S DMA addressing (`[m32][k16][row32][16B]` -> 4 KiB/m32) ---
        a_voffs, a_counts = [], []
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

        # --- B addressing (3 modes: INT8 LDS DMA, INT8 Direct-B, Packed u4 Direct-B) ---
        if const_expr(use_b_lds):
            b_dma_voffs = [
                i32(n32 * 32 * c.k) + ((wave * i32(2) + h) * i32(32) + l32) * i32(16)
                for n32 in range_constexpr(n32_cnt)
            ]
        elif const_expr(c.stage < 4):
            # Direct-B preshuffled INT8: [N/16][K/64][q4=4][r16=16][16B] -> 16*K B per n16!
            b_dir_soffs = [
                f.uniform_i32((wave_n * i32(wn16) + i32(ni)) * i32(16 * c.k))
                for ni in range_constexpr(wn16)
            ]
        else:
            # Packed u4 qw: [n32][k64][half2][row32][step2][8B]
            # lane l (r16, q4): half = q4 & 1, step = q4 >> 1
            b_half = q4 & i32(1)
            b_step = q4.shrui(i32(1))
            b_u4_voffs_hi = [
                b_half * i32(512) + (i32(hi * 16) + r16) * i32(16) + b_step * i32(8)
                for hi in range_constexpr(2)
            ]
            b_u4_n32_soffs = [
                f.uniform_i32((wave_n * i32(wn32) + i32(n32i)) * i32(16 * c.k))
                for n32i in range_constexpr(wn32)
            ]

        ws_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn32) + i32(n32i)) * i32(groups_total * 128))
            for n32i in range_constexpr(wn32)
        ]

        def dma_stage(stage_idx: int, panel):
            st_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
            for m32 in range_constexpr(m32_cnt):
                lds_off = f.uniform_i32(st_base + i32(m32 * 4096) + wave * i32(1024))
                soff = f.uniform_i32(panel * a_counts[m32] * i32(128))
                f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[m32], soff, 0)
            if const_expr(use_b_lds):
                b_st_base = f.uniform_i32(st_base + i32(a_stage_bytes))
                soff_b = f.uniform_i32(panel * i32(4096))
                for n32 in range_constexpr(n32_cnt):
                    lds_off = f.uniform_i32(
                        b_st_base + i32(n32 * 4096) + wave * i32(1024)
                    )
                    f.dma_g2s_async_b128(
                        b_buf, lds_off, b_dma_voffs[n32], soff_b, c.weight_cache
                    )
            rocdl.asyncmark()

        def read_a_k64(stage_idx: int, k64_in_panel: int):
            st_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
            wm32_base = f.uniform_i32(wave_m * i32(wm16 // 2))
            p_base = (
                f.uniform_i32(st_base + wm32_base * i32(4096) + i32(k64_in_panel * 2048))
                + a_rd_lane
            )
            return [
                f.lds_load_v4i32(p_base, i32((mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(wm16)
            ]

        def read_b_k64_lds(stage_idx: int, k64_in_panel: int):
            b_st_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes + a_stage_bytes))
            wn32_base = f.uniform_i32(wave_n * i32(wn32))
            p_base = (
                f.uniform_i32(b_st_base + wn32_base * i32(4096) + i32(k64_in_panel * 2048))
                + a_rd_lane
            )
            return [
                f.lds_load_v4i32(p_base, i32((ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(wn16)
            ]

        def load_b_k64_direct(k64_abs):
            if const_expr(c.stage < 4):
                k_off = f.uniform_i32(k64_abs * i32(1024))
                return [
                    f.buf_load_v4i32(
                        b_buf,
                        lane_x16,
                        f.uniform_i32(b_dir_soffs[ni] + k_off),
                        c.weight_cache,
                    )
                    for ni in range_constexpr(wn16)
                ]
            else:
                k_off = f.uniform_i32(k64_abs * i32(1024))
                return [
                    f.buf_load_v2i32(
                        b_buf,
                        b_u4_voffs_hi[ni & 1],
                        f.uniform_i32(b_u4_n32_soffs[ni >> 1] + k_off),
                        c.weight_cache,
                    )
                    for ni in range_constexpr(wn16)
                ]

        def load_ws_group(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            return [
                f.buf_load_i32(
                    ws_buf, l32_x4, f.uniform_i32(ws_n32_soffs[n32i] + g_off), 0
                )
                for n32i in range_constexpr(wn32)
            ]

        def stage_ws_to_lds(ws_l):
            # Branchless 64-lane write (256 B per n32 slice: lanes 0..31 & 32..63 write identical 128 B halves)
            for n32i in range_constexpr(wn32):
                f.lds_store_i32(
                    ws_l[n32i], lds_ws_wave, i32(n32i * 256) + lane_x4
                )

        # Bias & zero constants (only 4 regs for 16x16x64; 0 regs for stage==1 inline 0!)
        zero_v4i = fx.as_ir_value(Vec.filled(4, 0, i32))
        bias_v4i = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        init_dot = zero_v4i if const_expr(c.stage == 1) else bias_v4i
        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        unbias2 = Vec.filled(2, -12582912.0, f32)

        def dequant_one_tile(dot_v4, sc01, sc23, acc_v4):
            dv = Vec(dot_v4)
            av = Vec(acc_v4)
            p0 = (
                Vec(f.pair_f32(i32(dv[0]).bitcast(f32), i32(dv[1]).bitcast(f32)))
                + unbias2
            )
            p1 = (
                Vec(f.pair_f32(i32(dv[2]).bitcast(f32), i32(dv[3]).bitcast(f32)))
                + unbias2
            )
            n0 = Vec(f.fma2(sc01, p0, f.pair_f32(av[0], av[1])))
            n1 = Vec(f.fma2(sc23, p1, f.pair_f32(av[2], av[3])))
            return fx.as_ir_value(
                Vec.from_elements([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])], f32)
            )

        def load_ws_pair_for_ni(ni: int):
            wq = Vec(
                f.lds_load_v4i32(
                    lds_ws_wave, i32((ni >> 1) * 256 + (ni & 1) * 64) + q4_x16
                )
            )
            sc0 = f.unpack_ws_f16_lo(wq[0])
            sc1 = f.unpack_ws_f16_lo(wq[1])
            sc2 = f.unpack_ws_f16_lo(wq[2])
            sc3 = f.unpack_ws_f16_lo(wq[3])
            return f.pair_f32(sc0, sc1), f.pair_f32(sc2, sc3)

        def mfma_k64_step(
            a_ops,
            b_raw,
            dots,
            acc,
            *,
            do_dequant: bool,
            reset_dots: bool,
        ):
            out_dots = list(dots)
            out_acc = list(acc)
            for ni in range_constexpr(wn16):
                if const_expr(do_dequant):
                    sc01, sc23 = load_ws_pair_for_ni(ni)
                b_op = (
                    f.unpack_u4_centered_v2(b_raw[ni])
                    if const_expr(c.stage == 4)
                    else b_raw[ni]
                )
                for mi in range_constexpr(wm16):
                    idx = mi * wn16 + ni
                    if const_expr(do_dequant):
                        out_acc[idx] = dequant_one_tile(
                            out_dots[idx], sc01, sc23, out_acc[idx]
                        )
                    c_in = init_dot if const_expr(reset_dots) else out_dots[idx]
                    out_dots[idx] = f.mfma16_i8(b_op, a_ops[mi], c_in)
            return out_dots, out_acc

        def group_step(g_abs, is_first_grp: bool, has_next: bool, dots, acc, vb0, ws_cur):
            p_cur = f.uniform_i32(g_abs << i32(1))
            k64_cur = f.uniform_i32(g_abs << i32(2))
            do_dq = (c.stage >= 2) and (not is_first_grp)
            rst = (c.stage >= 2) or is_first_grp

            # --- Panel 0 (stage 0: k64 = 0, 1) ---
            a_k0 = read_a_k64(0, 0)
            if const_expr(use_b_lds):
                b_k0 = read_b_k64_lds(0, 0)
            else:
                b_k0 = vb0
                vb1 = load_b_k64_direct(f.uniform_i32(k64_cur + i32(1)))
            if const_expr(c.stage >= 2 and has_next):
                ws_nxt = load_ws_group(f.uniform_i32(g_abs + i32(1)))
            else:
                ws_nxt = ws_cur

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots, acc = mfma_k64_step(
                a_k0, b_k0, dots, acc, do_dequant=do_dq, reset_dots=rst
            )
            fx.rocdl.s_setprio(0)

            a_k1 = read_a_k64(0, 1)
            if const_expr(use_b_lds):
                b_k1 = read_b_k64_lds(0, 1)
            else:
                b_k1 = vb1
                vb2 = load_b_k64_direct(f.uniform_i32(k64_cur + i32(2)))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                dma_stage(0, f.uniform_i32(p_cur + i32(2)))

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots, acc = mfma_k64_step(
                a_k1, b_k1, dots, acc, do_dequant=False, reset_dots=False
            )
            fx.rocdl.s_setprio(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # --- Panel 1 (stage 1: k64 = 2, 3) ---
            a_k2 = read_a_k64(1, 0)
            if const_expr(use_b_lds):
                b_k2 = read_b_k64_lds(1, 0)
            else:
                b_k2 = vb2
                vb3 = load_b_k64_direct(f.uniform_i32(k64_cur + i32(3)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots, acc = mfma_k64_step(
                a_k2, b_k2, dots, acc, do_dequant=False, reset_dots=False
            )
            fx.rocdl.s_setprio(0)

            a_k3 = read_a_k64(1, 1)
            if const_expr(use_b_lds):
                b_k3 = read_b_k64_lds(1, 1)
                vb_n = vb0
            else:
                b_k3 = vb3
                vb_n = (
                    load_b_k64_direct(f.uniform_i32(k64_cur + i32(4)))
                    if const_expr(has_next)
                    else vb0
                )
            if const_expr(c.stage >= 2):
                stage_ws_to_lds(ws_cur)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                dma_stage(1, f.uniform_i32(p_cur + i32(3)))

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots, acc = mfma_k64_step(
                a_k3, b_k3, dots, acc, do_dequant=False, reset_dots=False
            )
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
            return dots, acc, vb_n, ws_nxt

        # --- Prologue: ExecuTorch FP32 C init FIRST (frees sx_buf/sx_voffs & avoids open asyncmark across f32 loop!) ---
        p0 = f.uniform_i32(g_base << i32(1))
        k64_0 = f.uniform_i32(g_base << i32(2))
        if const_expr(c.stage >= 3):
            acc = _offset_corr_16x16_f32_init(
                f,
                fx,
                wm16=wm16,
                wn16=wn16,
                groups_total=groups_total,
                groups_local=groups_local,
                g_base=g_base,
                sx_buf=sx_buf,
                ws_buf=ws_buf,
                wave_m=wave_m,
                wave_n=wave_n,
                rem_m=rem_m,
                r16=r16,
                q4=q4,
                ws_n32_base_soffs=ws_n32_soffs,
                wrong_offset=wrong_offset,
            )
        elif const_expr(c.stage == 2):
            acc = [zero_v4f] * n_acc
        else:
            acc = []
        dma_stage(0, p0)
        vb0 = (
            [zero_v4i]
            if const_expr(use_b_lds)
            else load_b_k64_direct(k64_0)
        )
        ws0 = load_ws_group(g_base) if const_expr(c.stage >= 2) else [i32(0)]
        dma_stage(1, f.uniform_i32(p0 + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        dots = [init_dot] * n_acc

        # Group 0 (peeled so scf.ForOp has 0 branch on is_first_grp!)
        dots, acc, vb_cur, ws_cur = group_step(
            g_base, True, True, dots, acc, vb0, ws0
        )

        def _pack(d_l, a_l, vb_l, ws_l):
            vals = [*d_l]
            if const_expr(c.stage >= 2):
                vals.extend(a_l)
            if const_expr(not use_b_lds):
                vals.extend(vb_l)
            if const_expr(c.stage >= 2):
                vals.extend(ws_l)
            return [fx.as_ir_value(v) for v in vals]

        def _unpack(vals):
            o = 0
            d_l = vals[o : o + n_acc]
            o += n_acc
            if const_expr(c.stage >= 2):
                a_l = vals[o : o + n_acc]
                o += n_acc
            else:
                a_l = []
            if const_expr(not use_b_lds):
                vb_l = vals[o : o + wn16]
                o += wn16
            else:
                vb_l = [zero_v4i]
            if const_expr(c.stage >= 2):
                ws_l = [i32(v) for v in vals[o : o + wn32]]
            else:
                ws_l = [i32(0)]
            return d_l, a_l, vb_l, ws_l

        if const_expr(groups_local > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_local - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pack(dots, acc, vb_cur, ws_cur),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(
                    arith.IndexCastOp(T.i32, loop.induction_variable).result
                )
                d_i, a_i, vb_i, ws_i = _unpack(list(loop.inner_iter_args))
                st = group_step(
                    f.uniform_i32(g_base + iv), False, True, d_i, a_i, vb_i, ws_i
                )
                scf.YieldOp(_pack(*st))
            dots, acc, vb_cur, ws_cur = _unpack(list(loop.results))

        # Final group (has_next=False)
        dots, acc, _, _ = group_step(
            f.uniform_i32(g_base + i32(groups_local - 1)),
            False,
            False,
            dots,
            acc,
            vb_cur,
            ws_cur,
        )

        # Final group dequant / conversion
        if const_expr(c.stage == 1):
            acc = []
            for idx in range_constexpr(n_acc):
                dv = Vec(dots[idx])
                acc.append(
                    fx.as_ir_value(
                        Vec.from_elements(
                            [f.i32_to_f32(dv[e]) for e in range_constexpr(4)], f32
                        )
                    )
                )
        else:
            out_acc = list(acc)
            for ni in range_constexpr(wn16):
                sc01, sc23 = load_ws_pair_for_ni(ni)
                for mi in range_constexpr(wm16):
                    idx = mi * wn16 + ni
                    out_acc[idx] = dequant_one_tile(dots[idx], sc01, sc23, out_acc[idx])
            acc = out_acc

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_16x16_gemm(
            f,
            fx,
            Vec,
            acc,
            sk=c.sk,
            wm16=wm16,
            wn16=wn16,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=lane,
            r16=r16,
            q4=q4,
            smem=smem,
            row0=row0,
            col0=col0,
            m_rows=m_rows,
            n_cols=n_cols,
            tile_m_live=tile_m_live,
            split_id=split_id,
            p_xs=p_xs,
            p_y=p_y,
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
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_y=p_y,
        ).launch(grid=(grid_x, c.sk, 1), block=(threads, 1, 1), stream=stream)

    if smem_bytes > 81920:
        wpe = 1
    elif n_acc <= 8 and c.bm <= 64 and c.sk == 1:
        wpe = 4
    elif n_acc <= 8:
        wpe = 3
    elif n_acc <= 16 and c.sk == 1:
        wpe = 2
    else:
        wpe = 1
    if wpe > 1:
        launch.compile_hints["waves_per_eu"] = wpe
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Builder 2: Stage 5 — 4-Wave `16x16x64_i8` + AGPR Fused `gate_up + SwiGLU`
# ---------------------------------------------------------------------------


@functools.cache
def build_s3_fused_swiglu_16x16x64(
    c: S3SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    assert c.mw * c.nw == 4 and c.k % GROUP == 0 and c.stage in (3, 4)
    assert c.bm % (c.mw * 32) == 0 and c.bn_half % (c.nw * 32) == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2
    use_b_lds = c.b_lds and (c.stage == 3)

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm16, wn16_h = c.wm16, c.wn16_half
    m32_cnt = c.bm // 32
    n32_half_cnt = c.bn_half // 32
    wn32_h = wn16_h // 2
    n_acc_h = wm16 * wn16_h
    gm = 4 if c.bm >= 128 else 8

    a_stage_bytes = m32_cnt * 4096
    b_half_bytes = (n32_half_cnt * 4096) if use_b_lds else 0
    stage_bytes = a_stage_bytes + 2 * b_half_bytes
    ws_scratch_off = 2 * stage_bytes
    ws_half_stride = wn32_h * 256
    ws_wave_stride = max(512, 2 * ws_half_stride)
    smem_bytes = max(4096, ws_scratch_off + 4 * ws_wave_stride)

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v2_s3_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_half",
        "m_blocks",
        "n_blocks",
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

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)
        q4_x16 = q4 * i32(16)
        a_rd_lane = q4 * i32(512) + r16 * i32(16)

        wg = f.uniform_i32(fx.block_idx.x)
        if const_expr(c.swizzle):
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, gm)
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn_half))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_n32_g = f.uniform_i32(n_block * i32(n32_half_cnt))
        b_n32_u = f.uniform_i32(b_n32_g + half_n32_total)

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        wsg_buf = f.make_rsrc(
            p_ws + i64(b_n32_g) * i64(groups_total * 128),
            i32(n32_half_cnt * groups_total * 128),
        )
        wsu_buf = f.make_rsrc(
            p_ws + i64(b_n32_u) * i64(groups_total * 128),
            i32(n32_half_cnt * groups_total * 128),
        )
        ws_n32_soffs = [
            f.uniform_i32((wave_n * i32(wn32_h) + i32(n32i)) * i32(groups_total * 128))
            for n32i in range_constexpr(wn32_h)
        ]

        # Run ExecuTorch FP32 C init BEFORE creating bg_buf/bu_buf or opening asyncmark
        # -> frees sx_buf SGPRs early (0 SGPR spills!) and keeps 0 vmcnt(0)!
        ag0 = _offset_corr_16x16_f32_init(
            f, fx, wm16=wm16, wn16=wn16_h, groups_total=groups_total,
            groups_local=groups_total, g_base=i32(0), sx_buf=sx_buf, ws_buf=wsg_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m, r16=r16, q4=q4,
            ws_n32_base_soffs=ws_n32_soffs,
        )
        au0 = _offset_corr_16x16_f32_init(
            f, fx, wm16=wm16, wn16=wn16_h, groups_total=groups_total,
            groups_local=groups_total, g_base=i32(0), sx_buf=sx_buf, ws_buf=wsu_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m, r16=r16, q4=q4,
            ws_n32_base_soffs=ws_n32_soffs,
        )

        row_bytes_n32 = 32 * c.k if c.stage == 3 else 16 * c.k
        bg_buf = f.make_rsrc(
            p_qw + i64(b_n32_g) * i64(row_bytes_n32),
            i32(n32_half_cnt * row_bytes_n32),
        )
        bu_buf = f.make_rsrc(
            p_qw + i64(b_n32_u) * i64(row_bytes_n32),
            i32(n32_half_cnt * row_bytes_n32),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_g = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(ws_wave_stride))
        lds_ws_u = f.uniform_i32(lds_ws_g + i32(ws_half_stride))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_counts = [], []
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

        if const_expr(use_b_lds):
            b_dma_voffs = [
                i32(n32 * 32 * c.k) + ((wave * i32(2) + h) * i32(32) + l32) * i32(16)
                for n32 in range_constexpr(n32_half_cnt)
            ]
        elif const_expr(c.stage == 3):
            b_dir_soffs = [
                f.uniform_i32((wave_n * i32(wn16_h) + i32(ni)) * i32(16 * c.k))
                for ni in range_constexpr(wn16_h)
            ]
        else:
            b_half = q4 & i32(1)
            b_step = q4.shrui(i32(1))
            b_u4_voffs_hi = [
                b_half * i32(512) + (i32(hi * 16) + r16) * i32(16) + b_step * i32(8)
                for hi in range_constexpr(2)
            ]
            b_u4_n32_soffs = [
                f.uniform_i32((wave_n * i32(wn32_h) + i32(n32i)) * i32(16 * c.k))
                for n32i in range_constexpr(wn32_h)
            ]

        def dma_stage(stage_idx: int, panel):
            st_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
            for m32 in range_constexpr(m32_cnt):
                lds_off = f.uniform_i32(st_base + i32(m32 * 4096) + wave * i32(1024))
                soff = f.uniform_i32(panel * a_counts[m32] * i32(128))
                f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[m32], soff, 0)
            if const_expr(use_b_lds):
                bg_st = f.uniform_i32(st_base + i32(a_stage_bytes))
                bu_st = f.uniform_i32(bg_st + i32(b_half_bytes))
                soff_b = f.uniform_i32(panel * i32(4096))
                for n32 in range_constexpr(n32_half_cnt):
                    off_w = i32(n32 * 4096) + wave * i32(1024)
                    f.dma_g2s_async_b128(
                        bg_buf, f.uniform_i32(bg_st + off_w), b_dma_voffs[n32], soff_b, c.weight_cache
                    )
                    f.dma_g2s_async_b128(
                        bu_buf, f.uniform_i32(bu_st + off_w), b_dma_voffs[n32], soff_b, c.weight_cache
                    )
            rocdl.asyncmark()

        def read_a_k64(stage_idx: int, k64_in_panel: int):
            st_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
            wm32_base = f.uniform_i32(wave_m * i32(wm16 // 2))
            p_base = (
                f.uniform_i32(st_base + wm32_base * i32(4096) + i32(k64_in_panel * 2048))
                + a_rd_lane
            )
            return [
                f.lds_load_v4i32(p_base, i32((mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(wm16)
            ]

        def read_b_pair_lds(stage_idx: int, k64_in_panel: int):
            st_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes + a_stage_bytes))
            wn32_base = f.uniform_i32(wave_n * i32(wn32_h))
            pg = f.uniform_i32(st_base + wn32_base * i32(4096) + i32(k64_in_panel * 2048)) + a_rd_lane
            pu = f.uniform_i32(st_base + i32(b_half_bytes) + wn32_base * i32(4096) + i32(k64_in_panel * 2048)) + a_rd_lane
            return (
                [f.lds_load_v4i32(pg, i32((ni >> 1) * 4096 + (ni & 1) * 256)) for ni in range_constexpr(wn16_h)],
                [f.lds_load_v4i32(pu, i32((ni >> 1) * 4096 + (ni & 1) * 256)) for ni in range_constexpr(wn16_h)],
            )

        def load_b_pair_direct(k64_abs):
            k_off = f.uniform_i32(k64_abs * i32(1024))
            if const_expr(c.stage == 3):
                return (
                    [f.buf_load_v4i32(bg_buf, lane_x16, f.uniform_i32(b_dir_soffs[ni] + k_off), c.weight_cache) for ni in range_constexpr(wn16_h)],
                    [f.buf_load_v4i32(bu_buf, lane_x16, f.uniform_i32(b_dir_soffs[ni] + k_off), c.weight_cache) for ni in range_constexpr(wn16_h)],
                )
            else:
                return (
                    [f.buf_load_v2i32(bg_buf, b_u4_voffs_hi[ni & 1], f.uniform_i32(b_u4_n32_soffs[ni >> 1] + k_off), c.weight_cache) for ni in range_constexpr(wn16_h)],
                    [f.buf_load_v2i32(bu_buf, b_u4_voffs_hi[ni & 1], f.uniform_i32(b_u4_n32_soffs[ni >> 1] + k_off), c.weight_cache) for ni in range_constexpr(wn16_h)],
                )

        def load_ws_pair(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            return (
                [f.buf_load_i32(wsg_buf, l32_x4, f.uniform_i32(ws_n32_soffs[n32i] + g_off), 0) for n32i in range_constexpr(wn32_h)],
                [f.buf_load_i32(wsu_buf, l32_x4, f.uniform_i32(ws_n32_soffs[n32i] + g_off), 0) for n32i in range_constexpr(wn32_h)],
            )

        def stage_ws_pair(wsg_l, wsu_l):
            for n32i in range_constexpr(wn32_h):
                f.lds_store_i32(wsg_l[n32i], lds_ws_g, i32(n32i * 256) + lane_x4)
                f.lds_store_i32(wsu_l[n32i], lds_ws_u, i32(n32i * 256) + lane_x4)

        bias_v4i = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        init_dot = bias_v4i
        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        unbias2 = Vec.filled(2, -12582912.0, f32)

        def dequant_one(dot_v4, sc01, sc23, acc_v4):
            dv, av = Vec(dot_v4), Vec(acc_v4)
            p0 = Vec(f.pair_f32(i32(dv[0]).bitcast(f32), i32(dv[1]).bitcast(f32))) + unbias2
            p1 = Vec(f.pair_f32(i32(dv[2]).bitcast(f32), i32(dv[3]).bitcast(f32))) + unbias2
            n0 = Vec(f.fma2(sc01, p0, f.pair_f32(av[0], av[1])))
            n1 = Vec(f.fma2(sc23, p1, f.pair_f32(av[2], av[3])))
            return fx.as_ir_value(
                Vec.from_elements([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])], f32)
            )

        def load_ws_sc(lds_base, ni: int):
            wq = Vec(
                f.lds_load_v4i32(
                    lds_base, i32((ni >> 1) * 256 + (ni & 1) * 64) + q4_x16
                )
            )
            return (
                f.pair_f32(f.unpack_ws_f16_lo(wq[0]), f.unpack_ws_f16_lo(wq[1])),
                f.pair_f32(f.unpack_ws_f16_lo(wq[2]), f.unpack_ws_f16_lo(wq[3])),
            )

        def mfma_k64_pair(a_ops, bg_raw, bu_raw, dg, du, ag, au, *, do_dq: bool, rst: bool):
            out_dg, out_du = list(dg), list(du)
            out_ag, out_au = list(ag), list(au)
            for ni in range_constexpr(wn16_h):
                if const_expr(do_dq):
                    sg01, sg23 = load_ws_sc(lds_ws_g, ni)
                bg_op = f.unpack_u4_centered_v2(bg_raw[ni]) if const_expr(c.stage == 4) else bg_raw[ni]
                for mi in range_constexpr(wm16):
                    idx = mi * wn16_h + ni
                    if const_expr(do_dq):
                        out_ag[idx] = dequant_one(out_dg[idx], sg01, sg23, out_ag[idx])
                    out_dg[idx] = f.mfma16_i8(bg_op, a_ops[mi], init_dot if const_expr(rst) else out_dg[idx])
                if const_expr(do_dq):
                    su01, su23 = load_ws_sc(lds_ws_u, ni)
                bu_op = f.unpack_u4_centered_v2(bu_raw[ni]) if const_expr(c.stage == 4) else bu_raw[ni]
                for mi in range_constexpr(wm16):
                    idx = mi * wn16_h + ni
                    if const_expr(do_dq):
                        out_au[idx] = dequant_one(out_du[idx], su01, su23, out_au[idx])
                    out_du[idx] = f.mfma16_i8(bu_op, a_ops[mi], init_dot if const_expr(rst) else out_du[idx])
            return out_dg, out_du, out_ag, out_au

        def group_step(g_abs, is_first_grp: bool, has_next: bool, dg, du, ag, au, vbg0, vbu0, wsg_c, wsu_c):
            p_cur = f.uniform_i32(g_abs << i32(1))
            k64_cur = f.uniform_i32(g_abs << i32(2))
            do_dq = not is_first_grp

            # Panel 0 (k64 = 0, 1)
            a_k0 = read_a_k64(0, 0)
            if const_expr(use_b_lds):
                bg0, bu0 = read_b_pair_lds(0, 0)
            else:
                bg0, bu0 = vbg0, vbu0
                vbg1, vbu1 = load_b_pair_direct(f.uniform_i32(k64_cur + i32(1)))
            if const_expr(has_next):
                wsg_n, wsu_n = load_ws_pair(f.uniform_i32(g_abs + i32(1)))
            else:
                wsg_n, wsu_n = wsg_c, wsu_c

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du, ag, au = mfma_k64_pair(a_k0, bg0, bu0, dg, du, ag, au, do_dq=do_dq, rst=True)
            fx.rocdl.s_setprio(0)

            a_k1 = read_a_k64(0, 1)
            if const_expr(use_b_lds):
                bg1, bu1 = read_b_pair_lds(0, 1)
            else:
                bg1, bu1 = vbg1, vbu1
                vbg2, vbu2 = load_b_pair_direct(f.uniform_i32(k64_cur + i32(2)))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                dma_stage(0, f.uniform_i32(p_cur + i32(2)))

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du, ag, au = mfma_k64_pair(a_k1, bg1, bu1, dg, du, ag, au, do_dq=False, rst=False)
            fx.rocdl.s_setprio(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # Panel 1 (k64 = 2, 3)
            a_k2 = read_a_k64(1, 0)
            if const_expr(use_b_lds):
                bg2, bu2 = read_b_pair_lds(1, 0)
            else:
                bg2, bu2 = vbg2, vbu2
                vbg3, vbu3 = load_b_pair_direct(f.uniform_i32(k64_cur + i32(3)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du, ag, au = mfma_k64_pair(a_k2, bg2, bu2, dg, du, ag, au, do_dq=False, rst=False)
            fx.rocdl.s_setprio(0)

            a_k3 = read_a_k64(1, 1)
            if const_expr(use_b_lds):
                bg3, bu3 = read_b_pair_lds(1, 1)
                vbg_n, vbu_n = vbg0, vbu0
            else:
                bg3, bu3 = vbg3, vbu3
                if const_expr(has_next):
                    vbg_n, vbu_n = load_b_pair_direct(f.uniform_i32(k64_cur + i32(4)))
                else:
                    vbg_n, vbu_n = vbg0, vbu0
            stage_ws_pair(wsg_c, wsu_c)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                dma_stage(1, f.uniform_i32(p_cur + i32(3)))

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du, ag, au = mfma_k64_pair(a_k3, bg3, bu3, dg, du, ag, au, do_dq=False, rst=False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
            return dg, du, ag, au, vbg_n, vbu_n, wsg_n, wsu_n

        # Prologue: A/B DMAs + initial B/ws loads (ag0/au0 already initialized above!)
        dma_stage(0, i32(0))
        vbg0, vbu0 = ([bias_v4i], [bias_v4i]) if const_expr(use_b_lds) else load_b_pair_direct(i32(0))
        wsg0, wsu0 = load_ws_pair(i32(0))
        dma_stage(1, i32(1))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c = group_step(
            i32(0), True, True, [init_dot] * n_acc_h, [init_dot] * n_acc_h,
            ag0, au0, vbg0, vbu0, wsg0, wsu0
        )

        def _pk(dg_l, du_l, ag_l, au_l, bg_l, bu_l, wg_l, wu_l):
            vals = [*dg_l, *du_l, *ag_l, *au_l]
            if const_expr(not use_b_lds):
                vals.extend(bg_l)
                vals.extend(bu_l)
            vals.extend(wg_l)
            vals.extend(wu_l)
            return [fx.as_ir_value(v) for v in vals]

        def _upk(vals):
            o = 0
            dg_l = vals[o : o + n_acc_h]; o += n_acc_h
            du_l = vals[o : o + n_acc_h]; o += n_acc_h
            ag_l = vals[o : o + n_acc_h]; o += n_acc_h
            au_l = vals[o : o + n_acc_h]; o += n_acc_h
            if const_expr(not use_b_lds):
                bg_l = vals[o : o + wn16_h]; o += wn16_h
                bu_l = vals[o : o + wn16_h]; o += wn16_h
            else:
                bg_l, bu_l = [bias_v4i], [bias_v4i]
            wg_l = [i32(v) for v in vals[o : o + wn32_h]]; o += wn32_h
            wu_l = [i32(v) for v in vals[o : o + wn32_h]]
            return dg_l, du_l, ag_l, au_l, bg_l, bu_l, wg_l, wu_l

        if const_expr(groups_total > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_total - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                st = group_step(iv, False, True, *_upk(list(loop.inner_iter_args)))
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c = _upk(list(loop.results))

        dg, du, ag, au, _, _, _, _ = group_step(
            i32(groups_total - 1), False, False, dg, du, ag, au, vbg_c, vbu_c, wsg_c, wsu_c
        )

        # Final group ws dequant
        ag, au = list(ag), list(au)
        for ni in range_constexpr(wn16_h):
            sg01, sg23 = load_ws_sc(lds_ws_g, ni)
            su01, su23 = load_ws_sc(lds_ws_u, ni)
            for mi in range_constexpr(wm16):
                idx = mi * wn16_h + ni
                ag[idx] = dequant_one(dg[idx], sg01, sg23, ag[idx])
                au[idx] = dequant_one(du[idx], su01, su23, au[idx])

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_16x16_swiglu(
            f, fx, Vec, ag, au, wm16=wm16, wn16_half=wn16_h, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, r16=r16, q4=q4,
            smem=smem, row0=row0, col0=col0, n_half=n_half,
            tile_m_live=tile_m_live, p_xs=p_xs, p_lut=p_lut, p_h=p_h,
            p_peaks=p_peaks, drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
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
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_half=n_half,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_lut=p_lut,
            p_h=p_h,
            p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    if n_acc_h <= 8:
        launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Runtime Entrypoints for Design 3 (`s3`)
# ---------------------------------------------------------------------------


def int4_highm_i8_s3_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    y: torch.Tensor | None = None,
    *,
    tile_name: str,
    qw_i8_override: torch.Tensor | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    wrong_offset: bool = False,
) -> torch.Tensor:
    """Run Design 3 (`s3`) 4-wave `16x16x64_i8` + AGPR GEMM (Stages 1-4)."""
    m, k = qx.shape
    n = ws.shape[0]
    if y is None:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    bm, bn, mw, nw, stage, b_lds, use_agpr, sk = S3_STANDALONE_TILES[tile_name]
    cfg = S3GemmConfig(
        k=k, bm=bm, bn=bn, mw=mw, nw=nw, stage=stage, b_lds=b_lds, use_agpr=use_agpr, sk=sk
    )
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = n // bn
    grid_x = m_blocks * n_blocks

    if stage < 4:
        if qw_i8_override is not None:
            b_tensor = qw_i8_override
        else:
            from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
                get_centered_i8_single,
            )

            b_tensor = get_centered_i8_single(qw, b_lds=b_lds)
    else:
        b_tensor = qw

    launcher = build_s3_gemm_16x16x64(
        cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
    )
    if sk == 1:
        _run(
            launcher,
            qx.data_ptr(),
            b_tensor.data_ptr(),
            sx.data_ptr(),
            ws.data_ptr(),
            m,
            n,
            m_blocks,
            n_blocks,
            xs.data_ptr(),
            y.data_ptr(),
            grid_x,
            device=qx.device,
        )
    else:
        part = qx.new_empty((sk, m, n), dtype=torch.float32)
        _run(
            launcher,
            qx.data_ptr(),
            b_tensor.data_ptr(),
            sx.data_ptr(),
            ws.data_ptr(),
            m,
            n,
            m_blocks,
            n_blocks,
            xs.data_ptr(),
            part.data_ptr(),
            grid_x,
            device=qx.device,
        )
        red_launcher = build_reduce_scale_bf16(sk, preload=use_pre)
        grid_r = -(-(n // 4) // 256)
        _run(
            red_launcher,
            part.data_ptr(),
            xs.data_ptr(),
            y.data_ptr(),
            m,
            n,
            grid_r,
            device=qx.device,
        )
    return y


def int4_highm_i8_s3_fused_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    *,
    tile_name: str,
    qw_i8_override: torch.Tensor | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Design 3 Stage 5 fused `gate_up + SiLU*up + INT8 Quant`."""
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
    bm, bn_h, mw, nw, stage, b_lds, use_agpr = S3_FUSED_SWIGLU_TILES[tile_name]
    cfg = S3SwigluConfig(
        k=k, bm=bm, bn_half=bn_h, mw=mw, nw=nw, stage=stage, b_lds=b_lds, use_agpr=use_agpr
    )
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = n_half // bn_h
    grid_x = m_blocks * n_blocks

    if stage == 3:
        if qw_i8_override is not None:
            b_tensor = qw_i8_override
        else:
            from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
                get_centered_i8_single,
            )

            b_tensor = get_centered_i8_single(qw, b_lds=b_lds)
    else:
        b_tensor = qw

    n_peaks = n_half // 32
    h = qx.new_empty((m, n_half), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, n_peaks), dtype=torch.float32)
    lut = silu_bf16_table(qx.device)

    sw_launcher = build_s3_fused_swiglu_16x16x64(
        cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
    )
    _run(
        sw_launcher,
        qx.data_ptr(),
        b_tensor.data_ptr(),
        sx.data_ptr(),
        ws.data_ptr(),
        m,
        n_half,
        m_blocks,
        n_blocks,
        xs.data_ptr(),
        lut.data_ptr(),
        h.data_ptr(),
        peaks.data_ptr(),
        grid_x,
        device=qx.device,
    )

    if os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ", "0") == "1":
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            peak_quant_highm_v2,
        )

        return peak_quant_highm_v2(h, peaks, preload=use_pre)

    out_qx = qx.new_empty((m, n_half), dtype=torch.int8)
    out_xs = qx.new_empty((m,), dtype=torch.float32)
    out_sx = qx.new_empty((m, n_half // GROUP), dtype=torch.int32)
    pq_launcher = build_peak_quant_highm(n_half, n_peaks, preload=use_pre)
    _run(
        pq_launcher,
        h.data_ptr(),
        peaks.data_ptr(),
        out_qx.data_ptr(),
        out_xs.data_ptr(),
        out_sx.data_ptr(),
        m,
        device=qx.device,
    )
    return out_qx, out_xs, out_sx
