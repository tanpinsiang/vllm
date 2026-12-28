# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) Coalesced INT4 Activation Quantization
Suite.

Replaces the three highest-overhead non-GEMM quantization bottlenecks measured in
live `MI355X INT4` Kineto traces (`mi-g6-43`, `c128 = 27.65 ms/rd`, `8K = 253.96 ms`):

  1. **Target A — `_sandwich_quant` (`K = 6656`, 103 calls/step; 1.105 ms/rd @ c128,
     9.258 ms @ 8K):**
     - Eliminates Gluon's `BLOCK = 8192` 18.75% dead lanes, 3 cross-wave reductions,
       and 4x-32x scatter-store write amplification on tiled `qx`/`sx` (+46% HBM RMW).
     - Unified parameterized builder `build_sandwich_quant_gfx950(k, mw_per_row, r_wg,
       ...)`:
       * **Design A1 (`mw=1, r_wg in {1, 2, 4, 8}`):** 1 wave64 = 1 row (`6656 =
         13*512`,
         exact divisor, ZERO padding/masking, ZERO cross-wave reductions, pure
         DPP/permlane,
         1 barrier total for zero-bank-conflict multi-row LDS transpose -> 100%
         coalesced
         `32B/64B/128B` `qx` and `8B/16B/32B` `sx` writes).
       * **Design A2 (`mw=4, r_wg in {1, 2}`):** 4 waves = 1 row (group-aligned 26
         groups
         across 8 half-waves = 4 turns, <= 64 VGPRs, 4x more waves at M=192..512 to
         saturate
         all 256 CUs in MALL!).
       * **Design A3 (`mw=2, r_wg in {1, 2, 4}`):** 2 waves = 1 row (`<= 88` VGPRs,
         `64B`
         full-L2-sector coalesced `qx` writes at `r_wg=4`, 2-wave reduction).

  2. **Target D — `gate_quant_k4096` (`K = 4096`, 52 calls/step; 0.372 ms/rd @ c128,
     3.121 ms @ 8K):**
     - Eliminates 33.5M random HBM/L2 LUT loads/layer (`sigmoid_bf16_table`), LDS
       atomics,
       and 4x-32x scatter-store write amp (`2,809 GB/s` -> `5,500+ GB/s`).
     - Pure-VALU exact BF16 sigmoid (`1 / (1 + exp2(-g * log2e))`, 0/65,282 BF16 bit
       diffs),
       pure-DPP `sx` group sums, and coalesced multi-row LDS transpose (`mw in {1, 2,
       4}`,
       `r_wg in {1, 2, 4, 8}`).

  3. **Target C — `peak_quant_v3` (`K = 19968`, 52 calls/step; 0.766 ms/rd @ c128, 5.180
     ms @ 8K):**
     - Upgrades `peak_quant_highm_v2` (which under-filled 256 CUs at M=256..512 with
       only
       104..208 WGs and ran 2 barriers per group) using sub-tile row splitting
       (`r_sub in {8, 16, 32}`, keeping 100% coalesced 128B full-cache-line `qx` writes)
       plus double-buffered 2-group-fused LDS (`4x` fewer barriers: 1 barrier per 2
       groups!).

All kernels use pointer-only FlyDSL ABI (`0` `mark_shape_dynamic`, `_run_compiled`,
`KARG_PRELOAD`), strict default-OFF environment switches, `0` VGPR spills, and exact
Official INT4 tiled `(qx, xs, sx)` layout (`sx` stored as FP32 bits in `int32` storage).
"""

import functools
import math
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
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
_OOB_SENTINEL = 0x7FFFFF00
_LOG2E = math.log2(math.e)
_SCALE_FLOOR = 2.0**-24  # 5.960464477539063e-08


def _run(launcher, *args, device=None):
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    return _run_compiled(launcher, *args, torch.cuda.current_stream(device))


def _tree_sum(vals: list):
    cur = list(vals)
    while len(cur) > 1:
        nxt = [cur[2 * i] + cur[2 * i + 1] for i in range(len(cur) // 2)]
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


@functools.cache
def _fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, rocdl, scf
    from flydsl._mlir.ir import IndexType, InsertionPoint, Type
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

    def buf_load_v4i32(rsrc, voff_bytes, soff_bytes=0, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_f32(rsrc, voff_bytes, soff_bytes=0, cpol=0):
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

    def buf_store_v4i32(val_v4, rsrc, voff_bytes, soff_bytes=0, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(val_v4),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        )

    def buf_store_v2i32(val_v2, rsrc, voff_bytes, soff_bytes=0, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(val_v2),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        )

    def buf_store_f32(val_f32, rsrc, voff_bytes, soff_bytes=0, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(fx.Float32(val_f32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        )

    def lds_store_v2i32(val_v2, base_i32, off_i32=None):
        llvm.StoreOp(fx.as_ir_value(val_v2), lds_ptr(base_i32, off_i32), alignment=8)

    def lds_load_v4i32(base_i32, off_i32=None):
        return llvm.LoadOp(
            T.vec(4, T.i32), lds_ptr(base_i32, off_i32), alignment=16
        ).result

    def lds_store_f32(val_f32, base_i32, off_i32=None):
        llvm.StoreOp(
            fx.as_ir_value(fx.Float32(val_f32)), lds_ptr(base_i32, off_i32), alignment=4
        )

    def lds_load_f32(base_i32, off_i32=None):
        return fx.Float32(
            llvm.LoadOp(T.f32, lds_ptr(base_i32, off_i32), alignment=4).result
        )

    def fma_f32(a, b, c):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.fma.f32",
                [
                    fx.as_ir_value(fx.Float32(a)),
                    fx.as_ir_value(fx.Float32(b)),
                    fx.as_ir_value(fx.Float32(c)),
                ],
                [],
                [],
            )
        )

    def rsq_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.amdgcn.rsq.f32",
                [fx.as_ir_value(fx.Float32(a))],
                [],
                [],
            )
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

    def minnum_f32(a, b):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.minnum.f32",
                [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
                [],
                [],
            )
        )

    def roundeven_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32, "llvm.roundeven.f32", [fx.as_ir_value(fx.Float32(a))], [], []
            )
        )

    def exp2_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32, "llvm.exp2.f32", [fx.as_ir_value(fx.Float32(a))], [], []
            )
        )

    def pk_bf16(a, b):
        return fx.Int32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
            )
        )

    def dpp_i32(val_i32, dpp_ctrl: int):
        vi = fx.Int32(val_i32)
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32,
                "llvm.amdgcn.update.dpp.i32",
                [
                    fx.as_ir_value(vi),
                    fx.as_ir_value(vi),
                    fx.as_ir_value(fx.Int32(dpp_ctrl)),
                    fx.as_ir_value(fx.Int32(0xF)),
                    fx.as_ir_value(fx.Int32(0xF)),
                    fx.as_ir_value(fx.Boolean(True)),
                ],
                [],
                [],
            )
        )

    def dpp_f32(val_f32, dpp_ctrl: int):
        vi = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(fx.Float32(val_f32))).result)
        r = dpp_i32(vi, dpp_ctrl)
        return fx.Float32(llvm.BitcastOp(T.f32, fx.as_ir_value(r)).result)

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

    def reduce32_sum_i32_dpp(val_i32, is_upper16):
        s = fx.Int32(val_i32) + dpp_i32(val_i32, 0xB1)
        s = s + dpp_i32(s, 0x4E)
        s = s + dpp_i32(s, 0x141)
        s = s + dpp_i32(s, 0x128)
        s = s + permlane16_swap_i32(s, is_upper16)
        return s

    def reduce64_sum_f32_dpp(val_f32, is_upper16, is_upper32):
        s = fx.Float32(val_f32) + dpp_f32(val_f32, 0xB1)
        s = s + dpp_f32(s, 0x4E)
        s = s + dpp_f32(s, 0x141)
        s = s + dpp_f32(s, 0x128)
        si = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(s)).result)
        s16 = fx.Float32(
            llvm.BitcastOp(
                T.f32, fx.as_ir_value(permlane16_swap_i32(si, is_upper16))
            ).result
        )
        s = s + s16
        si2 = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(s)).result)
        s32 = fx.Float32(
            llvm.BitcastOp(
                T.f32, fx.as_ir_value(permlane32_swap_i32(si2, is_upper32))
            ).result
        )
        return s + s32

    def reduce64_max_dpp(val_f32, is_upper16, is_upper32):
        m = maxnum_f32(val_f32, dpp_f32(val_f32, 0xB1))
        m = maxnum_f32(m, dpp_f32(m, 0x4E))
        m = maxnum_f32(m, dpp_f32(m, 0x141))
        m = maxnum_f32(m, dpp_f32(m, 0x128))
        mi = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(m)).result)
        m16 = fx.Float32(
            llvm.BitcastOp(
                T.f32, fx.as_ir_value(permlane16_swap_i32(mi, is_upper16))
            ).result
        )
        m = maxnum_f32(m, m16)
        mi2 = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(m)).result)
        m32 = fx.Float32(
            llvm.BitcastOp(
                T.f32, fx.as_ir_value(permlane32_swap_i32(mi2, is_upper32))
            ).result
        )
        return maxnum_f32(m, m32)

    def unpack_bf16_v4(v4_i32):
        """Unpack 4 packed BF16x2 dwords into 8 FP32 values."""
        i32, f32 = fx.Int32, fx.Float32
        vw = Vec(v4_i32)
        out = []
        for j in range_constexpr(4):
            w = i32(vw[j])
            out.append((w << i32(16)).bitcast(f32))
            out.append((w & i32(-65536)).bitcast(f32))
        return out

    def quantize_8_bf16_pk(pk_words, scale, inv):
        """Quantize 4 packed BF16x2 dwords (8 elements) -> (v2_i32 codes, i32 sum)."""
        i32, f32 = fx.Int32, fx.Float32
        vals = []
        for j in range_constexpr(4):
            w = i32(pk_words[j])
            vals.append((w << i32(16)).bitcast(f32))
            vals.append((w & i32(-65536)).bitcast(f32))
        words = []
        total = i32(0)
        for d in range_constexpr(2):
            word = i32(0)
            for j in range_constexpr(4):
                v = vals[4 * d + j]
                q = v * inv
                q = fma_f32(fma_f32(-q, scale, v), inv, q)
                q = roundeven_f32(q)
                q = minnum_f32(q, f32(127.0))
                qi = i32(maxnum_f32(q, f32(-127.0)))
                total = total + qi
                byte = qi if j == 3 else (qi & i32(255))
                word = word | (byte << i32(8 * j))
            words.append(word)
        return words[0], words[1], total

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        ir=ir,
        arith=arith,
        llvm=llvm,
        rocdl=rocdl,
        scf=scf,
        T=T,
        Vec=Vec,
        IndexType=IndexType,
        InsertionPoint=InsertionPoint,
        Type=Type,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_f32=buf_load_f32,
        buf_store_v4i32=buf_store_v4i32,
        buf_store_v2i32=buf_store_v2i32,
        buf_store_f32=buf_store_f32,
        lds_store_v2i32=lds_store_v2i32,
        lds_load_v4i32=lds_load_v4i32,
        lds_store_f32=lds_store_f32,
        lds_load_f32=lds_load_f32,
        fma_f32=fma_f32,
        rsq_f32=rsq_f32,
        fabs_f32=fabs_f32,
        maxnum_f32=maxnum_f32,
        minnum_f32=minnum_f32,
        roundeven_f32=roundeven_f32,
        exp2_f32=exp2_f32,
        pk_bf16=pk_bf16,
        dpp_i32=dpp_i32,
        reduce32_sum_i32_dpp=reduce32_sum_i32_dpp,
        reduce64_sum_f32_dpp=reduce64_sum_f32_dpp,
        reduce64_max_dpp=reduce64_max_dpp,
        unpack_bf16_v4=unpack_bf16_v4,
        quantize_8_bf16_pk=quantize_8_bf16_pk,
    )


# ===========================================================================
# Target A: Coalesced Multi-Row FlyDSL `_sandwich_quant` (`K = 6656`)
# ===========================================================================


@dataclass(frozen=True)
class SandwichQuantConfig:
    k: int = 6656
    mw_per_row: int = 1  # 1, 2, or 4 waves per row
    r_wg: int = 4  # 1, 2, 4, or 8 contiguous rows per WG (must divide 32)
    store_cpol: int = 0  # 0 = default cacheable, 2 = non-temporal (NT) for r_out/qx
    post_fp32: bool = False
    pre_fp32: bool = False

    @property
    def waves(self) -> int:
        return self.mw_per_row * self.r_wg

    @property
    def tag(self) -> str:
        cp = f"_nt{self.store_cpol}" if self.store_cpol else ""
        pt = (
            f"_pf{int(self.post_fp32)}{int(self.pre_fp32)}"
            if (self.post_fp32 or self.pre_fp32)
            else ""
        )
        return f"k{self.k}_mw{self.mw_per_row}_r{self.r_wg}{cp}{pt}"


SANDWICH_CONFIGS: dict[str, tuple[int, int, int]] = {
    # Design A1: 1 wave64/row (0 cross-wave reductions, 1 barrier total for r_wg>=2)
    "mw1_r1": (1, 1, 0),
    "mw1_r2": (1, 2, 0),
    "mw1_r4": (1, 4, 0),
    "mw1_r8": (1, 8, 0),
    "mw1_r4_nt": (1, 4, 2),
    "mw1_r8_nt": (1, 8, 2),
    # Design A3: 2 waves/row (<=88 VGPRs, 64B full-L2-sector coalesced at r_wg=4)
    "mw2_r1": (2, 1, 0),
    "mw2_r2": (2, 2, 0),
    "mw2_r4": (2, 4, 0),
    "mw2_r4_nt": (2, 4, 2),
    # Design A2: 4 waves/row (<=64 VGPRs, 4x more waves at M=16..512 MALL regime!)
    "mw4_r1": (4, 1, 0),
    "mw4_r2": (4, 2, 0),
    "mw4_r2_nt": (4, 2, 2),
}

_DEFAULT_SANDWICH_SPEC = (
    "16:mw4_r1;32:off;64:off;192:off;256:mw4_r1;"
    "384:mw4_r1;512:mw4_r1;640:mw4_r1;2048:mw2_r4_nt;8192:mw2_r4_nt"
)


@functools.cache
def build_sandwich_quant_gfx950(
    cfg: SandwichQuantConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    skip_plus_one: bool = False,
):
    """Build parameterized FlyDSL `_sandwich_quant` (`mw_per_row` x `r_wg`).

    Exact math matches `int4_quant_fusion._sandwich_quant(tiled=True)`:
      1. `s1 = rsqrt(sum(x^2)/K + post_eps)` (FP32)
      2. `val = fma(x * s1, post + 1.0, r)` (FP32), `r_out = bf16(val)`
      3. `s2 = rsqrt(sum(val^2)/K + pre_eps)` (FP32)
      4. `norm = f32(bf16(val * s2 * (pre + 1.0)))`
      5. `scale = f32(fp16(max(max(|norm|)/127, 2^-24)))`, `inv = 1 / scale`
      6. Tie-preserving INT8 `qx` + FP32-bit group-256 sums `sx` in 32-row tiled layout.
    """
    k = cfg.k
    mw = cfg.mw_per_row
    r_wg = cfg.r_wg
    assert k % GROUP == 0 and (k // GROUP) >= 1
    assert mw in (1, 2, 4) and r_wg in (1, 2, 4, 8)
    assert 32 % r_wg == 0
    waves = mw * r_wg
    assert waves <= 8
    threads = waves * 64
    groups = k // GROUP  # 26 for K=6656
    units = k // 16  # 416 for K=6656
    hw_per_row = (
        mw * 2
    )  # 2, 4, or 8 half-waves per row (each hw = 32 lanes = 1 group of 256!)
    turns = -(-groups // hw_per_row)  # 13 (mw=1), 7 (mw=2), 4 (mw=4)
    exact_groups = (turns * hw_per_row) == groups
    log2_r = int(math.log2(r_wg))
    use_lds_transpose = r_wg > 1
    use_cross_wave = mw > 1
    store_cpol = cfg.store_cpol

    # LDS layout:
    # [0 .. qx_lds_bytes)             : qx transpose (`units * (r_wg*16 + 16)` B, 0 bank
    # conflicts!)
    #   [qx_lds_bytes .. +sx_lds_bytes) : sx transpose (`groups * r_wg * 4` B)
    #   [red_off .. +red_bytes)         : cross-wave reductions (`3 * r_wg * mw * 4` B)
    lds_u_stride = r_wg * 16 + 16  # 48 (r2), 80 (r4), 144 (r8) -> 0 bank conflicts!
    qx_lds_bytes = (units * lds_u_stride) if use_lds_transpose else 0
    sx_lds_bytes = (groups * r_wg * 4) if use_lds_transpose else 0
    sx_lds_off = qx_lds_bytes
    red_off = (qx_lds_bytes + sx_lds_bytes + 15) & ~15
    red_slot_bytes = r_wg * mw * 4
    red_bytes = (3 * red_slot_bytes) if use_cross_wave else 0
    smem_bytes = max(16, red_off + red_bytes)
    assert smem_bytes <= 163840

    f = _fly()
    fx, Vec, _T = f.fx, f.Vec, f.T
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    mut = ("_RACE" if inject_race else "") + ("_BADPLUS1" if skip_plus_one else "")
    name = f"glimmer_mi355x_int4_swq_{cfg.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_x",
        "p_r",
        "p_post",
        "p_pre",
        "p_qx",
        "p_xs",
        "p_sx",
        "p_rout",
        "m_rows",
        "row_stride_x",
        "row_stride_r",
        "post_eps",
        "pre_eps",
        force=preload,
    )
    def kernel(
        p_x: fx.Int64,
        p_r: fx.Int64,
        p_post: fx.Int64,
        p_pre: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        p_rout: fx.Int64,
        m_rows: fx.Int32,
        row_stride_x: fx.Int32,
        row_stride_r: fx.Int32,
        post_eps: fx.Float32,
        pre_eps: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        l32 = tid & i32(31)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        if const_expr(mw == 1):
            r_local = wave
            w_in_row = i32(0)
            hw_in_row = lane.shrui(i32(5))
        else:
            r_local = f.uniform_i32(wave // i32(mw))
            w_in_row = f.uniform_i32(wave % i32(mw))
            hw_in_row = w_in_row * i32(2) + lane.shrui(i32(5))

        is_u16 = (lane & i32(16)) != i32(0)
        is_u32 = lane >= i32(32)
        is_u16_l32 = (l32 & i32(16)) != i32(0)

        wg = f.uniform_i32(fx.block_idx.x)
        row0 = f.uniform_i32(wg * i32(r_wg))
        tile = f.uniform_i32(row0.shrui(i32(5)))
        r0_in_tile = f.uniform_i32(row0 & i32(31))
        tile_left = f.uniform_i32(m_rows - tile * i32(32))
        rows_in_tile = f.uniform_i32((tile_left < i32(32)).select(tile_left, i32(32)))
        rem_wg = f.uniform_i32(rows_in_tile - r0_in_tile)
        r_live = f.uniform_i32((rem_wg < i32(r_wg)).select(rem_wg, i32(r_wg)))

        row = f.uniform_i32(row0 + r_local)
        row_ok = row < m_rows
        row_safe = f.uniform_i32(row_ok.select(row, i32(0)))

        # Per-row buffer resources (row is wave-uniform -> 0 2GiB overflow, strided X/R
        # safe!)
        x_bytes = f.uniform_i32(row_ok.select(i32(2 * k), i32(0)))
        x_rsrc = f.make_rsrc(p_x + i64(row_safe) * i64(row_stride_x) * i64(2), x_bytes)
        r_rsrc = f.make_rsrc(p_r + i64(row_safe) * i64(row_stride_r) * i64(2), x_bytes)
        rout_rsrc = f.make_rsrc(p_rout + i64(row_safe) * i64(2 * k), x_bytes)
        post_elem_b = 4 if cfg.post_fp32 else 2
        pre_elem_b = 4 if cfg.pre_fp32 else 2
        post_rsrc = f.make_rsrc(p_post, i32(post_elem_b * k))
        pre_rsrc = f.make_rsrc(p_pre, i32(pre_elem_b * k))
        qx_tile = f.make_rsrc(p_qx + i64(tile) * i64(32 * k), rows_in_tile * i32(k))
        sx_tile = f.make_rsrc(
            p_sx + i64(tile) * i64(32 * groups * 4),
            rows_in_tile * i32(groups * 4),
        )
        xs_rsrc = f.make_rsrc(p_xs, m_rows * i32(4))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)
        plus_one = f32(0.0) if const_expr(skip_plus_one) else f32(1.0)
        inv_k = f32(1.0 / float(k))

        def load_weight_8(w_rsrc, g_idx, is_fp32_w: bool):
            if const_expr(not is_fp32_w):
                if const_expr(exact_groups):
                    voff = g_idx * i32(512) + l32 * i32(16)
                else:
                    voff = (g_idx < i32(groups)).select(
                        g_idx * i32(512) + l32 * i32(16), oob
                    )
                return f.unpack_bf16_v4(f.buf_load_v4i32(w_rsrc, voff))
            else:
                if const_expr(exact_groups):
                    voff0 = g_idx * i32(1024) + l32 * i32(32)
                else:
                    voff0 = (g_idx < i32(groups)).select(
                        g_idx * i32(1024) + l32 * i32(32), oob
                    )
                v0 = Vec(f.buf_load_v4i32(w_rsrc, voff0))
                v1 = Vec(f.buf_load_v4i32(w_rsrc, voff0 + i32(16)))
                return [
                    i32(v0[0]).bitcast(f32),
                    i32(v0[1]).bitcast(f32),
                    i32(v0[2]).bitcast(f32),
                    i32(v0[3]).bitcast(f32),
                    i32(v1[0]).bitcast(f32),
                    i32(v1[1]).bitcast(f32),
                    i32(v1[2]).bitcast(f32),
                    i32(v1[3]).bitcast(f32),
                ]

        # Precompute per-turn group index and byte offset
        g_turns, voff_turns = [], []
        for t in range_constexpr(turns):
            gt = i32(t * hw_per_row) + hw_in_row
            g_turns.append(gt)
            if const_expr(exact_groups):
                voff_turns.append(gt * i32(512) + l32 * i32(16))
            else:
                voff_turns.append(
                    (gt < i32(groups)).select(gt * i32(512) + l32 * i32(16), oob)
                )

        # ---- Pass 1: Load all X turns + sum(x^2) ----
        x_raws = [
            f.buf_load_v4i32(x_rsrc, voff_turns[t]) for t in range_constexpr(turns)
        ]
        sx2_acc = [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
        for t in range_constexpr(turns):
            xv = f.unpack_bf16_v4(x_raws[t])
            for j in range_constexpr(8):
                sx2_acc[j & 3] = f.fma_f32(xv[j], xv[j], sx2_acc[j & 3])
        sx2 = f.reduce64_sum_f32_dpp(_tree_sum(sx2_acc), is_u16, is_u32)
        if const_expr(use_cross_wave):
            red0 = f.uniform_i32(smem + i32(red_off))
            if lane == i32(0):
                f.lds_store_f32(sx2, red0, (r_local * i32(mw) + w_in_row) * i32(4))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            sx2_all = [
                f.lds_load_f32(red0, (r_local * i32(mw) + i32(wi)) * i32(4))
                for wi in range_constexpr(mw)
            ]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            sx2 = _tree_sum(sx2_all)
        s1 = f.rsq_f32(f.fma_f32(sx2, inv_k, post_eps))

        # ---- Pass 2: Stream R + POST (prefetch 1 ahead), compute FP32 val, store R_OUT
        # ----
        val_turns = []
        sv2_acc = [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
        # Issue turn 0 of R and POST up front, then pipeline t+1 behind t!
        r_next = f.buf_load_v4i32(r_rsrc, voff_turns[0])
        p_next_raw = (
            None
            if const_expr(cfg.post_fp32)
            else f.buf_load_v4i32(post_rsrc, voff_turns[0])
        )
        for t in range_constexpr(turns):
            r_cur_raw = r_next
            if const_expr(cfg.post_fp32):
                pv = load_weight_8(post_rsrc, g_turns[t], True)
            else:
                p_cur_raw = p_next_raw
                if const_expr(t + 1 < turns):
                    r_next = f.buf_load_v4i32(r_rsrc, voff_turns[t + 1])
                    p_next_raw = f.buf_load_v4i32(post_rsrc, voff_turns[t + 1])
                pv = f.unpack_bf16_v4(p_cur_raw)
            if const_expr(cfg.post_fp32 and t + 1 < turns):
                r_next = f.buf_load_v4i32(r_rsrc, voff_turns[t + 1])
            xv = f.unpack_bf16_v4(x_raws[t])
            rv = f.unpack_bf16_v4(r_cur_raw)
            vt = []
            rout_pk = []
            for j in range_constexpr(4):
                v0 = f.fma_f32(xv[2 * j] * s1, pv[2 * j] + plus_one, rv[2 * j])
                v1 = f.fma_f32(
                    xv[2 * j + 1] * s1, pv[2 * j + 1] + plus_one, rv[2 * j + 1]
                )
                vt.append(v0)
                vt.append(v1)
                rout_pk.append(f.pk_bf16(v0, v1))
                sv2_acc[j] = f.fma_f32(v0, v0, f.fma_f32(v1, v1, sv2_acc[j]))
            val_turns.append(vt)
            # Hardware OOB buffer_store ignores oob voffset (for !exact_groups tail) and
            # 0-size rsrc!
            f.buf_store_v4i32(
                Vec.from_elements(rout_pk, i32),
                rout_rsrc,
                voff_turns[t],
                0,
                store_cpol,
            )

        sv2 = f.reduce64_sum_f32_dpp(_tree_sum(sv2_acc), is_u16, is_u32)
        if const_expr(use_cross_wave):
            red1 = f.uniform_i32(smem + i32(red_off + red_slot_bytes))
            if lane == i32(0):
                f.lds_store_f32(sv2, red1, (r_local * i32(mw) + w_in_row) * i32(4))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            sv2_all = [
                f.lds_load_f32(red1, (r_local * i32(mw) + i32(wi)) * i32(4))
                for wi in range_constexpr(mw)
            ]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            sv2 = _tree_sum(sv2_all)
        s2 = f.rsq_f32(f.fma_f32(sv2, inv_k, pre_eps))

        # ---- Pass 3: Stream PRE (prefetch 1 ahead), compute BF16-rounded norm_pk +
        # amax ----
        norm_pk_turns = []
        amax = f32(0.0)
        pre_next_raw = (
            None
            if const_expr(cfg.pre_fp32)
            else f.buf_load_v4i32(pre_rsrc, voff_turns[0])
        )
        for t in range_constexpr(turns):
            if const_expr(cfg.pre_fp32):
                qv = load_weight_8(pre_rsrc, g_turns[t], True)
            else:
                pre_cur_raw = pre_next_raw
                if const_expr(t + 1 < turns):
                    pre_next_raw = f.buf_load_v4i32(pre_rsrc, voff_turns[t + 1])
                qv = f.unpack_bf16_v4(pre_cur_raw)
            vt = val_turns[t]
            n_pk = []
            for j in range_constexpr(4):
                n0 = (vt[2 * j] * s2) * (qv[2 * j] + plus_one)
                n1 = (vt[2 * j + 1] * s2) * (qv[2 * j + 1] + plus_one)
                pk = f.pk_bf16(n0, n1)
                n_pk.append(pk)
                r0 = (pk << i32(16)).bitcast(f32)
                r1 = (pk & i32(-65536)).bitcast(f32)
                if const_expr(exact_groups):
                    amax = f.maxnum_f32(amax, f.fabs_f32(r0))
                    amax = f.maxnum_f32(amax, f.fabs_f32(r1))
                else:
                    ok_g = g_turns[t] < i32(groups)
                    amax = f.maxnum_f32(amax, ok_g.select(f.fabs_f32(r0), f32(0.0)))
                    amax = f.maxnum_f32(amax, ok_g.select(f.fabs_f32(r1), f32(0.0)))
            norm_pk_turns.append(n_pk)

        amax = f.reduce64_max_dpp(amax, is_u16, is_u32)
        if const_expr(use_cross_wave):
            red2 = f.uniform_i32(smem + i32(red_off + 2 * red_slot_bytes))
            if lane == i32(0):
                f.lds_store_f32(amax, red2, (r_local * i32(mw) + w_in_row) * i32(4))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            am_all = [
                f.lds_load_f32(red2, (r_local * i32(mw) + i32(wi)) * i32(4))
                for wi in range_constexpr(mw)
            ]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            amax = am_all[0]
            for wi in range_constexpr(1, mw):
                amax = f.maxnum_f32(amax, am_all[wi])

        scale3 = f32(fx.Float16(f.maxnum_f32(amax / f32(127.0), f32(_SCALE_FLOOR))))
        inv3 = f32(1.0) / scale3
        if (w_in_row == i32(0)) & (lane == i32(0)) & row_ok:
            f.buf_store_f32(scale3, xs_rsrc, row * i32(4))

        # ---- Pass 4: Quantize -> (Direct 16B DPP store for r_wg=1, OR Coalesced LDS
        # transpose!) ----
        if const_expr(not use_lds_transpose):
            # r_wg == 1: pack 2 neighbor lanes (2x8B -> 1x16B) via 1-cycle DPP quad_perm
            # 0xB1!
            is_even_l = (l32 & i32(1)) == i32(0)
            u_in_g = l32.shrui(i32(1))
            r_in_tile = f.uniform_i32(r0_in_tile)
            for t in range_constexpr(turns):
                gt = g_turns[t]
                w0, w1, tot = f.quantize_8_bf16_pk(norm_pk_turns[t], scale3, inv3)
                p0 = f.dpp_i32(w0, 0xB1)
                p1 = f.dpp_i32(w1, 0xB1)
                tot_g = f.reduce32_sum_i32_dpp(tot, is_u16_l32)
                u_abs = gt * i32(16) + u_in_g
                ok_g = (
                    (gt < i32(groups))
                    if const_expr(not exact_groups)
                    else fx.Boolean(True)
                )
                if is_even_l & ok_g & row_ok:
                    f.buf_store_v4i32(
                        Vec.from_elements([w0, w1, p0, p1], i32),
                        qx_tile,
                        (u_abs * rows_in_tile + r_in_tile) * i32(16),
                        0,
                        store_cpol,
                    )
                if (l32 == i32(0)) & ok_g & row_ok:
                    f.buf_store_f32(
                        f32(tot_g),
                        sx_tile,
                        (gt * rows_in_tile + r_in_tile) * i32(4),
                    )
        else:
            # r_wg in {2, 4, 8}: 0-bank-conflict LDS transpose -> 100% coalesced
            # 32B/64B/128B stores!
            u_in_g = l32.shrui(i32(1))
            sub8 = (l32 & i32(1)) * i32(8)
            lds_sx_base = f.uniform_i32(smem + i32(sx_lds_off))
            for t in range_constexpr(turns):
                gt = g_turns[t]
                w0, w1, tot = f.quantize_8_bf16_pk(norm_pk_turns[t], scale3, inv3)
                tot_g = f.reduce32_sum_i32_dpp(tot, is_u16_l32)
                ok_g = (
                    (gt < i32(groups))
                    if const_expr(not exact_groups)
                    else fx.Boolean(True)
                )
                if ok_g & row_ok:
                    u_abs = gt * i32(16) + u_in_g
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        smem + u_abs * i32(lds_u_stride) + r_local * i32(16) + sub8,
                    )
                    if l32 == i32(0):
                        f.lds_store_f32(
                            f32(tot_g),
                            lds_sx_base + (gt * i32(r_wg) + r_local) * i32(4),
                        )

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # Coalesced flush of `units * r_wg` 16-byte blocks:
            # Consecutive `r_wg` threads write `r_wg * 16 B` (32/64/128 B) contiguously!
            r_rel = tid & i32(r_wg - 1)
            u_tid0 = tid.shrui(i32(log2_r))
            u_step = threads // r_wg  # 64 * mw (64, 128, or 256)
            flush_iters = -(-units // u_step)
            r_rel_ok = r_rel < r_live
            r_dst = r0_in_tile + r_rel
            for fi in range_constexpr(flush_iters):
                u_cur = i32(fi * u_step) + u_tid0
                if const_expr((fi + 1) * u_step <= units):
                    if r_rel_ok:
                        v4 = f.lds_load_v4i32(
                            smem + u_cur * i32(lds_u_stride) + r_rel * i32(16)
                        )
                        f.buf_store_v4i32(
                            v4,
                            qx_tile,
                            (u_cur * rows_in_tile + r_dst) * i32(16),
                            0,
                            store_cpol,
                        )
                else:
                    if (u_cur < i32(units)) & r_rel_ok:
                        v4 = f.lds_load_v4i32(
                            smem + u_cur * i32(lds_u_stride) + r_rel * i32(16)
                        )
                        f.buf_store_v4i32(
                            v4,
                            qx_tile,
                            (u_cur * rows_in_tile + r_dst) * i32(16),
                            0,
                            store_cpol,
                        )

            # Coalesced flush of `groups * r_wg` sx floats (<= threads for K=6656!):
            sx_total = groups * r_wg
            sx_iters = -(-sx_total // threads)
            for si in range_constexpr(sx_iters):
                idx = i32(si * threads) + tid
                if idx < i32(sx_total):
                    g_s = idx.shrui(i32(log2_r))
                    r_s = idx & i32(r_wg - 1)
                    if r_s < r_live:
                        sv = f.lds_load_f32(lds_sx_base + idx * i32(4))
                        f.buf_store_f32(
                            sv,
                            sx_tile,
                            (g_s * rows_in_tile + r0_in_tile + r_s) * i32(4),
                        )

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_r: fx.Int64,
        p_post: fx.Int64,
        p_pre: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        p_rout: fx.Int64,
        m_rows: fx.Int32,
        row_stride_x: fx.Int32,
        row_stride_r: fx.Int32,
        post_eps: fx.Float32,
        pre_eps: fx.Float32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x=p_x,
            p_r=p_r,
            p_post=p_post,
            p_pre=p_pre,
            p_qx=p_qx,
            p_xs=p_xs,
            p_sx=p_sx,
            p_rout=p_rout,
            m_rows=m_rows,
            row_stride_x=row_stride_x,
            row_stride_r=row_stride_r,
            post_eps=post_eps,
            pre_eps=pre_eps,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@functools.cache
def _parse_bucket_spec(
    spec: str, valid_keys: frozenset[str]
) -> tuple[tuple[int, str], ...]:
    items: list[tuple[int, str]] = []
    for tok in (t.strip() for t in spec.split(";") if t.strip()):
        if ":" in tok:
            ms, cname = tok.split(":", 1)
            cname = cname.strip()
            low = cname.lower()
            if low in ("off", "inc", "none"):
                items.append((int(ms.strip()), "off"))
            elif cname in valid_keys:
                items.append((int(ms.strip()), cname))
        else:
            low = tok.lower()
            if low in ("off", "inc", "none"):
                items.append((1 << 30, "off"))
            elif tok in valid_keys:
                items.append((1 << 30, tok))
    items.sort(key=lambda kv: kv[0])
    return tuple(items)


def _pick_from_spec(
    m: int, spec: str, valid_keys: frozenset[str], fallback: str
) -> str | None:
    buckets = _parse_bucket_spec(spec, valid_keys)
    if not buckets:
        return fallback
    chosen = buckets[-1][1]
    for mb, cname in buckets:
        if m <= mb:
            chosen = cname
            break
    return None if chosen == "off" else chosen


_SANDWICH_KEYS = frozenset(SANDWICH_CONFIGS)


def select_sandwich_quant_name(m: int) -> str | None:
    spec = (
        os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_SPEC", "")
        or getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_SPEC", "")
        or _DEFAULT_SANDWICH_SPEC
    )
    return _pick_from_spec(m, spec, _SANDWICH_KEYS, "mw4_r1")


def sandwich_quant_gfx950(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    config_name: str | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    skip_plus_one: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Run coalesced FlyDSL `_sandwich_quant` (`tiled=True` Official INT4 layout)."""
    if x.data_ptr() % 4 or x.stride(-1) != 1 or x.stride(0) % 2:
        x = x.contiguous()
    if residual.data_ptr() % 4 or residual.stride(-1) != 1 or residual.stride(0) % 2:
        residual = residual.contiguous()
    if not post.is_contiguous() or post.data_ptr() % 4:
        post = post.contiguous()
    if not pre.is_contiguous() or pre.data_ptr() % 4:
        pre = pre.contiguous()

    m, k = x.shape
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.int32)
    r_out = x.new_empty((m, k), dtype=torch.bfloat16)
    if m == 0:
        return (qx, xs, sx), r_out

    cname = config_name or select_sandwich_quant_name(m)
    if cname is None:
        raise ValueError(f"sandwich_quant_gfx950 disabled by spec for M={m}")
    mw, r_wg, cpol = SANDWICH_CONFIGS[cname]
    cfg = SandwichQuantConfig(
        k=k,
        mw_per_row=mw,
        r_wg=r_wg,
        store_cpol=cpol,
        post_fp32=(post.dtype == torch.float32),
        pre_fp32=(pre.dtype == torch.float32),
    )
    use_pre = preload_enabled() if preload is None else preload
    launcher = build_sandwich_quant_gfx950(
        cfg,
        preload=use_pre,
        inject_race=inject_race,
        skip_plus_one=skip_plus_one,
    )
    grid_x = -(-m // r_wg)
    _run(
        launcher,
        x.data_ptr(),
        residual.data_ptr(),
        post.data_ptr(),
        pre.data_ptr(),
        qx.data_ptr(),
        xs.data_ptr(),
        sx.data_ptr(),
        r_out.data_ptr(),
        m,
        x.stride(0),
        residual.stride(0),
        float(post_eps),
        float(pre_eps),
        grid_x,
        device=x.device,
    )
    return (qx, xs, sx), r_out


# ===========================================================================
# Target D: LUT-Free Coalesced Multi-Row FlyDSL `gate_quant_k4096`
# ===========================================================================


@dataclass(frozen=True)
class GateQuantConfig:
    k: int = 4096
    mw_per_row: int = 1
    r_wg: int = 4
    store_cpol: int = 0

    @property
    def waves(self) -> int:
        return self.mw_per_row * self.r_wg

    @property
    def tag(self) -> str:
        cp = f"_nt{self.store_cpol}" if self.store_cpol else ""
        return f"k{self.k}_mw{self.mw_per_row}_r{self.r_wg}{cp}"


GATE_QUANT_CONFIGS: dict[str, tuple[int, int, int]] = {
    "mw1_r1": (1, 1, 0),
    "mw1_r2": (1, 2, 0),
    "mw1_r4": (1, 4, 0),
    "mw1_r8": (1, 8, 0),
    "mw1_r8_nt": (1, 8, 2),
    "mw2_r1": (2, 1, 0),
    "mw2_r2": (2, 2, 0),
    "mw2_r4": (2, 4, 0),
    "mw4_r1": (4, 1, 0),
    "mw4_r2": (4, 2, 0),
}

_DEFAULT_GATE_QUANT_SPEC = (
    "16:mw4_r1;32:mw4_r1;64:mw4_r1;192:mw4_r1;256:mw4_r1;"
    "384:mw4_r2;512:mw4_r2;640:mw2_r4;2048:mw2_r4;8192:mw1_r8_nt"
)


@functools.cache
def build_gate_quant_gfx950(
    cfg: GateQuantConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    skip_sigmoid: bool = False,
):
    """Build LUT-free coalesced multi-row FlyDSL `gate_quant` (`K = 4096`).

    Computes `bf16(x * bf16(sigmoid(gate)))` via pure-VALU exact BF16 sigmoid
    (`1 / (1 + exp2(-g * log2e))`, 0/65,282 BF16 diffs vs `torch.sigmoid`),
    eliminating 33.5M random LUT loads/layer, LDS atomics, and 4x-32x write amp!
    """
    k = cfg.k
    mw = cfg.mw_per_row
    r_wg = cfg.r_wg
    assert k % GROUP == 0
    assert mw in (1, 2, 4) and r_wg in (1, 2, 4, 8) and 32 % r_wg == 0
    waves = mw * r_wg
    assert waves <= 8
    threads = waves * 64
    groups = k // GROUP  # 16 for K=4096
    units = k // 16  # 256 for K=4096
    hw_per_row = mw * 2
    turns = -(
        -groups // hw_per_row
    )  # 8 (mw=1), 4 (mw=2), 2 (mw=4) — ALL EXACT for K=4096!
    exact_groups = (turns * hw_per_row) == groups
    log2_r = int(math.log2(r_wg))
    use_lds_transpose = r_wg > 1
    use_cross_wave = mw > 1
    store_cpol = cfg.store_cpol

    lds_u_stride = r_wg * 16 + 16
    qx_lds_bytes = (units * lds_u_stride) if use_lds_transpose else 0
    sx_lds_bytes = (groups * r_wg * 4) if use_lds_transpose else 0
    sx_lds_off = qx_lds_bytes
    red_off = (qx_lds_bytes + sx_lds_bytes + 15) & ~15
    red_bytes = (r_wg * mw * 4) if use_cross_wave else 0
    smem_bytes = max(16, red_off + red_bytes)
    assert smem_bytes <= 163840

    f = _fly()
    fx, Vec, _T = f.fx, f.Vec, f.T
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    mut = ("_RACE" if inject_race else "") + ("_NOSIG" if skip_sigmoid else "")
    name = f"glimmer_mi355x_int4_gq_{cfg.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_x",
        "p_gate",
        "p_qx",
        "p_xs",
        "p_sx",
        "m_rows",
        "gate_stride",
        force=preload,
    )
    def kernel(
        p_x: fx.Int64,
        p_gate: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
        gate_stride: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        l32 = tid & i32(31)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        if const_expr(mw == 1):
            r_local = wave
            w_in_row = i32(0)
            hw_in_row = lane.shrui(i32(5))
        else:
            r_local = f.uniform_i32(wave // i32(mw))
            w_in_row = f.uniform_i32(wave % i32(mw))
            hw_in_row = w_in_row * i32(2) + lane.shrui(i32(5))

        is_u16 = (lane & i32(16)) != i32(0)
        is_u32 = lane >= i32(32)
        is_u16_l32 = (l32 & i32(16)) != i32(0)

        wg = f.uniform_i32(fx.block_idx.x)
        row0 = f.uniform_i32(wg * i32(r_wg))
        tile = f.uniform_i32(row0.shrui(i32(5)))
        r0_in_tile = f.uniform_i32(row0 & i32(31))
        tile_left = f.uniform_i32(m_rows - tile * i32(32))
        rows_in_tile = f.uniform_i32((tile_left < i32(32)).select(tile_left, i32(32)))
        rem_wg = f.uniform_i32(rows_in_tile - r0_in_tile)
        r_live = f.uniform_i32((rem_wg < i32(r_wg)).select(rem_wg, i32(r_wg)))

        row = f.uniform_i32(row0 + r_local)
        row_ok = row < m_rows
        row_safe = f.uniform_i32(row_ok.select(row, i32(0)))

        x_bytes = f.uniform_i32(row_ok.select(i32(2 * k), i32(0)))
        x_rsrc = f.make_rsrc(p_x + i64(row_safe) * i64(2 * k), x_bytes)
        g_rsrc = f.make_rsrc(
            p_gate + i64(row_safe) * i64(gate_stride) * i64(2), x_bytes
        )
        qx_tile = f.make_rsrc(p_qx + i64(tile) * i64(32 * k), rows_in_tile * i32(k))
        sx_tile = f.make_rsrc(
            p_sx + i64(tile) * i64(32 * groups * 4),
            rows_in_tile * i32(groups * 4),
        )
        xs_rsrc = f.make_rsrc(p_xs, m_rows * i32(4))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)
        neg_log2e = f32(-_LOG2E)

        g_turns, voff_turns = [], []
        for t in range_constexpr(turns):
            gt = i32(t * hw_per_row) + hw_in_row
            g_turns.append(gt)
            if const_expr(exact_groups):
                voff_turns.append(gt * i32(512) + l32 * i32(16))
            else:
                voff_turns.append(
                    (gt < i32(groups)).select(gt * i32(512) + l32 * i32(16), oob)
                )

        # Issue all X and Gate loads up front (small: 2..8 turns -> hides HBM latency!)
        x_raws = [
            f.buf_load_v4i32(x_rsrc, voff_turns[t]) for t in range_constexpr(turns)
        ]
        g_raws = [
            f.buf_load_v4i32(g_rsrc, voff_turns[t]) for t in range_constexpr(turns)
        ]

        def sig_bf16_pair(ga, gb):
            if const_expr(skip_sigmoid):
                return f32(1.0), f32(1.0)
            sa = f32(1.0) / (f32(1.0) + f.exp2_f32(ga * neg_log2e))
            sb = f32(1.0) / (f32(1.0) + f.exp2_f32(gb * neg_log2e))
            pk = f.pk_bf16(sa, sb)
            return (pk << i32(16)).bitcast(f32), (pk & i32(-65536)).bitcast(f32)

        val_pk_turns = []
        amax = f32(0.0)
        for t in range_constexpr(turns):
            xv = f.unpack_bf16_v4(x_raws[t])
            gv = f.unpack_bf16_v4(g_raws[t])
            vp = []
            for j in range_constexpr(4):
                w0, w1 = sig_bf16_pair(gv[2 * j], gv[2 * j + 1])
                pk = f.pk_bf16(xv[2 * j] * w0, xv[2 * j + 1] * w1)
                vp.append(pk)
                r0 = (pk << i32(16)).bitcast(f32)
                r1 = (pk & i32(-65536)).bitcast(f32)
                if const_expr(exact_groups):
                    amax = f.maxnum_f32(amax, f.fabs_f32(r0))
                    amax = f.maxnum_f32(amax, f.fabs_f32(r1))
                else:
                    ok_g = g_turns[t] < i32(groups)
                    amax = f.maxnum_f32(amax, ok_g.select(f.fabs_f32(r0), f32(0.0)))
                    amax = f.maxnum_f32(amax, ok_g.select(f.fabs_f32(r1), f32(0.0)))
            val_pk_turns.append(vp)

        amax = f.reduce64_max_dpp(amax, is_u16, is_u32)
        if const_expr(use_cross_wave):
            red0 = f.uniform_i32(smem + i32(red_off))
            if lane == i32(0):
                f.lds_store_f32(amax, red0, (r_local * i32(mw) + w_in_row) * i32(4))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            am_all = [
                f.lds_load_f32(red0, (r_local * i32(mw) + i32(wi)) * i32(4))
                for wi in range_constexpr(mw)
            ]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            amax = am_all[0]
            for wi in range_constexpr(1, mw):
                amax = f.maxnum_f32(amax, am_all[wi])

        scale = f32(fx.Float16(f.maxnum_f32(amax / f32(127.0), f32(_SCALE_FLOOR))))
        inv = f32(1.0) / scale
        if (w_in_row == i32(0)) & (lane == i32(0)) & row_ok:
            f.buf_store_f32(scale, xs_rsrc, row * i32(4))

        if const_expr(not use_lds_transpose):
            is_even_l = (l32 & i32(1)) == i32(0)
            u_in_g = l32.shrui(i32(1))
            r_in_tile = f.uniform_i32(r0_in_tile)
            for t in range_constexpr(turns):
                gt = g_turns[t]
                w0, w1, tot = f.quantize_8_bf16_pk(val_pk_turns[t], scale, inv)
                p0 = f.dpp_i32(w0, 0xB1)
                p1 = f.dpp_i32(w1, 0xB1)
                tot_g = f.reduce32_sum_i32_dpp(tot, is_u16_l32)
                u_abs = gt * i32(16) + u_in_g
                ok_g = (
                    (gt < i32(groups))
                    if const_expr(not exact_groups)
                    else fx.Boolean(True)
                )
                if is_even_l & ok_g & row_ok:
                    f.buf_store_v4i32(
                        Vec.from_elements([w0, w1, p0, p1], i32),
                        qx_tile,
                        (u_abs * rows_in_tile + r_in_tile) * i32(16),
                        0,
                        store_cpol,
                    )
                if (l32 == i32(0)) & ok_g & row_ok:
                    f.buf_store_f32(
                        f32(tot_g),
                        sx_tile,
                        (gt * rows_in_tile + r_in_tile) * i32(4),
                    )
        else:
            u_in_g = l32.shrui(i32(1))
            sub8 = (l32 & i32(1)) * i32(8)
            lds_sx_base = f.uniform_i32(smem + i32(sx_lds_off))
            for t in range_constexpr(turns):
                gt = g_turns[t]
                w0, w1, tot = f.quantize_8_bf16_pk(val_pk_turns[t], scale, inv)
                tot_g = f.reduce32_sum_i32_dpp(tot, is_u16_l32)
                ok_g = (
                    (gt < i32(groups))
                    if const_expr(not exact_groups)
                    else fx.Boolean(True)
                )
                if ok_g & row_ok:
                    u_abs = gt * i32(16) + u_in_g
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        smem + u_abs * i32(lds_u_stride) + r_local * i32(16) + sub8,
                    )
                    if l32 == i32(0):
                        f.lds_store_f32(
                            f32(tot_g),
                            lds_sx_base + (gt * i32(r_wg) + r_local) * i32(4),
                        )

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            r_rel = tid & i32(r_wg - 1)
            u_tid0 = tid.shrui(i32(log2_r))
            u_step = threads // r_wg
            flush_iters = -(-units // u_step)
            r_rel_ok = r_rel < r_live
            r_dst = r0_in_tile + r_rel
            for fi in range_constexpr(flush_iters):
                u_cur = i32(fi * u_step) + u_tid0
                if const_expr((fi + 1) * u_step <= units):
                    if r_rel_ok:
                        v4 = f.lds_load_v4i32(
                            smem + u_cur * i32(lds_u_stride) + r_rel * i32(16)
                        )
                        f.buf_store_v4i32(
                            v4,
                            qx_tile,
                            (u_cur * rows_in_tile + r_dst) * i32(16),
                            0,
                            store_cpol,
                        )
                else:
                    if (u_cur < i32(units)) & r_rel_ok:
                        v4 = f.lds_load_v4i32(
                            smem + u_cur * i32(lds_u_stride) + r_rel * i32(16)
                        )
                        f.buf_store_v4i32(
                            v4,
                            qx_tile,
                            (u_cur * rows_in_tile + r_dst) * i32(16),
                            0,
                            store_cpol,
                        )

            sx_total = groups * r_wg
            sx_iters = -(-sx_total // threads)
            for si in range_constexpr(sx_iters):
                idx = i32(si * threads) + tid
                if idx < i32(sx_total):
                    g_s = idx.shrui(i32(log2_r))
                    r_s = idx & i32(r_wg - 1)
                    if r_s < r_live:
                        sv = f.lds_load_f32(lds_sx_base + idx * i32(4))
                        f.buf_store_f32(
                            sv,
                            sx_tile,
                            (g_s * rows_in_tile + r0_in_tile + r_s) * i32(4),
                        )

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_gate: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
        gate_stride: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x=p_x,
            p_gate=p_gate,
            p_qx=p_qx,
            p_xs=p_xs,
            p_sx=p_sx,
            m_rows=m_rows,
            gate_stride=gate_stride,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


_GATE_QUANT_KEYS = frozenset(GATE_QUANT_CONFIGS)


def select_gate_quant_name(m: int) -> str | None:
    spec = (
        os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_SPEC", "")
        or getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_SPEC", "")
        or _DEFAULT_GATE_QUANT_SPEC
    )
    return _pick_from_spec(m, spec, _GATE_QUANT_KEYS, "mw4_r2")


def gate_quant_gfx950(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    config_name: str | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    skip_sigmoid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run LUT-free gate quantization for the tiled INT4 layout."""
    if x.data_ptr() % 4 or not x.is_contiguous():
        x = x.contiguous()
    if gate.data_ptr() % 4 or gate.stride(-1) != 1 or gate.stride(0) % 2:
        gate = gate.contiguous()
    m, k = x.shape
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.int32)
    if m == 0:
        return qx, xs, sx

    cname = config_name or select_gate_quant_name(m)
    if cname is None:
        raise ValueError(f"gate_quant_gfx950 disabled by spec for M={m}")
    mw, r_wg, cpol = GATE_QUANT_CONFIGS[cname]
    cfg = GateQuantConfig(k=k, mw_per_row=mw, r_wg=r_wg, store_cpol=cpol)
    use_pre = preload_enabled() if preload is None else preload
    launcher = build_gate_quant_gfx950(
        cfg, preload=use_pre, inject_race=inject_race, skip_sigmoid=skip_sigmoid
    )
    grid_x = -(-m // r_wg)
    _run(
        launcher,
        x.data_ptr(),
        gate.data_ptr(),
        qx.data_ptr(),
        xs.data_ptr(),
        sx.data_ptr(),
        m,
        gate.stride(0),
        grid_x,
        device=x.device,
    )
    return qx, xs, sx


# ===========================================================================
# Target C: Sub-Tile Double-Buffered Coalesced `peak_quant_v3` (`K = 19968`)
# ===========================================================================


PEAK_QUANT_V3_CONFIGS: dict[str, tuple[int, int, int]] = {
    # (r_sub, k_chunks, store_cpol)
    "r8_c6": (8, 6, 0),
    "r8_c13": (8, 13, 0),
    "r8_c26": (8, 26, 0),
    "r8_c3": (8, 3, 0),
    "r8_c3_nt": (8, 3, 2),
    "r8_c13_nt": (8, 13, 2),
    "r16_c6": (16, 6, 0),
    "r16_c13": (16, 13, 0),
    "r16_c3": (16, 3, 0),
    "r32_c3": (32, 3, 0),
    "r32_c13": (32, 13, 0),
}

_DEFAULT_PEAK_QUANT_V3_SPEC = (
    "16:r8_c26;32:r8_c26;64:r8_c26;192:r8_c26;256:r8_c26;"
    "384:r8_c13;512:r8_c13_nt;640:r8_c13;2048:r8_c3_nt;8192:r32_c3;9137:r8_c13"
)


@functools.cache
def build_peak_quant_v3_gfx950(
    k: int,
    peak_tiles: int,
    r_sub: int,
    k_chunks: int,
    store_cpol: int = 0,
    *,
    preload: bool = False,
    inject_race: bool = False,
    skip_scale: bool = False,
):
    """4-wave sub-tile (`r_sub in {8, 16, 32}`) double-buffered coalesced
    `peak_quant_v3`.

    Fixes BOTH bottlenecks of `peak_quant_highm_v2` at Mid-M (`M=256..640`) & High-M
    (`8K`):
      1. Sub-tile row splitting (`r_sub = 8`) increases WG count 4x (`208 -> 832` WGs at
         M=512, `156 -> 624` at M=384, `104 -> 416` at M=256) so ALL 256 CUs stay busy,
         while keeping 100% coalesced `8 x 16B = 128B` FULL CACHE-LINE `qx` writes!
      2. Double-buffered 2-group-fused LDS (`g_step = 2` for `r_sub = 8` when
         `g_per_chunk`
         is even) cuts barriers 4x (`1` barrier per 2 groups vs `2` barriers per 1
         group!).
    Bit-for-bit identical (`diff_bytes == 0`) to `peak_quant_highm_v2` & `act_quant`!
    """
    assert k % GROUP == 0
    groups = k // GROUP
    assert groups % k_chunks == 0
    assert r_sub in (8, 16, 32)
    g_per_chunk = groups // k_chunks
    rows_per_hw = r_sub // 8  # 1 (r_sub=8), 2 (r_sub=16), 4 (r_sub=32)
    rows_per_wave = r_sub // 4  # 2, 4, or 8
    g_step = 2 if (r_sub == 8 and g_per_chunk % 2 == 0) else 1
    assert g_per_chunk % g_step == 0
    n_steps = g_per_chunk // g_step
    use_dbuf = n_steps > 1
    n_slots = 2 if use_dbuf else 1
    log2_r = int(math.log2(r_sub))

    vec4_peaks = peak_tiles % 4 == 0
    peak_iters = -(-(peak_tiles // 4) // 64) if vec4_peaks else -(-peak_tiles // 64)

    threads = 256
    units_per_step = 16 * g_step  # 32 (g_step=2) or 16 (g_step=1)
    lds_u_stride = (
        r_sub * 16 + 16
    )  # 144 (r8), 272 (r16), 528 (r32) -> 0 bank conflicts!
    slot_q_bytes = units_per_step * lds_u_stride
    slot_sx_bytes = g_step * r_sub * 4
    slot_bytes = (slot_q_bytes + slot_sx_bytes + 15) & ~15
    lds_scale_off = n_slots * slot_bytes
    lds_inv_off = lds_scale_off + r_sub * 4
    smem_bytes = (lds_inv_off + r_sub * 4 + 15) & ~15
    assert smem_bytes <= 163840

    f = _fly()
    fx, Vec, T, arith, scf = f.fx, f.Vec, f.T, f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    cp = f"_nt{store_cpol}" if store_cpol else ""
    mut = ("_RACE" if inject_race else "") + ("_BADSC" if skip_scale else "")
    name = f"glimmer_mi355x_int4_pqv3_k{k}_t{peak_tiles}_r{r_sub}_c{k_chunks}{cp}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first("p_h", "p_peaks", "p_qx", "p_xs", "p_sx", "m_rows", force=preload)
    def kernel(
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        hw = tid.shrui(i32(5))  # 0..7
        l32 = tid & i32(31)
        is_u16 = (lane & i32(16)) != i32(0)
        is_u32 = lane >= i32(32)
        is_u16_l32 = (l32 & i32(16)) != i32(0)

        sub_tile = f.uniform_i32(fx.block_idx.x)
        chunk = f.uniform_i32(fx.block_idx.y)
        row0 = f.uniform_i32(sub_tile * i32(r_sub))
        tile = f.uniform_i32(row0.shrui(i32(5)))
        r0_in_tile = f.uniform_i32(row0 & i32(31))
        tile_left = f.uniform_i32(m_rows - tile * i32(32))
        rows_in_tile = f.uniform_i32((tile_left < i32(32)).select(tile_left, i32(32)))
        rem_sub = f.uniform_i32(rows_in_tile - r0_in_tile)
        r_live = f.uniform_i32((rem_sub < i32(r_sub)).select(rem_sub, i32(r_sub)))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_scale = f.uniform_i32(smem + i32(lds_scale_off))
        lds_inv = f.uniform_i32(smem + i32(lds_inv_off))

        xs_buf = f.make_rsrc(p_xs, m_rows * i32(4))
        h_sub = f.make_rsrc(p_h + i64(row0) * i64(2 * k), r_live * i32(2 * k))
        qx_tile = f.make_rsrc(p_qx + i64(tile) * i64(32 * k), rows_in_tile * i32(k))
        sx_tile = f.make_rsrc(
            p_sx + i64(tile) * i64(32 * groups * 4),
            rows_in_tile * i32(groups * 4),
        )

        # Phase 1: 4 waves reduce `peaks` for `r_sub` rows (`rows_per_wave` = 2/4/8
        # rows/wave)
        for ri in range_constexpr(rows_per_wave):
            r_cur = f.uniform_i32(wave * i32(rows_per_wave) + i32(ri))
            if_r = scf.IfOp(fx.as_ir_value(r_cur < r_live), [], has_else=False)
            with f.InsertionPoint(if_r.then_block):
                row_g = f.uniform_i32(row0 + r_cur)
                peaks_row = f.make_rsrc(
                    p_peaks + i64(row_g) * i64(peak_tiles * 4),
                    i32(peak_tiles * 4),
                )
                peak = f32(0.0)
                if const_expr(vec4_peaks):
                    for it in range_constexpr(peak_iters):
                        v = Vec(
                            f.buf_load_v4i32(peaks_row, (i32(it * 64) + lane) * i32(16))
                        )
                        for j in range_constexpr(4):
                            peak = f.maxnum_f32(peak, i32(v[j]).bitcast(f32))
                else:
                    for it in range_constexpr(peak_iters):
                        w = f.buf_load_f32(peaks_row, (i32(it * 64) + lane) * i32(4))
                        peak = f.maxnum_f32(peak, w)
                peak = f.reduce64_max_dpp(peak, is_u16, is_u32)
                if const_expr(skip_scale):
                    scale = f32(1.0)
                else:
                    scale = f.maxnum_f32(peak / f32(127.0), f32(_SCALE_FLOOR))
                    scale = f32(fx.Float16(scale))
                inv = f32(1.0) / scale
                if lane == i32(0):
                    f.lds_store_f32(scale, lds_scale, r_cur * i32(4))
                    f.lds_store_f32(inv, lds_inv, r_cur * i32(4))
                    if chunk == i32(0):
                        f.buf_store_f32(scale, xs_buf, row_g * i32(4))
                scf.YieldOp([])

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        # Preload each half-wave's `rows_per_hw` (scale, inv) ONCE into VGPRs!
        sc_rows, inv_rows = [], []
        for ri in range_constexpr(rows_per_hw):
            r_cur = i32(ri * 8) + hw
            r_cl = (r_cur < r_live).select(r_cur, i32(0))
            sc_rows.append(f.lds_load_f32(lds_scale, r_cl * i32(4)))
            inv_rows.append(f.lds_load_f32(lds_inv, r_cl * i32(4)))
        fx.rocdl.s_waitcnt(lgkmcnt=0)

        u_wr = l32.shrui(i32(1))
        sub_wr = (l32 & i32(1)) * i32(8)
        r_rd = tid & i32(r_sub - 1)
        u_rd0 = tid.shrui(i32(log2_r))
        u_rd_step = threads // r_sub  # 32 (r8), 16 (r16), 8 (r32)
        rd_iters = -(-units_per_step // u_rd_step)  # 1 (r8,g1/g2 or r16,g1), 2 (r32,g1)
        exact_rd = (rd_iters * u_rd_step) == units_per_step
        oob = i32(_OOB_SENTINEL)
        g0 = f.uniform_i32(chunk * i32(g_per_chunk))

        # Phase 2: Double-buffered loop (ZERO trailing barrier between steps!)
        idx_ty = f.IndexType.get()
        loop = scf.ForOp(
            arith.ConstantOp(idx_ty, 0).result,
            arith.ConstantOp(idx_ty, n_steps).result,
            arith.ConstantOp(idx_ty, 1).result,
            [],
        )
        with f.InsertionPoint(loop.body):
            si = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
            slot_off = (
                f.uniform_i32((si & i32(1)) * i32(slot_bytes))
                if const_expr(use_dbuf)
                else i32(0)
            )
            slot_base = f.uniform_i32(smem + slot_off)
            slot_sx = f.uniform_i32(slot_base + i32(slot_q_bytes))
            g_base = f.uniform_i32(g0 + si * i32(g_step))

            # Issue all `g_step * rows_per_hw` coalesced `h` loads back-to-back!
            h_loads = []
            for gs in range_constexpr(g_step):
                g_col_b = f.uniform_i32((g_base + i32(gs)) * i32(512))
                for ri in range_constexpr(rows_per_hw):
                    r_cur = i32(ri * 8) + hw
                    voff = (r_cur < r_live).select(
                        r_cur * i32(2 * k) + l32 * i32(16), oob
                    )
                    h_loads.append(f.buf_load_v4i32(h_sub, voff, g_col_b))

            idx_l = 0
            for gs in range_constexpr(g_step):
                u_off_g = i32(gs * 16)
                for ri in range_constexpr(rows_per_hw):
                    r_cur = i32(ri * 8) + hw
                    h_v4 = h_loads[idx_l]
                    idx_l += 1
                    w0, w1, tot = f.quantize_8_bf16_pk(
                        Vec(h_v4), sc_rows[ri], inv_rows[ri]
                    )
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        slot_base
                        + (u_off_g + u_wr) * i32(lds_u_stride)
                        + r_cur * i32(16)
                        + sub_wr,
                    )
                    tot_g = f.reduce32_sum_i32_dpp(tot, is_u16_l32)
                    if l32 == i32(0):
                        f.lds_store_f32(
                            f32(tot_g),
                            slot_sx + (i32(gs * r_sub) + r_cur) * i32(4),
                        )

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # Coalesced `r_sub * 16B` (128B/256B/512B!) `qx_tile` stores + `sx_tile`!
            r_dst = r0_in_tile + r_rd
            for ri in range_constexpr(rd_iters):
                u_rel = i32(ri * u_rd_step) + u_rd0
                if const_expr(exact_rd):
                    if r_rd < r_live:
                        q_v4 = f.lds_load_v4i32(
                            slot_base + u_rel * i32(lds_u_stride) + r_rd * i32(16)
                        )
                        u_abs = g_base * i32(16) + u_rel
                        f.buf_store_v4i32(
                            q_v4,
                            qx_tile,
                            (u_abs * rows_in_tile + r_dst) * i32(16),
                            0,
                            store_cpol,
                        )
                else:
                    if (u_rel < i32(units_per_step)) & (r_rd < r_live):
                        q_v4 = f.lds_load_v4i32(
                            slot_base + u_rel * i32(lds_u_stride) + r_rd * i32(16)
                        )
                        u_abs = g_base * i32(16) + u_rel
                        f.buf_store_v4i32(
                            q_v4,
                            qx_tile,
                            (u_abs * rows_in_tile + r_dst) * i32(16),
                            0,
                            store_cpol,
                        )
            sx_cnt = g_step * r_sub
            if tid < i32(sx_cnt):
                gs_idx = tid.shrui(i32(log2_r))
                rs_idx = tid & i32(r_sub - 1)
                if rs_idx < r_live:
                    sv = f.lds_load_f32(slot_sx + tid * i32(4))
                    f.buf_store_f32(
                        sv,
                        sx_tile,
                        ((g_base + gs_idx) * rows_in_tile + r0_in_tile + rs_idx)
                        * i32(4),
                    )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            scf.YieldOp([])

    @f.flyc.jit
    def launch(
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
        m_sub_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_h=p_h,
            p_peaks=p_peaks,
            p_qx=p_qx,
            p_xs=p_xs,
            p_sx=p_sx,
            m_rows=m_rows,
        ).launch(grid=(m_sub_tiles, k_chunks, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


_PEAK_QUANT_V3_KEYS = frozenset(PEAK_QUANT_V3_CONFIGS)


def select_peak_quant_v3_name(m: int) -> str | None:
    spec = (
        os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3_SPEC", "")
        or getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3_SPEC", "")
        or _DEFAULT_PEAK_QUANT_V3_SPEC
    )
    return _pick_from_spec(m, spec, _PEAK_QUANT_V3_KEYS, "r8_c13")


def peak_quant_v3_gfx950(
    h: torch.Tensor,
    peaks: torch.Tensor,
    *,
    config_name: str | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    skip_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run sub-tile double-buffered coalesced `peak_quant_v3` (bit-exact with v2!)."""
    m, k = h.shape
    n_peaks = peaks.shape[1]
    groups = k // GROUP
    out_qx = h.new_empty((m, k), dtype=torch.int8)
    out_xs = h.new_empty((m,), dtype=torch.float32)
    out_sx = h.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return out_qx, out_xs, out_sx
    cname = config_name or select_peak_quant_v3_name(m)
    if cname is None:
        raise ValueError(f"peak_quant_v3_gfx950 disabled by spec for M={m}")
    r_sub, k_chunks, store_cpol = PEAK_QUANT_V3_CONFIGS[cname]
    if groups % k_chunks != 0:
        # Fallback cleanly for synthetic non-19968 K shapes in tests
        for kc in (k_chunks, 13, 6, 3, 2, 1):
            if groups % kc == 0:
                k_chunks = kc
                break
    use_pre = preload_enabled() if preload is None else preload
    pq = build_peak_quant_v3_gfx950(
        k,
        n_peaks,
        r_sub,
        k_chunks,
        store_cpol,
        preload=use_pre,
        inject_race=inject_race,
        skip_scale=skip_scale,
    )
    m_sub_tiles = -(-m // r_sub)
    _run(
        pq,
        h.data_ptr(),
        peaks.data_ptr(),
        out_qx.data_ptr(),
        out_xs.data_ptr(),
        out_sx.data_ptr(),
        m,
        m_sub_tiles,
        device=h.device,
    )
    return out_qx, out_xs, out_sx


# ===========================================================================
# Pre-Capture Warmup (Zero Late JIT in Serving!)
# ===========================================================================


def warm_up_int4_quant_gfx950(device: torch.device) -> None:
    """Precompile every active FlyDSL quant specialization before HIP graph capture."""
    use_pre = preload_enabled()
    sample_ms = (1, 16, 32, 64, 192, 256, 384, 512, 640, 2048, 8192, 9137)

    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_FLYDSL:
        seen_sw: set[str] = set()
        x = torch.zeros((16, 6656), dtype=torch.bfloat16, device=device)
        r = torch.zeros((16, 6656), dtype=torch.bfloat16, device=device)
        w_bf16 = torch.zeros((6656,), dtype=torch.bfloat16, device=device)
        w_fp32 = torch.zeros((6656,), dtype=torch.float32, device=device)
        for m in sample_ms:
            cname = select_sandwich_quant_name(m)
            if cname is None or cname in seen_sw:
                continue
            seen_sw.add(cname)
            sandwich_quant_gfx950(
                x, r, w_bf16, w_bf16, 1e-6, 1e-6, config_name=cname, preload=use_pre
            )
            sandwich_quant_gfx950(
                x, r, w_fp32, w_fp32, 1e-6, 1e-6, config_name=cname, preload=use_pre
            )

    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_FLYDSL:
        seen_gq: set[str] = set()
        x = torch.zeros((16, 4096), dtype=torch.bfloat16, device=device)
        g = torch.zeros((16, 4096), dtype=torch.bfloat16, device=device)
        for m in sample_ms:
            cname = select_gate_quant_name(m)
            if cname is None or cname in seen_gq:
                continue
            seen_gq.add(cname)
            gate_quant_gfx950(x, g, config_name=cname, preload=use_pre)

    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3:
        seen_pq: set[str] = set()
        h = torch.zeros((16, 19968), dtype=torch.bfloat16, device=device)
        for m in sample_ms:
            cname = select_peak_quant_v3_name(m)
            if cname is None or cname in seen_pq:
                continue
            seen_pq.add(cname)
            for pt in (156, 312, 624):
                p = torch.zeros((16, pt), dtype=torch.float32, device=device)
                peak_quant_v3_gfx950(h, p, config_name=cname, preload=use_pre)
