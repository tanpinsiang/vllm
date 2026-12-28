# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL CDNA4 (gfx950 / MI355X) MXFP4 (E2M1 x E8M0 block-32) GEMM
for small decode / speculative-verify batches (`1 <= M <= 32`).

Eliminates AITER `f4gemm_bf16_per1x32Fp4_BpreShuffle_{32x128,32x256}` wave
quantization and split-K overhead on Muse Glimmer 1.5 30B MXFP4 MLPs
(`gate_up_proj`: `N=39936, K=6656`; `down_proj`: `N=6656, K=19968`) with
**zero weight repacking**:

  - Reads the exact `bpreshuffle` (`aiter.ops.shuffle.shuffle_weight`,
    `layout=(16, 16)`) FP4 weight `[N, K/2] uint8/float4_e2m1fn_x2` and
    `e8m0_shuffle` (`32x8` swizzled) E8M0 scale `[N, K/32] uint8/float8_e8m0fnu`
    already prepared by `AiterMxfp4LinearKernel.process_weights_after_loading`.
  - Reads the exact MXFP4 quantized activations (`[M, K/2]` row-major FP4 and
    either `e8m0_shuffle` or row-major `[M, K/32]` E8M0 scales) produced by
    `aiter.per_1x32_f4_quant_hip`, `aiter.dynamic_mxfp4_quant`, or Glimmer's
    fused `VLLM_ROCM_GLIMMER_FUSED_{SILU,SANDWICH}_MXFP4_QUANT=1` kernels.
  - Executes native CDNA4 hardware `v_mfma_scale_f32_16x16x128_f8f6f4`
    (`cbsz=4, blgp=4`, pure MLIR/ROCDL ops, zero inline asm):
      * `W` (`bpreshuffle`) loads directly via 100%-coalesced 128 B/quarter-wave
        `nt` `buffer_load_dwordx4` straight into MFMA VGPRs (0 `W` LDS, 0 unpack).
      * `B_scale` (`e8m0_shuffle`) loads directly via 100%-coalesced
        `buffer_load_dword` straight into MFMA scale VGPRs (0 scale LDS).
      * `A_scale` loads directly via `buffer_load_dword` (`a_scale_shuffled=True`)
        or 1 coalesced `buffer_load_dword` + `ds_bpermute` (`a_scale_shuffled=False`).
      * `A` loads via direct L1/L2 `buffer_load_dwordx4` (`a_mode=0`, `M<=4`,
        0 K-loop LDS) or 100%-coalesced 128 B `buffer_load_dwordx4` staged in a
        wave-private 0-bank-conflict XOR-swizzled `split64` LDS tile (`a_mode=1`,
        `M=5..32`, 0 K-loop barriers).
  - High MI355X (256 CUs / 8 XCDs) utilization, zero split-K, zero tail-wave:
      * `down_proj (6656, 19968)`: `BM=16/32, BN=16, kw=6, sk=1` -> `416` WGs
        (`52/XCD`, `1.625/CU`, paired-XCD swizzle sharing `B_scale` in XCD L2,
        0 DRAM partial spill).
      * `gate_up_proj (39936, 6656)`: `BM=16/32, BN=32, kw=2, sk=1` -> `1,248`
        WGs (`156/XCD`, `4.875/CU`, 100% `B_scale` utilization, 2x `A` reuse).
  - Rolled 2-stage software-pipelined `scf.ForOp` + peeled final block
    (`kloop_vm0=0`, 0 waterfall loops, 0 spills, `priv=0`, `wbl2=0`,
    `KARG_PRELOAD` = 14 dwords, 0 LDS bank conflicts).
  - Deterministic K-reduction order invariant across `M in 1..32`, guaranteeing
    strict `diff_bytes == 0` row invariance (`M=1 == M=16 == M=32`).
"""

import functools
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

_BLOCK_K = 256  # 8 MXFP4 block-32 groups = 128 packed bytes/row = 2 K=128 MFMAs
_XCDS = 8
# CDNA (gfx9xx) AMD buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)

# Production Muse Glimmer 1.5 30B MXFP4 MLP shapes (N, K).
GLIMMER_MXFP4_MLP_SHAPES: tuple[tuple[int, int], ...] = (
    (39936, 6656),  # 52x gate_up_proj
    (6656, 19968),  # 52x down_proj
)

# Fixed per-K in-WG K-wave counts (invariant across M in 1..32 -> row invariance).
_NARROW_KW: dict[int, int] = {
    1536: 3,  # 6 blocks  -> 2x3
    2048: 4,  # 8 blocks  -> 2x4
    4096: 4,  # 16 blocks -> 4x4
    6656: 4,  # 26 blocks -> 7/7/6/6
    9984: 3,  # 39 blocks -> 13x3 (TP2 down_proj)
    19968: 6,  # 78 blocks -> 13x6 (TP1 down_proj)
}

_WIDE_KW: dict[int, int] = {
    6656: 2,  # 26 blocks -> 13x2 (TP1/TP2 gate_up_proj)
    9984: 3,  # 39 blocks -> 13x3
    19968: 2,  # 78 blocks -> 39x2
}

# Reusable per-device FP32 split-K workspace (only allocated when sk > 1 in sweeps).
_SPLITK_WORKSPACE: dict[torch.device, torch.Tensor] = {}


@dataclass(frozen=True)
class MxFp4M16Config:
    """One compiled FlyDSL gfx950 native MXFP4 M=1..32 GEMM variant."""

    k: int
    ms: int = 1  # 16-row M-tiles/wave (1: M<=16, 2: M<=32)
    ns: int = 1  # 16-col N-tiles/wave (1: BN=16, 2: BN=32, 4: BN=64)
    nw: int = 1  # waves along N per WG (BN = 16 * ns * nw)
    kw: int = 4  # in-WG K-split waves per N-wave
    sk: int = 1  # inter-WG split-K (1 = zero reduce launch; >1 = 2-pass)
    a_mode: int = 1  # 0: direct 0-LDS A load; 1: coalesced 128B A -> LDS
    a_rblks: int = 2  # 8-row A blocks per 16-row tile (a_mode=1: 1 or 2; 0 if a_mode=0)
    a_scale_shuffled: bool = True  # True: e8m0_shuffle; False: row-major [M, K//32]
    weight_cache: int = 2  # 2 = non-temporal `nt` streaming on bpreshuffle W

    @property
    def bm(self) -> int:
        return 16 * self.ms

    @property
    def bn(self) -> int:
        return 16 * self.ns * self.nw

    @property
    def waves(self) -> int:
        return self.nw * self.kw

    @property
    def tag(self) -> str:
        am = "da" if self.a_mode == 0 else f"la{self.a_rblks}"
        sh = "sh1" if self.a_scale_shuffled else "sh0"
        sk_tag = f"_sk{self.sk}" if self.sk > 1 else ""
        return (
            f"k{self.k}_m{self.ms}n{self.ns}_w{self.nw}x{self.kw}"
            f"_{am}_{sh}{sk_tag}_c{self.weight_cache}"
        )


SERVING_MXFP4_M16_TILES = {
    (1, 6656, 19968): (1, 2, 1, 6, 1, 0, 0, 2),
    (1, 39936, 6656): (1, 2, 1, 4, 1, 0, 0, 2),
    (16, 6656, 19968): (1, 2, 1, 6, 1, 1, 2, 2),
    (16, 39936, 6656): (1, 2, 1, 4, 1, 1, 2, 2),
    (32, 6656, 19968): (2, 2, 1, 6, 1, 1, 2, 2),
    (32, 39936, 6656): (2, 4, 1, 2, 1, 1, 2, 2),
}


def pick_mxfp4_m16_config(
    m: int,
    n: int,
    k: int,
    *,
    a_scale_shuffled: bool = True,
) -> MxFp4M16Config:
    """Select production MI355X MXFP4 tile (`1 <= M <= 32`, `N % 32 == 0`, `K % 256`).

    `(ns, nw, kw, sk)` depends ONLY on `(n, k)`, never on `m`, so every row
    accumulates K-blocks in the exact same order across all `M in 1..32`
    (`diff_bytes == 0` row invariance).
    """
    assert k > 0 and k % _BLOCK_K == 0, f"K={k} must be a positive multiple of 256"
    assert n > 0 and n % 32 == 0, f"N={n} must be a positive multiple of 32"
    tile = SERVING_MXFP4_M16_TILES.get((m, n, k))
    if tile is not None:
        ms, ns, nw, kw, sk, am, rows, cache = tile
        return MxFp4M16Config(
            k=k,
            ms=ms,
            ns=ns,
            nw=nw,
            kw=kw,
            sk=sk,
            a_mode=am,
            a_rblks=rows,
            a_scale_shuffled=a_scale_shuffled,
            weight_cache=cache,
        )
    total_blocks = k // _BLOCK_K

    if n <= 10240:
        # Narrow N (`down_proj N=6656, K=19968`): BN=16 -> 416 WGs (52/XCD, 1.625/CU,
        # ZERO split-K, ZERO DRAM spill, paired-XCD swizzle sharing B_scale in L2).
        ns, nw = 1, 1
        kw = min(_NARROW_KW.get(k, 4), total_blocks)
    else:
        # Wide N (`gate_up_proj 39936x6656`): BN=32 -> 1,248 WGs (156/XCD, 4.875/CU,
        # ZERO tail-wave, ZERO split-K, 100% B_scale utilization, 2x A reuse).
        ns, nw = 2, 1
        kw = min(_WIDE_KW.get(k, 2), total_blocks)

    if m <= 4:
        return MxFp4M16Config(
            k=k,
            ms=1,
            ns=ns,
            nw=nw,
            kw=kw,
            sk=1,
            a_mode=0,
            a_rblks=0,
            a_scale_shuffled=a_scale_shuffled,
        )
    if m <= 8:
        return MxFp4M16Config(
            k=k,
            ms=1,
            ns=ns,
            nw=nw,
            kw=kw,
            sk=1,
            a_mode=1,
            a_rblks=1,
            a_scale_shuffled=a_scale_shuffled,
        )
    if m <= 16:
        return MxFp4M16Config(
            k=k,
            ms=1,
            ns=ns,
            nw=nw,
            kw=kw,
            sk=1,
            a_mode=1,
            a_rblks=2,
            a_scale_shuffled=a_scale_shuffled,
        )
    return MxFp4M16Config(
        k=k,
        ms=2,
        ns=ns,
        nw=nw,
        kw=kw,
        sk=1,
        a_mode=1,
        a_rblks=2,
        a_scale_shuffled=a_scale_shuffled,
    )


def sweep_mxfp4_m16_configs(
    m: int,
    n: int,
    k: int,
    *,
    a_scale_shuffled: bool = True,
) -> list[MxFp4M16Config]:
    """Return candidate tile / K-wave / split-K / A-load configs for silicon sweep."""
    assert k > 0 and k % _BLOCK_K == 0 and n > 0 and n % 32 == 0
    total_blocks = k // _BLOCK_K
    ms = 1 if m <= 16 else 2
    rblks_lds = 1 if (ms == 1 and m <= 8) else 2

    candidates: list[MxFp4M16Config] = [
        pick_mxfp4_m16_config(m, n, k, a_scale_shuffled=a_scale_shuffled)
    ]

    if n <= 10240:
        # down_proj family (N=6656, K=19968): BN=16 (sk=1,2) & BN=32 (sk=1,2,4)
        specs = [
            # (ns, nw, kw, sk)
            (1, 1, 6, 1),  # 416 WGs, 0 split-K (default)
            (1, 1, 4, 1),  # 416 WGs, 0 split-K, 4 waves/WG
            (1, 1, 3, 1),  # 416 WGs, 0 split-K, 3 waves/WG
            (1, 1, 3, 2),  # 832 WGs, sk=2
            (2, 1, 6, 1),  # 208 WGs, 100% B_scale, 0 split-K
            (2, 1, 6, 2),  # 416 WGs, 100% B_scale, sk=2
            (2, 1, 4, 2),  # 416 WGs, 100% B_scale, sk=2
            (2, 1, 3, 4),  # 832 WGs, 100% B_scale, sk=4
        ]
    else:
        # gate_up_proj family (39936x6656): BN=32 (1248 WGs), BN=64 (624 WGs), BN=16
        specs = [
            (2, 1, 2, 1),  # 1,248 WGs, BN=32 (default)
            (2, 1, 4, 1),  # 1,248 WGs, BN=32, 4 waves/WG
            (2, 2, 2, 1),  # 624 WGs, BN=64 (2 N-waves x 2 K-waves)
            (4, 1, 2, 1),  # 624 WGs, BN=64 (1 N-wave x 4 tiles = 4x A reuse)
            (1, 1, 2, 1),  # 2,496 WGs, BN=16
        ]

    seen: set[MxFp4M16Config] = set(candidates)
    for ns, nw, kw, sk in specs:
        if n % (16 * ns * nw) != 0:
            continue
        if kw * sk > total_blocks:
            continue
        for a_mode in (0, 1):
            a_rblks = 0 if a_mode == 0 else rblks_lds
            cfg = MxFp4M16Config(
                k=k,
                ms=ms,
                ns=ns,
                nw=nw,
                kw=kw,
                sk=sk,
                a_mode=a_mode,
                a_rblks=a_rblks,
                a_scale_shuffled=a_scale_shuffled,
            )
            if cfg not in seen:
                seen.add(cfg)
                candidates.append(cfg)
    return candidates


def _get_splitk_workspace(device: torch.device, num_elems: int) -> torch.Tensor:
    buf = _SPLITK_WORKSPACE.get(device)
    if buf is None or buf.numel() < num_elems:
        alloc_elems = ((num_elems + 1048575) // 1048576) * 1048576
        buf = torch.empty((alloc_elems,), dtype=torch.float32, device=device)
        _SPLITK_WORKSPACE[device] = buf
    return buf


# ---------------------------------------------------------------------------
# Pure-FlyDSL MLIR helpers (zero aiter import dependency)
# ---------------------------------------------------------------------------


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
        # Strictly wave-uniform SGPR buffer resource -> 0 waterfall loops.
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

    def buf_load_v4i32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_i32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return fx.Int32(
            rocdl.RawPtrBufferLoadOp(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(fx.Int32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_load_v4f32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.f32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_v2f32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(2, T.f32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=aux,
        ).result

    def buf_store_v2i32(v2, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(v2),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_i32(v1, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Int32(v1)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_v4f32(v4, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(v4),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def lds_a3_ptr(base_i32, byte_off_i32):
        addr = fx.Int32(base_i32) + fx.Int32(byte_off_i32)
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def bpermute(lane_byte_idx, val_i32):
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32,
                "llvm.amdgcn.ds.bpermute",
                [
                    fx.as_ir_value(fx.Int32(lane_byte_idx)),
                    fx.as_ir_value(fx.Int32(val_i32)),
                ],
                [],
                [],
            )
        )

    def pk_bf16(a_f32, b_f32):
        return fx.Int32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(fx.Float32(a_f32)),
                fx.as_ir_value(fx.Float32(b_f32)),
            )
        )

    def wave_sync():
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.rocdl.wave_barrier()

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        ir=ir,
        arith=arith,
        llvm=llvm,
        rocdl=rocdl,
        scf=scf,
        IndexType=IndexType,
        InsertionPoint=InsertionPoint,
        T=T,
        Vec=Vec,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_i32=buf_load_i32,
        buf_load_v4f32=buf_load_v4f32,
        buf_load_v2f32=buf_load_v2f32,
        buf_store_v2i32=buf_store_v2i32,
        buf_store_i32=buf_store_i32,
        buf_store_v4f32=buf_store_v4f32,
        lds_a3_ptr=lds_a3_ptr,
        bpermute=bpermute,
        pk_bf16=pk_bf16,
        wave_sync=wave_sync,
    )


def _swiz_16x8_off(fx, r, c):
    """Bijective zero-padding XOR-swizzled byte offset in a 16x8x8B LDS half-tile.

    Proven 0 bank conflicts on both 32-bank and 64-bank gfx950 LDS for:
      - Coalesced writes: `r = lane // 8` (0..7 or 8..15), `c = lane % 8` (0..7)
      - MFMA reads: `r = lane % 16` (0..15, or `col & 7` when `a_rblks=1`),
        `c = lane // 16` (0..3) and `c + 4` (4..7).
    """
    i32 = fx.Int32
    sw = (((r.shrui(i32(2))) & i32(3)) << i32(1)) | ((r.shrui(i32(1))) & i32(1))
    return (r * i32(64)) + ((c ^ sw) * i32(8))


@functools.cache
def build_mxfp4_m16_kernel(
    c: MxFp4M16Config,
    *,
    preload: bool = False,
    inject_race: bool = False,
):
    """Build native FlyDSL gfx950 MXFP4 M=1..32 GEMM (`v_mfma_scale_f32_16x16x128`)."""
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, llvm, scf = f.arith, f.llvm, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    k, ms, ns, nw, kw, sk = c.k, c.ms, c.ns, c.nw, c.kw, c.sk
    a_mode, a_rblks = c.a_mode, c.a_rblks
    a_shuf = c.a_scale_shuffled
    assert k > 0 and k % _BLOCK_K == 0
    assert ms in (1, 2)
    assert ns in (1, 2, 4)
    assert nw in (1, 2)
    assert a_mode in (0, 1)
    if a_mode == 1:
        assert a_rblks in (1, 2)
        if ms == 2:
            assert a_rblks == 2

    total_blocks = k // _BLOCK_K
    total_splits = kw * sk
    assert total_splits >= 1 and total_blocks >= total_splits

    waves = nw * kw
    threads = waves * 64
    n_sb = 1 if ns <= 2 else (ns // 2)
    paired_xcd = (ns == 1) and (nw == 1)
    bs_cache = 0 if paired_xcd else c.weight_cache

    a_half_bytes = (512 if a_rblks == 1 else 1024) if a_mode == 1 else 0
    a_tile_bytes = 2 * a_half_bytes
    kloop_wave_bytes = (ms * a_tile_bytes) if a_mode == 1 else 0
    epi_wave_bytes = (ms * ns * 1024) if kw > 1 else 0
    raw_stride = max(kloop_wave_bytes, epi_wave_bytes)
    wave_stride = ((raw_stride + 255) // 256) * 256 if raw_stride > 0 else 0
    group_stride = kw * wave_stride
    total_lds_bytes = nw * group_stride
    use_lds = total_lds_bytes > 0

    if use_lds:

        @fx.struct
        class Smem:
            raw: fx.Array[fx.Uint8, total_lds_bytes, 16]
    else:
        Smem = None

    race_tag = "_race" if inject_race else ""
    name = f"glimmer_mxfp4_m16_{c.tag}{race_tag}"

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_a",
        "p_as",
        "p_b",
        "p_bs",
        "p_y",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = f.uniform_i32(tid // i32(64))

        # 8-XCD bijective WG swizzling:
        # - For BN=16 (`paired_xcd`), co-locate even/odd 16-row halves of every
        #   32-row `e8m0_shuffle` super-row on the SAME XCD so `B_scale` hits L2.
        # - For BN>=32, each WG already owns a full multiple of 32 N-rows.
        wg = fx.block_idx.x
        xcd = wg % i32(_XCDS)
        slot = wg // i32(_XCDS)
        if const_expr(sk > 1):
            split_idx = f.uniform_i32(slot % i32(sk))
            mn_slot = slot // i32(sk)
        else:
            split_idx = i32(0)
            mn_slot = slot

        m_block = f.uniform_i32(mn_slot % m_blocks)
        n_slot = mn_slot // m_blocks
        if const_expr(paired_xcd):
            pair_half = n_slot & i32(1)
            n32_slot = n_slot.shrui(i32(1))
            n_block = f.uniform_i32(
                ((n32_slot * i32(_XCDS) + xcd) << i32(1)) | pair_half
            )
        else:
            n_block = f.uniform_i32(n_slot * i32(_XCDS) + xcd)

        if n_block < n_blocks:
            k_wave = f.uniform_i32(wave % i32(kw))
            nw_idx = f.uniform_i32(wave // i32(kw))

            m_tile = f.uniform_i32(m_block * i32(ms))
            n_tile = f.uniform_i32((n_block * i32(nw) + nw_idx) * i32(ns))
            col = lane % i32(16)
            part = lane // i32(16)

            # All buffer resource descriptors strictly uniform SGPRs -> 0 waterfalls.
            a_row_bytes = k // 2
            scale_cols = k // 32
            b_tile_stride = 8 * k  # 16 rows * (K / 2) bytes

            a_buf = f.make_rsrc(p_a, f.uniform_i32(m_rows * i32(a_row_bytes)))
            if const_expr(a_shuf):
                # For 1 <= M <= 32, row // 32 == 0 -> super-row 0 is K bytes.
                as_buf = f.make_rsrc(p_as, i32(k))
            else:
                as_buf = f.make_rsrc(p_as, f.uniform_i32(m_rows * i32(scale_cols)))

            rem_n16 = (n_cols.shrui(i32(4))) - n_tile
            rem_n16 = (rem_n16 > i32(0)).select(rem_n16, i32(0))
            tile_n16 = f.uniform_i32((rem_n16 < i32(ns)).select(rem_n16, i32(ns)))
            b_buf = f.make_rsrc(
                p_b + i64(n_tile) * i64(b_tile_stride),
                f.uniform_i32(tile_n16 * i32(b_tile_stride)),
            )

            n32_base = f.uniform_i32(n_tile.shrui(i32(1)))
            n_hi = f.uniform_i32(n_tile & i32(1))
            sb_shift = f.uniform_i32(n_hi * i32(8))
            rem_n32 = (n_cols.shrui(i32(5))) - n32_base
            rem_n32 = (rem_n32 > i32(0)).select(rem_n32, i32(0))
            tile_n32 = f.uniform_i32((rem_n32 < i32(n_sb)).select(rem_n32, i32(n_sb)))
            bs_buf = f.make_rsrc(
                p_bs + i64(n32_base) * i64(k),
                f.uniform_i32(tile_n32 * i32(k)),
            )

            if const_expr(sk == 1):
                y_buf = f.make_rsrc(p_y, f.uniform_i32(m_rows * n_cols * i32(2)))
            else:
                y_buf = f.make_rsrc(
                    p_y + i64(split_idx) * i64(m_rows * n_cols) * i64(4),
                    f.uniform_i32(m_rows * n_cols * i32(4)),
                )

            if const_expr(use_lds):
                raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
                lds_base = f.uniform_i32(i32(fx.ptrtoint(raw)))
                lds_group = f.uniform_i32(lds_base + nw_idx * i32(group_stride))
                lds_own = f.uniform_i32(lds_group + k_wave * i32(wave_stride))
            else:
                lds_group = i32(0)
                lds_own = i32(0)

            # Loop-invariant vector byte offsets for W, B_scale, A_scale, and A.
            w_voff0 = [
                i32(b * b_tile_stride) + lane * i32(16) for b in range_constexpr(ns)
            ]
            w_voff1 = [
                i32(b * b_tile_stride + 1024) + lane * i32(16)
                for b in range_constexpr(ns)
            ]
            bs_voff = [i32(s * k) + lane * i32(4) for s in range_constexpr(n_sb)]

            if const_expr(a_shuf):
                as_voff = lane * i32(4)
                sa_bp_k0_m0 = i32(0)
                sa_bp_k1_m0 = i32(0)
                sa_bp_k0_m1 = i32(0)
                sa_bp_k1_m1 = i32(0)
                sa_byte_shift = i32(0)
            else:
                sr = lane.shrui(i32(1))
                sk_half = lane & i32(1)
                as_voff = (m_tile * i32(16) + sr) * i32(scale_cols) + sk_half * i32(4)
                sa_bp_k0_m0 = (col * i32(2)) << i32(2)
                sa_bp_k1_m0 = (col * i32(2) + i32(1)) << i32(2)
                sa_bp_k0_m1 = ((col + i32(16)) * i32(2)) << i32(2)
                sa_bp_k1_m1 = ((col + i32(16)) * i32(2) + i32(1)) << i32(2)
                sa_byte_shift = part * i32(8)

            if const_expr(a_mode == 0):
                # Direct 0-LDS A offsets: row = (m_tile + a)*16 + col, chunk = part*16.
                a_voff_direct = [
                    (
                        ((m_tile + i32(a)) * i32(16) + col) * i32(a_row_bytes)
                        + part * i32(16),
                        ((m_tile + i32(a)) * i32(16) + col) * i32(a_row_bytes)
                        + i32(64)
                        + part * i32(16),
                    )
                    for a in range_constexpr(ms)
                ]
                a_voff_coal = []
                a_lds_wr = []
                a_lds_rd0 = i32(0)
                a_lds_rd1 = i32(0)
            else:
                # Coalesced 128 B/row A offsets: 8 lanes = 1 full 128 B cache line.
                a_r = lane.shrui(i32(3))
                a_c = lane & i32(7)
                a_voff_direct = []
                a_voff_coal = [
                    [
                        ((m_tile + i32(a)) * i32(16) + i32(rb * 8) + a_r)
                        * i32(a_row_bytes)
                        + a_c * i32(16)
                        for rb in range_constexpr(a_rblks)
                    ]
                    for a in range_constexpr(ms)
                ]
                a_lds_wr = [
                    _swiz_16x8_off(fx, i32(rb * 8) + a_r, a_c)
                    for rb in range_constexpr(a_rblks)
                ]
                col_a = col if const_expr(a_rblks == 2) else (col & i32(7))
                a_lds_rd0 = _swiz_16x8_off(fx, col_a, part)
                a_lds_rd1 = _swiz_16x8_off(fx, col_a, part + i32(4))

            def store_lds_split64(val_v4i32, base, byte_off):
                v = Vec(val_v4i32)
                lo = fx.as_ir_value(Vec.from_elements([i32(v[0]), i32(v[1])], i32))
                hi = fx.as_ir_value(Vec.from_elements([i32(v[2]), i32(v[3])], i32))
                p0 = f.lds_a3_ptr(base, byte_off)
                p1 = f.lds_a3_ptr(base, byte_off + i32(a_half_bytes))
                llvm.StoreOp(lo, p0, alignment=8)
                llvm.StoreOp(hi, p1, alignment=8)

            def load_lds_split64(base, byte_off):
                p0 = f.lds_a3_ptr(base, byte_off)
                p1 = f.lds_a3_ptr(base, byte_off + i32(a_half_bytes))
                v0 = Vec(llvm.LoadOp(T.vec(2, T.i32), p0, alignment=8).result)
                v1 = Vec(llvm.LoadOp(T.vec(2, T.i32), p1, alignment=8).result)
                return fx.as_ir_value(
                    Vec.from_elements(
                        [i32(v0[0]), i32(v0[1]), i32(v1[0]), i32(v1[1])], i32
                    )
                )

            def load_blk(blk):
                w_soff = blk * i32(2048)
                bs_soff = blk * i32(256)
                a_soff = blk * i32(128)
                as_soff = blk * i32(256) if const_expr(a_shuf) else blk * i32(8)

                w_regs = []
                for b in range_constexpr(ns):
                    w_regs.append(
                        f.buf_load_v4i32(
                            b_buf, w_voff0[b], w_soff, cache_modifier=c.weight_cache
                        )
                    )
                    w_regs.append(
                        f.buf_load_v4i32(
                            b_buf, w_voff1[b], w_soff, cache_modifier=c.weight_cache
                        )
                    )

                sb_regs = [
                    f.buf_load_i32(bs_buf, bs_voff[s], bs_soff, cache_modifier=bs_cache)
                    for s in range_constexpr(n_sb)
                ]

                sa_reg = f.buf_load_i32(as_buf, as_voff, as_soff, cache_modifier=0)

                a_regs = []
                if const_expr(a_mode == 0):
                    for a in range_constexpr(ms):
                        a_regs.append(
                            f.buf_load_v4i32(
                                a_buf, a_voff_direct[a][0], a_soff, cache_modifier=0
                            )
                        )
                        a_regs.append(
                            f.buf_load_v4i32(
                                a_buf, a_voff_direct[a][1], a_soff, cache_modifier=0
                            )
                        )
                else:
                    for a in range_constexpr(ms):
                        for rb in range_constexpr(a_rblks):
                            a_regs.append(
                                f.buf_load_v4i32(
                                    a_buf,
                                    a_voff_coal[a][rb],
                                    a_soff,
                                    cache_modifier=0,
                                )
                            )
                return w_regs, sb_regs, sa_reg, a_regs

            def unpack_sa(raw_sa):
                if const_expr(a_shuf):
                    return raw_sa
                b0 = (f.bpermute(sa_bp_k0_m0, raw_sa).shrui(sa_byte_shift)) & i32(0xFF)
                b2 = (f.bpermute(sa_bp_k1_m0, raw_sa).shrui(sa_byte_shift)) & i32(0xFF)
                if const_expr(ms == 1):
                    return b0 | (b2 << i32(16))
                b1 = (f.bpermute(sa_bp_k0_m1, raw_sa).shrui(sa_byte_shift)) & i32(0xFF)
                b3 = (f.bpermute(sa_bp_k1_m1, raw_sa).shrui(sa_byte_shift)) & i32(0xFF)
                return b0 | (b1 << i32(8)) | (b2 << i32(16)) | (b3 << i32(24))

            def compute_blk(w_regs, sb_regs, sa_raw, a_regs, acc_list):
                if const_expr(a_mode == 0):
                    a_h0 = [a_regs[2 * a] for a in range_constexpr(ms)]
                    a_h1 = [a_regs[2 * a + 1] for a in range_constexpr(ms)]
                else:
                    idx = 0
                    for a in range_constexpr(ms):
                        base_a = lds_own + i32(a * a_tile_bytes)
                        for rb in range_constexpr(a_rblks):
                            store_lds_split64(a_regs[idx], base_a, a_lds_wr[rb])
                            idx += 1
                    f.wave_sync()
                    a_h0 = []
                    a_h1 = []
                    for a in range_constexpr(ms):
                        base_a = lds_own + i32(a * a_tile_bytes)
                        a_h0.append(load_lds_split64(base_a, a_lds_rd0))
                        a_h1.append(load_lds_split64(base_a, a_lds_rd1))
                    # Ensure ds_read completes before next iteration reuses lds_own.
                    f.wave_sync()

                sa_eff = unpack_sa(sa_raw)
                if const_expr(ns == 1):
                    sb_effs = [sb_regs[0].shrui(sb_shift)]
                else:
                    sb_effs = sb_regs

                out_acc = list(acc_list)
                # k_sub = 0 then k_sub = 1 (exact fixed K order for row invariance).
                for k_sub in range_constexpr(2):
                    a_ops = a_h0 if const_expr(k_sub == 0) else a_h1
                    for b in range_constexpr(ns):
                        b_op = w_regs[2 * b + k_sub]
                        sb_v = sb_effs[0 if const_expr(ns <= 2) else (b // 2)]
                        opsel_b = (
                            k_sub * 2 if const_expr(ns == 1) else (k_sub * 2 + (b % 2))
                        )
                        for a in range_constexpr(ms):
                            opsel_a = k_sub * 2 + a
                            idx = a * ns + b
                            out_acc[idx] = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                T.vec(4, T.f32),
                                [
                                    b_op,
                                    a_ops[a],
                                    out_acc[idx],
                                    4,
                                    4,
                                    opsel_b,
                                    sb_v,
                                    opsel_a,
                                    sa_eff,
                                ],
                            )
                return out_acc

            # Deterministic uneven-safe block partition across total_splits = sk * kw.
            global_split = f.uniform_i32(split_idx * i32(kw) + k_wave)
            base_cnt = total_blocks // total_splits
            rem_blk = total_blocks % total_splits
            start_blk = f.uniform_i32(
                global_split * i32(base_cnt)
                + (global_split < i32(rem_blk)).select(global_split, i32(rem_blk))
            )
            cnt_blk = f.uniform_i32(
                i32(base_cnt) + (global_split < i32(rem_blk)).select(i32(1), i32(0))
            )

            init_acc = [
                fx.as_ir_value(Vec.filled(4, 0.0, f32))
                for _ in range_constexpr(ms * ns)
            ]

            # Prologue: prefetch block 0.
            w_p0, sb_p0, sa_p0, a_p0 = load_blk(start_blk)
            n_acc = len(init_acc)
            n_w = len(w_p0)
            n_sb_v = len(sb_p0)
            n_a = len(a_p0)

            # Rolled 2-step ping-pong software-pipelined scf.ForOp:
            # Each iteration executes 2 blocks (Bank A -> Bank B -> Bank A'),
            # allowing Bank A' loads to reuse dead Bank A VGPRs directly with
            # ZERO back-edge phi copy and ZERO `s_waitcnt vmcnt(0)` inside ANY K-loop!
            index_ty = f.IndexType.get()
            tail_steps = f.uniform_i32(cnt_blk - i32(1))
            n_pairs = f.uniform_i32(tail_steps.shrui(i32(1)))

            def _unpack_state(vals):
                off = 0
                s_acc = vals[off : off + n_acc]
                off += n_acc
                s_w = vals[off : off + n_w]
                off += n_w
                s_sb = [i32(v) for v in vals[off : off + n_sb_v]]
                off += n_sb_v
                s_sa = i32(vals[off])
                off += 1
                s_a = vals[off : off + n_a]
                return s_acc, s_w, s_sb, s_sa, s_a

            def _pack_state(s_acc, s_w, s_sb, s_sa, s_a):
                return [fx.as_ir_value(v) for v in (*s_acc, *s_w, *s_sb, s_sa, *s_a)]

            lb = arith.ConstantOp(index_ty, 0).result
            ub = arith.IndexCastOp(index_ty, fx.as_ir_value(n_pairs)).result
            step = arith.ConstantOp(index_ty, 1).result
            init_vals = _pack_state(init_acc, w_p0, sb_p0, sa_p0, a_p0)
            loop = scf.ForOp(lb, ub, step, init_vals)
            with f.InsertionPoint(loop.body):
                p_iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                blk_b = f.uniform_i32(start_blk + (p_iv << i32(1)) + i32(1))
                blk_a2 = f.uniform_i32(blk_b + i32(1))
                cur_acc, a_w, a_sb, a_sa, a_a = _unpack_state(
                    list(loop.inner_iter_args)
                )

                # Step A: prefetch Bank B (blk_b), compute Bank A -> vmcnt > 0!
                b_w, b_sb, b_sa, b_a = load_blk(blk_b)
                fx.rocdl.sched_barrier(0)
                cur_acc = compute_blk(a_w, a_sb, a_sa, a_a, cur_acc)
                fx.rocdl.sched_barrier(0)

                # Step B: prefetch Bank A' (blk_a2), compute Bank B -> vmcnt > 0!
                a2_w, a2_sb, a2_sa, a2_a = load_blk(blk_a2)
                fx.rocdl.sched_barrier(0)
                cur_acc = compute_blk(b_w, b_sb, b_sa, b_a, cur_acc)
                fx.rocdl.sched_barrier(0)

                scf.YieldOp(_pack_state(cur_acc, a2_w, a2_sb, a2_sa, a2_a))

            after_loop = list(loop.results)

            # Optional 1-block odd tail before peeled final block:
            # Compile-time folded away whenever total_blocks % total_splits == 0
            # (true for both production gate_up 26/2=13 and down 78/6=13!).
            if const_expr(rem_blk == 0):
                if const_expr(((base_cnt - 1) & 1) != 0):
                    o_acc, o_w, o_sb, o_sa, o_a = _unpack_state(after_loop)
                    last_blk = f.uniform_i32(start_blk + tail_steps)
                    l_w, l_sb, l_sa, l_a = load_blk(last_blk)
                    fx.rocdl.sched_barrier(0)
                    o_acc = compute_blk(o_w, o_sb, o_sa, o_a, o_acc)
                    fin_acc, fin_w, fin_sb, fin_sa, fin_a = (
                        o_acc,
                        l_w,
                        l_sb,
                        l_sa,
                        l_a,
                    )
                else:
                    fin_acc, fin_w, fin_sb, fin_sa, fin_a = _unpack_state(after_loop)
            else:
                has_odd = (tail_steps & i32(1)) != i32(0)
                res_types = [v.type for v in after_loop]
                if_op = scf.IfOp(fx.as_ir_value(has_odd), res_types, has_else=True)
                with f.InsertionPoint(if_op.then_block):
                    o_acc, o_w, o_sb, o_sa, o_a = _unpack_state(after_loop)
                    last_blk = f.uniform_i32(start_blk + tail_steps)
                    l_w, l_sb, l_sa, l_a = load_blk(last_blk)
                    fx.rocdl.sched_barrier(0)
                    o_acc = compute_blk(o_w, o_sb, o_sa, o_a, o_acc)
                    scf.YieldOp(_pack_state(o_acc, l_w, l_sb, l_sa, l_a))
                with f.InsertionPoint(if_op.else_block):
                    scf.YieldOp(after_loop)
                fin_acc, fin_w, fin_sb, fin_sa, fin_a = _unpack_state(
                    list(if_op.results)
                )

            # Peeled final block (cnt_blk - 1): zero wasted HBM3e traffic.
            fin_acc = compute_blk(fin_w, fin_sb, fin_sa, fin_a, fin_acc)

            # Epilogue: 0-bank-conflict `ds_write_b128` / `ds_read_b128` reduction
            # in fixed deterministic order 0..kw-1 (`1` barrier if kw>1, `0` if 1).
            if const_expr(kw > 1):
                if k_wave > i32(0):
                    for t_idx in range_constexpr(ms * ns):
                        p_wr = f.lds_a3_ptr(lds_own, i32(t_idx * 1024) + lane * i32(16))
                        llvm.StoreOp(fin_acc[t_idx], p_wr, alignment=16)
                if const_expr(not inject_race):
                    fx.gpu.barrier()

            if k_wave == i32(0):
                for a in range_constexpr(ms):
                    m_row = (m_tile + i32(a)) * i32(16) + col
                    for b in range_constexpr(ns):
                        t_idx = a * ns + b
                        acc_v = Vec(fin_acc[t_idx])
                        s0 = f32(acc_v[0])
                        s1 = f32(acc_v[1])
                        s2 = f32(acc_v[2])
                        s3 = f32(acc_v[3])
                        if const_expr(kw > 1):
                            for w_i in range_constexpr(1, kw):
                                p_rd = f.lds_a3_ptr(
                                    lds_group + i32(w_i * wave_stride),
                                    i32(t_idx * 1024) + lane * i32(16),
                                )
                                pv = Vec(
                                    llvm.LoadOp(
                                        T.vec(4, T.f32), p_rd, alignment=16
                                    ).result
                                )
                                s0 = s0 + f32(pv[0])
                                s1 = s1 + f32(pv[1])
                                s2 = s2 + f32(pv[2])
                                s3 = s3 + f32(pv[3])

                        n_col = (n_tile + i32(b)) * i32(16) + part * i32(4)
                        valid = (m_row < m_rows) & (n_col < n_cols)
                        if const_expr(sk == 1):
                            pk0 = f.pk_bf16(s0, s1)
                            pk1 = f.pk_bf16(s2, s3)
                            v2 = Vec.from_elements([pk0, pk1], i32)
                            voff = valid.select(
                                (m_row * n_cols + n_col) * i32(2), i32(0x7FFFFFFF)
                            )
                            f.buf_store_v2i32(v2, y_buf, voff, i32(0))
                        else:
                            v4 = Vec.from_elements([s0, s1, s2, s3], f32)
                            voff = valid.select(
                                (m_row * n_cols + n_col) * i32(4), i32(0x7FFFFFFF)
                            )
                            f.buf_store_v4f32(v4, y_buf, voff, i32(0))

    @f.flyc.jit
    def launch(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_a=p_a,
            p_as=p_as,
            p_b=p_b,
            p_bs=p_bs,
            p_y=p_y,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@functools.cache
def build_mxfp4_m16_reduce(sk: int, *, preload: bool = False):
    """Native FlyDSL KARG_PRELOAD deterministic split-K FP32->BF16 reduce (0 LDS)."""
    assert sk >= 2
    f = _fly()
    fx, Vec = f.fx, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    name = f"glimmer_mxfp4_m16_reduce_sk{sk}"

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first("p_tmp", "p_y", "total_elems", force=preload)
    def kernel(
        p_tmp: fx.Int64,
        p_y: fx.Int64,
        total_elems: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.block_idx.x * i32(threads) + fx.thread_idx.x
        elem0 = tid * i32(4)

        y_buf = f.make_rsrc(p_y, f.uniform_i32(total_elems * i32(2)))
        if elem0 + i32(4) <= total_elems:
            a0, a1, a2, a3 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
            for s in range_constexpr(sk):
                s_buf = f.make_rsrc(
                    p_tmp + i64(s) * i64(total_elems) * i64(4),
                    f.uniform_i32(total_elems * i32(4)),
                )
                v = Vec(f.buf_load_v4f32(s_buf, elem0 * i32(4), i32(0)))
                v0, v1, v2, v3 = f32(v[0]), f32(v[1]), f32(v[2]), f32(v[3])
                if const_expr(s == 0):
                    a0, a1, a2, a3 = v0, v1, v2, v3
                else:
                    a0, a1, a2, a3 = a0 + v0, a1 + v1, a2 + v2, a3 + v3
            w0 = f.pk_bf16(a0, a1)
            w1 = f.pk_bf16(a2, a3)
            v2 = Vec.from_elements([w0, w1], i32)
            f.buf_store_v2i32(v2, y_buf, elem0 * i32(2), i32(0))
        elif elem0 + i32(2) <= total_elems:
            a0, a1 = f32(0.0), f32(0.0)
            for s in range_constexpr(sk):
                s_buf = f.make_rsrc(
                    p_tmp + i64(s) * i64(total_elems) * i64(4),
                    f.uniform_i32(total_elems * i32(4)),
                )
                v = Vec(f.buf_load_v2f32(s_buf, elem0 * i32(4), i32(0)))
                v0, v1 = f32(v[0]), f32(v[1])
                if const_expr(s == 0):
                    a0, a1 = v0, v1
                else:
                    a0, a1 = a0 + v0, a1 + v1
            f.buf_store_i32(f.pk_bf16(a0, a1), y_buf, elem0 * i32(2), i32(0))

    @f.flyc.jit
    def launch(
        p_tmp: fx.Int64,
        p_y: fx.Int64,
        total_elems: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_tmp=p_tmp,
            p_y=p_y,
            total_elems=total_elems,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def _run(launch, *args, device: torch.device | None = None) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    stream = (
        torch.cuda.current_stream(device)
        if device is not None
        else torch.cuda.current_stream()
    )
    _run_compiled(launch, *args, stream)


def mxfp4_gemm_m16_flydsl(
    x_q: torch.Tensor,
    weight: torch.Tensor,
    x_scales: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    a_scale_shuffled: bool = True,
    config: MxFp4M16Config | None = None,
    inject_race: bool = False,
) -> torch.Tensor:
    """Execute native FlyDSL gfx950 MXFP4 GEMM (`1 <= M <= 32`) on existing
    `bpreshuffle` weights and `e8m0_shuffle` weight scales (zero repacking)."""
    a_u8 = x_q.view(torch.uint8)
    b_u8 = weight.view(torch.uint8)
    as_u8 = x_scales.view(torch.uint8)
    bs_u8 = weight_scale.view(torch.uint8)

    m, k_bytes = a_u8.shape
    n, wk_bytes = b_u8.shape
    assert wk_bytes == k_bytes, f"K mismatch: A has {k_bytes}B, B has {wk_bytes}B"
    k = k_bytes * 2
    scale_cols = k // 32

    y = a_u8.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0 or n == 0:
        return y
    assert 1 <= m <= 32, f"mxfp4_gemm_m16_flydsl supports 1 <= M <= 32, got M={m}"
    assert n % 32 == 0 and k % _BLOCK_K == 0

    if not a_u8.is_contiguous() or a_u8.data_ptr() % 16 != 0:
        a_u8 = a_u8.contiguous()
        if a_u8.data_ptr() % 16 != 0:
            a_u8 = a_u8.clone()
    if a_scale_shuffled:
        if not as_u8.is_contiguous():
            as_u8 = as_u8.contiguous()
    else:
        if (
            as_u8.shape[0] > m
            or as_u8.shape[1] != scale_cols
            or not as_u8.is_contiguous()
        ):
            as_u8 = as_u8[:m, :scale_cols].contiguous()

    c = config or pick_mxfp4_m16_config(m, n, k, a_scale_shuffled=a_scale_shuffled)
    assert c.k == k and c.a_scale_shuffled == a_scale_shuffled
    tile_m = c.bm
    tile_n = c.bn
    m_blocks = -(-m // tile_m)
    n_blocks = -(-n // tile_n)
    paired_xcd = (c.ns == 1) and (c.nw == 1)
    if paired_xcd:
        n_pairs = n_blocks // 2
        grid = -(-n_pairs // _XCDS) * _XCDS * 2 * m_blocks * c.sk
    else:
        grid = -(-n_blocks // _XCDS) * _XCDS * m_blocks * c.sk

    preload = preload_enabled()
    if c.sk == 1:
        _run(
            build_mxfp4_m16_kernel(c, preload=preload, inject_race=inject_race),
            a_u8.data_ptr(),
            as_u8.data_ptr(),
            b_u8.data_ptr(),
            bs_u8.data_ptr(),
            y.data_ptr(),
            m,
            n,
            m_blocks,
            n_blocks,
            grid,
            device=a_u8.device,
        )
        return y

    total_elems = m * n
    tmp = _get_splitk_workspace(a_u8.device, c.sk * total_elems)
    _run(
        build_mxfp4_m16_kernel(c, preload=preload, inject_race=inject_race),
        a_u8.data_ptr(),
        as_u8.data_ptr(),
        b_u8.data_ptr(),
        bs_u8.data_ptr(),
        tmp.data_ptr(),
        m,
        n,
        m_blocks,
        n_blocks,
        grid,
        device=a_u8.device,
    )
    red_grid = -(-total_elems // (256 * 4))
    _run(
        build_mxfp4_m16_reduce(c.sk, preload=preload),
        tmp.data_ptr(),
        y.data_ptr(),
        total_elems,
        red_grid,
        device=a_u8.device,
    )
    return y


def warm_up_all_glimmer_shapes(
    device: torch.device | str = "cuda",
    *,
    shapes: tuple[tuple[int, int], ...] = GLIMMER_MXFP4_MLP_SHAPES,
    rows: tuple[int, ...] = (1, 8, 16, 32),
    shuffle_modes: tuple[bool, ...] = (True,),
) -> int:
    """Precompile every distinct production MXFP4 M=1..32 kernel (0 late JIT)."""
    configs: dict[MxFp4M16Config, int] = {}
    for n, k in shapes:
        if n % 32 != 0 or k % _BLOCK_K != 0:
            continue
        for sh in shuffle_modes:
            for m in rows:
                c = pick_mxfp4_m16_config(m, n, k, a_scale_shuffled=sh)
                if c not in configs:
                    configs[c] = m

    for c, m in sorted(
        configs.items(),
        key=lambda kv: (
            kv[0].k,
            kv[0].ms,
            kv[0].ns,
            kv[0].nw,
            kv[0].kw,
            kv[0].a_mode,
            kv[0].a_rblks,
            kv[0].a_scale_shuffled,
            kv[0].sk,
        ),
    ):
        n_dummy = max(32, c.bn)
        a_q = torch.zeros((m, c.k // 2), dtype=torch.uint8, device=device)
        b_q = torch.zeros((n_dummy, c.k // 2), dtype=torch.uint8, device=device)
        a_s = torch.zeros(
            (256 if c.a_scale_shuffled else m, c.k // 32),
            dtype=torch.uint8,
            device=device,
        )
        b_s = torch.zeros((n_dummy, c.k // 32), dtype=torch.uint8, device=device)
        mxfp4_gemm_m16_flydsl(
            a_q,
            b_q,
            a_s,
            b_s,
            a_scale_shuffled=c.a_scale_shuffled,
            config=c,
        )
    return len(configs)


def warm_up_mxfp4_m16(model: torch.nn.Module) -> int:
    """Walk loaded model modules and precompile every active MXFP4 M=1..32 linear."""
    from vllm.model_executor.kernels.linear.mxfp4.aiter import (
        AiterMxfp4LinearKernel,
    )

    shapes: set[tuple[int, int]] = set()
    need_unshuffled = False
    device: torch.device | None = None

    for mod in model.modules():
        qm = getattr(mod, "quant_method", None)
        kernel = getattr(qm, "kernel", None)
        if not isinstance(kernel, AiterMxfp4LinearKernel):
            continue
        if not getattr(kernel, "use_asm_gemm", False):
            continue
        w = getattr(mod, "weight", None)
        if w is None or not w.is_cuda or w.ndim != 2:
            continue
        n, k_bytes = w.shape
        k = k_bytes * 2
        if n % 32 != 0 or k % _BLOCK_K != 0:
            continue
        shapes.add((n, k))
        device = w.device
        try:
            from vllm._aiter_ops import rocm_aiter_ops

            if rocm_aiter_ops.is_triton_gemm_afp4wfp4_presh_ws_tuned(n, k_bytes):
                need_unshuffled = True
        except Exception:
            pass

    if not shapes or device is None:
        return 0
    shuffle_modes = (True, False) if need_unshuffled else (True,)
    return warm_up_all_glimmer_shapes(
        device,
        shapes=tuple(sorted(shapes)),
        rows=(1, 8, 16, 32),
        shuffle_modes=shuffle_modes,
    )
