# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) Fused `gate_up` Hardware FP4 MFMA
+ `SiLU * up` + Dynamic Block-32 `MXFP4 / E8M0` Quantization v2 (`M = 1..32`).

Targets Muse Glimmer 1.5 30B MXFP4 MLPs (`gate_up_proj`: `N_total = 39936`,
`N_half = 19968`, `K = 6656`, `1 <= M <= 32`) with **zero weight repacking**
and **zero G2S DMA (`dma == 0` everywhere)**:

  - Reads unmodified `AiterMxfp4LinearKernel` `bpreshuffle` (`layout=(16,16)`)
    FP4 weights (`gate` rows `0..N_half-1`, `up` rows `N_half..2*N_half-1`)
    and `e8m0_shuffle` (`32x8`) E8M0 weight scales directly via pure coalesced
    VGPR `buffer_load_dwordx4` (`dma == 0` -> immune to CDNA4 OOO G2S/VGPR
    `vmcnt` hardware races).
  - Shares activation `A` (`2x` fewer `A` loads) across paired `(gate, up)`
    N-tiles (`N_half_wave = 32` = `2` gate 16-row tiles + `2` up 16-row tiles
    = 1 complete MXFP4 block-32 quantization group!).
  - Upgrades over v1 (`fused_gate_up_silu_mxfp4_flydsl.py`):
      1. **Mandatory `_run_compiled` dispatch** (`retraces == 0`, 0 startup
         re-trace blowup).
      2. **64-bank XOR-swizzled `ds_write_b128` / `ds_read_b128`** for `a_mode=1`
         (`0` extra cycles on `rocjitsu --plugin lds-banks`) AND reads `A`
         from LDS **once** per block into VGPRs shared across BOTH `gate` and
         `up` MFMAs (`4x` fewer `A` DS reads vs v1's split64 double-reads).
      3. **`soff` constant-offset folding** for `W` tiles (`lane * 16` single
         VGPR) -> `<= 84` VGPRs (`5–6+` waves/SIMD) for `M <= 16`, `0` spills,
         `priv == 0`, `kloop_vm0 == 0`, `KARG_PRELOAD == 14`.
      4. **Zero-`FillFunctor` deterministic super-row 0 zero-pad** inside the
         epilogue for `out_shuffle=True`, while preserving AITER's `pad256(M)`
         scale buffer contract.
      5. **Exact bit-for-bit parity** (`diff_bytes == 0`) with live
         `mxfp4_m16_flydsl` + `glimmer_silu_mxfp4_quant` (`bf16(bf16(silu(
         bf16(gate))) * bf16(up))` + AITER RoundUp E8M0 + CDNA4
         `v_cvt_scalef32_pk_fp4_f32`) and strict `diff_bytes == 0` row
         invariance across `M in 1..32`.
      6. **Per-bucket silicon sweep override** via
         `VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC`.
"""

import functools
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
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

_BLOCK_K = 256  # 8 MXFP4 block-32 groups = 128 packed bytes/row = 2 K=128 MFMAs
_XCDS = 8
_MXFP4_GROUP = 32
_AMAX_FLOOR = 1e-10
_INV_FP4_MAX = 1.0 / 6.0
_NEG_LOG2E = -1.4426950408889634
# CDNA (gfx9xx) AMD buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
_OOB_SENTINEL = 0x7FFFFFFF

_FP4X2_DTYPE = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", torch.uint8)

SHUFFLE_NONE = 0
SHUFFLE_ALWAYS = 1
SHUFFLE_M_GE_32 = 2

MAX_FUSED_M = 32

# Production Muse Glimmer 1.5 30B target MLP gate_up shape: (N_half, K).
GLIMMER_GATE_UP_SHAPES: tuple[tuple[int, int], ...] = (
    (19968, 6656),  # 52x target MLP gate_up_proj (N_total = 39936)
)


@dataclass(frozen=True)
class FusedGuM16V2Config:
    """One compiled FlyDSL gfx950 fused gate_up + SiLU*up + MXFP4 v2 variant."""

    k: int
    ms: int = 1  # 16-row M-tiles/wave (1: M<=16, 2: M<=32)
    nw: int = 1  # N-waves per WG; each owns 32 gate + 32 up cols (N_half_tile=32*nw)
    kw: int = 4  # in-WG K-split waves per N-wave (1, 2, 4)
    a_mode: int = (
        1  # 0: direct 0-LDS A load (`da`); 1: coalesced 128B A -> 64b LDS (`la`)
    )
    a_scale_shuffled: bool = True  # input A scale layout (True: e8m0_shuffle)
    out_shuffle: bool = True  # output Y scale layout (True: e8m0_shuffle)
    out_pad_unshuf: bool = False  # SHUFFLE_M_GE_32 unshuffled padded stride
    weight_cache: int = 2  # 2 = non-temporal `nt` streaming on bpreshuffle W; 0 = L2

    def __post_init__(self) -> None:
        assert self.k > 0 and self.k % _BLOCK_K == 0
        assert self.ms in (1, 2)
        assert self.nw in (1, 2, 4)
        assert 1 <= self.kw <= self.k // _BLOCK_K
        assert self.nw * self.kw <= 8
        assert self.a_mode in (0, 1)
        assert self.weight_cache in (0, 2)

    @property
    def bm(self) -> int:
        return 16 * self.ms

    @property
    def n_half_tile(self) -> int:
        return 32 * self.nw

    @property
    def waves(self) -> int:
        return self.nw * self.kw

    @property
    def threads(self) -> int:
        return self.waves * 64

    @property
    def short_spec(self) -> str:
        am = "da" if self.a_mode == 0 else "la"
        return f"nh{self.n_half_tile}_w{self.nw}x{self.kw}_{am}_c{self.weight_cache}"

    @property
    def tag(self) -> str:
        am = "da" if self.a_mode == 0 else "la"
        ash = "ash1" if self.a_scale_shuffled else "ash0"
        osh = "osh1" if self.out_shuffle else f"osh0_ps{int(self.out_pad_unshuf)}"
        return (
            f"k{self.k}_m{self.ms}_nh{self.n_half_tile}"
            f"_w{self.nw}x{self.kw}_{am}_{ash}_{osh}_c{self.weight_cache}"
        )


def _m_bucket(m: int) -> int:
    if m <= 1:
        return 1
    if m <= 4:
        return 4
    if m <= 8:
        return 8
    if m <= 16:
        return 16
    return 32


def _parse_single_spec(spec: str) -> tuple[int, int, int, int] | None:
    """Parse `nh{32|64|128}_w{nw}x{kw}_{da|la}_c{0|2}` -> `(nw, kw, a_mode, cache)`."""
    parts = spec.strip().lower().split("_")
    if len(parts) != 4 or not parts[0].startswith("nh") or not parts[1].startswith("w"):
        return None
    if parts[2] not in ("da", "la") or not parts[3].startswith("c"):
        return None
    try:
        nh = int(parts[0][2:])
        nw_s, kw_s = parts[1][1:].split("x", 1)
        nw, kw = int(nw_s), int(kw_s)
        a_mode = 0 if parts[2] == "da" else 1
        cache = int(parts[3][1:])
    except ValueError:
        return None
    if nh != 32 * nw or nw not in (1, 2, 4) or kw < 1 or nw * kw > 8:
        return None
    if cache not in (0, 2):
        return None
    return nw, kw, a_mode, cache


_PINNED_SERVING_SPEC = "1=nh32_w1x2_la_c2"


def _parse_spec_env(raw: str) -> dict[str, tuple[int, int, int, int] | None]:
    """Parse `VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC`.

    Format: semicolon-separated `bucket=spec` entries, e.g.
      `1=nh32_w1x4_da_c2;16=nh32_w1x4_la_c2;32=nh32_w1x2_la_c2`
    or `*=nh32_w1x4_la_c2` (wildcard) or `32=off`.
    """
    out: dict[str, tuple[int, int, int, int] | None] = {}
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            key, val = item.split("=", 1)
            key, val = key.strip().lower(), val.strip().lower()
        else:
            key, val = "*", item.lower()
        if val == "off":
            out[key] = None
        else:
            parsed = _parse_single_spec(val)
            if parsed is not None:
                out[key] = parsed
    return out


def pick_fused_gu_m16_v2_config(
    m: int,
    n_half: int,
    k: int,
    *,
    a_scale_shuffled: bool = True,
    out_shuffle: bool = True,
    out_pad_unshuf: bool = False,
) -> FusedGuM16V2Config | None:
    """Select the MI355X tile for `1 <= M <= 32`, `N_half % 32 == 0`, `K % 256 == 0`.

    Default `(nw=1, kw=4)` matches live `mxfp4_m16` (`SERVING_MXFP4_M16_TILES`
    for `M=1, 16`) across all `M in 1..32`, guaranteeing strict `diff_bytes == 0`
    row invariance (`M=1 == M=16 == M=32`) and `diff_bytes == 0` parity against
    `mxfp4_m16(kw=4) + glimmer_silu_mxfp4_quant`.
    """
    assert k > 0 and k % _BLOCK_K == 0, f"K={k} must be a positive multiple of 256"
    assert n_half > 0 and n_half % 32 == 0, f"N_half={n_half} must be div by 32"
    if not (1 <= m <= 32):
        return None
    total_blocks = k // _BLOCK_K
    ms = 1 if m <= 16 else 2

    env_spec = envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC.strip()
    pinned_overlay = env_spec.startswith("+")
    spec_raw = (
        f"{_PINNED_SERVING_SPEC};{env_spec[1:]}"
        if pinned_overlay
        else (env_spec or _PINNED_SERVING_SPEC)
    )
    if spec_raw:
        table = _parse_spec_env(spec_raw)
        strict_pinned = pinned_overlay or (spec_raw == _PINNED_SERVING_SPEC)
        if strict_pinned and (
            (n_half, k) != (19968, 6656) or str(m) not in table
        ):
            return None
        b_exact = str(m)
        b_buck = str(_m_bucket(m))
        for key in (b_exact, b_buck, "*"):
            if key in table:
                entry = table[key]
                if entry is None:
                    return None
                nw, kw, a_mode, cache = entry
                if n_half % (32 * nw) != 0:
                    nw = 1
                kw = min(kw, total_blocks)
                return FusedGuM16V2Config(
                    k=k,
                    ms=ms,
                    nw=nw,
                    kw=kw,
                    a_mode=a_mode,
                    a_scale_shuffled=a_scale_shuffled,
                    out_shuffle=out_shuffle,
                    out_pad_unshuf=out_pad_unshuf,
                    weight_cache=cache,
                )

    nw = 1
    kw = min(4 if total_blocks >= 4 else 2, total_blocks)
    # For M <= 8, direct L1 A (`da`, 0 B K-loop LDS) touches <= 8 cache lines;
    # for M = 9..32, coalesced 128 B A -> 64-bank ds_b128 (`la`).
    a_mode = 0 if m <= 8 else 1
    return FusedGuM16V2Config(
        k=k,
        ms=ms,
        nw=nw,
        kw=kw,
        a_mode=a_mode,
        a_scale_shuffled=a_scale_shuffled,
        out_shuffle=out_shuffle,
        out_pad_unshuf=out_pad_unshuf,
        weight_cache=2,
    )


def sweep_fused_gu_m16_v2_configs(
    m: int,
    n_half: int,
    k: int,
    *,
    a_scale_shuffled: bool = True,
    out_shuffle: bool = True,
    out_pad_unshuf: bool = False,
) -> list[FusedGuM16V2Config]:
    """Return curated low-VGPR dma==0 sweep candidates for MI355X silicon."""
    assert k > 0 and k % _BLOCK_K == 0 and n_half > 0 and n_half % 32 == 0
    total_blocks = k // _BLOCK_K
    ms = 1 if m <= 16 else 2

    out: list[FusedGuM16V2Config] = []
    seen: set[FusedGuM16V2Config] = set()
    default_cfg = pick_fused_gu_m16_v2_config(
        m,
        n_half,
        k,
        a_scale_shuffled=a_scale_shuffled,
        out_shuffle=out_shuffle,
        out_pad_unshuf=out_pad_unshuf,
    )
    if default_cfg is not None:
        out.append(default_cfg)
        seen.add(default_cfg)

    specs = [
        # (nw, kw, cache)
        (1, 4, 2),  # nh32, 624 WGs, 4 K-waves (256 threads, nt streaming)
        (1, 4, 0),  # nh32, 624 WGs, 4 K-waves (L2 cached)
        (1, 2, 2),  # nh32, 624 WGs, 2 K-waves (exact 13+13 split for K=6656)
        (1, 1, 2),  # nh32, 624 WGs, 1 K-wave (0 B epilogue LDS, 0 barriers for da!)
        (2, 2, 2),  # nh64, 312 WGs, 2 N-waves x 2 K-waves (256 threads)
        (2, 4, 2),  # nh64, 312 WGs, 2 N-waves x 4 K-waves (512 threads)
        (4, 2, 2),  # nh128, 156 WGs, 4 N-waves x 2 K-waves (512 threads)
    ]
    for nw, kw, cache in specs:
        if n_half % (32 * nw) != 0 or kw > total_blocks:
            continue
        for a_mode in (0, 1):
            cfg = FusedGuM16V2Config(
                k=k,
                ms=ms,
                nw=nw,
                kw=kw,
                a_mode=a_mode,
                a_scale_shuffled=a_scale_shuffled,
                out_shuffle=out_shuffle,
                out_pad_unshuf=out_pad_unshuf,
                weight_cache=cache,
            )
            if cfg not in seen:
                seen.add(cfg)
                out.append(cfg)
    return out


# ---------------------------------------------------------------------------
# Pure-FlyDSL MLIR/ROCDL helpers (zero aiter dependency, zero inline asm, dma=0)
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
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_i32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return fx.Int32(
            rocdl.RawPtrBufferLoadOp(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_store_i32(val_i32, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Int32(val_i32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_u8(val_i32, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Uint8(val_i32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def lds_a3_ptr(base_i32, byte_off_i32):
        addr = fx.Int32(base_i32) + fx.Int32(byte_off_i32)
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def lds_write_v4i32(v4, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(v4), p, alignment=16)

    def lds_read_v4i32(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return llvm.LoadOp(T.vec(4, T.i32), p, alignment=16).result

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

    def fabs_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(T.f32, "llvm.fabs.f32", [fx.as_ir_value(a)], [], [])
        )

    def maxnum_f32(a, b):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.maxnum.f32",
                [fx.as_ir_value(a), fx.as_ir_value(b)],
                [],
                [],
            )
        )

    def pk_bf16_round_pair(a_f32, b_f32):
        i32, f32 = fx.Int32, fx.Float32
        pk = i32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(f32(a_f32)), fx.as_ir_value(f32(b_f32))
            )
        )
        return (pk << i32(16)).bitcast(f32), (pk & i32(-65536)).bitcast(f32)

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
        buf_store_i32=buf_store_i32,
        buf_store_u8=buf_store_u8,
        lds_a3_ptr=lds_a3_ptr,
        lds_write_v4i32=lds_write_v4i32,
        lds_read_v4i32=lds_read_v4i32,
        bpermute=bpermute,
        fabs_f32=fabs_f32,
        maxnum_f32=maxnum_f32,
        pk_bf16_round_pair=pk_bf16_round_pair,
        wave_sync=wave_sync,
    )


def _swiz_col16(fx, row_i32, col16_i32):
    """Provably 0-bank-conflict 64-bank CDNA4 XOR swizzle for 128-byte rows."""
    return col16_i32 ^ ((row_i32.shrui(fx.Int32(1))) & fx.Int32(7))


def _shuffled_scale_offset(fx, row_lo16, row_hi16, group):
    """Within-32-row-super-row byte offset matching `aiter::mx_scale_shuffle_idx`."""
    i32 = fx.Int32
    return (
        group.shrui(i32(3)) * i32(256)
        + (group & i32(3)) * i32(64)
        + row_lo16 * i32(4)
        + (group & i32(4)).shrui(i32(1))
        + row_hi16
    )


def _mx_e8m0_roundup(fx, amax):
    """Exact AITER `fp_f32_to_e8m0_scale<RoundUp, FP4_E2M1>` (`ceil_pow2(amax/6)`)."""
    i32, u32, f32 = fx.Int32, fx.Uint32, fx.Float32
    bits = (amax * f32(_INV_FP4_MAX)).bitcast(i32)
    exp = ((bits & i32(0x7FFFFFFF)) + i32(0x7FFFFF)).shrui(i32(23))
    e8m0 = (u32(exp) < u32(0xFF)).select(exp, i32(0xFF))
    scale_f32 = (e8m0 << i32(23)).bitcast(f32)
    return e8m0, scale_f32


def _run(launch, *args, device: torch.device | None = None) -> None:
    """Mandatory `_run_compiled` dispatch (caches `launch._cf`, 0 MLIR re-traces)."""
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    stream = (
        torch.cuda.current_stream(device)
        if device is not None
        else torch.cuda.current_stream()
    )
    _run_compiled(launch, *args, stream)


@functools.cache
def build_fused_gu_m16_v2_kernel(
    c: FusedGuM16V2Config,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
    e8m0_bias: int = 0,
):
    """Build native FlyDSL gfx950 dma==0 fused gate_up + SiLU*up + MXFP4 v2 kernel."""
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, llvm, scf = f.arith, f.llvm, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    k, ms, nw, kw = c.k, c.ms, c.nw, c.kw
    a_mode = c.a_mode
    a_shuf = c.a_scale_shuffled
    out_shuf = c.out_shuffle
    out_pad_unshuf = c.out_pad_unshuf

    total_blocks = k // _BLOCK_K
    threads = c.threads

    # Wave-private 64-bank XOR-swizzled 16x128B (2 KB) LDS per 16-row A tile.
    a_tile_bytes = 2048 if a_mode == 1 else 0
    kloop_wave_bytes = (ms * a_tile_bytes) if a_mode == 1 else 0
    # Epilogue stores 4 tiles per ms: gate0, gate1, up0, up1 (64 lanes * 16 B = 1024 B).
    epi_wave_bytes = (ms * 4 * 1024) if kw > 1 else 0
    raw_stride = max(kloop_wave_bytes, epi_wave_bytes)
    wave_stride = ((raw_stride + 255) // 256) * 256 if raw_stride > 0 else 0
    group_stride = kw * wave_stride
    total_lds_bytes = nw * group_stride
    use_lds = total_lds_bytes > 0
    assert total_lds_bytes <= 65536, f"LDS {total_lds_bytes} exceeds 64 KB for {c}"

    if use_lds:

        @fx.struct
        class Smem:
            raw: fx.Array[fx.Uint8, total_lds_bytes, 16]
    else:
        Smem = None

    mut_tag = ""
    if inject_race:
        mut_tag += "_race"
    if drop_silu:
        mut_tag += "_dropsilu"
    if e8m0_bias:
        mut_tag += f"_bias{e8m0_bias}"
    name = f"glimmer_mxfp4_m16_fused_gu_v2_{c.tag}{mut_tag}"

    # 14 dwords preloaded into CDNA4 user SGPRs; only p_ys left in kernarg mem.
    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_a",
        "p_as",
        "p_b",
        "p_bs",
        "m_rows",
        "n_half",
        "m_blocks",
        "n_blocks",
        "p_yq",
        force=preload,
    )
    def kernel(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_yq: fx.Int64,
        p_ys: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))

        # 8-XCD bijective WG swizzling keeping all m_blocks of a group on same XCD.
        wg_id = f.uniform_i32(fx.block_idx.x)
        xcd = wg_id % i32(_XCDS)
        slot = wg_id // i32(_XCDS)
        m_block = f.uniform_i32(slot % m_blocks)
        n_slot = slot // m_blocks
        n_block = f.uniform_i32(n_slot * i32(_XCDS) + xcd)

        if n_block < n_blocks:
            k_wave = f.uniform_i32(wave % i32(kw))
            nw_idx = f.uniform_i32(wave // i32(kw))

            m_tile = f.uniform_i32(m_block * i32(ms))
            g_idx = f.uniform_i32(n_block * i32(nw) + nw_idx)
            n_half_groups = f.uniform_i32(n_half.shrui(i32(5)))  # N_half // 32

            if g_idx < n_half_groups:
                col = lane & i32(15)
                part = lane.shrui(i32(4))

                a_row_bytes = k // 2
                scale_cols = k // 32
                b_tile_stride = 8 * k  # 16 rows * (K / 2) bytes

                # Strictly wave-uniform SGPR buffer descriptors -> 0 waterfalls.
                a_buf = f.make_rsrc(p_a, f.uniform_i32(m_rows * i32(a_row_bytes)))
                if const_expr(a_shuf):
                    m32_base = f.uniform_i32(m_tile.shrui(i32(1)))
                    m_hi = f.uniform_i32(m_tile & i32(1))
                    sa_m_shift = f.uniform_i32(m_hi * i32(8))
                    as_buf = f.make_rsrc(p_as + i64(m32_base) * i64(k), i32(k))
                else:
                    sa_m_shift = i32(0)
                    as_buf = f.make_rsrc(p_as, f.uniform_i32(m_rows * i32(scale_cols)))

                # Zero-repack bpreshuffle gate & up weight descriptors:
                # gate group g_idx -> tiles (2*g_idx, 2*g_idx + 1)
                # up   group g_idx -> tiles (2*g_idx + N_half//16, +1)
                n_tile_gate = f.uniform_i32(g_idx << i32(1))
                n_half_tiles = f.uniform_i32(n_half.shrui(i32(4)))
                b_gate_buf = f.make_rsrc(
                    p_b + i64(n_tile_gate) * i64(b_tile_stride),
                    i32(2 * b_tile_stride),
                )
                b_up_buf = f.make_rsrc(
                    p_b + i64(n_tile_gate + n_half_tiles) * i64(b_tile_stride),
                    i32(2 * b_tile_stride),
                )
                # Zero-repack e8m0_shuffle gate & up weight scale descriptors:
                bs_gate_buf = f.make_rsrc(p_bs + i64(g_idx) * i64(k), i32(k))
                bs_up_buf = f.make_rsrc(
                    p_bs + i64(g_idx + n_half_groups) * i64(k), i32(k)
                )

                if const_expr(use_lds):
                    raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
                    lds_base = f.uniform_i32(i32(fx.ptrtoint(raw)))
                    lds_group = f.uniform_i32(lds_base + nw_idx * i32(group_stride))
                    lds_own = f.uniform_i32(lds_group + k_wave * i32(wave_stride))
                else:
                    lds_group = i32(0)
                    lds_own = i32(0)

                # Single lane_x16 VGPR for all W loads (tile/half offsets folded in
                # soff!).
                lane_x16 = lane * i32(16)
                lane_x4 = lane * i32(4)

                if const_expr(a_shuf):
                    as_voff = lane_x4
                    sa_bp_k0_m0 = sa_bp_k1_m0 = sa_bp_k0_m1 = sa_bp_k1_m1 = i32(0)
                    sa_byte_shift = i32(0)
                else:
                    sr = lane.shrui(i32(1))
                    sk_half = lane & i32(1)
                    as_voff = (m_tile * i32(16) + sr) * i32(scale_cols) + sk_half * i32(
                        4
                    )
                    sa_bp_k0_m0 = (col * i32(2)) << i32(2)
                    sa_bp_k1_m0 = (col * i32(2) + i32(1)) << i32(2)
                    sa_bp_k0_m1 = ((col + i32(16)) * i32(2)) << i32(2)
                    sa_bp_k1_m1 = ((col + i32(16)) * i32(2) + i32(1)) << i32(2)
                    sa_byte_shift = part * i32(8)

                if const_expr(a_mode == 0):
                    # Direct 0-LDS A offsets (k_sub=1 adds +64 via uniform soff!).
                    a_voff_direct = [
                        ((m_tile + i32(a)) * i32(16) + col) * i32(a_row_bytes)
                        + part * i32(16)
                        for a in range_constexpr(ms)
                    ]
                    a_voff_coal = []
                    a_lds_wr = []  # noqa: F841
                    a_lds_rd0 = i32(0)
                    a_lds_rd1 = i32(0)  # noqa: F841
                else:
                    # Coalesced 128 B/row A loads -> 64-bank XOR
                    # ds_write_b128/ds_read_b128.
                    # Fold `+ 8 * a_row_bytes` (rb=1) into uniform `a_soff` and derive
                    # `wr1 = (wr0 ^ 64)` at `base_a + 1024` & `rd1 = rd0 ^ 64` locally
                    # so only 1 voff/ms + 2 LDS offset VGPRs stay live across the
                    # K-loop!
                    a_r = lane.shrui(i32(3))  # 0..7
                    a_c = lane & i32(7)  # 0..7
                    a_voff_direct = []
                    a_voff_coal = [
                        ((m_tile + i32(a)) * i32(16) + a_r) * i32(a_row_bytes)
                        + a_c * i32(16)
                        for a in range_constexpr(ms)
                    ]
                    a_lds_wr0 = a_r * i32(128) + _swiz_col16(fx, a_r, a_c) * i32(16)
                    a_lds_rd0 = col * i32(128) + _swiz_col16(fx, col, part) * i32(16)

                def load_w_half(b_buf, bs_buf, blk):
                    w_soff = f.uniform_i32(blk * i32(2048))
                    bs_soff = f.uniform_i32(blk * i32(256))
                    w0 = f.buf_load_v4i32(
                        b_buf, lane_x16, w_soff, cache_modifier=c.weight_cache
                    )
                    w1 = f.buf_load_v4i32(
                        b_buf,
                        lane_x16,
                        f.uniform_i32(w_soff + i32(1024)),
                        cache_modifier=c.weight_cache,
                    )
                    w2 = f.buf_load_v4i32(
                        b_buf,
                        lane_x16,
                        f.uniform_i32(w_soff + i32(b_tile_stride)),
                        cache_modifier=c.weight_cache,
                    )
                    w3 = f.buf_load_v4i32(
                        b_buf,
                        lane_x16,
                        f.uniform_i32(w_soff + i32(b_tile_stride + 1024)),
                        cache_modifier=c.weight_cache,
                    )
                    sb = f.buf_load_i32(
                        bs_buf, lane_x4, bs_soff, cache_modifier=c.weight_cache
                    )
                    return [w0, w1, w2, w3], sb

                def load_a_blk(blk):
                    a_soff = f.uniform_i32(blk * i32(128))
                    as_soff = f.uniform_i32(
                        blk * i32(256) if const_expr(a_shuf) else blk * i32(8)
                    )
                    sa_reg = f.buf_load_i32(as_buf, as_voff, as_soff, cache_modifier=0)
                    a_regs = []
                    if const_expr(a_mode == 0):
                        a_soff_hi = f.uniform_i32(a_soff + i32(64))
                        for a in range_constexpr(ms):
                            a_regs.append(
                                f.buf_load_v4i32(
                                    a_buf, a_voff_direct[a], a_soff, cache_modifier=0
                                )
                            )
                            a_regs.append(
                                f.buf_load_v4i32(
                                    a_buf, a_voff_direct[a], a_soff_hi, cache_modifier=0
                                )
                            )
                    else:
                        a_soff_rb1 = f.uniform_i32(a_soff + i32(8 * a_row_bytes))
                        for a in range_constexpr(ms):
                            a_regs.append(
                                f.buf_load_v4i32(
                                    a_buf,
                                    a_voff_coal[a],
                                    a_soff,
                                    cache_modifier=0,
                                )
                            )
                            a_regs.append(
                                f.buf_load_v4i32(
                                    a_buf,
                                    a_voff_coal[a],
                                    a_soff_rb1,
                                    cache_modifier=0,
                                )
                            )
                    return sa_reg, a_regs

                def unpack_sa(raw_sa):
                    if const_expr(a_shuf):
                        if const_expr(ms == 1):
                            return raw_sa.shrui(sa_m_shift)
                        return raw_sa
                    b0 = (f.bpermute(sa_bp_k0_m0, raw_sa).shrui(sa_byte_shift)) & i32(
                        0xFF
                    )
                    b2 = (f.bpermute(sa_bp_k1_m0, raw_sa).shrui(sa_byte_shift)) & i32(
                        0xFF
                    )
                    if const_expr(ms == 1):
                        return b0 | (b2 << i32(16))
                    b1 = (f.bpermute(sa_bp_k0_m1, raw_sa).shrui(sa_byte_shift)) & i32(
                        0xFF
                    )
                    b3 = (f.bpermute(sa_bp_k1_m1, raw_sa).shrui(sa_byte_shift)) & i32(
                        0xFF
                    )
                    return b0 | (b1 << i32(8)) | (b2 << i32(16)) | (b3 << i32(24))

                def prepare_a_ops(a_regs):
                    """Return `[a_h0_list, a_h1_list]` ready for BOTH gate & up MFMAs.

                    In `a_mode == 1`, stages `A` into wave-private 64-bank XOR LDS via
                    `ds_write_b128` and reads `a_h0, a_h1` ONCE via `ds_read_b128`,
                    reusing the VGPRs across both `gate` and `up` MFMAs (zero 2nd
                    read!).
                    """
                    if const_expr(a_mode == 0):
                        a_h0 = [a_regs[2 * a] for a in range_constexpr(ms)]
                        a_h1 = [a_regs[2 * a + 1] for a in range_constexpr(ms)]
                        return a_h0, a_h1
                    idx = 0
                    a_lds_wr1 = a_lds_wr0 ^ i32(64)
                    for a in range_constexpr(ms):
                        base_a = f.uniform_i32(lds_own + i32(a * a_tile_bytes))
                        f.lds_write_v4i32(a_regs[idx], base_a, a_lds_wr0)
                        f.lds_write_v4i32(
                            a_regs[idx + 1],
                            f.uniform_i32(base_a + i32(1024)),
                            a_lds_wr1,
                        )
                        idx += 2
                    f.wave_sync()
                    a_h0 = []
                    a_h1 = []
                    a_lds_rd1 = a_lds_rd0 ^ i32(64)
                    for a in range_constexpr(ms):
                        base_a = f.uniform_i32(lds_own + i32(a * a_tile_bytes))
                        a_h0.append(f.lds_read_v4i32(base_a, a_lds_rd0))
                        a_h1.append(f.lds_read_v4i32(base_a, a_lds_rd1))
                    # Wave-private LDS done for this block; free for reuse next iter.
                    f.wave_sync()
                    return a_h0, a_h1

                def compute_w_pair(w_regs, sb_reg, sa_eff, a_h0, a_h1, acc_list):
                    out_acc = list(acc_list)
                    for k_sub in range_constexpr(2):
                        a_ops = a_h0 if const_expr(k_sub == 0) else a_h1
                        for b in range_constexpr(2):
                            b_op = w_regs[2 * b + k_sub]
                            opsel_b = k_sub * 2 + b
                            for a in range_constexpr(ms):
                                opsel_a = (
                                    k_sub * 2
                                    if const_expr(ms == 1)
                                    else (k_sub * 2 + a)
                                )
                                idx = a * 2 + b
                                out_acc[idx] = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                    T.vec(4, T.f32),
                                    [
                                        b_op,
                                        a_ops[a],
                                        out_acc[idx],
                                        4,
                                        4,
                                        opsel_b,
                                        sb_reg,
                                        opsel_a,
                                        sa_eff,
                                    ],
                                )
                    return out_acc

                # Deterministic uneven-safe block partition across kw K-waves.
                base_cnt = total_blocks // kw
                rem_blk = total_blocks % kw
                start_blk = f.uniform_i32(
                    k_wave * i32(base_cnt)
                    + (k_wave < i32(rem_blk)).select(k_wave, i32(rem_blk))
                )
                cnt_blk = f.uniform_i32(
                    i32(base_cnt) + (k_wave < i32(rem_blk)).select(i32(1), i32(0))
                )

                n_acc_half = ms * 2
                zero_v4 = fx.as_ir_value(Vec.filled(4, 0.0, f32))
                init_g = [zero_v4] * n_acc_half
                init_u = [zero_v4] * n_acc_half

                # Prologue: prefetch block 0 gate weights + shared A.
                wg_p0, sbg_p0 = load_w_half(b_gate_buf, bs_gate_buf, start_blk)
                sa_p0, a_p0 = load_a_blk(start_blk)
                fx.rocdl.sched_barrier(0)
                n_a = len(a_p0)

                def _pack(ag, au, wg, sbg, sa, ar):
                    return [fx.as_ir_value(v) for v in (*ag, *au, *wg, sbg, sa, *ar)]

                def _unpack(vals):
                    off = 0
                    ag = vals[off : off + n_acc_half]
                    off += n_acc_half
                    au = vals[off : off + n_acc_half]
                    off += n_acc_half
                    wg = vals[off : off + 4]
                    off += 4
                    sbg = i32(vals[off])
                    off += 1
                    sa = i32(vals[off])
                    off += 1
                    ar = vals[off : off + n_a]
                    return ag, au, wg, sbg, sa, ar

                # Single-block staggered Gate/Up ping-pong rolled scf.ForOp:
                #   Step 1: prefetch W_up[b] (5 nt loads) -> prepare shared A[b] once
                #           -> compute W_gate[b] (vmcnt(5) > 0!)
                #   Step 2: prefetch A[b+1] FIRST, then W_gate[b+1] (5 nt loads)
                #           -> compute W_up[b] using same shared A[b] VGPRs (vmcnt >=
                # 5!)
                # ZERO back-edge copies, kloop_vm0 == 0, dma == 0, HALF W VGPRs!
                idx_ty = f.IndexType.get()
                main_iters = f.uniform_i32(cnt_blk - i32(1))
                lb = arith.ConstantOp(idx_ty, 0).result
                ub = arith.IndexCastOp(idx_ty, fx.as_ir_value(main_iters)).result
                step = arith.ConstantOp(idx_ty, 1).result
                loop = scf.ForOp(
                    lb, ub, step, _pack(init_g, init_u, wg_p0, sbg_p0, sa_p0, a_p0)
                )
                with f.InsertionPoint(loop.body):
                    iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                    blk = f.uniform_i32(start_blk + iv)
                    nxt_blk = f.uniform_i32(blk + i32(1))
                    ag, au, wg_cur, sbg, sa_raw, a_cur = _unpack(
                        list(loop.inner_iter_args)
                    )

                    # Step 1: prefetch W_up[blk] while computing W_gate[blk].
                    wu, sbu = load_w_half(b_up_buf, bs_up_buf, blk)
                    fx.rocdl.sched_barrier(0)
                    a_h0, a_h1 = prepare_a_ops(a_cur)
                    sa_eff = unpack_sa(sa_raw)
                    ag = compute_w_pair(wg_cur, sbg, sa_eff, a_h0, a_h1, ag)
                    fx.rocdl.sched_barrier(0)

                    # Step 2: prefetch W_gate[blk+1] (5 nt loads, reuses dead
                    # W_gate[blk]
                    # VGPRs) while computing W_up[blk] -> strictly positive vmcnt >= 5!
                    # Issue A[blk+1] RIGHT AFTER W_up[blk] completes so A[blk+1] reuses
                    # dead A[blk] VGPRs (-9 VGPRs peak -> <= 84 VGPRs = 6 w/SIMD!).
                    # Next iter's Step 1 issues 5 W_up loads before consuming A[blk+1],
                    # keeping vmcnt >= 5 across the backedge too!
                    wg_n, sbg_n = load_w_half(b_gate_buf, bs_gate_buf, nxt_blk)
                    fx.rocdl.sched_barrier(0)
                    au = compute_w_pair(wu, sbu, sa_eff, a_h0, a_h1, au)
                    fx.rocdl.sched_barrier(0)
                    sa_n, a_n = load_a_blk(nxt_blk)
                    fx.rocdl.sched_barrier(0)

                    scf.YieldOp(_pack(ag, au, wg_n, sbg_n, sa_n, a_n))

                ag, au, wg_l, sbg_l, sa_l, a_l = _unpack(list(loop.results))

                # Peeled final block (start_blk + cnt_blk - 1): zero wasted HBM traffic.
                last_blk = f.uniform_i32(start_blk + main_iters)
                wu_l, sbu_l = load_w_half(b_up_buf, bs_up_buf, last_blk)
                fx.rocdl.sched_barrier(0)
                a_h0_l, a_h1_l = prepare_a_ops(a_l)
                sa_eff_l = unpack_sa(sa_l)
                ag = compute_w_pair(wg_l, sbg_l, sa_eff_l, a_h0_l, a_h1_l, ag)
                fx.rocdl.sched_barrier(0)
                au = compute_w_pair(wu_l, sbu_l, sa_eff_l, a_h0_l, a_h1_l, au)

                # Epilogue Step 1: deterministic in-WG K-wave reduction (if kw > 1).
                # 0-bank-conflict ds_write_b128 / ds_read_b128, 1 barrier total.
                all_acc = [*ag, *au]
                if const_expr(kw > 1):
                    if k_wave > i32(0):
                        for t_idx in range_constexpr(4 * ms):
                            p_wr = f.lds_a3_ptr(lds_own, i32(t_idx * 1024) + lane_x16)
                            llvm.StoreOp(all_acc[t_idx], p_wr, alignment=16)
                    if const_expr(not inject_race):
                        fx.gpu.barrier()

                # Epilogue Step 2: Zero-LDS in-wave SiLU*up + block-32 MXFP4 quant!
                if k_wave == i32(0):
                    # Construct output buffers in epilogue (saves SGPRs in K-loop).
                    yq_row_bytes = f.uniform_i32(n_half.shrui(i32(1)))
                    yq_buf = f.make_rsrc(p_yq, f.uniform_i32(m_rows * yq_row_bytes))
                    scale_n_pad = f.uniform_i32(
                        ((n_half_groups + i32(7)) // i32(8)) * i32(8)
                    )
                    unshuf_stride = (
                        scale_n_pad if const_expr(out_pad_unshuf) else n_half_groups
                    )
                    if const_expr(out_shuf):
                        m32_out = f.uniform_i32(m_tile.shrui(i32(1)))
                        ys_buf = f.make_rsrc(
                            p_ys + i64(m32_out) * i64(scale_n_pad * i32(32)),
                            f.uniform_i32(scale_n_pad * i32(32)),
                        )
                    else:
                        ys_buf = f.make_rsrc(
                            p_ys, f.uniform_i32(m_rows * unshuf_stride)
                        )
                    log2e_neg = f32(_NEG_LOG2E)
                    one = f32(1.0)
                    src_a_bp = (((part & i32(1)) << i32(1)) * i32(16) + col) << i32(2)
                    src_b_bp = (
                        (((part & i32(1)) << i32(1)) + i32(1)) * i32(16) + col
                    ) << i32(2)
                    pack_shift = (part & i32(2)) << i32(3)
                    is_scale_leader = part == i32(0)
                    is_pad_leader = part == i32(1)

                    for a in range_constexpr(ms):
                        # Reduce gate0, gate1, up0, up1 in fixed order 0..kw-1.
                        red = []
                        for slot_i in range_constexpr(4):
                            t_idx = (
                                (a * 2 + slot_i)
                                if const_expr(slot_i < 2)
                                else (n_acc_half + a * 2 + (slot_i - 2))
                            )
                            av = Vec(all_acc[t_idx])
                            s0, s1, s2, s3 = (
                                f32(av[0]),
                                f32(av[1]),
                                f32(av[2]),
                                f32(av[3]),
                            )
                            if const_expr(kw > 1):
                                for w_i in range_constexpr(1, kw):
                                    p_rd = f.lds_a3_ptr(
                                        lds_group + i32(w_i * wave_stride),
                                        i32(t_idx * 1024) + lane_x16,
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
                            red.append((s0, s1, s2, s3))

                        # Match live mxfp4_m16 + glimmer_silu_mxfp4_quant bit-for-bit:
                        # bf16(bf16(silu(bf16(gate))) * bf16(up)).
                        y_vals = []
                        for half_i in range_constexpr(2):
                            gt = red[half_i]
                            ut = red[2 + half_i]
                            for p_i in range_constexpr(2):
                                g0, g1 = f.pk_bf16_round_pair(
                                    gt[2 * p_i], gt[2 * p_i + 1]
                                )
                                u0, u1 = f.pk_bf16_round_pair(
                                    ut[2 * p_i], ut[2 * p_i + 1]
                                )
                                if const_expr(drop_silu):
                                    a0, a1 = g0, g1
                                else:
                                    e0 = f32(
                                        fx.rocdl.exp2(
                                            T.f32, fx.as_ir_value(g0 * log2e_neg)
                                        )
                                    )
                                    e1 = f32(
                                        fx.rocdl.exp2(
                                            T.f32, fx.as_ir_value(g1 * log2e_neg)
                                        )
                                    )
                                    a0, a1 = f.pk_bf16_round_pair(
                                        g0 / (one + e0), g1 / (one + e1)
                                    )
                                h0, h1 = f.pk_bf16_round_pair(a0 * u0, a1 * u1)
                                y_vals.extend((h0, h1))

                        # Zero-LDS in-wave 32-col amax across the 4 part lanes.
                        m0 = f.maxnum_f32(f.fabs_f32(y_vals[0]), f.fabs_f32(y_vals[1]))
                        m1 = f.maxnum_f32(f.fabs_f32(y_vals[2]), f.fabs_f32(y_vals[3]))
                        m2 = f.maxnum_f32(f.fabs_f32(y_vals[4]), f.fabs_f32(y_vals[5]))
                        m3 = f.maxnum_f32(f.fabs_f32(y_vals[6]), f.fabs_f32(y_vals[7]))
                        amax = f.maxnum_f32(f.maxnum_f32(m0, m1), f.maxnum_f32(m2, m3))
                        amax = f.maxnum_f32(amax, f32(_AMAX_FLOOR))

                        for xor_d in (16, 32):
                            peer = (lane ^ i32(xor_d)) << i32(2)
                            remote = f.bpermute(peer, amax.bitcast(i32))
                            amax = f.maxnum_f32(amax, remote.bitcast(f32))

                        e8m0, scale_f32 = _mx_e8m0_roundup(fx, amax)
                        if const_expr(e8m0_bias != 0):
                            u32 = fx.Uint32
                            biased = e8m0 + i32(e8m0_bias)
                            e8m0 = (u32(biased) < u32(0xFF)).select(biased, i32(0xFF))
                            scale_f32 = (e8m0 << i32(23)).bitcast(f32)

                        # Hardware CDNA4 FP4 quant: 8 elements -> 1 i32.
                        packed = fx.as_ir_value(i32(0))
                        scale_ir = fx.as_ir_value(scale_f32)
                        for w_i in range_constexpr(4):
                            packed = fx.rocdl.cvt_scalef32_pk_fp4_f32(
                                T.i32,
                                packed,
                                fx.as_ir_value(y_vals[2 * w_i]),
                                fx.as_ir_value(y_vals[2 * w_i + 1]),
                                scale_ir,
                                w_i,
                            )
                        both_u32 = i32(packed)

                        # Re-pack via 2 ds_bpermutes -> 4 contiguous FP4 bytes/lane.
                        pa = f.bpermute(src_a_bp, both_u32)
                        pb = f.bpermute(src_b_bp, both_u32)
                        w_lo = (pa.shrui(pack_shift)) & i32(0xFFFF)
                        w_hi = (pb.shrui(pack_shift)) & i32(0xFFFF)
                        out_dw = w_lo | (w_hi << i32(16))

                        m_row = (m_tile + i32(a)) * i32(16) + col
                        valid_row = m_row < m_rows
                        q_off = m_row * yq_row_bytes + g_idx * i32(16) + part * i32(4)
                        f.buf_store_i32(
                            out_dw,
                            yq_buf,
                            valid_row.select(q_off, i32(_OOB_SENTINEL)),
                            i32(0),
                        )

                        if const_expr(out_shuf):
                            # Deterministic super-row 0 zero-fill (0 FillFunctor!).
                            if is_scale_leader:
                                row_hi16 = m_row.shrui(i32(4)) & i32(1)
                                s_off = _shuffled_scale_offset(fx, col, row_hi16, g_idx)
                                f.buf_store_u8(
                                    valid_row.select(e8m0, i32(0)),
                                    ys_buf,
                                    s_off,
                                    i32(0),
                                )
                            if const_expr(ms == 1):  # noqa: SIM102
                                if is_pad_leader:
                                    s_off_hi = _shuffled_scale_offset(
                                        fx, col, i32(1), g_idx
                                    )
                                    f.buf_store_u8(i32(0), ys_buf, s_off_hi, i32(0))
                        else:
                            if is_scale_leader & valid_row:
                                s_off = (
                                    m_row
                                    * (
                                        scale_n_pad
                                        if const_expr(out_pad_unshuf)
                                        else n_half_groups
                                    )
                                    + g_idx
                                )
                                f.buf_store_u8(e8m0, ys_buf, s_off, i32(0))

    @f.flyc.jit
    def launch(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_yq: fx.Int64,
        p_ys: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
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
            p_yq=p_yq,
            p_ys=p_ys,
            m_rows=m_rows,
            n_half=n_half,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def _alloc_mxfp4_out(
    device: torch.device, m: int, n_half: int, out_shuffle_mode: int
) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
    scale_n = n_half // _MXFP4_GROUP
    scale_n_pad = ((scale_n + 7) // 8) * 8
    y_q = torch.empty((m, n_half // 2), dtype=torch.uint8, device=device)
    if out_shuffle_mode == SHUFFLE_NONE:
        y_s = torch.empty((m, scale_n), dtype=torch.uint8, device=device)
        return y_q, y_s, False, False
    m_pad = ((m + 255) // 256) * 256 if m > 0 else 0
    y_s = torch.empty((m_pad, scale_n_pad), dtype=torch.uint8, device=device)
    if out_shuffle_mode == SHUFFLE_ALWAYS:
        return y_q, y_s, True, False
    do_shuffle = m >= 32
    return y_q, y_s, do_shuffle, not do_shuffle


def fused_gu_silu_mxfp4_m16_v2_flydsl(
    x_q: torch.Tensor,
    weight: torch.Tensor,
    x_scales: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    a_scale_shuffled: bool = True,
    out_shuffle_mode: int = SHUFFLE_ALWAYS,
    config: FusedGuM16V2Config | None = None,
    out_scales_buf: torch.Tensor | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
    e8m0_bias: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute 1-launch dma==0 fused `gate_up` FP4 MFMA + `SiLU*up` + MXFP4 quant."""
    a_u8 = x_q.view(torch.uint8)
    b_u8 = weight.view(torch.uint8)
    as_u8 = x_scales.view(torch.uint8)
    bs_u8 = weight_scale.view(torch.uint8)

    m, k_bytes = a_u8.shape
    n_total, wk_bytes = b_u8.shape
    assert wk_bytes == k_bytes, f"K mismatch: A={k_bytes}B vs W={wk_bytes}B"
    assert n_total % 64 == 0, f"N_total={n_total} must be a multiple of 64"
    n_half = n_total // 2
    k = k_bytes * 2
    scale_cols = k // 32
    assert k % _BLOCK_K == 0, f"K={k} must be a multiple of 256"

    if out_scales_buf is None:
        y_q, y_s, out_shuf, out_pad_unshuf = _alloc_mxfp4_out(
            a_u8.device, m, n_half, out_shuffle_mode
        )
    else:
        y_q = torch.empty((m, n_half // 2), dtype=torch.uint8, device=a_u8.device)
        y_s = out_scales_buf.view(torch.uint8)
        out_shuf = out_shuffle_mode == SHUFFLE_ALWAYS or (
            out_shuffle_mode == SHUFFLE_M_GE_32 and m >= 32
        )
        out_pad_unshuf = out_shuffle_mode == SHUFFLE_M_GE_32 and not out_shuf

    if m == 0 or n_half == 0:
        if out_shuffle_mode == SHUFFLE_NONE:
            return y_q, y_s
        return y_q.view(_FP4X2_DTYPE), y_s.view(_E8M0_DTYPE)

    assert 1 <= m <= MAX_FUSED_M, f"supports 1 <= M <= {MAX_FUSED_M}, got M={m}"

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

    c = config or pick_fused_gu_m16_v2_config(
        m,
        n_half,
        k,
        a_scale_shuffled=a_scale_shuffled,
        out_shuffle=out_shuf,
        out_pad_unshuf=out_pad_unshuf,
    )
    assert c is not None
    assert c.k == k and c.a_scale_shuffled == a_scale_shuffled
    assert c.out_shuffle == out_shuf and c.out_pad_unshuf == out_pad_unshuf

    m_blocks = -(-m // c.bm)
    n_blocks = -(-n_half // c.n_half_tile)
    grid = -(-n_blocks // _XCDS) * _XCDS * m_blocks

    _run(
        build_fused_gu_m16_v2_kernel(
            c,
            preload=preload_enabled(),
            inject_race=inject_race,
            drop_silu=drop_silu,
            e8m0_bias=e8m0_bias,
        ),
        a_u8.data_ptr(),
        as_u8.data_ptr(),
        b_u8.data_ptr(),
        bs_u8.data_ptr(),
        y_q.data_ptr(),
        y_s.data_ptr(),
        m,
        n_half,
        m_blocks,
        n_blocks,
        grid,
        device=a_u8.device,
    )

    if out_shuffle_mode == SHUFFLE_NONE:
        return y_q, y_s
    return y_q.view(_FP4X2_DTYPE), y_s.view(_E8M0_DTYPE)


# ---------------------------------------------------------------------------
# torch.compile / HIP-Graph-Safe Custom Op & Model Serving Hooks
# ---------------------------------------------------------------------------


def _fallback_gate_up_silu_mxfp4(
    x: torch.Tensor,
    x_scales: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_shuffle_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runtime fallback for `M > 32` or SPEC-disabled bucket."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.muse_glimmer.amd.mxfp4_fusion_flydsl import (
        silu_and_mul_mxfp4_quant_flydsl,
    )

    gate_up = rocm_aiter_ops.mxfp4_gemm_dynamic_quant(
        x,
        weight,
        weight_scale,
        True,
        torch.bfloat16,
        x_scales=x_scales,
        hadamard_rotate=False,
    )
    return silu_and_mul_mxfp4_quant_flydsl(gate_up, shuffle_mode=out_shuffle_mode)


def _fused_gu_m16_v2_op(
    x: torch.Tensor,
    x_scales: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    in_shuffle_mode: int,
    out_shuffle_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    n_half = weight.shape[0] // 2
    k = weight.shape[1] * 2
    if m == 0:
        y_q, y_s, _, _ = _alloc_mxfp4_out(x.device, 0, n_half, out_shuffle_mode)
        if out_shuffle_mode == SHUFFLE_NONE:
            return y_q, y_s
        return y_q.view(_FP4X2_DTYPE), y_s.view(_E8M0_DTYPE)

    if m > MAX_FUSED_M:
        return _fallback_gate_up_silu_mxfp4(
            x, x_scales, weight, weight_scale, out_shuffle_mode
        )

    out_shuf = out_shuffle_mode == SHUFFLE_ALWAYS or (
        out_shuffle_mode == SHUFFLE_M_GE_32 and m >= 32
    )
    out_pad_unshuf = out_shuffle_mode == SHUFFLE_M_GE_32 and not out_shuf
    a_scale_shuffled = (
        True
        if x_scales is None
        else (
            in_shuffle_mode == SHUFFLE_ALWAYS
            or (in_shuffle_mode == SHUFFLE_M_GE_32 and m >= 32)
        )
    )
    cfg = pick_fused_gu_m16_v2_config(
        m,
        n_half,
        k,
        a_scale_shuffled=a_scale_shuffled,
        out_shuffle=out_shuf,
        out_pad_unshuf=out_pad_unshuf,
    )
    if cfg is None:
        return _fallback_gate_up_silu_mxfp4(
            x, x_scales, weight, weight_scale, out_shuffle_mode
        )

    if x_scales is None:
        from aiter import per_1x32_f4_quant_hip

        x_q, x_s = per_1x32_f4_quant_hip(x, shuffle=True)
    else:
        x_q = x
        x_s = x_scales

    return fused_gu_silu_mxfp4_m16_v2_flydsl(
        x_q,
        weight,
        x_s,
        weight_scale,
        a_scale_shuffled=a_scale_shuffled,
        out_shuffle_mode=out_shuffle_mode,
        config=cfg,
    )


def _fused_gu_m16_v2_fake(
    x: torch.Tensor,
    x_scales: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    in_shuffle_mode: int,
    out_shuffle_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    n_half = weight.shape[0] // 2
    scale_n = n_half // _MXFP4_GROUP
    if out_shuffle_mode == SHUFFLE_NONE:
        return (
            torch.empty((m, n_half // 2), dtype=torch.uint8, device=x.device),
            torch.empty((m, scale_n), dtype=torch.uint8, device=x.device),
        )
    scale_n_pad = ((scale_n + 7) // 8) * 8
    m_pad = ((m + 255) // 256) * 256
    return (
        torch.empty((m, n_half // 2), dtype=_FP4X2_DTYPE, device=x.device),
        torch.empty((m_pad, scale_n_pad), dtype=_E8M0_DTYPE, device=x.device),
    )


direct_register_custom_op(
    "glimmer_mi355x_fused_gu_silu_mxfp4_m16_v2",
    _fused_gu_m16_v2_op,
    fake_impl=_fused_gu_m16_v2_fake,
)
_fused_gu_m16_v2 = eager_bypass_custom_op(
    "glimmer_mi355x_fused_gu_silu_mxfp4_m16_v2", _fused_gu_m16_v2_op
)


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def _aiter_mxfp4_asm_kernel(layer: torch.nn.Module):
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if kernel is None or getattr(kernel, "backend", None) != "aiter":
        return None
    from vllm.model_executor.kernels.linear.mxfp4.aiter import (
        AiterMxfp4LinearKernel,
    )

    if not isinstance(kernel, AiterMxfp4LinearKernel):
        return None
    if not getattr(kernel, "use_asm_gemm", False):
        return None
    if getattr(kernel, "is_hadamard_fused", False):
        return None
    return kernel


def _mxfp4_shuffle_mode(layer: torch.nn.Module) -> int:
    kernel = _aiter_mxfp4_asm_kernel(layer)
    if kernel is None:
        return SHUFFLE_NONE
    from vllm._aiter_ops import rocm_aiter_ops

    n, k_bytes = layer.weight.shape
    if (
        not envs.VLLM_BATCH_INVARIANT
        and rocm_aiter_ops.is_triton_gemm_afp4wfp4_presh_ws_tuned(n, k_bytes)
    ):
        return SHUFFLE_M_GE_32
    return SHUFFLE_ALWAYS


def fused_gu_silu_mxfp4_m16_enabled(
    gate_up_proj: torch.nn.Module,
    down_proj: torch.nn.Module,
    x,
) -> bool:
    """Static (Dynamo-guard-free) predicate for Deliverable 1."""
    if not envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16:
        return False
    if not _on_gfx950():
        return False
    if getattr(gate_up_proj, "bias", None) is not None:
        return False
    if getattr(gate_up_proj, "gather_output", False) and (
        getattr(gate_up_proj, "tp_size", 1) > 1
    ):
        return False
    if getattr(down_proj, "tp_size", 1) > 1 and not getattr(
        down_proj, "input_is_parallel", True
    ):
        return False
    if getattr(gate_up_proj, "requires_unquantized_input", False) or getattr(
        down_proj, "requires_unquantized_input", False
    ):
        return False
    if _aiter_mxfp4_asm_kernel(gate_up_proj) is None:
        return False
    if _aiter_mxfp4_asm_kernel(down_proj) is None:
        return False
    w = getattr(gate_up_proj, "weight", None)
    if w is None or not w.is_cuda or w.ndim != 2:
        return False
    n_total, k_bytes = w.shape
    k = k_bytes * 2
    if n_total % 64 != 0 or k == 0 or k % _BLOCK_K != 0:
        return False
    if isinstance(x, torch.Tensor):
        if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2:
            return False
        m = x.shape[0]
    elif hasattr(x, "x_q") and hasattr(x, "x_s") and x.x_q.is_cuda:
        m = x.x_q.shape[0]
    else:
        return False
    if not (1 <= m <= 32):
        return False
    in_mode = _mxfp4_shuffle_mode(gate_up_proj)
    out_mode = _mxfp4_shuffle_mode(down_proj)
    return (
        pick_fused_gu_m16_v2_config(
            m,
            n_total // 2,
            k,
            a_scale_shuffled=in_mode == SHUFFLE_ALWAYS
            or (in_mode == SHUFFLE_M_GE_32 and m >= 32),
            out_shuffle=out_mode == SHUFFLE_ALWAYS
            or (out_mode == SHUFFLE_M_GE_32 and m >= 32),
            out_pad_unshuf=out_mode == SHUFFLE_M_GE_32 and m < 32,
        )
        is not None
    )


def run_fused_gu_silu_mxfp4_m16_to_down(
    gate_up_proj: torch.nn.Module,
    down_proj: torch.nn.Module,
    x,
) -> torch.Tensor:
    """Run Deliverable 1 fused gate_up+SiLU+MXFP4 v2 and feed `down_proj`."""
    from vllm.models.muse_glimmer.amd.mxfp4_fusion_flydsl import (
        GlimmerMxfp4Input,
        apply_mxfp4_input,
    )

    in_mode = _mxfp4_shuffle_mode(gate_up_proj)
    out_mode = _mxfp4_shuffle_mode(down_proj)
    if isinstance(x, torch.Tensor):
        x_in = x
        x_s_in = None
        orig_shape = x.shape
    else:
        x_in = x.x_q
        x_s_in = x.x_s
        orig_shape = x.orig_shape

    y_q, y_s = _fused_gu_m16_v2(
        x_in,
        x_s_in,
        gate_up_proj.weight,
        gate_up_proj.weight_scale,
        in_mode,
        out_mode,
    )
    down_in = GlimmerMxfp4Input(x_q=y_q, x_s=y_s, orig_shape=orig_shape)
    return apply_mxfp4_input(down_proj, down_in)


# ---------------------------------------------------------------------------
# Warmup (0 Late JIT)
# ---------------------------------------------------------------------------


def warm_up_all_glimmer_shapes(
    device: torch.device | str = "cuda",
    *,
    shapes: tuple[tuple[int, int], ...] = GLIMMER_GATE_UP_SHAPES,
    rows: tuple[int, ...] = (1, 4, 8, 16, 32),
    in_shuffle_modes: tuple[bool, ...] = (True,),
    out_shuffle_modes: tuple[tuple[bool, bool], ...] = ((True, False),),
    include_sweep: bool = False,
) -> int:
    """Precompile every distinct Deliverable 1 kernel (0 late JIT)."""
    configs: dict[FusedGuM16V2Config, tuple[int, int]] = {}
    for n_half, k in shapes:
        if n_half % 32 != 0 or k % _BLOCK_K != 0:
            continue
        for ash in in_shuffle_modes:
            for osh, opad in out_shuffle_modes:
                for m in rows:
                    cands = (
                        sweep_fused_gu_m16_v2_configs(
                            m,
                            n_half,
                            k,
                            a_scale_shuffled=ash,
                            out_shuffle=osh,
                            out_pad_unshuf=opad,
                        )
                        if include_sweep
                        else [
                            pick_fused_gu_m16_v2_config(
                                m,
                                n_half,
                                k,
                                a_scale_shuffled=ash,
                                out_shuffle=osh,
                                out_pad_unshuf=opad,
                            )
                        ]
                    )
                    for cfg in cands:
                        if cfg is not None and cfg not in configs:
                            configs[cfg] = (m, n_half)

    for cfg, (m, _nh) in sorted(
        configs.items(),
        key=lambda kv: (
            kv[0].k,
            kv[0].ms,
            kv[0].nw,
            kv[0].kw,
            kv[0].a_mode,
            kv[0].a_scale_shuffled,
            kv[0].out_shuffle,
            kv[0].out_pad_unshuf,
            kv[0].weight_cache,
        ),
    ):
        nh_dummy = max(32, cfg.n_half_tile)
        a_q = torch.zeros((m, cfg.k // 2), dtype=torch.uint8, device=device)
        b_q = torch.zeros((nh_dummy * 2, cfg.k // 2), dtype=torch.uint8, device=device)
        a_s = torch.zeros(
            (256 if cfg.a_scale_shuffled else m, cfg.k // 32),
            dtype=torch.uint8,
            device=device,
        )
        b_s = torch.zeros((nh_dummy * 2, cfg.k // 32), dtype=torch.uint8, device=device)
        out_mode = (
            SHUFFLE_ALWAYS
            if cfg.out_shuffle
            else (SHUFFLE_M_GE_32 if cfg.out_pad_unshuf else SHUFFLE_NONE)
        )
        fused_gu_silu_mxfp4_m16_v2_flydsl(
            a_q,
            b_q,
            a_s,
            b_s,
            a_scale_shuffled=cfg.a_scale_shuffled,
            out_shuffle_mode=out_mode,
            config=cfg,
        )
    return len(configs)


def warm_up_fused_gu_silu_mxfp4_m16(model: torch.nn.Module) -> int:
    """Walk loaded model modules and precompile all active Deliverable 1 MLPs."""
    if not envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16 or not _on_gfx950():
        return 0
    shapes: set[tuple[int, int]] = set()
    in_shuf: set[bool] = {True}
    out_shuf: set[tuple[bool, bool]] = {(True, False)}
    device: torch.device | None = None

    for mod in model.modules():
        mlp = getattr(mod, "mlp", None)
        if mlp is None:
            continue
        gu = getattr(mlp, "gate_up_proj", None)
        dn = getattr(mlp, "down_proj", None)
        if gu is None or dn is None:
            continue
        if _aiter_mxfp4_asm_kernel(gu) is None or _aiter_mxfp4_asm_kernel(dn) is None:
            continue
        w = getattr(gu, "weight", None)
        if w is None or not w.is_cuda or w.ndim != 2:
            continue
        n_total, k_bytes = w.shape
        k = k_bytes * 2
        if n_total % 64 != 0 or k == 0 or k % _BLOCK_K != 0:
            continue
        shapes.add((n_total // 2, k))
        device = w.device
        if _mxfp4_shuffle_mode(gu) == SHUFFLE_M_GE_32:
            in_shuf.add(False)
        if _mxfp4_shuffle_mode(dn) == SHUFFLE_M_GE_32:
            out_shuf.add((False, True))

    if not shapes or device is None:
        return 0
    return warm_up_all_glimmer_shapes(
        device,
        shapes=tuple(sorted(shapes)),
        rows=(1, 4, 8, 16, 32),
        in_shuffle_modes=tuple(sorted(in_shuf)),
        out_shuffle_modes=tuple(sorted(out_shuf)),
    )
