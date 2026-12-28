# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Design 12A-V2 (`d12a`): Native-IR (`0` Inline-Asm MFMA, `0` Spills,
`0` `op_sel:[0,1]`) 8-Wave `A`-First Zero-LDS-`ws` MI355X (`gfx950`) High-M
Prefill W4A8/INT8 Suite Targeting `2.15–2.35+ POPS` (`M = 1024..16384+`).

Built directly from the `mi-g1-36` live silicon POPS ladder & `d12a-v1` vs
`d11` ISA autopsy (with all abandoned `d12b` 4-wave code deleted):

  1. **`A`-First Zero-LDS-`ws` + 100% In-MFMA Zero-Shadow Carried Dequant:**
     * Each lane owns ONE column `r16` and 4 rows `4*q4 + 0..3`; `ws[0..3]`
       loads via 4 L1-broadcast `buffer_load_dword`s 1 group ahead (`0` LDS,
       `0` `ws` `ds_write`/`ds_read`/`lgkmcnt(0)`).
     * Splits dequant evenly: `ni=0,1` folded into `k64=3` (`sched_barrier`
       after `ni=0` eliminates `s_nop 3` MFMA->VALU RAW stalls!) and carried
       `ni=2,3` folded into `k64=0` of group `g+1` BEFORE overwrite (`0` extra
       `dots_prev` VGPRs, `[MEM 0]` == `ST1`!).

  2. **NEW `burst40` (`160x256_2x4w` & `160x128h_2x4w`, `BK=128` 3-Stage
     `156 KiB <= 160 KiB` LDS — ONLY Possible With Zero-LDS-`ws`!):**
     * Cuts barriers in HALF vs `BK=64` (`8 -> 4` barriers/group!), runs
       `40`-MFMA (`640`-cycle) super-bursts, reduces B-weight & `C`-offset HBM
       traffic by `20%` vs `128x256`/`128x128h`, and hides all `10` tiles of
       dequant per phase inside `20` MFMAs (`1` tile/MFMA, `0` serial tail!).

  3. **Carried `k64_wide` (`160x256_2x4w` & `160x128h_2x4w`, `BK=64` 4-Stage
     `104 KiB` LDS):**
     * Fixes `d12a-v1`'s `88`-VALU `[MFMA 3]` overflow by carrying `ni=2,3`
       into `k64=0` (`40` VALU in `k64=0` + `40` VALU in `k64=3`, `0` tail!).

  4. **V2 Epilogue & Offset Engine (Slays BOTH `gu` Gap A AND `ST3-ST2` Gap B!):**
     * **Coalesced LDS-Staged `sx`** (`smem + 8192`, `136`-byte bank-free
       stride, disjoint from `lds_c`): cuts uncoalesced 4-sector `sx` VMEM
       loads by `4–16×`, eliminates `4×` duplicate N-wave L2 reads, and drops
       the barrier between offset correction and CShuffle!
     * **DPP `quad_perm` + `v_perm_b32` 4×4 BF16 Transpose -> `ds_write_b64`:**
       replaces `32–80` bank-conflicting `ds_write_b16`s with `8–20` XOR-swizzled
       bank-conflict-free `ds_write_b64`s (`4×` fewer LDS writes!).
     * **ZERO-`ds_swizzle` `v_pk_max_u16` + DPP `quad_perm` SwiGLU Peaks:**
       reduces all `64–80` serialized `ds_swizzle_b32`s in `gu` epilogue to
       **`0`**, cutting `peaks` stores `4×` (`16–20 -> 4–5`), overlapped with
       `buffer_store_dwordx4(h_buf)`!
     * **Batched 16-Byte `xs` Loads (`buffer_load_dwordx4`):** `4×` fewer `xs`
       VMEM loads, pre-issued in parallel before the `mi` epilogue loop!
     * **L2 XCD Swizzle `gm=16` Variants:** cuts `B` footprint per XCD to
       `3.4 MiB < 4 MiB` L2 (`16×` reuse on `gu` & `dn`).

Strictly default-OFF unless `VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3=d12` or
an explicit `d12a` tile is requested via `V2_SPEC`. Shares the existing
`get_centered_i8_single(..., b_lds=True)` and `get_c_bf16x2(...)` weight sidecars.
"""

import functools
from dataclasses import dataclass

import torch

from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
    build_peak_quant_highm,
)
from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
    _OOB_SENTINEL,
    GROUP,
    _fly,
    _run,
    _xcd_2d_swizzle,
    get_c_bf16x2,
    get_centered_i8_single,
    peak_quant_highm_v2,
)
from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d11_gfx950_flydsl import (
    _fast_exp2_f32,
    _fast_maxnum_f32,
    _opt_barrier_s32,
    _rot_group,
    _xcd_g_start,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)


@dataclass(frozen=True)
class D12GemmConfig:
    """One compiled Design 12A (`d12a` 8-wave) standalone GEMM."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    pipe: str = "burst32"  # "burst32", "burst40", or "k64"
    stage: int = 3  # 2=g256 ws diag, 3=exact W4A8 (+BF16x2 offset)
    gm: int = 8
    k_rot: bool = False
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def tag(self) -> str:
        p_s = {"burst32": "d12a", "burst40": "d12ab40", "k64": "d12ak64"}[self.pipe]
        st_s = "st2" if self.stage == 2 else "i8"
        kr_s = "_kr" if self.k_rot else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_"
            f"{p_s}{st_s}_lds_gm{self.gm}{kr_s}"
        )


@dataclass(frozen=True)
class D12SwigluConfig:
    """One compiled Design 12A (`d12a` 8-wave) fused SwiGLU."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    pipe: str = "burst32"  # "burst32", "burst40", or "k64"
    stage: int = 3  # 2=g256 ws diag (no offset), 3=exact W4A8
    gm: int = 8
    k_rot: bool = True
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def tag(self) -> str:
        p_s = {"burst32": "d12a", "burst40": "d12ab40", "k64": "d12ak64"}[self.pipe]
        st_s = "st2" if self.stage == 2 else "i8"
        kr_s = "_kr" if self.k_rot else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_"
            f"{p_s}{st_s}_lds_gm{self.gm}{kr_s}"
        )


# Standalone Design 12A tile catalog:
#   name -> (bm, bn, mw, nw, pipe, stage, gm)
D12_STANDALONE_TILES: dict[str, tuple[int, int, int, int, str, int, int]] = {
    # --- 8-wave `burst32` (`BK=128` 3-stage, `144 KiB` LDS, 4 bar/grp) ---
    "128x256_2x4w_d12a_st2_lds": (128, 256, 2, 4, "burst32", 2, 8),
    "128x256_2x4w_d12ai8_lds_sk1": (128, 256, 2, 4, "burst32", 3, 8),
    "128x256_2x4w_d12ai8_lds_gm16_sk1": (128, 256, 2, 4, "burst32", 3, 16),
    "256x128_4x2w_d12ai8_lds_sk1": (256, 128, 4, 2, "burst32", 3, 8),
    # --- NEW 8-wave `burst40` (`160x256`, `BK=128` 3-stage, `156 KiB` LDS, 4 bar/grp!)
    # ---
    "160x256_2x4w_d12a_b40_st2_lds": (160, 256, 2, 4, "burst40", 2, 8),
    "160x256_2x4w_d12a_b40i8_lds_sk1": (160, 256, 2, 4, "burst40", 3, 8),
    "160x256_2x4w_d12a_b40i8_lds_gm16_sk1": (160, 256, 2, 4, "burst40", 3, 16),
    # --- Upgraded 8-wave `k64` (`160x256`, `BK=64` 4-stage `104 KiB` LDS + carry!) ---
    "160x256_2x4w_d12a_st2_lds": (160, 256, 2, 4, "k64", 2, 8),
    "160x256_2x4w_d12ai8_lds_sk1": (160, 256, 2, 4, "k64", 3, 8),
}

# Fused SwiGLU Design 12A tile catalog:
#   name -> (bm, bn_half, mw, nw, pipe, stage, gm)
D12_FUSED_SWIGLU_TILES: dict[str, tuple[int, int, int, int, str, int, int]] = {
    # --- 8-wave `burst32` (`BK=128` 3-stage, `144 KiB` LDS, 4 bar/grp) ---
    "128x128h_2x4w_d12a_st2_lds": (128, 128, 2, 4, "burst32", 2, 8),
    "128x128h_2x4w_d12ai8_lds": (128, 128, 2, 4, "burst32", 3, 8),
    "128x128h_2x4w_d12ai8_lds_gm16": (128, 128, 2, 4, "burst32", 3, 16),
    "256x64h_4x2w_d12ai8_lds": (256, 64, 4, 2, "burst32", 3, 8),
    # --- NEW 8-wave `burst40` (`160x128h`, `BK=128` 3-stage, `156 KiB` LDS, 4 bar/grp!)
    # ---
    "160x128h_2x4w_d12a_b40_st2_lds": (160, 128, 2, 4, "burst40", 2, 8),
    "160x128h_2x4w_d12a_b40i8_lds": (160, 128, 2, 4, "burst40", 3, 8),
    "160x128h_2x4w_d12a_b40i8_lds_gm16": (160, 128, 2, 4, "burst40", 3, 16),
    # --- Upgraded 8-wave `k64` (`160x128h`, `BK=64` 4-stage `104 KiB` LDS + carry!) ---
    "160x128h_2x4w_d12ai8_lds": (160, 128, 2, 4, "k64", 3, 8),
}


def _d12_k_rot(k: int) -> bool:
    """Rotate XCD K-start for `K <= 6656` (`qkv/o/gu`), disable for `dn K=19968`."""
    return k <= 6656


def inv_xcd_2d_swizzle_py(
    m_block: int, n_block: int, m_blocks: int, n_blocks: int, gm: int
) -> int:
    """Pure-Python reference inverse of `_xcd_2d_swizzle(wg, m_blocks, n_blocks, gm)`."""
    group_id = m_block // gm
    first_m = group_id * gm
    cur_gm = min(gm, m_blocks - first_m)
    in_grp = n_block * cur_gm + (m_block - first_m)
    pid = group_id * (gm * n_blocks) + in_grp

    total = m_blocks * n_blocks
    base = total >> 3
    rem = total & 7
    big_limit = rem * (base + 1)
    if pid < big_limit:
        xcd = pid // (base + 1)
        local = pid - xcd * (base + 1)
    else:
        adj = pid - big_limit
        xcd = rem + (adj // base)
        local = adj - (adj // base) * base
    return (local << 3) | xcd


def _inv_xcd_2d_swizzle(f, fx, m_block, n_block, m_blocks, n_blocks, gm: int):
    """Exact FlyDSL inverse of `_xcd_2d_swizzle(wg, m_blocks, n_blocks, gm)`.

    Reconstructs the exact original full-grid `wg_orig` so BOTH `(m_block, n_block)`
    AND `_xcd_g_start(wg_orig, groups_total, c.k_rot)` match the full-M launch
    bit-for-bit (preserving identical K-rotation and FP32 accumulation order!).
    """
    i32 = fx.Int32
    group_id = f.uniform_i32(m_block // i32(gm))
    first_m = f.uniform_i32(group_id * i32(gm))
    rem_m = f.uniform_i32(m_blocks - first_m)
    cur_gm = f.uniform_i32((rem_m < i32(gm)).select(rem_m, i32(gm)))
    in_grp = f.uniform_i32(n_block * cur_gm + (m_block - first_m))
    pid = f.uniform_i32(group_id * f.uniform_i32(i32(gm) * n_blocks) + in_grp)

    total = f.uniform_i32(m_blocks * n_blocks)
    base = f.uniform_i32(total.shrui(i32(3)))
    rem = f.uniform_i32(total & i32(7))
    base_p1 = f.uniform_i32(base + i32(1))
    big_limit = f.uniform_i32(rem * base_p1)
    in_big = pid < big_limit
    safe_base = f.uniform_i32((base > i32(0)).select(base, i32(1)))
    xcd_big = f.uniform_i32(pid // base_p1)
    loc_big = f.uniform_i32(pid - xcd_big * base_p1)
    adj = f.uniform_i32(pid - big_limit)
    q_sm = f.uniform_i32(adj // safe_base)
    xcd_sm = f.uniform_i32(rem + q_sm)
    loc_sm = f.uniform_i32(adj - q_sm * safe_base)
    xcd = f.uniform_i32(in_big.select(xcd_big, xcd_sm))
    local = f.uniform_i32(in_big.select(loc_big, loc_sm))
    return f.uniform_i32((local << i32(3)) | xcd)


def _wrap_d12_gemm_launch(
    f, fx, threads: int, name: str, preload: bool, slab_prune: bool, body_fn
):
    if not slab_prune:

        @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
        @kernargs_first(
            "p_qx",
            "p_qw",
            "p_sx",
            "p_ws",
            "p_c",
            "m_rows",
            "n_cols",
            "m_blocks",
            "n_blocks",
            "p_xs",
            "p_y",
            force=preload,
        )
        def kernel(
            p_qx: fx.Int64,
            p_qw: fx.Int64,
            p_sx: fx.Int64,
            p_ws: fx.Int64,
            p_c: fx.Int64,
            m_rows: fx.Int32,
            n_cols: fx.Int32,
            m_blocks: fx.Int32,
            n_blocks: fx.Int32,
            p_xs: fx.Int64,
            p_y: fx.Int64,
        ):
            body_fn(
                p_qx,
                p_qw,
                p_sx,
                p_ws,
                p_c,
                m_rows,
                n_cols,
                m_blocks,
                n_blocks,
                p_xs,
                p_y,
            )

        @f.flyc.jit
        def launch(
            p_qx: fx.Int64,
            p_qw: fx.Int64,
            p_sx: fx.Int64,
            p_ws: fx.Int64,
            p_c: fx.Int64,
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
                p_qx,
                p_qw,
                p_sx,
                p_ws,
                p_c,
                m_rows,
                n_cols,
                m_blocks,
                n_blocks,
                p_xs,
                p_y,
            ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

        return preload_kernargs(launch, force=preload)

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "p_c",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        "m_block_start",
        "m_blocks_run",
        "in_row_base",
        "out_row_base",
        "p_xs",
        "p_y",
        force=preload,
    )
    def kernel_slab(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        m_block_start: fx.Int32,
        m_blocks_run: fx.Int32,
        in_row_base: fx.Int32,
        out_row_base: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        body_fn(
            p_qx,
            p_qw,
            p_sx,
            p_ws,
            p_c,
            m_rows,
            n_cols,
            m_blocks,
            n_blocks,
            p_xs,
            p_y,
            m_block_start,
            m_blocks_run,
            in_row_base,
            out_row_base,
        )

    @f.flyc.jit
    def launch_slab(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        m_block_start: fx.Int32,
        m_blocks_run: fx.Int32,
        in_row_base: fx.Int32,
        out_row_base: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_slab(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            p_c=p_c,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            m_block_start=m_block_start,
            m_blocks_run=m_blocks_run,
            in_row_base=in_row_base,
            out_row_base=out_row_base,
            p_xs=p_xs,
            p_y=p_y,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch_slab, force=preload)


def _wrap_d12_swiglu_launch(
    f, fx, threads: int, name: str, preload: bool, slab_prune: bool, body_fn
):
    if not slab_prune:

        @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
        @kernargs_first(
            "p_qx",
            "p_qw",
            "p_sx",
            "p_ws",
            "p_c",
            "m_rows",
            "n_half",
            "m_blocks",
            "n_blocks",
            "p_xs",
            "p_h",
            "p_peaks",
            force=preload,
        )
        def kernel(
            p_qx: fx.Int64,
            p_qw: fx.Int64,
            p_sx: fx.Int64,
            p_ws: fx.Int64,
            p_c: fx.Int64,
            m_rows: fx.Int32,
            n_half: fx.Int32,
            m_blocks: fx.Int32,
            n_blocks: fx.Int32,
            p_xs: fx.Int64,
            p_h: fx.Int64,
            p_peaks: fx.Int64,
        ):
            body_fn(
                p_qx,
                p_qw,
                p_sx,
                p_ws,
                p_c,
                m_rows,
                n_half,
                m_blocks,
                n_blocks,
                p_xs,
                p_h,
                p_peaks,
            )

        @f.flyc.jit
        def launch(
            p_qx: fx.Int64,
            p_qw: fx.Int64,
            p_sx: fx.Int64,
            p_ws: fx.Int64,
            p_c: fx.Int64,
            m_rows: fx.Int32,
            n_half: fx.Int32,
            m_blocks: fx.Int32,
            n_blocks: fx.Int32,
            p_xs: fx.Int64,
            p_h: fx.Int64,
            p_peaks: fx.Int64,
            grid_x: fx.Int32,
            stream: fx.Stream,
        ):
            kernel(
                p_qx,
                p_qw,
                p_sx,
                p_ws,
                p_c,
                m_rows,
                n_half,
                m_blocks,
                n_blocks,
                p_xs,
                p_h,
                p_peaks,
            ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

        return preload_kernargs(launch, force=preload)

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "p_c",
        "m_rows",
        "n_half",
        "m_blocks",
        "n_blocks",
        "m_block_start",
        "m_blocks_run",
        "in_row_base",
        "out_row_base",
        "p_xs",
        "p_h",
        "p_peaks",
        force=preload,
    )
    def kernel_slab(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        m_block_start: fx.Int32,
        m_blocks_run: fx.Int32,
        in_row_base: fx.Int32,
        out_row_base: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        body_fn(
            p_qx,
            p_qw,
            p_sx,
            p_ws,
            p_c,
            m_rows,
            n_half,
            m_blocks,
            n_blocks,
            p_xs,
            p_h,
            p_peaks,
            m_block_start,
            m_blocks_run,
            in_row_base,
            out_row_base,
        )

    @f.flyc.jit
    def launch_slab(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        m_block_start: fx.Int32,
        m_blocks_run: fx.Int32,
        in_row_base: fx.Int32,
        out_row_base: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_slab(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            p_c=p_c,
            m_rows=m_rows,
            n_half=n_half,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            m_block_start=m_block_start,
            m_blocks_run=m_blocks_run,
            in_row_base=in_row_base,
            out_row_base=out_row_base,
            p_xs=p_xs,
            p_h=p_h,
            p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch_slab, force=preload)


# ---------------------------------------------------------------------------
# Shared Native-IR Helpers (`A`-First Packed `v2f32` Dequant, DPP `quad_perm`
# 4x4 Transpose -> `ds_write_b64`, ZERO-`ds_swizzle` `v_pk_max_u16` Peaks,
# Coalesced LDS-Staged `sx` Offset Correction)
# ---------------------------------------------------------------------------


def _dpp_quad_i32(f, fx, val_i32, ctrl: int):
    """1-cycle `v_mov_b32_dpp quad_perm` (`0xB1`=[1,0,3,2], `0x4E`=[2,3,0,1])."""
    i32 = fx.Int32
    return i32(
        f.llvm.call_intrinsic(
            f.T.i32,
            "llvm.amdgcn.mov.dpp.i32",
            [
                fx.as_ir_value(i32(val_i32)),
                fx.as_ir_value(i32(ctrl)),
                fx.as_ir_value(i32(0xF)),
                fx.as_ir_value(i32(0xF)),
                fx.as_ir_value(fx.Boolean(True)),
            ],
            [],
            [],
        )
    )


def _perm_b32(f, fx, hi_src, lo_src, sel):
    """Single-instruction `v_perm_b32(hi_src, lo_src, sel)`."""
    i32 = fx.Int32
    return i32(
        f.llvm.call_intrinsic(
            f.T.i32,
            "llvm.amdgcn.perm",
            [
                fx.as_ir_value(i32(hi_src)),
                fx.as_ir_value(i32(lo_src)),
                fx.as_ir_value(i32(sel)),
            ],
            [],
            [],
        )
    )


def _pk_max_u16(f, fx, a_i32, b_i32):
    """Single-instruction `v_pk_max_u16` for exact unsigned BF16-abs max."""
    v2i16 = f.T.vec(2, f.T.i16)
    va = f.llvm.BitcastOp(v2i16, fx.as_ir_value(fx.Int32(a_i32))).result
    vb = f.llvm.BitcastOp(v2i16, fx.as_ir_value(fx.Int32(b_i32))).result
    vm = f.arith.MaxUIOp(va, vb).result
    return fx.Int32(f.llvm.BitcastOp(f.T.i32, vm).result)


def _max_u32(f, fx, a_i32, b_i32):
    """Single-instruction `v_max_u32`."""
    return fx.Int32(
        f.arith.MaxUIOp(
            fx.as_ir_value(fx.Int32(a_i32)), fx.as_ir_value(fx.Int32(b_i32))
        ).result
    )


def _dpp_transpose_4x4_bf16_to_v2i32(f, fx, Vec, w01, w23, perm_sel, hi_k):
    """Transpose 4x4 BF16 tile across each 4-lane DPP quad (`k = lane & 3`):
      Input:  lane `k` owns 4 rows `[r0..r3]` at col `4*g4 + k` in `(w01, w23)`.
      Output: lane `k` owns 4 consecutive cols `[4*g4 + 0..3]` of row `4*q4 + k`
              packed as a single `v2i32` (8 bytes) ready for `ds_write_b64`!
    Cost: 3 `v_mov_b32_dpp` + 2 `v_perm_b32` + 3 `v_cndmask` (`0` LDS ops!).
    """
    p01 = _dpp_quad_i32(f, fx, w01, 0xB1)
    p23 = _dpp_quad_i32(f, fx, w23, 0xB1)
    s01 = _perm_b32(f, fx, p01, w01, perm_sel)
    s23 = _perm_b32(f, fx, p23, w23, perm_sel)
    send = hi_k.select(s01, s23)
    recv = _dpp_quad_i32(f, fx, send, 0x4E)
    lo32 = hi_k.select(recv, s01)
    hi32 = hi_k.select(s23, recv)
    return Vec.from_elements([lo32, hi32], fx.Int32)


def _pin_after_barrier_i32(f, fx, val_i32):
    """Zero-instruction side-effect fence preventing LLVM IR from hoisting `ws`
    unpack / dequant VALU upward across `s_barrier` into `[MEM]`!"""
    return fx.Int32(
        f.llvm.InlineAsmOp(
            f.T.i32,
            [fx.as_ir_value(fx.Int32(val_i32))],
            "",
            "=v,0",
            has_side_effects=True,
        ).result
    )


def _fence_v2f32(f, fx, v2):
    """Zero-instruction side-effect fence preventing LLVM IR from sinking
    dequant VALU downward across `s_barrier`."""
    return f.llvm.InlineAsmOp(
        f.T.vec(2, f.T.f32),
        [fx.as_ir_value(v2)],
        "",
        "=v,0",
        has_side_effects=True,
    ).result


def _dequant_one_tile_v2f32(f, fx, Vec, dot_v4i32, acc_lo, acc_hi, ws2):
    """Dequant ONE `16x16` tile (`4` elems) -> `v_pk_add_f32` + `v_pk_fma_f32`."""
    i32, f32 = fx.Int32, fx.Float32
    unbias2 = Vec.filled(2, -12582912.0, f32)
    dv = Vec(dot_v4i32)
    p0 = Vec(f.pair_f32(i32(dv[0]).bitcast(f32), i32(dv[1]).bitcast(f32))) + unbias2
    p1 = Vec(f.pair_f32(i32(dv[2]).bitcast(f32), i32(dv[3]).bitcast(f32))) + unbias2
    n0 = f.fma2(ws2, p0, acc_lo)
    n1 = f.fma2(ws2, p1, acc_hi)
    return n0, n1


def _combine_acc_v2_to_v4(f, fx, Vec, acc_v2_list, n_tiles: int):
    """Pack `2*n_tiles` `v2f32`s back to `n_tiles` `v4f32`s for epilogue."""
    f32 = fx.Float32
    out = []
    for t in f.range_constexpr(n_tiles):
        lo = Vec(acc_v2_list[2 * t])
        hi = Vec(acc_v2_list[2 * t + 1])
        out.append(
            Vec.from_elements([f32(lo[0]), f32(lo[1]), f32(hi[0]), f32(hi[1])], f32)
        )
    return out


# ---------------------------------------------------------------------------
# V2 Coalesced LDS-Staged `sx` Offset Correction (`smem + 8192`, `136`-B Stride)
# Cuts uncoalesced 4-sector `sx` VMEM loads by 4–16x & eliminates 4x N-wave dup!
# ---------------------------------------------------------------------------


_LDS_SX_BASE_OFF = 8192  # Strictly disjoint from `lds_c = smem[0..8191]`!
_LDS_SX_ROW_STRIDE = 136  # 34 dwords = 0 bank conflicts on BOTH write & read!


def _stage_sx_to_lds(
    f,
    fx,
    *,
    bm: int,
    groups_total: int,
    sx_buf,
    smem,
    tid,
    rem_m,
):
    """Cooperatively load `sx[m32_cnt, groups_total, 32]` into `smem + 8192`
    using 100%-coalesced 128-byte (32-lane) cache-line loads (`0` LDS bank
    conflicts, handles arbitrary ragged `cnt in 1..32` cleanly!)."""
    i32, f32 = fx.Int32, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    m32_cnt = bm // 32
    g_chunks = (groups_total + 31) // 32
    g_pad = g_chunks * 32
    oob = i32(_OOB_SENTINEL)

    lds_sx = f.uniform_i32(smem + i32(_LDS_SX_BASE_OFF))
    t_grp = tid.shrui(i32(5))  # 0..15 (16 half-waves across 512 threads!)
    t_r = tid & i32(31)  # 0..31 (32 consecutive rows -> 128B cache line!)
    t_r_x4 = t_r * i32(4)

    # Issue loads in small pipelined batches per m32 block so VMEM overlaps!
    n_gsteps = g_pad // 16
    for m32_i in range_constexpr(m32_cnt):
        sub_rem = f.uniform_i32(rem_m - i32(m32_i * 32))
        cnt = f.uniform_i32(
            (sub_rem < i32(32)).select(
                (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
            )
        )
        cnt_x4 = f.uniform_i32(cnt * i32(4))
        valid_r = (sub_rem > i32(0)) & (t_r < cnt)
        m32_base_v = i32(m32_i * 32 * groups_total * 4) + t_r_x4
        lds_m_base = f.uniform_i32(lds_sx + i32(m32_i * g_pad * _LDS_SX_ROW_STRIDE))
        # Issue all `g_steps` loads for this `m32` block in flight together!
        vals = []
        for gs in range_constexpr(n_gsteps):
            if const_expr(gs * 16 >= groups_total):
                vals.append(f32(0.0))
            else:
                g_idx = i32(gs * 16) + t_grp
                in_g = valid_r & (g_idx < i32(groups_total))
                vo = in_g.select(m32_base_v + g_idx * cnt_x4, oob)
                vals.append(f.buf_load_f32(sx_buf, vo, 0, 0))
        for gs in range_constexpr(n_gsteps):
            g_idx = i32(gs * 16) + t_grp
            f.lds_store_f32(
                vals[gs],
                lds_m_base,
                g_idx * i32(_LDS_SX_ROW_STRIDE) + t_r_x4,
            )


def _pack_sx_bf16x2_vals(f, fx, Vec, vals):
    i32, f32 = fx.Int32, fx.Float32
    hi_ws, lo_ws = [], []
    for p in f.range_constexpr(4):
        a, b = vals[2 * p], vals[2 * p + 1]
        pk_h = f.pk_bf16(a, b)
        a_h = (pk_h << i32(16)).bitcast(f32)
        b_h = (pk_h & i32(-65536)).bitcast(f32)
        hi_ws.append(pk_h)
        lo_ws.append(f.pk_bf16(a - a_h, b - b_h))
    return (
        f.bitcast_v4i32_to_v8bf16(Vec.from_elements(hi_ws, i32)),
        f.bitcast_v4i32_to_v8bf16(Vec.from_elements(lo_ws, i32)),
    )


def _offset_corr_16x16_afirst_lds_gemm(
    f,
    fx,
    *,
    bm: int,
    wm16: int,
    wn16: int,
    groups_total: int,
    sx_buf,
    c_buf,
    smem,
    tid,
    wave_m,
    wave_n,
    rem_m,
    r16,
    q4,
    lane_x16,
    acc_init,
    wrong_offset: bool = False,
):
    """`A`-first coalesced LDS-staged `sx` + prefetched `C` BF16x2 offset!
    Uses `smem + 8192` (`_LDS_SX_BASE_OFF`), strictly disjoint from `lds_c`,
    so NO barrier is needed between offset correction and CShuffle!"""
    i32 = fx.Int32
    Vec = f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    if const_expr(wrong_offset):
        return [f.opt_barrier_v4f32(v) for v in acc_init]

    g_chunks = (groups_total + 31) // 32
    g_pad = g_chunks * 32
    lds_sx = f.uniform_i32(smem + i32(_LDS_SX_BASE_OFF))

    # Stage ALL `sx` into `smem + 8192` via coalesced 128B cache-line loads!
    _stage_sx_to_lds(
        f,
        fx,
        bm=bm,
        groups_total=groups_total,
        sx_buf=sx_buf,
        smem=smem,
        tid=tid,
        rem_m=rem_m,
    )

    # Pre-issue `gc = 0` `C_hi/C_lo` loads BEFORE the `sx` barrier so they
    # overlap completely with `sx` HBM->LDS staging!
    c_ni_soffs = [
        f.uniform_i32((wave_n * i32(wn16) + i32(ni)) * i32(g_chunks * 2048))
        for ni in range_constexpr(wn16)
    ]

    def _load_c_chunk(gc: int):
        g_off = i32(gc * 2048)
        ch_l, cl_l = [], []
        for ni in range_constexpr(wn16):
            so = f.uniform_i32(c_ni_soffs[ni] + g_off)
            ch_l.append(
                f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(c_buf, lane_x16, so, 0))
            )
            cl_l.append(
                f.bitcast_v4i32_to_v8bf16(
                    f.buf_load_v4i32(c_buf, lane_x16, f.uniform_i32(so + i32(1024)), 0)
                )
            )
        return ch_l, cl_l

    ch_cur, cl_cur = _load_c_chunk(0)
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.s_barrier()

    # Precompute per-`mi` LDS read base (`0` bank conflicts via `136`-B stride!)
    sx_lds_mi = []
    q4_g_off = q4 * i32(8 * _LDS_SX_ROW_STRIDE)
    for mi in range_constexpr(wm16):
        m16_g = f.uniform_i32(wave_m * i32(wm16) + i32(mi))
        m32_g = f.uniform_i32(m16_g.shrui(i32(1)))
        m16_hi = f.uniform_i32(m16_g & i32(1))
        base = f.uniform_i32(
            lds_sx + m32_g * i32(g_pad * _LDS_SX_ROW_STRIDE) + m16_hi * i32(64)
        )
        sx_lds_mi.append(base + q4_g_off + r16 * i32(4))

    def _read_sx_lds(mi: int, gc: int):
        b = sx_lds_mi[mi]
        gc_b = gc * 32 * _LDS_SX_ROW_STRIDE
        return [
            f.lds_load_f32(b, i32(gc_b + j * _LDS_SX_ROW_STRIDE))
            for j in range_constexpr(8)
        ]

    acc = list(acc_init)
    for gc in range_constexpr(g_chunks):
        # Prefetch `gc + 1` `C` loads BEFORE `gc`'s MFMAs!
        if const_expr(gc + 1 < g_chunks):
            ch_nxt, cl_nxt = _load_c_chunk(gc + 1)
        sx_cur = _read_sx_lds(0, gc)
        for mi in range_constexpr(wm16):
            if const_expr(mi + 1 < wm16):
                sx_nxt = _read_sx_lds(mi + 1, gc)
            sx_hi, sx_lo = _pack_sx_bf16x2_vals(f, fx, Vec, sx_cur)
            for ni in range_constexpr(wn16):
                idx = mi * wn16 + ni
                t1 = f.mfma16_bf16(sx_hi, ch_cur[ni], acc[idx])
                t2 = f.mfma16_bf16(sx_lo, ch_cur[ni], t1)
                acc[idx] = f.mfma16_bf16(sx_hi, cl_cur[ni], t2)
            fx.rocdl.sched_barrier(0)
            if const_expr(mi + 1 < wm16):
                sx_cur = sx_nxt
        if const_expr(gc + 1 < g_chunks):
            ch_cur, cl_cur = ch_nxt, cl_nxt
    return [f.opt_barrier_v4f32(v) for v in acc]


def _offset_corr_16x16_afirst_lds_gu(
    f,
    fx,
    *,
    bm: int,
    wm16: int,
    wn16_half: int,
    groups_total: int,
    sx_buf,
    cg_buf,
    cu_buf,
    smem,
    tid,
    wave_m,
    wave_n,
    rem_m,
    r16,
    q4,
    lane_x16,
    ag_init,
    au_init,
):
    """Compute gate/up offsets from LDS-staged sx and prefetched panels."""
    i32 = fx.Int32
    Vec = f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    g_chunks = (groups_total + 31) // 32
    g_pad = g_chunks * 32
    lds_sx = f.uniform_i32(smem + i32(_LDS_SX_BASE_OFF))

    _stage_sx_to_lds(
        f,
        fx,
        bm=bm,
        groups_total=groups_total,
        sx_buf=sx_buf,
        smem=smem,
        tid=tid,
        rem_m=rem_m,
    )

    c_ni_soffs = [
        f.uniform_i32((wave_n * i32(wn16_half) + i32(ni)) * i32(g_chunks * 2048))
        for ni in range_constexpr(wn16_half)
    ]

    def _load_c_chunk(gc: int):
        g_off = i32(gc * 2048)
        cgh, cgl, cuh, cul = [], [], [], []
        for ni in range_constexpr(wn16_half):
            so = f.uniform_i32(c_ni_soffs[ni] + g_off)
            so_lo = f.uniform_i32(so + i32(1024))
            cgh.append(
                f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cg_buf, lane_x16, so, 0))
            )
            cgl.append(
                f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cg_buf, lane_x16, so_lo, 0))
            )
            cuh.append(
                f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cu_buf, lane_x16, so, 0))
            )
            cul.append(
                f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cu_buf, lane_x16, so_lo, 0))
            )
        return cgh, cgl, cuh, cul

    cgh_cur, cgl_cur, cuh_cur, cul_cur = _load_c_chunk(0)
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.s_barrier()

    sx_lds_mi = []
    q4_g_off = q4 * i32(8 * _LDS_SX_ROW_STRIDE)
    for mi in range_constexpr(wm16):
        m16_g = f.uniform_i32(wave_m * i32(wm16) + i32(mi))
        m32_g = f.uniform_i32(m16_g.shrui(i32(1)))
        m16_hi = f.uniform_i32(m16_g & i32(1))
        base = f.uniform_i32(
            lds_sx + m32_g * i32(g_pad * _LDS_SX_ROW_STRIDE) + m16_hi * i32(64)
        )
        sx_lds_mi.append(base + q4_g_off + r16 * i32(4))

    def _read_sx_lds(mi: int, gc: int):
        b = sx_lds_mi[mi]
        gc_b = gc * 32 * _LDS_SX_ROW_STRIDE
        return [
            f.lds_load_f32(b, i32(gc_b + j * _LDS_SX_ROW_STRIDE))
            for j in range_constexpr(8)
        ]

    ag = list(ag_init)
    au = list(au_init)
    for gc in range_constexpr(g_chunks):
        if const_expr(gc + 1 < g_chunks):
            cgh_n, cgl_n, cuh_n, cul_n = _load_c_chunk(gc + 1)
        sx_cur = _read_sx_lds(0, gc)
        for mi in range_constexpr(wm16):
            if const_expr(mi + 1 < wm16):
                sx_nxt = _read_sx_lds(mi + 1, gc)
            sx_hi, sx_lo = _pack_sx_bf16x2_vals(f, fx, Vec, sx_cur)
            for ni in range_constexpr(wn16_half):
                idx = mi * wn16_half + ni
                t1 = f.mfma16_bf16(sx_hi, cgh_cur[ni], ag[idx])
                t2 = f.mfma16_bf16(sx_lo, cgh_cur[ni], t1)
                ag[idx] = f.mfma16_bf16(sx_hi, cgl_cur[ni], t2)
                u1 = f.mfma16_bf16(sx_hi, cuh_cur[ni], au[idx])
                u2 = f.mfma16_bf16(sx_lo, cuh_cur[ni], u1)
                au[idx] = f.mfma16_bf16(sx_hi, cul_cur[ni], u2)
            fx.rocdl.sched_barrier(0)
            if const_expr(mi + 1 < wm16):
                sx_cur = sx_nxt
        if const_expr(gc + 1 < g_chunks):
            cgh_cur, cgl_cur, cuh_cur, cul_cur = cgh_n, cgl_n, cuh_n, cul_n
    return (
        [f.opt_barrier_v4f32(v) for v in ag],
        [f.opt_barrier_v4f32(v) for v in au],
    )


# ---------------------------------------------------------------------------
# V2 Epilogues: DPP `quad_perm` -> Bank-Free `ds_write_b64` + 16B Batched `xs`
# + ZERO-`ds_swizzle` `v_pk_max_u16` Peaks!
# ---------------------------------------------------------------------------


def _epilogue_cshuffle_afirst_v2_gemm(
    f,
    fx,
    Vec,
    acc_v4,
    *,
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
    n_cols,
    tile_m_live,
    p_xs,
    p_y,
    apply_xs: bool = True,
    row0_out=None,
):
    """V2 `A`-first CShuffle GEMM epilogue:
    * Batched 16-byte `buffer_load_dwordx4` for `xs` (`4x` fewer VMEM loads!)
    * DPP `quad_perm` + `v_perm_b32` 4x4 BF16 transpose -> XOR-swizzled
      bank-conflict-free `ds_write_b64` (`4x` fewer LDS writes vs `b16`!)
    * Coalesced 16-byte `buffer_store_dwordx4` to `y[M, N]`!
    """
    assert wn16 % 2 == 0
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    out_r0 = row0 if row0_out is None else row0_out

    xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
    y_buf = f.make_rsrc(
        p_y + i64(out_r0) * i64(n_cols) * i64(2), tile_m_live * n_cols * i32(2)
    )
    lds_c = f.uniform_i32(smem + wave * i32(1024))
    q4_x4 = q4 * i32(4)

    # Pre-issue ALL `wm16` 16-byte `xs` loads in flight before the `mi` loop!
    m_bases = [
        f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
        for mi in range_constexpr(wm16)
    ]
    xs_v4s = (
        [
            f.buf_load_v4i32(xs_buf, (m_bases[mi] + q4_x4) * i32(4), 0, 0)
            for mi in range_constexpr(wm16)
        ]
        if const_expr(apply_xs)
        else None
    )

    # DPP 4x4 transpose constants + XOR-swizzled `ds_write_b64` / `ds_read_b128` offsets
    k4 = r16 & i32(3)
    g4 = r16.shrui(i32(2))
    odd_k = (k4 & i32(1)) != i32(0)
    hi_k = (k4 & i32(2)) != i32(0)
    perm_sel = odd_k.select(i32(0x03020706), i32(0x05040100))

    row_w = q4_x4 + k4
    row_w_x64 = row_w * i32(64)
    row_w_m4 = row_w & i32(3)
    q16_w0 = g4.shrui(i32(1))
    sub8_w = (g4 & i32(1)) * i32(8)
    wr_off0 = row_w_x64 + (q16_w0 ^ row_w_m4) * i32(16) + sub8_w
    wr_off1 = row_w_x64 + ((q16_w0 + i32(2)) ^ row_w_m4) * i32(16) + sub8_w

    r_out = lane.shrui(i32(2))
    q16_out = lane & i32(3)
    rd_off = r_out * i32(64) + (q16_out ^ (r_out & i32(3))) * i32(16)
    q16_out_x8 = q16_out * i32(8)

    for mi in range_constexpr(wm16):
        m_base = m_bases[mi]
        if const_expr(apply_xs):
            xv = Vec(xs_v4s[mi])
            rs = [i32(xv[e]).bitcast(f32) for e in range_constexpr(4)]
        for np in range_constexpr(wn16 // 2):
            n_base = f.uniform_i32(col0 + (wave_n * i32(wn16) + i32(np * 2)) * i32(16))
            for sub in range_constexpr(2):
                av = Vec(acc_v4[mi * wn16 + np * 2 + sub])
                if const_expr(apply_xs):
                    w01 = f.pk_bf16(f32(av[0]) * rs[0], f32(av[1]) * rs[1])
                    w23 = f.pk_bf16(f32(av[2]) * rs[2], f32(av[3]) * rs[3])
                else:
                    w01 = f.pk_bf16(f32(av[0]), f32(av[1]))
                    w23 = f.pk_bf16(f32(av[2]), f32(av[3]))
                v2 = _dpp_transpose_4x4_bf16_to_v2i32(
                    f, fx, Vec, w01, w23, perm_sel, hi_k
                )
                f.lds_store_v2i32(
                    v2, lds_c, wr_off0 if const_expr(sub == 0) else wr_off1
                )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            v4 = f.lds_load_v4i32(lds_c, rd_off)
            r_loc = m_base + r_out
            col_abs = n_base + q16_out_x8
            y_voff = ((r_loc < tile_m_live) & (col_abs < n_cols)).select(
                (r_loc * n_cols + col_abs) * i32(2), i32(_OOB_SENTINEL)
            )
            f.buf_store_v4i32(v4, y_buf, y_voff)
            fx.rocdl.s_waitcnt(lgkmcnt=0)


def _epilogue_cshuffle_afirst_v2_swiglu(
    f,
    fx,
    Vec,
    ag_v4,
    au_v4,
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
    p_h,
    p_peaks,
    drop_silu: bool = False,
    row0_out=None,
):
    """V2 `A`-first fused SwiGLU epilogue:
    * Batched 16-byte `buffer_load_dwordx4` for `xs` (`4x` fewer VMEM loads!)
    * DPP `quad_perm` + `v_perm_b32` -> bank-free `ds_write_b64` (`4x` fewer LDS ops!)
    * **ZERO `ds_swizzle_b32`** (down from `64–80`!): computes exact 32-col
      row peak directly from `v4` (`8` BF16s/lane) via `v_and_b32(0x7FFF7FFF)`
      + `v_pk_max_u16` + 2 `v_mov_b32_dpp quad_perm`s IN PARALLEL with
      `buffer_store_dwordx4(h_buf)`, issuing only `1` `peaks` store per pair!
    """
    assert wn16_half % 2 == 0
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    out_r0 = row0 if row0_out is None else row0_out

    xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
    h_buf = f.make_rsrc(
        p_h + i64(out_r0) * i64(n_half) * i64(2), tile_m_live * n_half * i32(2)
    )
    n_peaks = f.uniform_i32(n_half.shrui(i32(5)))
    peaks_buf = f.make_rsrc(
        p_peaks + i64(out_r0) * i64(n_peaks) * i64(4),
        tile_m_live * n_peaks * i32(4),
    )

    lds_c = f.uniform_i32(smem + wave * i32(1024))
    q4_x4 = q4 * i32(4)

    # Batch ALL `wm16` 16-byte `xs` loads up front!
    m_bases = [
        f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
        for mi in range_constexpr(wm16)
    ]
    xs_v4s = [
        f.buf_load_v4i32(xs_buf, (m_bases[mi] + q4_x4) * i32(4), 0, 0)
        for mi in range_constexpr(wm16)
    ]

    # DPP 4x4 transpose constants + XOR-swizzled `ds_write_b64` / `ds_read_b128`
    k4 = r16 & i32(3)
    g4 = r16.shrui(i32(2))
    odd_k = (k4 & i32(1)) != i32(0)
    hi_k = (k4 & i32(2)) != i32(0)
    perm_sel = odd_k.select(i32(0x03020706), i32(0x05040100))

    row_w = q4_x4 + k4
    row_w_x64 = row_w * i32(64)
    row_w_m4 = row_w & i32(3)
    q16_w0 = g4.shrui(i32(1))
    sub8_w = (g4 & i32(1)) * i32(8)
    wr_off0 = row_w_x64 + (q16_w0 ^ row_w_m4) * i32(16) + sub8_w
    wr_off1 = row_w_x64 + ((q16_w0 + i32(2)) ^ row_w_m4) * i32(16) + sub8_w

    r_out = lane.shrui(i32(2))
    q16_out = lane & i32(3)
    rd_off = r_out * i32(64) + (q16_out ^ (r_out & i32(3))) * i32(16)
    q16_out_x8 = q16_out * i32(8)
    is_q0 = q16_out == i32(0)

    neg_log2e = f32(-1.4426950408889634)
    one_f = f32(1.0)
    min_g = f32(-88.0)
    abs_mask = i32(0x7FFF7FFF)
    mask16 = i32(0xFFFF)

    def _swiglu_tile_pack(g_v4, u_v4, rs):
        gv, uv = Vec(g_v4), Vec(u_v4)

        def _pair(e0: int, e1: int):
            g01 = f.pk_bf16(f32(gv[e0]) * rs[e0], f32(gv[e1]) * rs[e1])
            u01 = f.pk_bf16(f32(uv[e0]) * rs[e0], f32(uv[e1]) * rs[e1])
            g0_b = (g01 << i32(16)).bitcast(f32)
            g1_b = (g01 & i32(-65536)).bitcast(f32)
            u0_b = (u01 << i32(16)).bitcast(f32)
            u1_b = (u01 & i32(-65536)).bitcast(f32)
            if const_expr(drop_silu):
                return f.pk_bf16(g0_b * u0_b, g1_b * u1_b)
            gc0 = _fast_maxnum_f32(f, fx, g0_b, min_g)
            gc1 = _fast_maxnum_f32(f, fx, g1_b, min_g)
            s0 = gc0 * f.rcp_f32(one_f + _fast_exp2_f32(f, fx, gc0 * neg_log2e))
            s1 = gc1 * f.rcp_f32(one_f + _fast_exp2_f32(f, fx, gc1 * neg_log2e))
            s01 = f.pk_bf16(s0, s1)
            s0_b = (s01 << i32(16)).bitcast(f32)
            s1_b = (s01 & i32(-65536)).bitcast(f32)
            return f.pk_bf16(s0_b * u0_b, s1_b * u1_b)

        return _pair(0, 1), _pair(2, 3)

    for mi in range_constexpr(wm16):
        m_base = m_bases[mi]
        xv = Vec(xs_v4s[mi])
        rs = [i32(xv[e]).bitcast(f32) for e in range_constexpr(4)]
        for np in range_constexpr(wn16_half // 2):
            n_base = f.uniform_i32(
                col0 + (wave_n * i32(wn16_half) + i32(np * 2)) * i32(16)
            )
            peak_col = f.uniform_i32(n_base.shrui(i32(5)))
            w01a, w23a = _swiglu_tile_pack(
                ag_v4[mi * wn16_half + np * 2], au_v4[mi * wn16_half + np * 2], rs
            )
            v2a = _dpp_transpose_4x4_bf16_to_v2i32(
                f, fx, Vec, w01a, w23a, perm_sel, hi_k
            )
            f.lds_store_v2i32(v2a, lds_c, wr_off0)
            w01b, w23b = _swiglu_tile_pack(
                ag_v4[mi * wn16_half + np * 2 + 1],
                au_v4[mi * wn16_half + np * 2 + 1],
                rs,
            )
            v2b = _dpp_transpose_4x4_bf16_to_v2i32(
                f, fx, Vec, w01b, w23b, perm_sel, hi_k
            )
            f.lds_store_v2i32(v2b, lds_c, wr_off1)

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            v4 = f.lds_load_v4i32(lds_c, rd_off)
            r_loc = m_base + r_out
            col_abs = n_base + q16_out_x8
            h_voff = ((r_loc < tile_m_live) & (col_abs < n_half)).select(
                (r_loc * n_half + col_abs) * i32(2), i32(_OOB_SENTINEL)
            )
            f.buf_store_v4i32(v4, h_buf, h_voff)

            # ZERO-`ds_swizzle` exact 32-col peak reduction on `v4` (runs while `h_buf`
            # flies!)
            vv = Vec(v4)
            m01 = _pk_max_u16(f, fx, i32(vv[0]) & abs_mask, i32(vv[1]) & abs_mask)
            m23 = _pk_max_u16(f, fx, i32(vv[2]) & abs_mask, i32(vv[3]) & abs_mask)
            m = _pk_max_u16(f, fx, m01, m23)
            m = _pk_max_u16(f, fx, m, _dpp_quad_i32(f, fx, m, 0xB1))
            m = _pk_max_u16(f, fx, m, _dpp_quad_i32(f, fx, m, 0x4E))
            pk_u16 = _max_u32(f, fx, m & mask16, m.shrui(i32(16)))
            pk_f32 = (pk_u16 << i32(16)).bitcast(f32)
            pk_voff = (is_q0 & (r_loc < tile_m_live)).select(
                (r_loc * n_peaks + peak_col) * i32(4), i32(_OOB_SENTINEL)
            )
            f.buf_store_f32(pk_f32, peaks_buf, pk_voff)
            fx.rocdl.s_waitcnt(lgkmcnt=0)


# ---------------------------------------------------------------------------
# Architecture 12A-1: 8-Wave `A`-First Zero-LDS-`ws` `burst32` (`BK=128` 3-Stage)
# Standalone GEMM (`128x256_2x4w` & `256x128_4x2w`, `144 KiB` LDS, 4 bar/grp)
# ---------------------------------------------------------------------------


@functools.cache
def build_d12a_gemm_8w_burst32(
    c: D12GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
    slab_prune: bool = False,
):
    """8-wave (`16` tiles/wave, `144 KiB` LDS) `A`-first zero-LDS-`ws` `burst32`
    GEMM + V2 DPP-`ds_write_b64` + Coalesced LDS-`sx` Epilogue."""
    assert (
        c.pipe == "burst32" and c.waves == 8 and c.stage in (2, 3) and c.k % GROUP == 0
    )
    assert (c.bm, c.bn, c.mw, c.nw) in ((128, 256, 2, 4), (256, 128, 4, 2))
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, Vec = f.fx, f.Vec
    rocdl, scf = f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    m32_cnt = c.bm // 32
    n32_cnt = c.bn // 32
    n_a_dma = m32_cnt // 2
    n_b_dma = n32_cnt // 2
    n_acc = 16

    a_stage_bytes = m32_cnt * 4096
    b_stage_bytes = n32_cnt * 4096
    stage_bytes = a_stage_bytes + b_stage_bytes  # 48 KiB
    smem_bytes = 3 * stage_bytes  # 144 KiB (0 ws LDS!)

    mut = (
        ("_race" if inject_race else "")
        + ("_badOff" if wrong_offset else "")
        + ("_slab" if slab_prune else "")
    )
    name = f"glimmer_mi355x_int4_v2_d12_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    def _body(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        m_block_start=None,
        m_blocks_run=None,
        in_row_base=None,
        out_row_base=None,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        if const_expr(c.mw == 2):
            wave_m = wg_half
            wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        else:
            wave_m = f.uniform_i32((w_in4.shrui(i32(1)) << i32(1)) | wg_half)
            wave_n = f.uniform_i32((w_in4 & i32(1)) ^ wg_half)
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        if const_expr(slab_prune):
            local_m = f.uniform_i32(wg % m_blocks_run)
            n_block = f.uniform_i32(wg // m_blocks_run)
            m_block = f.uniform_i32(m_block_start + local_m)
            wg_orig = _inv_xcd_2d_swizzle(
                f, fx, m_block, n_block, m_blocks, n_blocks, c.gm
            )
            g_start = _xcd_g_start(f, fx, wg_orig, groups_total, c.k_rot)
        else:
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
            g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0_global = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0_global)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )
        row0 = (
            f.uniform_i32(row0_global - in_row_base)
            if const_expr(slab_prune)
            else row0_global
        )
        row0_out = (
            f.uniform_i32(row0_global - out_row_base)
            if const_expr(slab_prune)
            else row0_global
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(
            p_qw + i64(n_block * i32(n32_cnt)) * i64(32 * c.k),
            i32(n32_cnt * 32 * c.k),
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(n_block * i32(n32_cnt)) * i64(groups_total * 128),
            i32(n32_cnt * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_strides = [], []
        for i in range_constexpr(n_a_dma):
            m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(
                16
            )
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_strides.append(f.uniform_i32(cnt * i32(128)))

        b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
        b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))

        a_rd_st = [
            f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(2 * 4096))
            + a_rd_lane
            for st in range_constexpr(3)
        ]
        b_rd_st = [
            f.uniform_i32(
                smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(2 * 4096)
            )
            + a_rd_lane
            for st in range_constexpr(3)
        ]

        ws_ni_soffs = [
            f.uniform_i32(
                (wave_n * i32(2) + i32(ni >> 1)) * i32(groups_total * 128)
                + i32((ni & 1) * 64)
            )
            for ni in range_constexpr(4)
        ]

        def dma_panel(st_idx: int, p_abs):
            st_dma = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + dma_lds_base + i32(st_idx * stage_bytes))
            )
            for i in range_constexpr(n_a_dma):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_dma + i32(i * 2 * 4096)),
                    a_voffs[i],
                    f.uniform_i32(p_abs * a_strides[i]),
                    0,
                )
            sb_p = _opt_barrier_s32(
                f, fx, f.uniform_i32(b_base_soff + p_abs * i32(4096))
            )
            for i in range_constexpr(n_b_dma):
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(st_dma + i32(a_stage_bytes + i * 2 * 4096)),
                    b_dma_lane,
                    f.uniform_i32(sb_p + i32(i * 2 * 32 * c.k)),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int, k64_in_p: int):
            a_base = a_rd_st[st_idx]
            b_base = b_rd_st[st_idx]
            koff = k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_base, i32(koff + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(4)
            ]
            b_ops = [
                f.lds_load_v4i32(b_base, i32(koff + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_all(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            r16x4 = (a_rd_lane.shrui(i32(2))) & i32(60)
            return [
                f.buf_load_i32(ws_buf, r16x4, f.uniform_i32(ws_ni_soffs[ni] + g_off), 0)
                for ni in range_constexpr(4)
            ]

        def _g_abs(g_lin):
            return _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)

        d_init_v = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        z2 = fx.as_ir_value(Vec.filled(2, 0.0, f32))

        def _dq_tile(acc_v2, dot_v4, idx: int, ws2):
            acc_v2[2 * idx], acc_v2[2 * idx + 1] = _dequant_one_tile_v2f32(
                f, fx, Vec, dot_v4, acc_v2[2 * idx], acc_v2[2 * idx + 1], ws2
            )

        g0 = _g_abs(i32(0))
        ws0_raw = load_ws_all(g0)
        dma_panel(0, f.uniform_i32(g0 << i32(1)))
        dma_panel(1, f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step(
            g_lin,
            st0: int,
            is_first: bool,
            has_next: bool,
            carry_dots,
            acc_v2,
            ws_cur,
            carry_ws,
        ):
            st1 = (st0 + 1) % 3
            st2 = (st0 + 2) % 3
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_carry = not is_first

            if const_expr(has_next):
                ws_nxt = load_ws_all(g_nxt)
                dma_panel(st2, p_nxt0)
                fx.rocdl.sched_barrier(0)
            a0, b0 = read_ab_k64(st0, 0)
            a1, b1 = read_ab_k64(st0, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            acc_o = list(acc_v2)
            dots = [d_init_v] * n_acc
            if const_expr(do_carry):
                w_p2 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[0]))
                w_p3 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[1]))
                ws2_p2 = f.pair_f32(w_p2, w_p2)
                ws2_p3 = f.pair_f32(w_p3, w_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a0[mi], b0[ni], d_init_v)
                    if const_expr(do_carry):
                        if const_expr(ni == 0 and mi < 3):
                            _dq_tile(acc_o, carry_dots[mi], mi * 4 + 2, ws2_p2)
                        elif const_expr(ni == 1 and mi == 0):
                            _dq_tile(acc_o, carry_dots[3], 3 * 4 + 2, ws2_p2)
                        elif const_expr(ni == 1 and mi in (1, 2)):
                            _dq_tile(
                                acc_o,
                                carry_dots[4 + (mi - 1)],
                                (mi - 1) * 4 + 3,
                                ws2_p3,
                            )
                        elif const_expr(ni == 2 and mi < 2):
                            _dq_tile(
                                acc_o, carry_dots[6 + mi], (2 + mi) * 4 + 3, ws2_p3
                            )
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a1[mi], b1[ni], dots[idx])
            if const_expr(do_carry):
                for mi in range_constexpr(4):
                    for nc in range_constexpr(2):
                        t = mi * 4 + 2 + nc
                        acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                        acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_panel(st0, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, b2 = read_ab_k64(st1, 0)
            a3, b3 = read_ab_k64(st1, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a2[mi], b2[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            w_c0 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[0]))
            w_c1 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[1]))
            ws2_c0 = f.pair_f32(w_c0, w_c0)
            ws2_c1 = f.pair_f32(w_c1, w_c1)
            # `ni=0` finishes completely BEFORE `sched_barrier(0)` -> 4-MFMA (64-cyc)
            # separation eliminates `s_nop 3` MFMA->VALU RAW stalls!
            for mi in range_constexpr(4):
                dots[mi * 4 + 0] = f.mfma16_i8(a3[mi], b3[0], dots[mi * 4 + 0])
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(1, 4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a3[mi], b3[ni], dots[idx])
                    if const_expr(ni == 1 and mi < 3):
                        _dq_tile(acc_o, dots[mi * 4 + 0], mi * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2 and mi == 0):
                        _dq_tile(acc_o, dots[3 * 4 + 0], 3 * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2 and mi in (1, 2)):
                        _dq_tile(
                            acc_o, dots[(mi - 1) * 4 + 1], (mi - 1) * 4 + 1, ws2_c1
                        )
                    elif const_expr(ni == 3 and mi < 2):
                        _dq_tile(
                            acc_o, dots[(2 + mi) * 4 + 1], (2 + mi) * 4 + 1, ws2_c1
                        )
                if const_expr(ni == 1):
                    fx.rocdl.sched_barrier(0)
            for mi in range_constexpr(4):
                for nc in range_constexpr(2):
                    t = mi * 4 + nc
                    acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                    acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            next_carry_dots = [dots[mi * 4 + 2] for mi in range_constexpr(4)] + [
                dots[mi * 4 + 3] for mi in range_constexpr(4)
            ]
            return (
                next_carry_dots,
                acc_o,
                (ws_nxt if const_expr(has_next) else ws_cur),
                [ws_cur[2], ws_cur[3]],
            )

        carry_dots, acc_v2, ws_cur, carry_ws = group_step(
            i32(0),
            0,
            True,
            True,
            [d_init_v] * 8,
            [z2] * (2 * n_acc),
            ws0_raw,
            [i32(0), i32(0)],
        )

        rem_g = groups_total - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(cd, av2, wc, cw):
            return [fx.as_ir_value(v) for v in (*cd, *av2, *wc, *cw)]

        def _upk(vals):
            n_cd = 8
            n_av = 2 * n_acc
            return (
                list(vals[:n_cd]),
                list(vals[n_cd : n_cd + n_av]),
                [i32(v) for v in vals[n_cd + n_av : n_cd + n_av + 4]],
                [i32(v) for v in vals[n_cd + n_av + 4 : n_cd + n_av + 6]],
            )

        if const_expr(body_triples > 0):
            loop = scf.ForOp(
                fx.as_ir_value(i32(0)),
                fx.as_ir_value(i32(body_triples)),
                fx.as_ir_value(i32(1)),
                _pk(carry_dots, acc_v2, ws_cur, carry_ws),
            )
            with f.InsertionPoint(loop.body):
                t_iv = f.uniform_i32(i32(loop.induction_variable))
                g_b = f.uniform_i32(i32(1) + t_iv * i32(3))
                cd, av2, wc, cw = _upk(list(loop.inner_iter_args))
                cd, av2, wc, cw = group_step(g_b, 2, False, True, cd, av2, wc, cw)
                cd, av2, wc, cw = group_step(
                    f.uniform_i32(g_b + i32(1)), 1, False, True, cd, av2, wc, cw
                )
                cd, av2, wc, cw = group_step(
                    f.uniform_i32(g_b + i32(2)), 0, False, True, cd, av2, wc, cw
                )
                scf.YieldOp(_pk(cd, av2, wc, cw))
            carry_dots, acc_v2, ws_cur, carry_ws = _upk(list(loop.results))

        cur_st = 2
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            has_n = (ti + 1) < tail_g
            carry_dots, acc_v2, ws_cur, carry_ws = group_step(
                i32(g_tail_start + ti),
                cur_st,
                False,
                has_n,
                carry_dots,
                acc_v2,
                ws_cur,
                carry_ws,
            )
            cur_st = (cur_st + 2) % 3

        w_f2 = f.unpack_ws_f16_lo(carry_ws[0])
        w_f3 = f.unpack_ws_f16_lo(carry_ws[1])
        ws2_f2 = f.pair_f32(w_f2, w_f2)
        ws2_f3 = f.pair_f32(w_f3, w_f3)
        for mi in range_constexpr(4):
            _dq_tile(acc_v2, carry_dots[mi], mi * 4 + 2, ws2_f2)
            _dq_tile(acc_v2, carry_dots[4 + mi], mi * 4 + 3, ws2_f3)

        acc_v4 = _combine_acc_v2_to_v4(f, fx, Vec, acc_v2, n_acc)

        if const_expr(not inject_race):
            end_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(end_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        if const_expr(c.stage == 3):
            g_chunks = (groups_total + 31) // 32
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total) * i64(4),
                tile_m_live * i32(groups_total * 4),
            )
            c_buf = f.make_rsrc(
                p_c + i64(n_block * i32(c.bn // 16)) * i64(g_chunks * 2048),
                i32((c.bn // 16) * g_chunks * 2048),
            )
            acc_v4 = _offset_corr_16x16_afirst_lds_gemm(
                f,
                fx,
                bm=c.bm,
                wm16=4,
                wn16=4,
                groups_total=groups_total,
                sx_buf=sx_buf,
                c_buf=c_buf,
                smem=smem,
                tid=tid,
                wave_m=wave_m,
                wave_n=wave_n,
                rem_m=rem_m,
                r16=r16,
                q4=q4,
                lane_x16=lane * i32(16),
                acc_init=acc_v4,
                wrong_offset=wrong_offset,
            )
        else:
            fx.rocdl.s_barrier()

        # `lds_c = smem[0..8191]` is disjoint from `lds_sx = smem[8192..]`: 0 barrier!
        _epilogue_cshuffle_afirst_v2_gemm(
            f,
            fx,
            Vec,
            acc_v4,
            wm16=4,
            wn16=4,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=lane,
            r16=r16,
            q4=q4,
            smem=smem,
            row0=row0,
            col0=col0,
            n_cols=n_cols,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_y=p_y,
            apply_xs=True,
            row0_out=row0_out,
        )

    return _wrap_d12_gemm_launch(f, fx, threads, name, preload, slab_prune, _body)


# ---------------------------------------------------------------------------
# Architecture 12A-2: 8-Wave `A`-First Zero-LDS-`ws` `burst32` Fused SwiGLU
# (`128x128h_2x4w` & `256x64h_4x2w`, `144 KiB` LDS, 4 bar/grp + V2 Epilogue!)
# ---------------------------------------------------------------------------


@functools.cache
def build_d12a_swiglu_8w_burst32(
    c: D12SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
    slab_prune: bool = False,
):
    """8-wave (`16` tiles/wave = 8 gate + 8 up, `144 KiB` LDS) `A`-first `burst32`
    fused SwiGLU + V2 DPP-`ds_write_b64` + ZERO-`ds_swizzle` `v_pk_max_u16` Peaks!"""
    assert (
        c.pipe == "burst32" and c.waves == 8 and c.stage in (2, 3) and c.k % GROUP == 0
    )
    assert (c.bm, c.bn_half, c.mw, c.nw) in ((128, 128, 2, 4), (256, 64, 4, 2))
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, Vec = f.fx, f.Vec
    rocdl, scf = f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    m32_cnt = c.bm // 32
    nh32_cnt = c.bn_half // 32
    n_a_dma = m32_cnt // 2
    n_bh_dma = nh32_cnt // 2

    a_stage_bytes = m32_cnt * 4096
    bh_stage_bytes = nh32_cnt * 4096
    stage_bytes = a_stage_bytes + 2 * bh_stage_bytes  # 48 KiB
    smem_bytes = 3 * stage_bytes  # 144 KiB

    mut = (
        ("_race" if inject_race else "")
        + ("_noSilu" if drop_silu else "")
        + ("_slab" if slab_prune else "")
    )
    name = f"glimmer_mi355x_int4_v2_d12_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    def _body(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        m_block_start=None,
        m_blocks_run=None,
        in_row_base=None,
        out_row_base=None,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        if const_expr(c.mw == 2):
            wave_m = wg_half
            wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        else:
            wave_m = f.uniform_i32((w_in4.shrui(i32(1)) << i32(1)) | wg_half)
            wave_n = f.uniform_i32((w_in4 & i32(1)) ^ wg_half)
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        if const_expr(slab_prune):
            local_m = f.uniform_i32(wg % m_blocks_run)
            n_block = f.uniform_i32(wg // m_blocks_run)
            m_block = f.uniform_i32(m_block_start + local_m)
            wg_orig = _inv_xcd_2d_swizzle(
                f, fx, m_block, n_block, m_blocks, n_blocks, c.gm
            )
            g_start = _xcd_g_start(f, fx, wg_orig, groups_total, c.k_rot)
        else:
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
            g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0_global = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn_half))
        rem_m = f.uniform_i32(m_rows - row0_global)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )
        row0 = (
            f.uniform_i32(row0_global - in_row_base)
            if const_expr(slab_prune)
            else row0_global
        )
        row0_out = (
            f.uniform_i32(row0_global - out_row_base)
            if const_expr(slab_prune)
            else row0_global
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_g_off = f.uniform_i32(n_block * i32(nh32_cnt))
        b_buf = f.make_rsrc(
            p_qw + i64(b_g_off) * i64(32 * c.k),
            (half_n32_total + i32(nh32_cnt)) * i32(32 * c.k),
        )
        u_b_byte_off = f.uniform_i32(half_n32_total * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_g_off) * i64(groups_total * 128),
            (half_n32_total + i32(nh32_cnt)) * i32(groups_total * 128),
        )
        u_ws_byte_off = f.uniform_i32(half_n32_total * i32(groups_total * 128))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_strides = [], []
        for i in range_constexpr(n_a_dma):
            m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(
                16
            )
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_strides.append(f.uniform_i32(cnt * i32(128)))

        b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
        b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))

        a_rd_st = [
            f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(2 * 4096))
            + a_rd_lane
            for st in range_constexpr(3)
        ]
        bg_rd_st = [
            f.uniform_i32(
                smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(4096)
            )
            + a_rd_lane
            for st in range_constexpr(3)
        ]

        ws_g0_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_soffs = [
            ws_g0_soff,
            f.uniform_i32(ws_g0_soff + i32(64)),
            f.uniform_i32(ws_g0_soff + u_ws_byte_off),
            f.uniform_i32(ws_g0_soff + u_ws_byte_off + i32(64)),
        ]

        def dma_panel(st_idx: int, p_abs):
            st_dma = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + dma_lds_base + i32(st_idx * stage_bytes))
            )
            for i in range_constexpr(n_a_dma):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_dma + i32(i * 2 * 4096)),
                    a_voffs[i],
                    f.uniform_i32(p_abs * a_strides[i]),
                    0,
                )
            sb_p = _opt_barrier_s32(
                f, fx, f.uniform_i32(b_base_soff + p_abs * i32(4096))
            )
            for i in range_constexpr(n_bh_dma):
                sb_i = f.uniform_i32(sb_p + i32(i * 2 * 32 * c.k))
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(st_dma + i32(a_stage_bytes + i * 2 * 4096)),
                    b_dma_lane,
                    sb_i,
                    c.weight_cache,
                )
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(
                        st_dma + i32(a_stage_bytes + bh_stage_bytes + i * 2 * 4096)
                    ),
                    b_dma_lane,
                    f.uniform_i32(sb_i + u_b_byte_off),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int, k64_in_p: int):
            a_base = a_rd_st[st_idx]
            bg_base = bg_rd_st[st_idx]
            koff = k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_base, i32(koff + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(4)
            ]
            b_ops = [
                f.lds_load_v4i32(bg_base, i32(koff)),
                f.lds_load_v4i32(bg_base, i32(koff + 256)),
                f.lds_load_v4i32(bg_base, i32(koff + bh_stage_bytes)),
                f.lds_load_v4i32(bg_base, i32(koff + bh_stage_bytes + 256)),
            ]
            return a_ops, b_ops

        def load_ws_all(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            r16x4 = (a_rd_lane.shrui(i32(2))) & i32(60)
            return [
                f.buf_load_i32(ws_buf, r16x4, f.uniform_i32(ws_soffs[ni] + g_off), 0)
                for ni in range_constexpr(4)
            ]

        def _g_abs(g_lin):
            return _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)

        d_init_v = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        z2 = fx.as_ir_value(Vec.filled(2, 0.0, f32))

        def _dq_tile(acc_v2, dot_v4, idx: int, ws2):
            acc_v2[2 * idx], acc_v2[2 * idx + 1] = _dequant_one_tile_v2f32(
                f, fx, Vec, dot_v4, acc_v2[2 * idx], acc_v2[2 * idx + 1], ws2
            )

        g0 = _g_abs(i32(0))
        ws0_raw = load_ws_all(g0)
        dma_panel(0, f.uniform_i32(g0 << i32(1)))
        dma_panel(1, f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step(
            g_lin,
            st0: int,
            is_first: bool,
            has_next: bool,
            carry_dots,
            acc_v2,
            ws_cur,
            carry_ws,
        ):
            st1 = (st0 + 1) % 3
            st2 = (st0 + 2) % 3
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_carry = not is_first

            if const_expr(has_next):
                ws_nxt = load_ws_all(g_nxt)
                dma_panel(st2, p_nxt0)
                fx.rocdl.sched_barrier(0)
            a0, b0 = read_ab_k64(st0, 0)
            a1, b1 = read_ab_k64(st0, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            acc_o = list(acc_v2)
            dots = [d_init_v] * 16
            if const_expr(do_carry):
                w_p2 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[0]))
                w_p3 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[1]))
                ws2_p2 = f.pair_f32(w_p2, w_p2)
                ws2_p3 = f.pair_f32(w_p3, w_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a0[mi], b0[ni], d_init_v)
                    if const_expr(do_carry):
                        if const_expr(ni == 0 and mi < 3):
                            _dq_tile(acc_o, carry_dots[mi], mi * 4 + 2, ws2_p2)
                        elif const_expr(ni == 1 and mi == 0):
                            _dq_tile(acc_o, carry_dots[3], 3 * 4 + 2, ws2_p2)
                        elif const_expr(ni == 1 and mi in (1, 2)):
                            _dq_tile(
                                acc_o,
                                carry_dots[4 + (mi - 1)],
                                (mi - 1) * 4 + 3,
                                ws2_p3,
                            )
                        elif const_expr(ni == 2 and mi < 2):
                            _dq_tile(
                                acc_o, carry_dots[6 + mi], (2 + mi) * 4 + 3, ws2_p3
                            )
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a1[mi], b1[ni], dots[idx])
            if const_expr(do_carry):
                for mi in range_constexpr(4):
                    for nc in range_constexpr(2):
                        t = mi * 4 + 2 + nc
                        acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                        acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_panel(st0, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, b2 = read_ab_k64(st1, 0)
            a3, b3 = read_ab_k64(st1, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a2[mi], b2[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            w_c0 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[0]))
            w_c1 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[1]))
            ws2_c0 = f.pair_f32(w_c0, w_c0)
            ws2_c1 = f.pair_f32(w_c1, w_c1)
            for mi in range_constexpr(4):
                dots[mi * 4 + 0] = f.mfma16_i8(a3[mi], b3[0], dots[mi * 4 + 0])
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(1, 4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a3[mi], b3[ni], dots[idx])
                    if const_expr(ni == 1 and mi < 3):
                        _dq_tile(acc_o, dots[mi * 4 + 0], mi * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2 and mi == 0):
                        _dq_tile(acc_o, dots[3 * 4 + 0], 3 * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2 and mi in (1, 2)):
                        _dq_tile(
                            acc_o, dots[(mi - 1) * 4 + 1], (mi - 1) * 4 + 1, ws2_c1
                        )
                    elif const_expr(ni == 3 and mi < 2):
                        _dq_tile(
                            acc_o, dots[(2 + mi) * 4 + 1], (2 + mi) * 4 + 1, ws2_c1
                        )
                if const_expr(ni == 1):
                    fx.rocdl.sched_barrier(0)
            for mi in range_constexpr(4):
                for nc in range_constexpr(2):
                    t = mi * 4 + nc
                    acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                    acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            next_carry_dots = [dots[mi * 4 + 2] for mi in range_constexpr(4)] + [
                dots[mi * 4 + 3] for mi in range_constexpr(4)
            ]
            return (
                next_carry_dots,
                acc_o,
                (ws_nxt if const_expr(has_next) else ws_cur),
                [ws_cur[2], ws_cur[3]],
            )

        carry_dots, acc_v2, ws_cur, carry_ws = group_step(
            i32(0),
            0,
            True,
            True,
            [d_init_v] * 8,
            [z2] * 32,
            ws0_raw,
            [i32(0), i32(0)],
        )

        rem_g = groups_total - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(cd, av2, wc, cw):
            return [fx.as_ir_value(v) for v in (*cd, *av2, *wc, *cw)]

        def _upk(vals):
            return (
                list(vals[:8]),
                list(vals[8:40]),
                [i32(v) for v in vals[40:44]],
                [i32(v) for v in vals[44:46]],
            )

        if const_expr(body_triples > 0):
            loop = scf.ForOp(
                fx.as_ir_value(i32(0)),
                fx.as_ir_value(i32(body_triples)),
                fx.as_ir_value(i32(1)),
                _pk(carry_dots, acc_v2, ws_cur, carry_ws),
            )
            with f.InsertionPoint(loop.body):
                t_iv = f.uniform_i32(i32(loop.induction_variable))
                g_b = f.uniform_i32(i32(1) + t_iv * i32(3))
                cd, av2, wc, cw = _upk(list(loop.inner_iter_args))
                cd, av2, wc, cw = group_step(g_b, 2, False, True, cd, av2, wc, cw)
                cd, av2, wc, cw = group_step(
                    f.uniform_i32(g_b + i32(1)), 1, False, True, cd, av2, wc, cw
                )
                cd, av2, wc, cw = group_step(
                    f.uniform_i32(g_b + i32(2)), 0, False, True, cd, av2, wc, cw
                )
                scf.YieldOp(_pk(cd, av2, wc, cw))
            carry_dots, acc_v2, ws_cur, carry_ws = _upk(list(loop.results))

        cur_st = 2
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            has_n = (ti + 1) < tail_g
            carry_dots, acc_v2, ws_cur, carry_ws = group_step(
                i32(g_tail_start + ti),
                cur_st,
                False,
                has_n,
                carry_dots,
                acc_v2,
                ws_cur,
                carry_ws,
            )
            cur_st = (cur_st + 2) % 3

        w_f2 = f.unpack_ws_f16_lo(carry_ws[0])
        w_f3 = f.unpack_ws_f16_lo(carry_ws[1])
        ws2_f2 = f.pair_f32(w_f2, w_f2)
        ws2_f3 = f.pair_f32(w_f3, w_f3)
        for mi in range_constexpr(4):
            _dq_tile(acc_v2, carry_dots[mi], mi * 4 + 2, ws2_f2)
            _dq_tile(acc_v2, carry_dots[4 + mi], mi * 4 + 3, ws2_f3)

        acc_all = _combine_acc_v2_to_v4(f, fx, Vec, acc_v2, 16)
        ag_v4 = [
            acc_all[mi * 4 + ni]
            for mi in range_constexpr(4)
            for ni in range_constexpr(2)
        ]
        au_v4 = [
            acc_all[mi * 4 + 2 + ni]
            for mi in range_constexpr(4)
            for ni in range_constexpr(2)
        ]

        if const_expr(not inject_race):
            end_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(end_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        if const_expr(c.stage == 3):
            g_chunks = (groups_total + 31) // 32
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total) * i64(4),
                tile_m_live * i32(groups_total * 4),
            )
            n16_half = f.uniform_i32(n_half.shrui(i32(4)))
            c_g_base = p_c + i64(n_block * i32(c.bn_half // 16)) * i64(g_chunks * 2048)
            cg_buf = f.make_rsrc(c_g_base, i32((c.bn_half // 16) * g_chunks * 2048))
            cu_buf = f.make_rsrc(
                c_g_base + i64(n16_half) * i64(g_chunks * 2048),
                i32((c.bn_half // 16) * g_chunks * 2048),
            )
            ag_v4, au_v4 = _offset_corr_16x16_afirst_lds_gu(
                f,
                fx,
                bm=c.bm,
                wm16=4,
                wn16_half=2,
                groups_total=groups_total,
                sx_buf=sx_buf,
                cg_buf=cg_buf,
                cu_buf=cu_buf,
                smem=smem,
                tid=tid,
                wave_m=wave_m,
                wave_n=wave_n,
                rem_m=rem_m,
                r16=r16,
                q4=q4,
                lane_x16=lane * i32(16),
                ag_init=ag_v4,
                au_init=au_v4,
            )
        else:
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_afirst_v2_swiglu(
            f,
            fx,
            Vec,
            ag_v4,
            au_v4,
            wm16=4,
            wn16_half=2,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=lane,
            r16=r16,
            q4=q4,
            smem=smem,
            row0=row0,
            col0=col0,
            n_half=n_half,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_h=p_h,
            p_peaks=p_peaks,
            drop_silu=drop_silu,
            row0_out=row0_out,
        )

    return _wrap_d12_swiglu_launch(f, fx, threads, name, preload, slab_prune, _body)


# ---------------------------------------------------------------------------
# Architecture 12A-3 (NEW!!): 8-Wave `A`-First Zero-LDS-`ws` `burst40`
# (`160x256_2x4w` GEMM & `160x128h_2x4w` Fused SwiGLU, `BK=128` 3-Stage
# `156 KiB <= 160 KiB` LDS, ONLY 4 Barriers/Group, 40-MFMA = `640`-Cycle Bursts!)
# ---------------------------------------------------------------------------


@functools.cache
def build_d12a_gemm_8w_burst40(
    c: D12GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
    slab_prune: bool = False,
):
    """NEW 8-wave `160x256_2x4w` (`20` tiles/wave, `BK=128` 3-stage, `156 KiB` LDS!)
    `A`-first zero-LDS-`ws` `burst40` GEMM — ONLY possible because zero-LDS-`ws`
    keeps `3 × 52 KiB = 156 KiB <= 160 KiB`!

    * Cuts barriers in HALF vs `BK=64` (`8 -> 4` barriers/group!)
    * `40`-MFMA (`640`-cycle) uninterrupted bursts with `10` tiles of carried
      dequant folded 1:1 into `k64=0` (`ni=0,1`) and `k64=3` (`ni=1,2`) -> `0`
      serial tail, `0` `s_nop` RAW stalls, `0` extra `dots_prev` VGPRs!
    * Defers `b1[0..3]` `ds_read_b128` into `k64=0` (4 reads hidden behind 15
      MFMAs = 240 cyc on read-only stage `st0`/`st1`!) to guarantee `V <= 248`,
      `0` spills!
    """
    assert (
        c.pipe == "burst40" and c.waves == 8 and c.stage in (2, 3) and c.k % GROUP == 0
    )
    assert (c.bm, c.bn, c.mw, c.nw) == (160, 256, 2, 4)
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, Vec = f.fx, f.Vec
    rocdl, scf = f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    _wm16, _wn16 = 5, 4
    m32_cnt = 5
    n32_cnt = 8
    n_acc = 20

    a_stage_bytes = m32_cnt * 4096  # 20 KiB
    b_stage_bytes = n32_cnt * 4096  # 32 KiB
    stage_bytes = a_stage_bytes + b_stage_bytes  # 52 KiB
    smem_bytes = 3 * stage_bytes  # 156 KiB <= 160 KiB!

    mut = (
        ("_race" if inject_race else "")
        + ("_badOff" if wrong_offset else "")
        + ("_slab" if slab_prune else "")
    )
    name = f"glimmer_mi355x_int4_v2_d12_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    def _body(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        m_block_start=None,
        m_blocks_run=None,
        in_row_base=None,
        out_row_base=None,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        wave_m = wg_half
        wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        if const_expr(slab_prune):
            local_m = f.uniform_i32(wg % m_blocks_run)
            n_block = f.uniform_i32(wg // m_blocks_run)
            m_block = f.uniform_i32(m_block_start + local_m)
            wg_orig = _inv_xcd_2d_swizzle(
                f, fx, m_block, n_block, m_blocks, n_blocks, c.gm
            )
            g_start = _xcd_g_start(f, fx, wg_orig, groups_total, c.k_rot)
        else:
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
            g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0_global = f.uniform_i32(m_block * i32(160))
        col0 = f.uniform_i32(n_block * i32(256))
        rem_m = f.uniform_i32(m_rows - row0_global)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(160)).select((rem_m > i32(0)).select(rem_m, i32(0)), i32(160))
        )
        row0 = (
            f.uniform_i32(row0_global - in_row_base)
            if const_expr(slab_prune)
            else row0_global
        )
        row0_out = (
            f.uniform_i32(row0_global - out_row_base)
            if const_expr(slab_prune)
            else row0_global
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(
            p_qw + i64(n_block * i32(8)) * i64(32 * c.k), i32(8 * 32 * c.k)
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(n_block * i32(8)) * i64(groups_total * 128),
            i32(8 * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        def _make_a_voff_stride(m32_idx):
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(
                16
            )
            return (sub_rem > i32(0)).select(voff, oob), f.uniform_i32(cnt * i32(128))

        # wg_half=0 loads m32=0, 2, 4; wg_half=1 loads m32=1, 3 (wave-uniform!)
        a0_voff, a0_stride = _make_a_voff_stride(wg_half)
        a1_voff, a1_stride = _make_a_voff_stride(f.uniform_i32(i32(2) + wg_half))
        a2_voff, a2_stride = _make_a_voff_stride(i32(4))
        is_half0 = wg_half == i32(0)

        b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
        b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))

        # Compact 1-VGPR `a_rd_lane` + 3 SGPR bases (saves 8 VGPRs vs 9 precomputed
        # bases!):
        #   wave_m==0: mi 0..4 -> [0, 256, 4096, 4352, 8192]
        #   wave_m==1: mi 0..4 -> [8448, 12288, 12544, 16384, 16640]
        a_ev_u = f.uniform_i32(smem + wave_m * i32(8448))
        a_od_u = f.uniform_i32(smem + i32(256) + wave_m * i32(12032))
        b_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(2 * 4096))

        ws_ni_soffs = [
            f.uniform_i32(
                (wave_n * i32(2) + i32(ni >> 1)) * i32(groups_total * 128)
                + i32((ni & 1) * 64)
            )
            for ni in range_constexpr(4)
        ]

        def _adv1(st_off):
            return f.uniform_i32(
                (st_off == i32(2 * stage_bytes)).select(
                    i32(0), st_off + i32(stage_bytes)
                )
            )

        def dma_panel_off(st_off, p_abs):
            st_dma = f.uniform_i32(smem + dma_lds_base + st_off)
            f.dma_g2s_async_b128(
                a_buf,
                st_dma,
                a0_voff,
                f.uniform_i32(p_abs * a0_stride),
                0,
            )
            f.dma_g2s_async_b128(
                a_buf,
                f.uniform_i32(st_dma + i32(2 * 4096)),
                a1_voff,
                f.uniform_i32(p_abs * a1_stride),
                0,
            )
            ex_if = scf.IfOp(fx.as_ir_value(is_half0), [], has_else=False)
            with f.InsertionPoint(ex_if.then_block):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_dma + i32(4 * 4096)),
                    a2_voff,
                    f.uniform_i32(p_abs * a2_stride),
                    0,
                )
                scf.YieldOp([])
            sb_p = f.uniform_i32(b_base_soff + p_abs * i32(4096))
            for i in range_constexpr(4):
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(st_dma + i32(a_stage_bytes + i * 2 * 4096)),
                    b_dma_lane,
                    f.uniform_i32(sb_p + i32(i * 2 * 32 * c.k)),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab_k64(st_off, k64_in_p: int):
            ev_b = f.uniform_i32(a_ev_u + st_off) + a_rd_lane
            od_b = f.uniform_i32(a_od_u + st_off) + a_rd_lane
            b_b = f.uniform_i32(b_rd_u + st_off) + a_rd_lane
            koff = k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(
                    ev_b if (mi & 1) == 0 else od_b, i32(koff + (mi >> 1) * 4096)
                )
                for mi in range_constexpr(5)
            ]
            b_ops = [
                f.lds_load_v4i32(b_b, i32(koff + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_pair(g_abs, base_ni: int):
            g_off = f.uniform_i32(g_abs * i32(128))
            r16x4 = (a_rd_lane.shrui(i32(2))) & i32(60)
            return [
                f.buf_load_i32(
                    ws_buf, r16x4, f.uniform_i32(ws_ni_soffs[base_ni] + g_off), 0
                ),
                f.buf_load_i32(
                    ws_buf, r16x4, f.uniform_i32(ws_ni_soffs[base_ni + 1] + g_off), 0
                ),
            ]

        def _g_abs(g_lin):
            return _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)

        d_init_v = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        z2 = fx.as_ir_value(Vec.filled(2, 0.0, f32))

        def _dq_tile(acc_v2, dot_v4, idx: int, ws2):
            acc_v2[2 * idx], acc_v2[2 * idx + 1] = _dequant_one_tile_v2f32(
                f, fx, Vec, dot_v4, acc_v2[2 * idx], acc_v2[2 * idx + 1], ws2
            )

        g0 = _g_abs(i32(0))
        dma_panel_off(i32(0), f.uniform_i32(g0 << i32(1)))
        dma_panel_off(i32(stage_bytes), f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step(
            g_lin, st0_off, is_first: bool, has_next: bool, carry_dots, acc_v2, carry_ws
        ):
            st1_off = _adv1(st0_off)
            st2_off = _adv1(st1_off)
            g_cur = _g_abs(g_lin)
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_carry = not is_first

            # ==== [MEM 0]: Load `ws01` (2 VGPRs) + DMA `st2` + ALL `ds_read(st0)`
            # BEFORE barrier! ====
            ws01 = load_ws_pair(g_cur, 0)
            if const_expr(has_next):
                dma_panel_off(st2_off, p_nxt0)
                fx.rocdl.sched_barrier(0)
            a0, b0 = read_ab_k64(st0_off, 0)
            a1, b1 = read_ab_k64(st0_off, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 0]: PURE 40-MFMA (`640` cyc) burst (`0` ds_read, `0` wait!) +
            # `10` carried tiles ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            acc_o = list(acc_v2)
            dots = [d_init_v] * n_acc
            if const_expr(do_carry):
                w_p2 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[0]))
                w_p3 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[1]))
                ws2_p2 = f.pair_f32(w_p2, w_p2)
                ws2_p3 = f.pair_f32(w_p3, w_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a0[mi], b0[ni], d_init_v)
                    if const_expr(do_carry and ni == 0):
                        _dq_tile(acc_o, carry_dots[mi], mi * 4 + 2, ws2_p2)
                    elif const_expr(do_carry and ni == 1):
                        _dq_tile(acc_o, carry_dots[5 + mi], mi * 4 + 3, ws2_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a1[mi], b1[ni], dots[idx])
            if const_expr(do_carry):
                for mi in range_constexpr(5):
                    for nc in range_constexpr(2):
                        t = mi * 4 + 2 + nc
                        acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                        acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MEM 1]: DMA `st0` (100% dead for BOTH halves!) + ALL `ds_read(st1)`
            # BEFORE barrier! ====
            if const_expr(has_next):
                dma_panel_off(st0_off, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, b2 = read_ab_k64(st1_off, 0)
            a3, b3 = read_ab_k64(st1_off, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 1]: PURE 40-MFMA (`640` cyc) burst (`0` ds_read!) + `10`
            # current tiles + `ws23` load ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a2[mi], b2[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            # `a2/b2` (36 VGPRs) are now DEAD -> issue `ws23` load (2 VGPRs) 600+ cyc
            # ahead of next `[MFMA 0]`!
            ws23 = load_ws_pair(g_cur, 2)
            w_c0 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws01[0]))
            w_c1 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws01[1]))
            ws2_c0 = f.pair_f32(w_c0, w_c0)
            ws2_c1 = f.pair_f32(w_c1, w_c1)
            for mi in range_constexpr(5):
                dots[mi * 4 + 0] = f.mfma16_i8(a3[mi], b3[0], dots[mi * 4 + 0])
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(1, 4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a3[mi], b3[ni], dots[idx])
                    if const_expr(ni == 1):
                        _dq_tile(acc_o, dots[mi * 4 + 0], mi * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2):
                        _dq_tile(acc_o, dots[mi * 4 + 1], mi * 4 + 1, ws2_c1)
                if const_expr(ni == 1):
                    fx.rocdl.sched_barrier(0)
            for mi in range_constexpr(5):
                for nc in range_constexpr(2):
                    t = mi * 4 + nc
                    acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                    acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            next_carry_dots = [dots[mi * 4 + 2] for mi in range_constexpr(5)] + [
                dots[mi * 4 + 3] for mi in range_constexpr(5)
            ]
            return next_carry_dots, acc_o, ws23, st2_off

        carry_dots, acc_v2, carry_ws, st_off_cur = group_step(
            i32(0),
            i32(0),
            True,
            True,
            [d_init_v] * 10,
            [z2] * (2 * n_acc),
            [i32(0), i32(0)],
        )

        def _pk(cd, av2, cw, so):
            return [fx.as_ir_value(v) for v in (*cd, *av2, *cw, so)]

        def _upk(vals):
            n_cd = 10
            n_av = 2 * n_acc
            return (
                list(vals[:n_cd]),
                list(vals[n_cd : n_cd + n_av]),
                [i32(v) for v in vals[n_cd + n_av : n_cd + n_av + 2]],
                f.uniform_i32(i32(vals[n_cd + n_av + 2])),
            )

        if const_expr(groups_total > 2):
            loop = scf.ForOp(
                fx.as_ir_value(i32(1)),
                fx.as_ir_value(i32(groups_total - 1)),
                fx.as_ir_value(i32(1)),
                _pk(carry_dots, acc_v2, carry_ws, st_off_cur),
            )
            with f.InsertionPoint(loop.body):
                g_iv = f.uniform_i32(i32(loop.induction_variable))
                cd, av2, cw, so = _upk(list(loop.inner_iter_args))
                cd, av2, cw, so = group_step(g_iv, so, False, True, cd, av2, cw)
                scf.YieldOp(_pk(cd, av2, cw, so))
            carry_dots, acc_v2, carry_ws, st_off_cur = _upk(list(loop.results))

        carry_dots, acc_v2, carry_ws, _ = group_step(
            i32(groups_total - 1),
            st_off_cur,
            False,
            False,
            carry_dots,
            acc_v2,
            carry_ws,
        )

        w_f2 = f.unpack_ws_f16_lo(carry_ws[0])
        w_f3 = f.unpack_ws_f16_lo(carry_ws[1])
        ws2_f2 = f.pair_f32(w_f2, w_f2)
        ws2_f3 = f.pair_f32(w_f3, w_f3)
        for mi in range_constexpr(5):
            _dq_tile(acc_v2, carry_dots[mi], mi * 4 + 2, ws2_f2)
            _dq_tile(acc_v2, carry_dots[5 + mi], mi * 4 + 3, ws2_f3)

        acc_v4 = _combine_acc_v2_to_v4(f, fx, Vec, acc_v2, n_acc)

        if const_expr(not inject_race):
            end_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(end_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        ep_rd = _pin_after_barrier_i32(f, fx, a_rd_lane)
        ep_r16 = (ep_rd.shrui(i32(4))) & i32(15)
        ep_q4 = ep_rd.shrui(i32(9))
        ep_lane = (ep_q4 << i32(4)) | ep_r16
        ep_tid = (wave << i32(6)) | ep_lane

        if const_expr(c.stage == 3):
            g_chunks = (groups_total + 31) // 32
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total) * i64(4),
                tile_m_live * i32(groups_total * 4),
            )
            c_buf = f.make_rsrc(
                p_c + i64(n_block * i32(16)) * i64(g_chunks * 2048),
                i32(16 * g_chunks * 2048),
            )
            acc_v4 = _offset_corr_16x16_afirst_lds_gemm(
                f,
                fx,
                bm=160,
                wm16=5,
                wn16=4,
                groups_total=groups_total,
                sx_buf=sx_buf,
                c_buf=c_buf,
                smem=smem,
                tid=ep_tid,
                wave_m=wave_m,
                wave_n=wave_n,
                rem_m=rem_m,
                r16=ep_r16,
                q4=ep_q4,
                lane_x16=ep_lane * i32(16),
                acc_init=acc_v4,
                wrong_offset=wrong_offset,
            )
        else:
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_afirst_v2_gemm(
            f,
            fx,
            Vec,
            acc_v4,
            wm16=5,
            wn16=4,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=ep_lane,
            r16=ep_r16,
            q4=ep_q4,
            smem=smem,
            row0=row0,
            col0=col0,
            n_cols=n_cols,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_y=p_y,
            apply_xs=True,
            row0_out=row0_out,
        )

    return _wrap_d12_gemm_launch(f, fx, threads, name, preload, slab_prune, _body)


@functools.cache
def build_d12a_swiglu_8w_burst40(
    c: D12SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
    slab_prune: bool = False,
):
    """NEW 8-wave `160x128h_2x4w` (`20` tiles/wave = 10 gate + 10 up, `BK=128`
    3-stage `156 KiB <= 160 KiB` LDS!) `A`-first `burst40` fused SwiGLU!"""
    assert (
        c.pipe == "burst40" and c.waves == 8 and c.stage in (2, 3) and c.k % GROUP == 0
    )
    assert (c.bm, c.bn_half, c.mw, c.nw) == (160, 128, 2, 4)
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, Vec = f.fx, f.Vec
    rocdl, scf = f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    _wm16, _wn16_h = 5, 2
    m32_cnt = 5
    nh32_cnt = 4
    n_acc = 20

    a_stage_bytes = m32_cnt * 4096  # 20 KiB
    bh_stage_bytes = nh32_cnt * 4096  # 16 KiB
    stage_bytes = a_stage_bytes + 2 * bh_stage_bytes  # 52 KiB
    smem_bytes = 3 * stage_bytes  # 156 KiB <= 160 KiB!

    mut = (
        ("_race" if inject_race else "")
        + ("_noSilu" if drop_silu else "")
        + ("_slab" if slab_prune else "")
    )
    name = f"glimmer_mi355x_int4_v2_d12_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    def _body(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        m_block_start=None,
        m_blocks_run=None,
        in_row_base=None,
        out_row_base=None,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        wave_m = wg_half
        wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        if const_expr(slab_prune):
            local_m = f.uniform_i32(wg % m_blocks_run)
            n_block = f.uniform_i32(wg // m_blocks_run)
            m_block = f.uniform_i32(m_block_start + local_m)
            wg_orig = _inv_xcd_2d_swizzle(
                f, fx, m_block, n_block, m_blocks, n_blocks, c.gm
            )
            g_start = _xcd_g_start(f, fx, wg_orig, groups_total, c.k_rot)
        else:
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
            g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0_global = f.uniform_i32(m_block * i32(160))
        col0 = f.uniform_i32(n_block * i32(128))
        rem_m = f.uniform_i32(m_rows - row0_global)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(160)).select((rem_m > i32(0)).select(rem_m, i32(0)), i32(160))
        )
        row0 = (
            f.uniform_i32(row0_global - in_row_base)
            if const_expr(slab_prune)
            else row0_global
        )
        row0_out = (
            f.uniform_i32(row0_global - out_row_base)
            if const_expr(slab_prune)
            else row0_global
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_g_off = f.uniform_i32(n_block * i32(4))
        b_buf = f.make_rsrc(
            p_qw + i64(b_g_off) * i64(32 * c.k),
            (half_n32_total + i32(4)) * i32(32 * c.k),
        )
        u_b_byte_off = f.uniform_i32(half_n32_total * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_g_off) * i64(groups_total * 128),
            (half_n32_total + i32(4)) * i32(groups_total * 128),
        )
        u_ws_byte_off = f.uniform_i32(half_n32_total * i32(groups_total * 128))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        def _make_a_voff_stride(m32_idx):
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(
                16
            )
            return (sub_rem > i32(0)).select(voff, oob), f.uniform_i32(cnt * i32(128))

        a0_voff, a0_stride = _make_a_voff_stride(wg_half)
        a1_voff, a1_stride = _make_a_voff_stride(f.uniform_i32(i32(2) + wg_half))
        a2_voff, a2_stride = _make_a_voff_stride(i32(4))
        is_half0 = wg_half == i32(0)

        b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
        b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))

        a_ev_u = f.uniform_i32(smem + wave_m * i32(8448))
        a_od_u = f.uniform_i32(smem + i32(256) + wave_m * i32(12032))
        bg_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(4096))

        ws_g0_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_soffs = [
            ws_g0_soff,
            f.uniform_i32(ws_g0_soff + i32(64)),
            f.uniform_i32(ws_g0_soff + u_ws_byte_off),
            f.uniform_i32(ws_g0_soff + u_ws_byte_off + i32(64)),
        ]

        def _adv1(st_off):
            return f.uniform_i32(
                (st_off == i32(2 * stage_bytes)).select(
                    i32(0), st_off + i32(stage_bytes)
                )
            )

        def dma_panel_off(st_off, p_abs):
            st_dma = f.uniform_i32(smem + dma_lds_base + st_off)
            f.dma_g2s_async_b128(
                a_buf,
                st_dma,
                a0_voff,
                f.uniform_i32(p_abs * a0_stride),
                0,
            )
            f.dma_g2s_async_b128(
                a_buf,
                f.uniform_i32(st_dma + i32(2 * 4096)),
                a1_voff,
                f.uniform_i32(p_abs * a1_stride),
                0,
            )
            ex_if = scf.IfOp(fx.as_ir_value(is_half0), [], has_else=False)
            with f.InsertionPoint(ex_if.then_block):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_dma + i32(4 * 4096)),
                    a2_voff,
                    f.uniform_i32(p_abs * a2_stride),
                    0,
                )
                scf.YieldOp([])
            sb_p = f.uniform_i32(b_base_soff + p_abs * i32(4096))
            for i in range_constexpr(2):
                sb_i = f.uniform_i32(sb_p + i32(i * 2 * 32 * c.k))
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(st_dma + i32(a_stage_bytes + i * 2 * 4096)),
                    b_dma_lane,
                    sb_i,
                    c.weight_cache,
                )
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(
                        st_dma + i32(a_stage_bytes + bh_stage_bytes + i * 2 * 4096)
                    ),
                    b_dma_lane,
                    f.uniform_i32(sb_i + u_b_byte_off),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab_k64(st_off, k64_in_p: int):
            ev_b = f.uniform_i32(a_ev_u + st_off) + a_rd_lane
            od_b = f.uniform_i32(a_od_u + st_off) + a_rd_lane
            bg_b = f.uniform_i32(bg_rd_u + st_off) + a_rd_lane
            koff = k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(
                    ev_b if (mi & 1) == 0 else od_b, i32(koff + (mi >> 1) * 4096)
                )
                for mi in range_constexpr(5)
            ]
            b_ops = [
                f.lds_load_v4i32(
                    bg_b, i32(koff + (ni >> 1) * bh_stage_bytes + (ni & 1) * 256)
                )
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_pair(g_abs, base_ni: int):
            g_off = f.uniform_i32(g_abs * i32(128))
            r16x4 = (a_rd_lane.shrui(i32(2))) & i32(60)
            return [
                f.buf_load_i32(
                    ws_buf, r16x4, f.uniform_i32(ws_soffs[base_ni] + g_off), 0
                ),
                f.buf_load_i32(
                    ws_buf, r16x4, f.uniform_i32(ws_soffs[base_ni + 1] + g_off), 0
                ),
            ]

        def _g_abs(g_lin):
            return _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)

        d_init_v = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        z2 = fx.as_ir_value(Vec.filled(2, 0.0, f32))

        def _dq_tile(acc_v2, dot_v4, idx: int, ws2):
            acc_v2[2 * idx], acc_v2[2 * idx + 1] = _dequant_one_tile_v2f32(
                f, fx, Vec, dot_v4, acc_v2[2 * idx], acc_v2[2 * idx + 1], ws2
            )

        g0 = _g_abs(i32(0))
        dma_panel_off(i32(0), f.uniform_i32(g0 << i32(1)))
        dma_panel_off(i32(stage_bytes), f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step(
            g_lin, st0_off, is_first: bool, has_next: bool, carry_dots, acc_v2, carry_ws
        ):
            st1_off = _adv1(st0_off)
            st2_off = _adv1(st1_off)
            g_cur = _g_abs(g_lin)
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_carry = not is_first

            # ==== [MEM 0]: Load `ws01` (2 VGPRs) + DMA `st2` + ALL `ds_read(st0)`
            # BEFORE barrier! ====
            ws01 = load_ws_pair(g_cur, 0)
            if const_expr(has_next):
                dma_panel_off(st2_off, p_nxt0)
                fx.rocdl.sched_barrier(0)
            a0, b0 = read_ab_k64(st0_off, 0)
            a1, b1 = read_ab_k64(st0_off, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 0]: PURE 40-MFMA (`640` cyc) burst (`0` ds_read, `0` wait!) +
            # `10` carried tiles ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            acc_o = list(acc_v2)
            dots = [d_init_v] * n_acc
            if const_expr(do_carry):
                w_p2 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[0]))
                w_p3 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[1]))
                ws2_p2 = f.pair_f32(w_p2, w_p2)
                ws2_p3 = f.pair_f32(w_p3, w_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a0[mi], b0[ni], d_init_v)
                    if const_expr(do_carry and ni == 0):
                        _dq_tile(acc_o, carry_dots[mi], mi * 4 + 2, ws2_p2)
                    elif const_expr(do_carry and ni == 1):
                        _dq_tile(acc_o, carry_dots[5 + mi], mi * 4 + 3, ws2_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a1[mi], b1[ni], dots[idx])
            if const_expr(do_carry):
                for mi in range_constexpr(5):
                    for nc in range_constexpr(2):
                        t = mi * 4 + 2 + nc
                        acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                        acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MEM 1]: DMA `st0` (100% dead for BOTH halves!) + ALL `ds_read(st1)`
            # BEFORE barrier! ====
            if const_expr(has_next):
                dma_panel_off(st0_off, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, b2 = read_ab_k64(st1_off, 0)
            a3, b3 = read_ab_k64(st1_off, 1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 1]: PURE 40-MFMA (`640` cyc) burst (`0` ds_read!) + `10`
            # current tiles + `ws23` load ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a2[mi], b2[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            ws23 = load_ws_pair(g_cur, 2)
            w_c0 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws01[0]))
            w_c1 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws01[1]))
            ws2_c0 = f.pair_f32(w_c0, w_c0)
            ws2_c1 = f.pair_f32(w_c1, w_c1)
            for mi in range_constexpr(5):
                dots[mi * 4 + 0] = f.mfma16_i8(a3[mi], b3[0], dots[mi * 4 + 0])
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(1, 4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a3[mi], b3[ni], dots[idx])
                    if const_expr(ni == 1):
                        _dq_tile(acc_o, dots[mi * 4 + 0], mi * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2):
                        _dq_tile(acc_o, dots[mi * 4 + 1], mi * 4 + 1, ws2_c1)
                if const_expr(ni == 1):
                    fx.rocdl.sched_barrier(0)
            for mi in range_constexpr(5):
                for nc in range_constexpr(2):
                    t = mi * 4 + nc
                    acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                    acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            next_carry_dots = [dots[mi * 4 + 2] for mi in range_constexpr(5)] + [
                dots[mi * 4 + 3] for mi in range_constexpr(5)
            ]
            return next_carry_dots, acc_o, ws23, st2_off

        carry_dots, acc_v2, carry_ws, st_off_cur = group_step(
            i32(0),
            i32(0),
            True,
            True,
            [d_init_v] * 10,
            [z2] * (2 * n_acc),
            [i32(0), i32(0)],
        )

        def _pk(cd, av2, cw, so):
            return [fx.as_ir_value(v) for v in (*cd, *av2, *cw, so)]

        def _upk(vals):
            n_cd = 10
            n_av = 2 * n_acc
            return (
                list(vals[:n_cd]),
                list(vals[n_cd : n_cd + n_av]),
                [i32(v) for v in vals[n_cd + n_av : n_cd + n_av + 2]],
                f.uniform_i32(i32(vals[n_cd + n_av + 2])),
            )

        if const_expr(groups_total > 2):
            loop = scf.ForOp(
                fx.as_ir_value(i32(1)),
                fx.as_ir_value(i32(groups_total - 1)),
                fx.as_ir_value(i32(1)),
                _pk(carry_dots, acc_v2, carry_ws, st_off_cur),
            )
            with f.InsertionPoint(loop.body):
                g_iv = f.uniform_i32(i32(loop.induction_variable))
                cd, av2, cw, so = _upk(list(loop.inner_iter_args))
                cd, av2, cw, so = group_step(g_iv, so, False, True, cd, av2, cw)
                scf.YieldOp(_pk(cd, av2, cw, so))
            carry_dots, acc_v2, carry_ws, st_off_cur = _upk(list(loop.results))

        carry_dots, acc_v2, carry_ws, _ = group_step(
            i32(groups_total - 1),
            st_off_cur,
            False,
            False,
            carry_dots,
            acc_v2,
            carry_ws,
        )

        w_f2 = f.unpack_ws_f16_lo(carry_ws[0])
        w_f3 = f.unpack_ws_f16_lo(carry_ws[1])
        ws2_f2 = f.pair_f32(w_f2, w_f2)
        ws2_f3 = f.pair_f32(w_f3, w_f3)
        for mi in range_constexpr(5):
            _dq_tile(acc_v2, carry_dots[mi], mi * 4 + 2, ws2_f2)
            _dq_tile(acc_v2, carry_dots[5 + mi], mi * 4 + 3, ws2_f3)

        acc_all = _combine_acc_v2_to_v4(f, fx, Vec, acc_v2, n_acc)
        ag_v4 = [
            acc_all[mi * 4 + ni]
            for mi in range_constexpr(5)
            for ni in range_constexpr(2)
        ]
        au_v4 = [
            acc_all[mi * 4 + 2 + ni]
            for mi in range_constexpr(5)
            for ni in range_constexpr(2)
        ]

        if const_expr(not inject_race):
            end_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(end_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        ep_rd = _pin_after_barrier_i32(f, fx, a_rd_lane)
        ep_r16 = (ep_rd.shrui(i32(4))) & i32(15)
        ep_q4 = ep_rd.shrui(i32(9))
        ep_lane = (ep_q4 << i32(4)) | ep_r16
        ep_tid = (wave << i32(6)) | ep_lane

        if const_expr(c.stage == 3):
            g_chunks = (groups_total + 31) // 32
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total) * i64(4),
                tile_m_live * i32(groups_total * 4),
            )
            n16_half = f.uniform_i32(n_half.shrui(i32(4)))
            c_g_base = p_c + i64(n_block * i32(8)) * i64(g_chunks * 2048)
            cg_buf = f.make_rsrc(c_g_base, i32(8 * g_chunks * 2048))
            cu_buf = f.make_rsrc(
                c_g_base + i64(n16_half) * i64(g_chunks * 2048),
                i32(8 * g_chunks * 2048),
            )
            ag_v4, au_v4 = _offset_corr_16x16_afirst_lds_gu(
                f,
                fx,
                bm=160,
                wm16=5,
                wn16_half=2,
                groups_total=groups_total,
                sx_buf=sx_buf,
                cg_buf=cg_buf,
                cu_buf=cu_buf,
                smem=smem,
                tid=ep_tid,
                wave_m=wave_m,
                wave_n=wave_n,
                rem_m=rem_m,
                r16=ep_r16,
                q4=ep_q4,
                lane_x16=ep_lane * i32(16),
                ag_init=ag_v4,
                au_init=au_v4,
            )
        else:
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_afirst_v2_swiglu(
            f,
            fx,
            Vec,
            ag_v4,
            au_v4,
            wm16=5,
            wn16_half=2,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=ep_lane,
            r16=ep_r16,
            q4=ep_q4,
            smem=smem,
            row0=row0,
            col0=col0,
            n_half=n_half,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_h=p_h,
            p_peaks=p_peaks,
            drop_silu=drop_silu,
            row0_out=row0_out,
        )

    return _wrap_d12_swiglu_launch(f, fx, threads, name, preload, slab_prune, _body)


# ---------------------------------------------------------------------------
# Architecture 12A-4: Upgraded 8-Wave `A`-First `k64` 4-Stage 3-Prefetch Ring
# (`160x256_2x4w` & `160x128h_2x4w`, `104 KiB` LDS — NOW WITH `carry_dots`!)
# ---------------------------------------------------------------------------


@functools.cache
def build_d12a_gemm_8w_k64_wide(
    c: D12GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """8-wave `160x256_2x4w` `BK=64` 4-stage 3-prefetch (`104 KiB` LDS) GEMM
    WITH carried `ni=2,3` streaming dequant (`0` `[MFMA 3]` overflow, `0` tail!)
    + V2 DPP-`ds_write_b64` + Coalesced LDS-`sx` Epilogue!"""
    assert (
        c.pipe == "k64"
        and c.waves == 8
        and (c.bm, c.bn, c.mw, c.nw) == (160, 256, 2, 4)
    )
    assert c.stage in (2, 3) and c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, Vec = f.fx, f.Vec
    rocdl, scf = f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    _wm16, _wn16 = 5, 4
    n_acc = 20

    a_stage_bytes = 5 * 2048  # 10 KiB
    b_stage_bytes = 8 * 2048  # 16 KiB
    stage_bytes = a_stage_bytes + b_stage_bytes  # 26 KiB
    smem_bytes = 4 * stage_bytes  # 104 KiB (0 ws LDS!)

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v2_d12_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "p_c",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        "p_xs",
        "p_y",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        wave_m = wg_half
        wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        k32_sub = f.uniform_i32(wave & i32(1))
        blk_grp = f.uniform_i32(wave.shrui(i32(1)))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(160))
        col0 = f.uniform_i32(n_block * i32(256))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(160)).select((rem_m > i32(0)).select(rem_m, i32(0)), i32(160))
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(
            p_qw + i64(n_block * i32(8)) * i64(32 * c.k), i32(8 * 32 * c.k)
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(n_block * i32(8)) * i64(groups_total * 128),
            i32(8 * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        def _make_a_voff_stride(m32_idx):
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((k32_sub * i32(2) + h) * cnt + own) * i32(
                16
            )
            return (sub_rem > i32(0)).select(voff, oob), f.uniform_i32(cnt * i32(64))

        a0_voff, a0_stride = _make_a_voff_stride(blk_grp)
        a1_voff, a1_stride = _make_a_voff_stride(i32(4))
        do_extra = blk_grp == i32(0)

        b_dma_lane = ((k32_sub * i32(2) + h) * i32(32) + l32) * i32(16)
        b0_soff = f.uniform_i32(blk_grp * i32(32 * c.k))
        b1_soff = f.uniform_i32((blk_grp + i32(4)) * i32(32 * c.k))
        a0_lds_rel = f.uniform_i32(blk_grp * i32(2048) + k32_sub * i32(1024))
        a1_lds_rel = f.uniform_i32(i32(4 * 2048) + k32_sub * i32(1024))
        b0_lds_rel = f.uniform_i32(
            i32(a_stage_bytes) + blk_grp * i32(2048) + k32_sub * i32(1024)
        )
        b1_lds_rel = f.uniform_i32(
            i32(a_stage_bytes) + (blk_grp + i32(4)) * i32(2048) + k32_sub * i32(1024)
        )

        a_even_u = f.uniform_i32(smem + wave_m * i32(4352))
        a_odd_u = f.uniform_i32(smem + i32(256) + wave_m * i32(5888))
        b_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(2 * 2048))

        ws_ni_soffs = [
            f.uniform_i32(
                (wave_n * i32(2) + i32(ni >> 1)) * i32(groups_total * 128)
                + i32((ni & 1) * 64)
            )
            for ni in range_constexpr(4)
        ]

        def dma_k64(st_idx: int, k64_abs):
            st_base = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes))
            )
            f.dma_g2s_async_b128(
                a_buf,
                f.uniform_i32(st_base + a0_lds_rel),
                a0_voff,
                f.uniform_i32(k64_abs * a0_stride),
                0,
            )
            ex_if = scf.IfOp(fx.as_ir_value(do_extra), [], has_else=False)
            with f.InsertionPoint(ex_if.then_block):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_base + a1_lds_rel),
                    a1_voff,
                    f.uniform_i32(k64_abs * a1_stride),
                    0,
                )
                scf.YieldOp([])
            kb = _opt_barrier_s32(f, fx, f.uniform_i32(k64_abs * i32(2048)))
            f.dma_g2s_async_b128(
                b_buf,
                f.uniform_i32(st_base + b0_lds_rel),
                b_dma_lane,
                f.uniform_i32(b0_soff + kb),
                c.weight_cache,
            )
            f.dma_g2s_async_b128(
                b_buf,
                f.uniform_i32(st_base + b1_lds_rel),
                b_dma_lane,
                f.uniform_i32(b1_soff + kb),
                c.weight_cache,
            )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int):
            ev_b = (
                _opt_barrier_s32(
                    f, fx, f.uniform_i32(a_even_u + i32(st_idx * stage_bytes))
                )
                + a_rd_lane
            )
            od_b = (
                _opt_barrier_s32(
                    f, fx, f.uniform_i32(a_odd_u + i32(st_idx * stage_bytes))
                )
                + a_rd_lane
            )
            b_b = (
                _opt_barrier_s32(
                    f, fx, f.uniform_i32(b_rd_u + i32(st_idx * stage_bytes))
                )
                + a_rd_lane
            )
            a_ops = [
                f.lds_load_v4i32(ev_b if (mi & 1) == 0 else od_b, i32((mi >> 1) * 2048))
                for mi in range_constexpr(5)
            ]
            b_ops = [
                f.lds_load_v4i32(b_b, i32((ni >> 1) * 2048 + (ni & 1) * 256))
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_all(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            r16x4 = (a_rd_lane.shrui(i32(2))) & i32(60)
            return [
                f.buf_load_i32(ws_buf, r16x4, f.uniform_i32(ws_ni_soffs[ni] + g_off), 0)
                for ni in range_constexpr(4)
            ]

        d_init_v = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        z2 = fx.as_ir_value(Vec.filled(2, 0.0, f32))

        def _dq_tile(acc_v2, dot_v4, idx: int, ws2):
            acc_v2[2 * idx], acc_v2[2 * idx + 1] = _dequant_one_tile_v2f32(
                f, fx, Vec, dot_v4, acc_v2[2 * idx], acc_v2[2 * idx + 1], ws2
            )

        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        k0_base = f.uniform_i32(g0 << i32(2))
        dma_k64(0, k0_base)
        dma_k64(1, f.uniform_i32(k0_base + i32(1)))
        dma_k64(2, f.uniform_i32(k0_base + i32(2)))
        rocdl.wait_asyncmark(2)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step(
            g_lin, is_first: bool, has_next: bool, carry_dots, acc_v2, carry_ws
        ):
            g_cur = _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            k_cur = f.uniform_i32(g_cur << i32(2))
            k_nxt = f.uniform_i32(g_nxt << i32(2))
            acc_o = list(acc_v2)
            do_carry = not is_first

            ws_cur = load_ws_all(g_cur)
            dma_k64(3, f.uniform_i32(k_cur + i32(3)))
            a0, b0 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 0: fold carried `ni=2,3` (`10` tiles) into `ni=0,1` MFMAs!
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots = [d_init_v] * n_acc
            if const_expr(do_carry):
                w_p2 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[0]))
                w_p3 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[1]))
                ws2_p2 = f.pair_f32(w_p2, w_p2)
                ws2_p3 = f.pair_f32(w_p3, w_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a0[mi], b0[ni], d_init_v)
                    if const_expr(do_carry and ni == 0):
                        _dq_tile(acc_o, carry_dots[mi], mi * 4 + 2, ws2_p2)
                    elif const_expr(do_carry and ni == 1):
                        _dq_tile(acc_o, carry_dots[5 + mi], mi * 4 + 3, ws2_p3)
            if const_expr(do_carry):
                for mi in range_constexpr(5):
                    for nc in range_constexpr(2):
                        t = mi * 4 + 2 + nc
                        acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                        acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_k64(0, k_nxt)
            a1, b1 = read_ab_k64(1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a1[mi], b1[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_k64(1, f.uniform_i32(k_nxt + i32(1)))
            a2, b2 = read_ab_k64(2)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a2[mi], b2[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_k64(2, f.uniform_i32(k_nxt + i32(2)))
            a3, b3 = read_ab_k64(3)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(2)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 3: fold ONLY `ni=0,1` (`10` tiles) inside `ni=1,2`; carry
            # `ni=2,3`!
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            w_c0 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[0]))
            w_c1 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[1]))
            ws2_c0 = f.pair_f32(w_c0, w_c0)
            ws2_c1 = f.pair_f32(w_c1, w_c1)
            for mi in range_constexpr(5):
                dots[mi * 4 + 0] = f.mfma16_i8(a3[mi], b3[0], dots[mi * 4 + 0])
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(1, 4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a3[mi], b3[ni], dots[idx])
                    if const_expr(ni == 1):
                        _dq_tile(acc_o, dots[mi * 4 + 0], mi * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2):
                        _dq_tile(acc_o, dots[mi * 4 + 1], mi * 4 + 1, ws2_c1)
                if const_expr(ni == 1):
                    fx.rocdl.sched_barrier(0)
            for mi in range_constexpr(5):
                for nc in range_constexpr(2):
                    t = mi * 4 + nc
                    acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                    acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            next_carry_dots = [dots[mi * 4 + 2] for mi in range_constexpr(5)] + [
                dots[mi * 4 + 3] for mi in range_constexpr(5)
            ]
            return next_carry_dots, acc_o, [ws_cur[2], ws_cur[3]]

        carry_dots, acc_v2, carry_ws = group_step(
            i32(0),
            True,
            True,
            [d_init_v] * 10,
            [z2] * (2 * n_acc),
            [i32(0), i32(0)],
        )

        def _pk(cd, av2, cw):
            return [fx.as_ir_value(v) for v in (*cd, *av2, *cw)]

        def _upk(vals):
            n_cd = 10
            n_av = 2 * n_acc
            return (
                list(vals[:n_cd]),
                list(vals[n_cd : n_cd + n_av]),
                [i32(v) for v in vals[n_cd + n_av : n_cd + n_av + 2]],
            )

        if const_expr(groups_total > 2):
            loop = scf.ForOp(
                fx.as_ir_value(i32(1)),
                fx.as_ir_value(i32(groups_total - 1)),
                fx.as_ir_value(i32(1)),
                _pk(carry_dots, acc_v2, carry_ws),
            )
            with f.InsertionPoint(loop.body):
                g_iv = f.uniform_i32(i32(loop.induction_variable))
                cd, av2, cw = _upk(list(loop.inner_iter_args))
                cd, av2, cw = group_step(g_iv, False, True, cd, av2, cw)
                scf.YieldOp(_pk(cd, av2, cw))
            carry_dots, acc_v2, carry_ws = _upk(list(loop.results))

        carry_dots, acc_v2, carry_ws = group_step(
            i32(groups_total - 1),
            False,
            False,
            carry_dots,
            acc_v2,
            carry_ws,
        )

        w_f2 = f.unpack_ws_f16_lo(carry_ws[0])
        w_f3 = f.unpack_ws_f16_lo(carry_ws[1])
        ws2_f2 = f.pair_f32(w_f2, w_f2)
        ws2_f3 = f.pair_f32(w_f3, w_f3)
        for mi in range_constexpr(5):
            _dq_tile(acc_v2, carry_dots[mi], mi * 4 + 2, ws2_f2)
            _dq_tile(acc_v2, carry_dots[5 + mi], mi * 4 + 3, ws2_f3)

        acc_v4 = _combine_acc_v2_to_v4(f, fx, Vec, acc_v2, n_acc)

        if const_expr(not inject_race):
            end_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(end_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        ep_rd = _pin_after_barrier_i32(f, fx, a_rd_lane)
        ep_r16 = (ep_rd.shrui(i32(4))) & i32(15)
        ep_q4 = ep_rd.shrui(i32(9))
        ep_lane = (ep_q4 << i32(4)) | ep_r16
        ep_tid = (wave << i32(6)) | ep_lane

        if const_expr(c.stage == 3):
            g_chunks = (groups_total + 31) // 32
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total) * i64(4),
                tile_m_live * i32(groups_total * 4),
            )
            c_buf = f.make_rsrc(
                p_c + i64(n_block * i32(16)) * i64(g_chunks * 2048),
                i32(16 * g_chunks * 2048),
            )
            acc_v4 = _offset_corr_16x16_afirst_lds_gemm(
                f,
                fx,
                bm=160,
                wm16=5,
                wn16=4,
                groups_total=groups_total,
                sx_buf=sx_buf,
                c_buf=c_buf,
                smem=smem,
                tid=ep_tid,
                wave_m=wave_m,
                wave_n=wave_n,
                rem_m=rem_m,
                r16=ep_r16,
                q4=ep_q4,
                lane_x16=ep_lane * i32(16),
                acc_init=acc_v4,
                wrong_offset=wrong_offset,
            )
        else:
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_afirst_v2_gemm(
            f,
            fx,
            Vec,
            acc_v4,
            wm16=5,
            wn16=4,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=ep_lane,
            r16=ep_r16,
            q4=ep_q4,
            smem=smem,
            row0=row0,
            col0=col0,
            n_cols=n_cols,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_y=p_y,
            apply_xs=True,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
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
            p_qx,
            p_qw,
            p_sx,
            p_ws,
            p_c,
            m_rows,
            n_cols,
            m_blocks,
            n_blocks,
            p_xs,
            p_y,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@functools.cache
def build_d12a_swiglu_8w_k64_wide(
    c: D12SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """8-wave `160x128h_2x4w` `BK=64` 4-stage 3-prefetch (`104 KiB` LDS) SwiGLU
    WITH carried `ni=2,3` streaming dequant + V2 DPP-`ds_write_b64` + ZERO-`ds_swizzle`!
    """
    assert (
        c.pipe == "k64"
        and c.waves == 8
        and (c.bm, c.bn_half, c.mw, c.nw) == (160, 128, 2, 4)
    )
    assert c.stage in (2, 3) and c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, Vec = f.fx, f.Vec
    rocdl, scf = f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    n_acc = 20

    a_stage_bytes = 5 * 2048  # 10 KiB
    bh_stage_bytes = 4 * 2048  # 8 KiB
    stage_bytes = a_stage_bytes + 2 * bh_stage_bytes  # 26 KiB
    smem_bytes = 4 * stage_bytes  # 104 KiB

    mut = ("_race" if inject_race else "") + ("_noSilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v2_d12_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "p_c",
        "m_rows",
        "n_half",
        "m_blocks",
        "n_blocks",
        "p_xs",
        "p_h",
        "p_peaks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        wave_m = wg_half
        wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        k32_sub = f.uniform_i32(wave & i32(1))
        blk_grp = f.uniform_i32(wave.shrui(i32(1)))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(160))
        col0 = f.uniform_i32(n_block * i32(128))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(160)).select((rem_m > i32(0)).select(rem_m, i32(0)), i32(160))
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_g_off = f.uniform_i32(n_block * i32(4))
        b_buf = f.make_rsrc(
            p_qw + i64(b_g_off) * i64(32 * c.k),
            (half_n32_total + i32(4)) * i32(32 * c.k),
        )
        u_b_byte_off = f.uniform_i32(half_n32_total * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_g_off) * i64(groups_total * 128),
            (half_n32_total + i32(4)) * i32(groups_total * 128),
        )
        u_ws_byte_off = f.uniform_i32(half_n32_total * i32(groups_total * 128))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        oob = i32(_OOB_SENTINEL)

        def _make_a_voff_stride(m32_idx):
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((k32_sub * i32(2) + h) * cnt + own) * i32(
                16
            )
            return (sub_rem > i32(0)).select(voff, oob), f.uniform_i32(cnt * i32(64))

        a0_voff, a0_stride = _make_a_voff_stride(blk_grp)
        a1_voff, a1_stride = _make_a_voff_stride(i32(4))
        do_extra = blk_grp == i32(0)

        b_dma_lane = ((k32_sub * i32(2) + h) * i32(32) + l32) * i32(16)
        a0_lds_rel = f.uniform_i32(blk_grp * i32(2048) + k32_sub * i32(1024))
        a1_lds_rel = f.uniform_i32(i32(4 * 2048) + k32_sub * i32(1024))
        bg_soff = f.uniform_i32(blk_grp * i32(32 * c.k))
        bu_soff = f.uniform_i32(bg_soff + u_b_byte_off)
        bg_lds_rel = f.uniform_i32(
            i32(a_stage_bytes) + blk_grp * i32(2048) + k32_sub * i32(1024)
        )
        bu_lds_rel = f.uniform_i32(bg_lds_rel + i32(bh_stage_bytes))

        a_even_u = f.uniform_i32(smem + wave_m * i32(4352))
        a_odd_u = f.uniform_i32(smem + i32(256) + wave_m * i32(5888))
        bg_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(2048))

        ws_g0_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_soffs = [
            ws_g0_soff,
            f.uniform_i32(ws_g0_soff + i32(64)),
            f.uniform_i32(ws_g0_soff + u_ws_byte_off),
            f.uniform_i32(ws_g0_soff + u_ws_byte_off + i32(64)),
        ]

        def dma_k64(st_idx: int, k64_abs):
            st_base = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes))
            )
            f.dma_g2s_async_b128(
                a_buf,
                f.uniform_i32(st_base + a0_lds_rel),
                a0_voff,
                f.uniform_i32(k64_abs * a0_stride),
                0,
            )
            ex_if = scf.IfOp(fx.as_ir_value(do_extra), [], has_else=False)
            with f.InsertionPoint(ex_if.then_block):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_base + a1_lds_rel),
                    a1_voff,
                    f.uniform_i32(k64_abs * a1_stride),
                    0,
                )
                scf.YieldOp([])
            kb = _opt_barrier_s32(f, fx, f.uniform_i32(k64_abs * i32(2048)))
            f.dma_g2s_async_b128(
                b_buf,
                f.uniform_i32(st_base + bg_lds_rel),
                b_dma_lane,
                f.uniform_i32(bg_soff + kb),
                c.weight_cache,
            )
            f.dma_g2s_async_b128(
                b_buf,
                f.uniform_i32(st_base + bu_lds_rel),
                b_dma_lane,
                f.uniform_i32(bu_soff + kb),
                c.weight_cache,
            )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int):
            ev_b = (
                _opt_barrier_s32(
                    f, fx, f.uniform_i32(a_even_u + i32(st_idx * stage_bytes))
                )
                + a_rd_lane
            )
            od_b = (
                _opt_barrier_s32(
                    f, fx, f.uniform_i32(a_odd_u + i32(st_idx * stage_bytes))
                )
                + a_rd_lane
            )
            bg_b = (
                _opt_barrier_s32(
                    f, fx, f.uniform_i32(bg_rd_u + i32(st_idx * stage_bytes))
                )
                + a_rd_lane
            )
            a_ops = [
                f.lds_load_v4i32(ev_b if (mi & 1) == 0 else od_b, i32((mi >> 1) * 2048))
                for mi in range_constexpr(5)
            ]
            b_ops = [
                f.lds_load_v4i32(bg_b, i32(0)),
                f.lds_load_v4i32(bg_b, i32(256)),
                f.lds_load_v4i32(bg_b, i32(bh_stage_bytes)),
                f.lds_load_v4i32(bg_b, i32(bh_stage_bytes + 256)),
            ]
            return a_ops, b_ops

        def load_ws_all(g_abs):
            g_off = f.uniform_i32(g_abs * i32(128))
            r16x4 = (a_rd_lane.shrui(i32(2))) & i32(60)
            return [
                f.buf_load_i32(ws_buf, r16x4, f.uniform_i32(ws_soffs[ni] + g_off), 0)
                for ni in range_constexpr(4)
            ]

        d_init_v = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
        z2 = fx.as_ir_value(Vec.filled(2, 0.0, f32))

        def _dq_tile(acc_v2, dot_v4, idx: int, ws2):
            acc_v2[2 * idx], acc_v2[2 * idx + 1] = _dequant_one_tile_v2f32(
                f, fx, Vec, dot_v4, acc_v2[2 * idx], acc_v2[2 * idx + 1], ws2
            )

        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        k0_base = f.uniform_i32(g0 << i32(2))
        dma_k64(0, k0_base)
        dma_k64(1, f.uniform_i32(k0_base + i32(1)))
        dma_k64(2, f.uniform_i32(k0_base + i32(2)))
        rocdl.wait_asyncmark(2)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step(
            g_lin, is_first: bool, has_next: bool, carry_dots, acc_v2, carry_ws
        ):
            g_cur = _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            k_cur = f.uniform_i32(g_cur << i32(2))
            k_nxt = f.uniform_i32(g_nxt << i32(2))
            acc_o = list(acc_v2)
            do_carry = not is_first

            ws_cur = load_ws_all(g_cur)
            dma_k64(3, f.uniform_i32(k_cur + i32(3)))
            a0, b0 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots = [d_init_v] * n_acc
            if const_expr(do_carry):
                w_p2 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[0]))
                w_p3 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, carry_ws[1]))
                ws2_p2 = f.pair_f32(w_p2, w_p2)
                ws2_p3 = f.pair_f32(w_p3, w_p3)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a0[mi], b0[ni], d_init_v)
                    if const_expr(do_carry and ni == 0):
                        _dq_tile(acc_o, carry_dots[mi], mi * 4 + 2, ws2_p2)
                    elif const_expr(do_carry and ni == 1):
                        _dq_tile(acc_o, carry_dots[5 + mi], mi * 4 + 3, ws2_p3)
            if const_expr(do_carry):
                for mi in range_constexpr(5):
                    for nc in range_constexpr(2):
                        t = mi * 4 + 2 + nc
                        acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                        acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_k64(0, k_nxt)
            a1, b1 = read_ab_k64(1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a1[mi], b1[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_k64(1, f.uniform_i32(k_nxt + i32(1)))
            a2, b2 = read_ab_k64(2)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a2[mi], b2[ni], dots[idx])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_k64(2, f.uniform_i32(k_nxt + i32(2)))
            a3, b3 = read_ab_k64(3)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(2)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            w_c0 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[0]))
            w_c1 = f.unpack_ws_f16_lo(_pin_after_barrier_i32(f, fx, ws_cur[1]))
            ws2_c0 = f.pair_f32(w_c0, w_c0)
            ws2_c1 = f.pair_f32(w_c1, w_c1)
            for mi in range_constexpr(5):
                dots[mi * 4 + 0] = f.mfma16_i8(a3[mi], b3[0], dots[mi * 4 + 0])
            fx.rocdl.sched_barrier(0)
            for ni in range_constexpr(1, 4):
                for mi in range_constexpr(5):
                    idx = mi * 4 + ni
                    dots[idx] = f.mfma16_i8(a3[mi], b3[ni], dots[idx])
                    if const_expr(ni == 1):
                        _dq_tile(acc_o, dots[mi * 4 + 0], mi * 4 + 0, ws2_c0)
                    elif const_expr(ni == 2):
                        _dq_tile(acc_o, dots[mi * 4 + 1], mi * 4 + 1, ws2_c1)
                if const_expr(ni == 1):
                    fx.rocdl.sched_barrier(0)
            for mi in range_constexpr(5):
                for nc in range_constexpr(2):
                    t = mi * 4 + nc
                    acc_o[2 * t] = _fence_v2f32(f, fx, acc_o[2 * t])
                    acc_o[2 * t + 1] = _fence_v2f32(f, fx, acc_o[2 * t + 1])
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            next_carry_dots = [dots[mi * 4 + 2] for mi in range_constexpr(5)] + [
                dots[mi * 4 + 3] for mi in range_constexpr(5)
            ]
            return next_carry_dots, acc_o, [ws_cur[2], ws_cur[3]]

        carry_dots, acc_v2, carry_ws = group_step(
            i32(0),
            True,
            True,
            [d_init_v] * 10,
            [z2] * (2 * n_acc),
            [i32(0), i32(0)],
        )

        def _pk(cd, av2, cw):
            return [fx.as_ir_value(v) for v in (*cd, *av2, *cw)]

        def _upk(vals):
            n_cd = 10
            n_av = 2 * n_acc
            return (
                list(vals[:n_cd]),
                list(vals[n_cd : n_cd + n_av]),
                [i32(v) for v in vals[n_cd + n_av : n_cd + n_av + 2]],
            )

        if const_expr(groups_total > 2):
            loop = scf.ForOp(
                fx.as_ir_value(i32(1)),
                fx.as_ir_value(i32(groups_total - 1)),
                fx.as_ir_value(i32(1)),
                _pk(carry_dots, acc_v2, carry_ws),
            )
            with f.InsertionPoint(loop.body):
                g_iv = f.uniform_i32(i32(loop.induction_variable))
                cd, av2, cw = _upk(list(loop.inner_iter_args))
                cd, av2, cw = group_step(g_iv, False, True, cd, av2, cw)
                scf.YieldOp(_pk(cd, av2, cw))
            carry_dots, acc_v2, carry_ws = _upk(list(loop.results))

        carry_dots, acc_v2, carry_ws = group_step(
            i32(groups_total - 1),
            False,
            False,
            carry_dots,
            acc_v2,
            carry_ws,
        )

        w_f2 = f.unpack_ws_f16_lo(carry_ws[0])
        w_f3 = f.unpack_ws_f16_lo(carry_ws[1])
        ws2_f2 = f.pair_f32(w_f2, w_f2)
        ws2_f3 = f.pair_f32(w_f3, w_f3)
        for mi in range_constexpr(5):
            _dq_tile(acc_v2, carry_dots[mi], mi * 4 + 2, ws2_f2)
            _dq_tile(acc_v2, carry_dots[5 + mi], mi * 4 + 3, ws2_f3)

        acc_all = _combine_acc_v2_to_v4(f, fx, Vec, acc_v2, n_acc)
        ag_v4 = [
            acc_all[mi * 4 + ni]
            for mi in range_constexpr(5)
            for ni in range_constexpr(2)
        ]
        au_v4 = [
            acc_all[mi * 4 + 2 + ni]
            for mi in range_constexpr(5)
            for ni in range_constexpr(2)
        ]

        if const_expr(not inject_race):
            end_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(end_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        ep_rd = _pin_after_barrier_i32(f, fx, a_rd_lane)
        ep_r16 = (ep_rd.shrui(i32(4))) & i32(15)
        ep_q4 = ep_rd.shrui(i32(9))
        ep_lane = (ep_q4 << i32(4)) | ep_r16
        ep_tid = (wave << i32(6)) | ep_lane

        if const_expr(c.stage == 3):
            g_chunks = (groups_total + 31) // 32
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total) * i64(4),
                tile_m_live * i32(groups_total * 4),
            )
            n16_half = f.uniform_i32(n_half.shrui(i32(4)))
            c_g_base = p_c + i64(n_block * i32(8)) * i64(g_chunks * 2048)
            cg_buf = f.make_rsrc(c_g_base, i32(8 * g_chunks * 2048))
            cu_buf = f.make_rsrc(
                c_g_base + i64(n16_half) * i64(g_chunks * 2048),
                i32(8 * g_chunks * 2048),
            )
            ag_v4, au_v4 = _offset_corr_16x16_afirst_lds_gu(
                f,
                fx,
                bm=160,
                wm16=5,
                wn16_half=2,
                groups_total=groups_total,
                sx_buf=sx_buf,
                cg_buf=cg_buf,
                cu_buf=cu_buf,
                smem=smem,
                tid=ep_tid,
                wave_m=wave_m,
                wave_n=wave_n,
                rem_m=rem_m,
                r16=ep_r16,
                q4=ep_q4,
                lane_x16=ep_lane * i32(16),
                ag_init=ag_v4,
                au_init=au_v4,
            )
        else:
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_afirst_v2_swiglu(
            f,
            fx,
            Vec,
            ag_v4,
            au_v4,
            wm16=5,
            wn16_half=2,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=ep_lane,
            r16=ep_r16,
            q4=ep_q4,
            smem=smem,
            row0=row0,
            col0=col0,
            n_half=n_half,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_h=p_h,
            p_peaks=p_peaks,
            drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx,
            p_qw,
            p_sx,
            p_ws,
            p_c,
            m_rows,
            n_half,
            m_blocks,
            n_blocks,
            p_xs,
            p_h,
            p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Runtime Dispatch Wrappers (Shares Existing Centered-i8 & BF16x2 C Sidecars!)
# ---------------------------------------------------------------------------


def _build_d12_gemm(
    c: D12GemmConfig,
    *,
    preload: bool,
    inject_race: bool,
    wrong_offset: bool,
    slab_prune: bool = False,
):
    if c.pipe == "burst40":
        return build_d12a_gemm_8w_burst40(
            c,
            preload=preload,
            inject_race=inject_race,
            wrong_offset=wrong_offset,
            slab_prune=slab_prune,
        )
    if c.pipe == "k64":
        assert not slab_prune, "slab_prune supported for burst32/burst40 tiles only"
        return build_d12a_gemm_8w_k64_wide(
            c, preload=preload, inject_race=inject_race, wrong_offset=wrong_offset
        )
    return build_d12a_gemm_8w_burst32(
        c,
        preload=preload,
        inject_race=inject_race,
        wrong_offset=wrong_offset,
        slab_prune=slab_prune,
    )


def _build_d12_swiglu(
    c: D12SwigluConfig,
    *,
    preload: bool,
    inject_race: bool,
    drop_silu: bool,
    slab_prune: bool = False,
):
    if c.pipe == "burst40":
        return build_d12a_swiglu_8w_burst40(
            c,
            preload=preload,
            inject_race=inject_race,
            drop_silu=drop_silu,
            slab_prune=slab_prune,
        )
    if c.pipe == "k64":
        assert not slab_prune, "slab_prune supported for burst32/burst40 tiles only"
        return build_d12a_swiglu_8w_k64_wide(
            c, preload=preload, inject_race=inject_race, drop_silu=drop_silu
        )
    return build_d12a_swiglu_8w_burst32(
        c,
        preload=preload,
        inject_race=inject_race,
        drop_silu=drop_silu,
        slab_prune=slab_prune,
    )


def int4_highm_i8_d12_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw_packed: torch.Tensor,
    ws_packed: torch.Tensor,
    *,
    y: torch.Tensor | None = None,
    tile_name: str = "160x256_2x4w_d12a_b40i8_lds_sk1",
    preload: bool | None = None,
    inject_race: bool = False,
    wrong_offset: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_bf16x2_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Design 12A (`d12a` 8-wave) standalone W4A8/INT8 GEMM."""
    m, k = qx.shape
    n = qw_packed.shape[0]
    if y is None:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y

    bm, bn, mw, nw, pipe, stage, gm = D12_STANDALONE_TILES[tile_name]
    use_pre = preload_enabled() if preload is None else preload
    cfg = D12GemmConfig(
        k=k,
        bm=bm,
        bn=bn,
        mw=mw,
        nw=nw,
        pipe=pipe,
        stage=stage,
        gm=gm,
        k_rot=_d12_k_rot(k),
    )
    fn = _build_d12_gemm(
        cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
    )

    qw_i8 = (
        get_centered_i8_single(qw_packed, b_lds=True)
        if qw_i8_override is None
        else qw_i8_override
    )
    c_bf = get_c_bf16x2(ws_packed) if c_bf16x2_override is None else c_bf16x2_override

    m_blocks = -(-m // bm)
    n_blocks = n // bn
    grid_x = m_blocks * n_blocks

    _run(
        fn,
        qx.data_ptr(),
        qw_i8.data_ptr(),
        sx.data_ptr(),
        ws_packed.data_ptr(),
        c_bf.data_ptr(),
        m,
        n,
        m_blocks,
        n_blocks,
        xs.data_ptr(),
        y.data_ptr(),
        grid_x,
        device=qx.device,
    )
    return y


def int4_highm_i8_d12_swiglu_only(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw_packed: torch.Tensor,
    ws_packed: torch.Tensor,
    *,
    h: torch.Tensor | None = None,
    peaks: torch.Tensor | None = None,
    tile_name: str = "160x128h_2x4w_d12a_b40i8_lds",
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_bf16x2_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ONLY the fused SwiGLU GEMM kernel `(h, peaks)` (for isolated POPS
    diagnostics).
    """
    m, k = qx.shape
    n_half = qw_packed.shape[0] // 2
    peak_tiles = n_half // 32
    if h is None:
        h = qx.new_empty((m, n_half), dtype=torch.bfloat16)
    if peaks is None:
        peaks = qx.new_empty((m, peak_tiles), dtype=torch.float32)
    if m == 0:
        return h, peaks

    bm, bn_h, mw, nw, pipe, stage, gm = D12_FUSED_SWIGLU_TILES[tile_name]
    use_pre = preload_enabled() if preload is None else preload
    cfg = D12SwigluConfig(
        k=k,
        bm=bm,
        bn_half=bn_h,
        mw=mw,
        nw=nw,
        pipe=pipe,
        stage=stage,
        gm=gm,
        k_rot=_d12_k_rot(k),
    )
    fn = _build_d12_swiglu(
        cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
    )
    qw_i8 = (
        get_centered_i8_single(qw_packed, b_lds=True)
        if qw_i8_override is None
        else qw_i8_override
    )
    c_bf = get_c_bf16x2(ws_packed) if c_bf16x2_override is None else c_bf16x2_override

    m_blocks = -(-m // bm)
    n_blocks = n_half // bn_h
    grid_x = m_blocks * n_blocks

    _run(
        fn,
        qx.data_ptr(),
        qw_i8.data_ptr(),
        sx.data_ptr(),
        ws_packed.data_ptr(),
        c_bf.data_ptr(),
        m,
        n_half,
        m_blocks,
        n_blocks,
        xs.data_ptr(),
        h.data_ptr(),
        peaks.data_ptr(),
        grid_x,
        device=qx.device,
    )
    return h, peaks


def int4_highm_i8_d12_fused_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw_packed: torch.Tensor,
    ws_packed: torch.Tensor,
    *,
    tile_name: str = "160x128h_2x4w_d12a_b40i8_lds",
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_bf16x2_override: torch.Tensor | None = None,
    use_v2_pq: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Design 12A (`d12a` 8-wave) fused SwiGLU + INT8 quant."""
    m, k = qx.shape
    n_half = qw_packed.shape[0] // 2
    peak_tiles = n_half // 32
    groups_out = n_half // GROUP

    if m == 0:
        return (
            qx.new_empty((0, n_half), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, groups_out), dtype=torch.int32),
        )

    use_pre = preload_enabled() if preload is None else preload
    h, peaks = int4_highm_i8_d12_swiglu_only(
        qx,
        xs,
        sx,
        qw_packed,
        ws_packed,
        tile_name=tile_name,
        preload=use_pre,
        inject_race=inject_race,
        drop_silu=drop_silu,
        qw_i8_override=qw_i8_override,
        c_bf16x2_override=c_bf16x2_override,
    )

    want_v2_pq = (m >= 1024) if use_v2_pq is None else use_v2_pq
    if want_v2_pq:
        return peak_quant_highm_v2(h, peaks, preload=use_pre)

    out_qx = qx.new_empty((m, n_half), dtype=torch.int8)
    out_xs = qx.new_empty((m,), dtype=torch.float32)
    out_sx = qx.new_empty((m, groups_out), dtype=torch.int32)
    pq = build_peak_quant_highm(n_half, peak_tiles, preload=use_pre)
    _run(
        pq,
        h.data_ptr(),
        peaks.data_ptr(),
        out_qx.data_ptr(),
        out_xs.data_ptr(),
        out_sx.data_ptr(),
        m,
        device=qx.device,
    )
    return out_qx, out_xs, out_sx


def d12_tile_supports_slab_prune(tile_name: str, *, swiglu: bool) -> bool:
    """Return True if `tile_name` is a stage-3 D12 burst32/burst40 slab-prunable tile."""
    table = D12_FUSED_SWIGLU_TILES if swiglu else D12_STANDALONE_TILES
    entry = table.get(tile_name)
    if entry is None:
        return False
    pipe, stage = entry[4], entry[5]
    return pipe in ("burst32", "burst40") and stage == 3


def int4_highm_i8_d12_swiglu_slab(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw_packed: torch.Tensor,
    ws_packed: torch.Tensor,
    *,
    m_rows_full: int,
    m_block_start: int,
    m_blocks_run: int,
    in_row_base: int = 0,
    out_row_base: int | None = None,
    tile_name: str = "128x128h_2x4w_d12ai8_lds",
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_bf16x2_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run slab-pruned Design 12A fused SwiGLU on `[m_block_start, m_block_start + m_blocks_run)`.

    Reconstructs every launched WG's exact original full-grid `(m_block, n_block, g_start)`
    so outputs are 100% bit-exact with full-M `int4_highm_i8_d12_swiglu_only`!
    """
    k = qx.shape[1]
    n_half = qw_packed.shape[0] // 2
    peak_tiles = n_half // 32
    bm, bn_h, mw, nw, pipe, stage, gm = D12_FUSED_SWIGLU_TILES[tile_name]
    assert pipe in ("burst32", "burst40") and stage == 3

    slab_start = m_block_start * bm
    slab_end = min(m_rows_full, (m_block_start + m_blocks_run) * bm)
    slab_rows = max(0, slab_end - slab_start)
    out_base = slab_start if out_row_base is None else out_row_base

    h = qx.new_empty((slab_rows, n_half), dtype=torch.bfloat16)
    peaks = qx.new_empty((slab_rows, peak_tiles), dtype=torch.float32)
    if slab_rows == 0:
        return h, peaks

    use_pre = preload_enabled() if preload is None else preload
    cfg = D12SwigluConfig(
        k=k,
        bm=bm,
        bn_half=bn_h,
        mw=mw,
        nw=nw,
        pipe=pipe,
        stage=stage,
        gm=gm,
        k_rot=_d12_k_rot(k),
    )
    fn = _build_d12_swiglu(
        cfg,
        preload=use_pre,
        inject_race=inject_race,
        drop_silu=drop_silu,
        slab_prune=True,
    )
    qw_i8 = (
        get_centered_i8_single(qw_packed, b_lds=True)
        if qw_i8_override is None
        else qw_i8_override
    )
    c_bf = get_c_bf16x2(ws_packed) if c_bf16x2_override is None else c_bf16x2_override

    m_blocks_full = -(-m_rows_full // bm)
    n_blocks = n_half // bn_h
    grid_x = m_blocks_run * n_blocks

    _run(
        fn,
        qx.data_ptr(),
        qw_i8.data_ptr(),
        sx.data_ptr(),
        ws_packed.data_ptr(),
        c_bf.data_ptr(),
        m_rows_full,
        n_half,
        m_blocks_full,
        n_blocks,
        m_block_start,
        m_blocks_run,
        in_row_base,
        out_base,
        xs.data_ptr(),
        h.data_ptr(),
        peaks.data_ptr(),
        grid_x,
        device=qx.device,
    )
    return h, peaks


def int4_highm_i8_d12_w4a8_slab(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw_packed: torch.Tensor,
    ws_packed: torch.Tensor,
    *,
    m_rows_full: int,
    m_block_start: int,
    m_blocks_run: int,
    in_row_base: int | None = None,
    out_row_base: int | None = None,
    y: torch.Tensor | None = None,
    tile_name: str = "256x128_4x2w_d12ai8_lds_sk1",
    preload: bool | None = None,
    inject_race: bool = False,
    wrong_offset: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_bf16x2_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run slab-pruned Design 12A standalone GEMM on `[m_block_start, m_block_start + m_blocks_run)`.

    Reconstructs every launched WG's exact original full-grid `(m_block, n_block, g_start)`
    so outputs are 100% bit-exact with full-M `int4_highm_i8_d12_w4a8`!
    """
    k = qx.shape[1]
    n = qw_packed.shape[0]
    bm, bn, mw, nw, pipe, stage, gm = D12_STANDALONE_TILES[tile_name]
    assert pipe in ("burst32", "burst40") and stage == 3

    slab_start = m_block_start * bm
    slab_end = min(m_rows_full, (m_block_start + m_blocks_run) * bm)
    slab_rows = max(0, slab_end - slab_start)
    in_base = slab_start if in_row_base is None else in_row_base
    out_base = slab_start if out_row_base is None else out_row_base

    if y is None:
        y = qx.new_empty((slab_rows, n), dtype=torch.bfloat16)
    if slab_rows == 0:
        return y

    use_pre = preload_enabled() if preload is None else preload
    cfg = D12GemmConfig(
        k=k,
        bm=bm,
        bn=bn,
        mw=mw,
        nw=nw,
        pipe=pipe,
        stage=stage,
        gm=gm,
        k_rot=_d12_k_rot(k),
    )
    fn = _build_d12_gemm(
        cfg,
        preload=use_pre,
        inject_race=inject_race,
        wrong_offset=wrong_offset,
        slab_prune=True,
    )
    qw_i8 = (
        get_centered_i8_single(qw_packed, b_lds=True)
        if qw_i8_override is None
        else qw_i8_override
    )
    c_bf = get_c_bf16x2(ws_packed) if c_bf16x2_override is None else c_bf16x2_override

    m_blocks_full = -(-m_rows_full // bm)
    n_blocks = n // bn
    grid_x = m_blocks_run * n_blocks

    _run(
        fn,
        qx.data_ptr(),
        qw_i8.data_ptr(),
        sx.data_ptr(),
        ws_packed.data_ptr(),
        c_bf.data_ptr(),
        m_rows_full,
        n,
        m_blocks_full,
        n_blocks,
        m_block_start,
        m_blocks_run,
        in_base,
        out_base,
        xs.data_ptr(),
        y.data_ptr(),
        grid_x,
        device=qx.device,
    )
    return y
