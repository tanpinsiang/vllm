# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL 0.5.5 RDNA4 (`gfx1201`) Version 2 High-TFLOPS Prefill
Attention Builders (`br256_v2`, `br256_db`, `br256_pp`) for `G=16, D=128` BF16.

Targets 145-175+ TFLOPS (`75-92%` of 191.4 TF BF16 WMMA peak) on Radeon AI PRO
R9700 (`gfx1201`, WGP mode: 4 SIMDs / WGP, 128 KiB LDS / WGP, 1,536 VGPRs /
SIMD) by eliminating all 5 ISA bottlenecks diagnosed in `br256` v1 (`120.4 TF`):

1. **SMEM `s_buffer_load_b32` page-table lookups + hoisted `page_id[step+1]`
   + shared `rsrc` for K & V:** removes both per-step VMEM `global_load_b32`
   instructions and both `s_wait_loadcnt 0x0` stalls inside barrier windows
   (closes the `bs=16` vs `bs=64` gap completely).
2. **1-instruction `v_perm_b32` `trunc_shft` BF16 `P` packing (`+0.003904`
   exponent bias cancelled once in epilogue by `2^-0.003904 = 0.99729763`):**
   cuts BF16 packing from `80 -> 16` VALU instructions/step (`-64` ops/step)
   while matching or beating RNE `rel_l2` (`<= 2.0e-3` vs FP32 SDPA) and
   remaining exact on 1-hot spikes.
3. **Zero-extra-VGPR 2-wide software-pipelined `ds_load_b128` ping-pong inside
   BOTH `Q@K^T` and `P@V`:** replaces drain-to-zero `s_wait_dscnt 0x0` batches
   with steady-state `s_wait_dscnt 0x3, 0x2` overlap (`0` LDS stall cycles).
4. **Lazy sub-tile Softmax (`p_ops[1..3]` interleaved inside `P@V` WMMAs):**
   hides `75%` of `v_exp_f32` (1/4-rate TRANS unit) behind `P@V` WMMAs and
   frees `12` VGPRs.
5. **Three distinct pipeline structures, all `<= 192` VGPRs (`waves_per_eu=8`,
   `0` spills, `2` concurrent 16-wave WGs/WGP = `8` waves/SIMD = 1,024 waves):**
   - **`br256_v2`:** `32 KiB` LDS, split-phase K/V ping-pong (2 barriers/step).
   - **`br256_db`:** **`64 KiB` LDS double-buffered K+V**, unrolled 2x even/odd
     (**`1` single barrier per 64-key step**, `64`-WMMA global flight hiding!).
   - **`br256_pp`:** **`64 KiB` LDS FA3 2-wavegroup ping-pong** (`grp=wave&1`,
     `s_setprio 1/0`) overlapping `P@V` WMMAs on half the waves with
     `Q@K^T + Softmax` on the other half on every single SIMD!
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.rdna4_prefill_attn_v2_flydsl import (
    _GQA,
    _MAX_SLACK,
    _RSRC_WORD3_GFX12,
    _ballot_i32,
    _base,
    _exp2,
    _fma,
    _fmax,
    _gep32,
    _gep64,
    _i16,
    _i32,
    _lds_load_v4,
    _lds_store_i32,
    _lds_store_v4,
    _make_buf_rsrc_from_ptr,
    _neg_inf_f32,
    _pack_v8f32_to_v4i32_bf16,
    _perm_b32,
    _raw,
    _rcp,
    _readfirstlane,
    _scale_v8f32,
    _sched_group,
    _select_v4i32,
    _split_barrier_arrive,
    _split_barrier_wait,
    _ty,
    _vec,
    _wmma_bf16_g12,
    _xhalf_f32,
    _zero_v4i32,
    _zero_v8f32,
)

# Optimal bias-cancelling exponent shift for 1-op `v_perm_b32` BF16 truncation
# on positive `exp2` probabilities: E[trunc(x)/x] = 1 - 0.5*2^-7*ln(2) = 0.997294.
# 2^(+0.003904) = 1.0027097; 2^(-0.003904) = 0.99729763.
_TRUNC_EXP_SHIFT = 0.003904
_TRUNC_SUM_SCALE = 0.99729763


def _buf_load_v4_soff(rsrc, voff, soff_imm: int = 0):
    """`buffer_load_b128` using scalar inline `soffset` (saves 1 VGPR/load!)."""
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(fx.Int32(voff)), _i32(soff_imm), _i32(0)],
        [],
        [],
    )


def _s_setprio(prio: int):
    llvm.call_intrinsic(None, "llvm.amdgcn.s.setprio", [_i16(prio)], [], [])


def _s_wait_loadcnt_0():
    llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.loadcnt", [_i16(0)], [], [])


def _sched_barrier(mask: int = 0):
    llvm.call_intrinsic(None, "llvm.amdgcn.sched.barrier", [_i32(mask)], [], [])


def _pack_v8f32_to_v4i32_trunc(vals: list[fx.Float32]):
    """1-op-per-pair `v_perm_b32` BF16 pack (`4` VALU ops vs `20` for RNE!)."""
    v4 = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        u0 = llvm.bitcast(_ty("i32"), _raw(vals[2 * j]))
        u1 = llvm.bitcast(_ty("i32"), _raw(vals[2 * j + 1]))
        w = _perm_b32(u1, u0, 0x07060302)
        v4 = llvm.insertelement(v4, w, _i32(j))
    return v4


def _make_bt_smem_buf(bt_t):
    bt_view = fx.rocdl.make_buffer_tensor(
        fx.make_view(fx.get_iter(bt_t), fx.make_layout(0xFFFFFFFF, 1))
    )
    return fx.get_iter(bt_view)


def _sload_page_id(bt_buf, l_page: fx.Int32) -> fx.Int32:
    return fx.Int32(fx.rocdl.s_buffer_load(bt_buf, _readfirstlane(l_page), count=1))


def _make_rsrc_for_page(
    kv_p, kv_head_off_64: fx.Int64, page_stride_bytes: int, page_id: fx.Int32
):
    pg_off_64 = (
        fx.Int64(_raw(_readfirstlane(page_id))) * fx.Int64(page_stride_bytes)
        + kv_head_off_64
    )
    return _make_buf_rsrc_from_ptr(_gep64(kv_p, pg_off_64))


# ---------------------------------------------------------------------------
# Unified Zero-Spill Version 2 Builder (`br256_v2` | `br256_db` | `br256_pp`)
# ---------------------------------------------------------------------------


@functools.cache
def _build_br256_v2_family(
    pipeline_mode: str,
    num_kv_heads: int,
    block_size: int,
    window: int,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Build 16-wave `B_r=256, B_c=64` RDNA4 prefill kernel (`v2`, `db`, `pp`).

    All 3 variants share:
      - `16` waves (`512` thr), `B_r=256` (`16` Q tok x `16` GQA heads), `B_c=64`
      - `waves_per_eu = 8` (`<= 192` VGPRs, `0` spills -> `2` WGs/WGP = `8` w/SIMD)
      - SMEM `s_buffer_load_b32` page table + 1-op `trunc_shft` BF16 `P` pack
      - 2-wide software-pipelined `ds_load_b128` in BOTH `Q@K^T` and `P@V`
      - Lazy sub-tile Softmax (`p_ops[1..3]` interleaved inside `P@V` WMMAs)

    Pipeline variants:
      - `"br256_v2"`: `32 KiB` LDS, 2 split-barriers/step (upgraded `br256`).
      - `"br256_db"`: `64 KiB` LDS double-buffered K+V, unrolled 2x even/odd,
                      **1 barrier per 64-key step**, 64-WMMA global hiding!
      - `"br256_pp"`: `64 KiB` LDS FA3 2-wavegroup ping-pong (`grp=wave&1`,
                      `s_setprio`), overlapping `PV` WMMAs || `QK + Softmax`!
    """
    assert pipeline_mode in ("br256_v2", "br256_db", "br256_pp")
    assert num_kv_heads in (1, 2)
    assert block_size in (16, 64)

    num_waves = 16
    threads = 512
    key_tile = 64
    sub_tiles = 4
    loads_per_thr = 2
    num_q_heads = num_kv_heads * _GQA
    has_window = window > 0
    page_stride_bytes = num_kv_heads * block_size * 512
    head_stride_bytes = block_size * 512
    page_shift = 6 if block_size == 64 else 4
    page_mask = block_size - 1

    use_64k_lds = pipeline_mode in ("br256_db", "br256_pp")
    SLOT_STRIDE = 32768
    VT_REL_BASE = 16384
    LDS_I32 = 16384 if use_64k_lds else 8192  # 64 KiB or 32 KiB

    win_tag = f"w{window}" if has_window else "full"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_rdna4_pf_{pipeline_mode}_hkv{num_kv_heads}_bs{block_size}_{win_tag}"
        f"{bar_tag}{mut_tag}"
    )
    skip_causal_mut = _mutant == "skip_causal"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        q_t: fx.Tensor,
        kv_t: fx.Tensor,
        bt_t: fx.Tensor,
        out_t: fx.Tensor,
        seqlens_t: fx.Tensor,
        num_tokens: fx.Int32,
        scale_log2: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        q_p = _base(q_t)
        kv_p = _base(kv_t)
        bt_p = _base(bt_t)
        out_p = _base(out_t)
        seq_p = _base(seqlens_t)
        bt_buf = _make_bt_smem_buf(bt_t)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_I32, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = _readfirstlane(tid >> i32(5))
        r = lane & i32(15)
        h = lane >> i32(4)

        def _peer_bperm() -> fx.Int32:
            return (lane ^ i32(16)) << i32(2)

        # Heavy-first triangular tile scheduling + KV-head interleaving.
        bid = _readfirstlane(i32(fx.block_idx.x))
        num_tiles = (num_tokens + i32(15)) >> i32(4)
        if const_expr(num_kv_heads == 2):
            tile = num_tiles - i32(1) - (bid >> i32(1))
            kv_head = bid & i32(1)
        else:
            tile = num_tiles - i32(1) - bid
            kv_head = i32(0)

        seq_len = _readfirstlane(i32(llvm.load(_ty("i32"), seq_p, alignment=4)))
        context = seq_len - num_tokens

        wg_first_tok = tile << i32(4)
        wg_last_tok_raw = wg_first_tok + i32(15)
        wg_last_tok = (wg_last_tok_raw < num_tokens).select(
            wg_last_tok_raw, num_tokens - i32(1)
        )
        wg_last_key = context + wg_last_tok
        wg_min_last_key = context + wg_first_tok

        def _q_tok() -> fx.Int32:
            return _readfirstlane(wg_first_tok + wave)

        def _q_tok_safe() -> fx.Int32:
            qt = _q_tok()
            return (qt < num_tokens).select(qt, num_tokens - i32(1))

        def _row_last_key() -> fx.Int32:
            return context + _q_tok_safe()

        if const_expr(has_window):
            w_first_raw = context + wg_first_tok - i32(window - 1)
            wg_first_key = _readfirstlane(
                (w_first_raw > i32(0)).select(w_first_raw, i32(0))
            )
            key_begin = _readfirstlane(wg_first_key & i32(-64))
            w_max_first_raw = wg_last_key - i32(window - 1)
            wg_max_first_key = _readfirstlane(
                (w_max_first_raw > i32(0)).select(w_max_first_raw, i32(0))
            )
        else:
            wg_first_key = i32(0)
            key_begin = i32(0)
            wg_max_first_key = i32(0)

        def _row_first_key() -> fx.Int32:
            if const_expr(has_window):
                rf = _row_last_key() - i32(window - 1)
                return _readfirstlane((rf > i32(0)).select(rf, i32(0)))
            return i32(0)

        steps_end = _readfirstlane(wg_last_key + i32(1))
        n_steps = _readfirstlane((steps_end - key_begin + i32(63)) >> i32(6))

        if const_expr(not has_window):
            s_fast_start = i32(0)
            fast_raw = (wg_min_last_key + i32(1) - key_begin) >> i32(6)
            n_fast = _readfirstlane((fast_raw > i32(0)).select(fast_raw, i32(0)))
            n_fast = _readfirstlane((n_fast < n_steps).select(n_fast, n_steps))
        else:
            fs_raw = (wg_max_first_key - key_begin + i32(63)) >> i32(6)
            s_fast_start = _readfirstlane((fs_raw > i32(0)).select(fs_raw, i32(0)))
            s_fast_start = _readfirstlane(
                (s_fast_start < n_steps).select(s_fast_start, n_steps)
            )
            fe_raw = (wg_min_last_key + i32(1) - key_begin) >> i32(6)
            s_fast_end = _readfirstlane(
                (fe_raw > s_fast_start).select(fe_raw, s_fast_start)
            )
            s_fast_end = _readfirstlane(
                (s_fast_end < n_steps).select(s_fast_end, n_steps)
            )
            n_fast = _readfirstlane(s_fast_end - s_fast_start)

        # Pin Q[q_tok, kv_head*16 + r, 16*c + 8*h : +8] in 32 VGPRs (`8 x v4i32`)!
        q_row_base_64 = (
            i64(_raw(_q_tok_safe())) * i64(num_q_heads)
            + i64(_raw((kv_head << i32(4)) + r))
        ) * i64(256)
        q_op = []
        for c in range_constexpr(8):
            off_b = q_row_base_64 + i64(_raw((i32(c * 16) + (h << i32(3))) << i32(1)))
            q_op.append(llvm.load(_vec(4, "i32"), _gep64(q_p, off_b), alignment=16))
        # Ensure Q is complete before entering Loop 1 so Q@K^T never emits
        # spurious s_wait_loadcnt waiting on in-flight V[step]/K[step+1]!
        _s_wait_loadcnt_0()

        # Ultra-compact slot-relative base LDS read offsets (ONLY 4 VGPRs total!
        # Indices 2,3 equal indices 0,1 XOR 64 since (u*2+h)^4 shifts bit 6 = 64
        # and (r<<8)/(r<<7) have bits 0..6 == 0!).
        r_mod8 = r & i32(7)
        r_hi1 = (r >> i32(3)) & i32(1)

        k_rd_base01 = [
            (r << i32(8)) + (((i32(c * 2) + h) ^ r_mod8) << i32(4))
            for c in range_constexpr(2)
        ]
        vt_rd_base01 = [
            (r << i32(7)) + (((i32(u * 2) + h) ^ r_mod8 ^ r_hi1) << i32(4))
            for u in range_constexpr(2)
        ]

        def _k_rd_off(c_mod4: int) -> fx.Int32:
            return (
                k_rd_base01[c_mod4]
                if const_expr(c_mod4 < 2)
                else (k_rd_base01[c_mod4 - 2] ^ i32(64))
            )

        def _vt_rd_off(u: int) -> fx.Int32:
            return (
                vt_rd_base01[u]
                if const_expr(u < 2)
                else (vt_rd_base01[u - 2] ^ i32(64))
            )

        kv_head_off_64 = i64(_raw(kv_head)) * i64(head_stride_bytes)

        # Helper lambdas (compute k_voff / v_voff inline -> saves 2 pinned VGPRs!)
        def _lpage_for(key_start: fx.Int32) -> fx.Int32:
            return _readfirstlane((key_start + (wave << i32(2))) >> i32(page_shift))

        def _issue_k_from_rsrc(rsrc):
            wave_k_in_pg_b = ((wave << i32(2)) & i32(page_mask)) << i32(9)
            k_voff = wave_k_in_pg_b + ((lane >> i32(4)) << i32(9)) + ((lane & i32(15)) << i32(4))
            return [_buf_load_v4_soff(rsrc, k_voff, ri * 1024) for ri in range_constexpr(2)]

        def _issue_v_from_rsrc(rsrc):
            wave_k_in_pg_b = ((wave << i32(2)) & i32(page_mask)) << i32(9)
            v_voff = wave_k_in_pg_b + i32(256) + ((lane >> i32(4)) << i32(10)) + ((lane & i32(15)) << i32(4))
            return [_buf_load_v4_soff(rsrc, v_voff, ri * 512) for ri in range_constexpr(2)]

        def _issue_k_edge(key_start: fx.Int32):
            w_k = wave << i32(2)
            col_blk = lane & i32(15)
            k_sub = lane >> i32(4)
            col_b = col_blk << i32(4)
            z4 = _zero_v4i32()
            out_v = []
            for ri in range_constexpr(2):
                k_abs = key_start + w_k + i32(ri * 2) + k_sub
                valid = (k_abs < seq_len) & (k_abs >= wg_first_key)
                k_safe = (k_abs < seq_len).select(k_abs, seq_len - i32(1))
                k_safe = (k_safe >= i32(0)).select(k_safe, i32(0))
                lp = k_safe >> i32(page_shift)
                pg = i32(llvm.load(_ty("i32"), _gep32(bt_p, lp << i32(2)), alignment=4))
                off64 = (
                    i64(_raw(pg)) * i64(page_stride_bytes)
                    + kv_head_off_64
                    + i64(_raw(((k_safe & i32(page_mask)) << i32(9)) + col_b))
                )
                ld = llvm.load(_vec(4, "i32"), _gep64(kv_p, off64), alignment=16)
                out_v.append(_select_v4i32(valid, ld, z4))
            return out_v

        def _issue_v_edge(key_start: fx.Int32):
            w_k = wave << i32(2)
            col_blk = lane & i32(15)
            k_sub = lane >> i32(4)
            col_b = i32(256) + (col_blk << i32(4))
            z4 = _zero_v4i32()
            out_v = []
            for ri in range_constexpr(2):
                k_abs = key_start + w_k + (k_sub << i32(1)) + i32(ri)
                valid = (k_abs < seq_len) & (k_abs >= wg_first_key)
                k_safe = (k_abs < seq_len).select(k_abs, seq_len - i32(1))
                k_safe = (k_safe >= i32(0)).select(k_safe, i32(0))
                lp = k_safe >> i32(page_shift)
                pg = i32(llvm.load(_ty("i32"), _gep32(bt_p, lp << i32(2)), alignment=4))
                off64 = (
                    i64(_raw(pg)) * i64(page_stride_bytes)
                    + kv_head_off_64
                    + i64(_raw(((k_safe & i32(page_mask)) << i32(9)) + col_b))
                )
                ld = llvm.load(_vec(4, "i32"), _gep64(kv_p, off64), alignment=16)
                out_v.append(_select_v4i32(valid, ld, z4))
            return out_v

        def _stage_k(k_regs, slot: int):
            s_imm = slot * SLOT_STRIDE
            w_k = wave << i32(2)
            col_blk = lane & i32(15)
            k_sub = lane >> i32(4)
            for ri in range_constexpr(2):
                k_loc = w_k + i32(ri * 2) + k_sub
                swiz_c = col_blk ^ (k_loc & i32(7))
                _lds_store_v4(lds_ptr, (k_loc << i32(8)) + (swiz_c << i32(4)), k_regs[ri], s_imm)

        def _stage_v(v_regs, slot: int):
            vt_imm = slot * SLOT_STRIDE + VT_REL_BASE
            col_blk = lane & i32(15)
            k_sub = lane >> i32(4)
            v_k_blk = wave >> i32(1)
            v_k_dw_b = (((wave & i32(1)) << i32(1)) | k_sub) << i32(2)
            v_d_base = col_blk << i32(3)
            w_xor_c = v_k_blk ^ (col_blk & i32(7))
            for dp in range_constexpr(4):
                a0 = llvm.extractelement(v_regs[0], _i32(dp))
                a1 = llvm.extractelement(v_regs[1], _i32(dp))
                off0 = (
                    ((v_d_base + i32(2 * dp)) << i32(7))
                    + ((w_xor_c ^ i32(2 * dp)) << i32(4))
                    + v_k_dw_b
                )
                _lds_store_i32(
                    lds_ptr, off0, _perm_b32(a1, a0, 0x05040100), vt_imm
                )
                off1 = (
                    ((v_d_base + i32(2 * dp + 1)) << i32(7))
                    + ((w_xor_c ^ i32(2 * dp + 1)) << i32(4))
                    + v_k_dw_b
                )
                _lds_store_i32(
                    lds_ptr, off1, _perm_b32(a1, a0, 0x07060302), vt_imm
                )

        def _compute_qk_pipelined(slot: int):
            """2-wide double-buffered `ds_load_b128` Q@K^T (`s_wait_dscnt 0x3,0x2`!)."""
            s_base = slot * SLOT_STRIDE
            s_vecs = [_zero_v8f32() for _ in range_constexpr(4)]

            def _load_k_pair(idx: int):
                c = idx >> 1
                half = idx & 1
                c_base = _k_rd_off(c & 3)
                c_imm = s_base + (128 if c >= 4 else 0)
                st0 = half * 2
                return (
                    _lds_load_v4(lds_ptr, c_base, c_imm + st0 * 4096),
                    _lds_load_v4(lds_ptr, c_base, c_imm + (st0 + 1) * 4096),
                )

            # Force 4 ds_load_b128 (pairs 0 & 1) BEFORE first WMMA -> 0 LDS stalls!
            cur0, cur1 = _load_k_pair(0)
            nxt0, nxt1 = _load_k_pair(1)
            _sched_group(0x0100, 4, 0)
            for idx in range_constexpr(16):
                c = idx >> 1
                st0 = (idx & 1) * 2
                s_vecs[st0] = _wmma_bf16_g12(cur0, q_op[c], s_vecs[st0])
                s_vecs[st0 + 1] = _wmma_bf16_g12(cur1, q_op[c], s_vecs[st0 + 1])
                _sched_group(0x0008, 2, 0)
                cur0, cur1 = nxt0, nxt1
                if const_expr(idx < 14):
                    nxt0, nxt1 = _load_k_pair(idx + 2)
                    _sched_group(0x0100, 2, 0)
            return s_vecs

        def _softmax_head(
            s_vecs,
            o_vecs,
            run_max: fx.Float32,
            key_start: fx.Int32,
            is_fast: bool,
        ):
            """Mask (if edge), rowmax, lazy O-rescale, and pack ONLY `p_ops[0]`."""
            neg_inf = _neg_inf_f32()
            scores = []
            tile_max = neg_inf
            for st in range_constexpr(4):
                st_s = []
                base_k = key_start + i32(st * 16) + (h << i32(3))
                for e in range_constexpr(8):
                    sv = f32(llvm.extractelement(s_vecs[st], _i32(e)))
                    if const_expr(not is_fast and not skip_causal_mut):
                        k_pos = base_k + i32(e)
                        if const_expr(has_window):
                            in_b = (k_pos <= _row_last_key()) & (k_pos >= _row_first_key())
                        else:
                            in_b = k_pos <= _row_last_key()
                        sv = in_b.select(sv, neg_inf)
                    st_s.append(sv)
                    tile_max = _fmax(tile_max, sv)
                scores.append(st_s)

            tile_max = _fmax(tile_max, _xhalf_f32(tile_max, _peer_bperm())) * scale_log2
            move_max = tile_max > (run_max + f32(_MAX_SLACK))
            new_max = move_max.select(tile_max, run_max)
            safe_max = (new_max == neg_inf).select(f32(0.0), new_max)
            rescale = _exp2(run_max - safe_max)
            need_resc = _ballot_i32(rescale != f32(1.0)) != i32(0)

            o_rescaled_if = scf.IfOp(_raw(need_resc), [_vec(8, "f32")] * 8, has_else=True)
            with ir.InsertionPoint(o_rescaled_if.then_block):
                scf.YieldOp([_scale_v8f32(o_vecs[j], rescale) for j in range_constexpr(8)])
            with ir.InsertionPoint(o_rescaled_if.else_block):
                scf.YieldOp(o_vecs)
            o_vecs = [o_rescaled_if.results[j] for j in range_constexpr(8)]

            neg_safe_sh = f32(_TRUNC_EXP_SHIFT) - safe_max
            p0_op = llvm.mlir_undef(_vec(4, "i32"))
            sum0 = f32(0.0)
            for j in range_constexpr(4):
                pr0 = _exp2(_fma(scores[0][2 * j], scale_log2, neg_safe_sh))
                pr1 = _exp2(_fma(scores[0][2 * j + 1], scale_log2, neg_safe_sh))
                sum0 = sum0 + pr0 + pr1
                w = _perm_b32(
                    llvm.bitcast(_ty("i32"), _raw(pr1)),
                    llvm.bitcast(_ty("i32"), _raw(pr0)),
                    0x07060302,
                )
                p0_op = llvm.insertelement(p0_op, w, _i32(j))
            return scores, o_vecs, new_max, rescale, neg_safe_sh, p0_op, sum0

        def _compute_pv_pipelined(
            slot: int,
            o_vecs_in,
            scores,
            neg_safe_sh: fx.Float32,
            p0_op,
            sum0: fx.Float32,
            run_sum: fx.Float32,
            rescale: fx.Float32,
        ):
            """2-wide double-buffered `ds_load_b128` P@V + interleaved lazy `p_ops[1..3]`!"""
            o_vecs = list(o_vecs_in)
            vt_base = slot * SLOT_STRIDE + VT_REL_BASE

            def _load_v_pair(idx: int):
                st = idx >> 2
                pair = idx & 3
                j0 = pair * 2
                j1 = j0 + 1
                return (
                    _lds_load_v4(lds_ptr, _vt_rd_off((st ^ j0) & 3), vt_base + j0 * 2048),
                    _lds_load_v4(lds_ptr, _vt_rd_off((st ^ j1) & 3), vt_base + j1 * 2048),
                )

            # Force 4 ds_load_b128 (idx=0 & idx=1) BEFORE first P@V WMMA -> 0 LDS stalls!
            v0, v1 = _load_v_pair(0)
            nv0, nv1 = _load_v_pair(1)
            _sched_group(0x0100, 4, 0)
            p_cur = p0_op
            tile_sum = sum0
            p_nxt = None
            for idx in range_constexpr(16):
                st = idx >> 2
                pair = idx & 3
                j0 = pair * 2
                j1 = j0 + 1

                # Pairwise-pack next sub-tile's `fma + exp2 + 1-op perm` inside P@V!
                # Only 2 FP32 probs live at a time -> saves 6 VGPRs vs holding 8!
                if const_expr(st < 3 and pair == 0):
                    p_nxt = llvm.mlir_undef(_vec(4, "i32"))
                if const_expr(st < 3):
                    pr0 = _exp2(_fma(scores[st + 1][2 * pair], scale_log2, neg_safe_sh))
                    pr1 = _exp2(_fma(scores[st + 1][2 * pair + 1], scale_log2, neg_safe_sh))
                    tile_sum = tile_sum + pr0 + pr1
                    w = _perm_b32(
                        llvm.bitcast(_ty("i32"), _raw(pr1)),
                        llvm.bitcast(_ty("i32"), _raw(pr0)),
                        0x07060302,
                    )
                    p_nxt = llvm.insertelement(p_nxt, w, _i32(pair))

                o_vecs[j0] = _wmma_bf16_g12(v0, p_cur, o_vecs[j0])
                o_vecs[j1] = _wmma_bf16_g12(v1, p_cur, o_vecs[j1])
                _sched_group(0x0008, 2, 0)
                v0, v1 = nv0, nv1
                if const_expr(idx < 14):
                    nv0, nv1 = _load_v_pair(idx + 2)
                    _sched_group(0x0100, 2, 0)
                if const_expr(st < 3 and pair == 3):
                    p_cur = p_nxt

            new_sum = run_sum * rescale + tile_sum + _xhalf_f32(tile_sum, _peer_bperm())
            return o_vecs, new_sum

        def _pack_scores_to_v8(scores):
            """Pack `4 x 8` Python f32 list back to `4 x v8f32` for `scf.ForOp` state."""
            out_s = []
            for st in range_constexpr(4):
                v8 = llvm.mlir_undef(_vec(8, "f32"))
                for e in range_constexpr(8):
                    v8 = llvm.insertelement(v8, _raw(scores[st][e]), _i32(e))
                out_s.append(v8)
            return out_s

        def _unpack_v8_to_scores(s_vecs):
            return [
                [f32(llvm.extractelement(s_vecs[st], _i32(e))) for e in range_constexpr(8)]
                for st in range_constexpr(4)
            ]

        init_state = [_zero_v8f32() for _ in range_constexpr(8)] + [
            _raw(_neg_inf_f32()),
            _raw(f32(0.0)),
        ]

        # ===================================================================
        # PIPELINE A: `br256_v2` (32 KiB LDS, upgraded split-phase ping-pong)
        # ===================================================================
        if const_expr(pipeline_mode == "br256_v2"):
            fi_raw = n_fast - i32(1)
            n_fast_inner = (fi_raw > i32(0)).select(fi_raw, i32(0))
            right_edge_start = s_fast_start + n_fast_inner

            # Prologue: load & stage K[0] into slot 0, and retain `pg0` for V[0]!
            has_any = n_steps > i32(0)
            p_if = scf.IfOp(_raw(has_any), [_ty("i32")], has_else=True)
            with ir.InsertionPoint(p_if.then_block):
                first_fast = (
                    (n_fast > i32(0))
                    if const_expr(not has_window)
                    else ((s_fast_start == i32(0)) & (n_fast > i32(0)))
                )
                ff_if = scf.IfOp(_raw(first_fast), [_ty("i32")], has_else=True)
                with ir.InsertionPoint(ff_if.then_block):
                    pg0 = _sload_page_id(bt_buf, _lpage_for(key_begin))
                    rsrc0 = _make_rsrc_for_page(
                        kv_p, kv_head_off_64, page_stride_bytes, pg0
                    )
                    _stage_k(_issue_k_from_rsrc(rsrc0), 0)
                    scf.YieldOp([_raw(pg0)])
                with ir.InsertionPoint(ff_if.else_block):
                    _stage_k(_issue_k_edge(key_begin), 0)
                    scf.YieldOp([_i32(0)])
                scf.YieldOp([ff_if.results[0]])
            with ir.InsertionPoint(p_if.else_block):
                scf.YieldOp([_i32(0)])
            pg_init = p_if.results[0]

            def _v2_edge_step(s_i32: fx.Int32, o_cur, rm_cur: fx.Float32, rs_cur: fx.Float32):
                ks = key_begin + (s_i32 << i32(6))
                _split_barrier_arrive(_strip_barrier)
                v_regs = _issue_v_edge(ks)
                _split_barrier_wait(_strip_barrier)

                s_vecs = _compute_qk_pipelined(0)
                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, False
                )
                _stage_v(v_regs, 0)

                nxt_s = s_i32 + i32(1)
                _split_barrier_arrive(_strip_barrier)
                kn_if = scf.IfOp(_raw(nxt_s < n_steps), [_vec(4, "i32")] * 2, has_else=True)
                with ir.InsertionPoint(kn_if.then_block):
                    scf.YieldOp(_issue_k_edge(key_begin + (nxt_s << i32(6))))
                with ir.InsertionPoint(kn_if.else_block):
                    scf.YieldOp([_zero_v4i32(), _zero_v4i32()])
                k_nxt = [kn_if.results[0], kn_if.results[1]]
                _split_barrier_wait(_strip_barrier)

                o_nxt, rs_nxt = _compute_pv_pipelined(
                    0, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                st_if = scf.IfOp(_raw(nxt_s < n_steps), [], has_else=False)
                with ir.InsertionPoint(st_if.then_block):
                    _stage_k(k_nxt, 0)
                    scf.YieldOp([])
                return o_nxt, rm_nxt, rs_nxt

            if const_expr(has_window):
                lb0 = arith.index_cast(ir.IndexType.get(), _i32(0))
                ub0 = arith.index_cast(ir.IndexType.get(), _raw(s_fast_start))
                st0 = arith.index_cast(ir.IndexType.get(), _i32(1))
                for0 = scf.ForOp(lb0, ub0, st0, init_state)
                with ir.InsertionPoint(for0.body):
                    s_i32 = i32(arith.index_cast(_ty("i32"), for0.induction_variable))
                    o_cur = [for0.inner_iter_args[j] for j in range_constexpr(8)]
                    rm_cur = f32(for0.inner_iter_args[8])
                    rs_cur = f32(for0.inner_iter_args[9])
                    o_nxt, rm_nxt, rs_nxt = _v2_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                    scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
                pre_fast_state = [for0.results[k] for k in range_constexpr(10)]

                pg_if = scf.IfOp(_raw(n_fast_inner > i32(0)), [_ty("i32")], has_else=True)
                with ir.InsertionPoint(pg_if.then_block):
                    ks_fs = key_begin + (s_fast_start << i32(6))
                    scf.YieldOp([_raw(_sload_page_id(bt_buf, _lpage_for(ks_fs)))])
                with ir.InsertionPoint(pg_if.else_block):
                    scf.YieldOp([_i32(0)])
                pg_fast_init = pg_if.results[0]
            else:
                pre_fast_state = init_state
                pg_fast_init = pg_init

            lb1 = arith.index_cast(ir.IndexType.get(), _raw(s_fast_start))
            ub1 = arith.index_cast(ir.IndexType.get(), _raw(right_edge_start))
            st1 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for1 = scf.ForOp(lb1, ub1, st1, pre_fast_state + [pg_fast_init])
            with ir.InsertionPoint(for1.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
                o_cur = [for1.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for1.inner_iter_args[8])
                rs_cur = f32(for1.inner_iter_args[9])
                pg_cur = i32(for1.inner_iter_args[10])
                ks = key_begin + (s_i32 << i32(6))

                # Hoist SMEM page_id[step+1] BEFORE Q@K^T (500+ cyc K$ hiding!)
                pg_nxt = _sload_page_id(bt_buf, _lpage_for(ks + i32(64)))
                # Reuse `pg_cur` directly for V[step] -> ZERO page load in Barrier A!
                rsrc_cur = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_cur
                )
                _split_barrier_arrive(_strip_barrier)
                v_regs = _issue_v_from_rsrc(rsrc_cur)
                _split_barrier_wait(_strip_barrier)

                s_vecs = _compute_qk_pipelined(0)
                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, True
                )
                _stage_v(v_regs, 0)

                # `pg_nxt` already arrived from SMEM -> ZERO loadcnt stall in Barrier B!
                rsrc_nxt = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_nxt
                )
                _split_barrier_arrive(_strip_barrier)
                k_nxt = _issue_k_from_rsrc(rsrc_nxt)
                _split_barrier_wait(_strip_barrier)

                o_nxt, rs_nxt = _compute_pv_pipelined(
                    0, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                _stage_k(k_nxt, 0)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt), _raw(pg_nxt)])
            mid_state = [for1.results[k] for k in range_constexpr(10)]

            # Loop 2: edge / causal steps
            lb2 = arith.index_cast(ir.IndexType.get(), _raw(right_edge_start))
            ub2 = arith.index_cast(ir.IndexType.get(), _raw(n_steps))
            st2 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for2 = scf.ForOp(lb2, ub2, st2, mid_state)
            with ir.InsertionPoint(for2.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for2.induction_variable))
                o_cur = [for2.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for2.inner_iter_args[8])
                rs_cur = f32(for2.inner_iter_args[9])
                o_nxt, rm_nxt, rs_nxt = _v2_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])

            final_o = [for2.results[j] for j in range_constexpr(8)]
            final_sum = f32(for2.results[9])

        # ===================================================================
        # PIPELINE B: `br256_db` (64 KiB LDS double-buffered, 1 BARRIER/STEP!)
        # ===================================================================
        elif const_expr(pipeline_mode == "br256_db"):
            np_raw = (n_fast - i32(1)) >> i32(1)
            n_pairs = (np_raw > i32(0)).select(np_raw, i32(0))
            edge_start = s_fast_start + (n_pairs << i32(1))

            # Prologue: stage K[0] AND V[0] into slot 0, then 1 barrier!
            has_any = n_steps > i32(0)
            p_if = scf.IfOp(_raw(has_any), [], has_else=False)
            with ir.InsertionPoint(p_if.then_block):
                first_fast = (
                    (n_fast > i32(0))
                    if const_expr(not has_window)
                    else ((s_fast_start == i32(0)) & (n_fast > i32(0)))
                )
                ff_if = scf.IfOp(_raw(first_fast), [], has_else=True)
                with ir.InsertionPoint(ff_if.then_block):
                    pg0 = _sload_page_id(bt_buf, _lpage_for(key_begin))
                    rsrc0 = _make_rsrc_for_page(
                        kv_p, kv_head_off_64, page_stride_bytes, pg0
                    )
                    k0 = _issue_k_from_rsrc(rsrc0)
                    v0 = _issue_v_from_rsrc(rsrc0)
                    _stage_k(k0, 0)
                    _stage_v(v0, 0)
                    scf.YieldOp([])
                with ir.InsertionPoint(ff_if.else_block):
                    k0 = _issue_k_edge(key_begin)
                    v0 = _issue_v_edge(key_begin)
                    _stage_k(k0, 0)
                    _stage_v(v0, 0)
                    scf.YieldOp([])
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)
                scf.YieldOp([])

            def _db_edge_step(s_i32: fx.Int32, o_cur, rm_cur: fx.Float32, rs_cur: fx.Float32):
                ks = key_begin + (s_i32 << i32(6))
                s_vecs = _compute_qk_pipelined(0)
                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, False
                )
                _sched_barrier(0)
                o_nxt, rs_nxt = _compute_pv_pipelined(
                    0, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                nxt_s = s_i32 + i32(1)
                nx_if = scf.IfOp(_raw(nxt_s < n_steps), [], has_else=False)
                with ir.InsertionPoint(nx_if.then_block):
                    nxt_ks = key_begin + (nxt_s << i32(6))
                    _split_barrier_arrive(_strip_barrier)
                    kn = _issue_k_edge(nxt_ks)
                    vn = _issue_v_edge(nxt_ks)
                    _split_barrier_wait(_strip_barrier)
                    _stage_k(kn, 0)
                    _stage_v(vn, 0)
                    _split_barrier_arrive(_strip_barrier)
                    _split_barrier_wait(_strip_barrier)
                    scf.YieldOp([])
                return o_nxt, rm_nxt, rs_nxt

            def _db_half_step(
                ks: fx.Int32,
                o_cur,
                rm_cur: fx.Float32,
                rs_cur: fx.Float32,
                cur_slot: int,
                nxt_slot: int,
            ):
                pg_nxt = _sload_page_id(bt_buf, _lpage_for(ks + i32(64)))
                rsrc_nxt = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_nxt
                )
                k_nxt = _issue_k_from_rsrc(rsrc_nxt)

                s_vecs = _compute_qk_pipelined(cur_slot)
                _stage_k(k_nxt, nxt_slot)

                scores, o_cur, rm_nxt, resc, neg_sh, p0_op, sum0 = _softmax_head(
                    s_vecs, o_cur, rm_cur, ks, True
                )
                _sched_barrier(0)
                v_nxt = _issue_v_from_rsrc(rsrc_nxt)
                o_nxt, rs_nxt = _compute_pv_pipelined(
                    cur_slot, o_cur, scores, neg_sh, p0_op, sum0, rs_cur, resc
                )
                _stage_v(v_nxt, nxt_slot)
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)
                return o_nxt, rm_nxt, rs_nxt

            if const_expr(has_window):
                lb0 = arith.index_cast(ir.IndexType.get(), _i32(0))
                ub0 = arith.index_cast(ir.IndexType.get(), _raw(s_fast_start))
                st0 = arith.index_cast(ir.IndexType.get(), _i32(1))
                for0 = scf.ForOp(lb0, ub0, st0, init_state)
                with ir.InsertionPoint(for0.body):
                    s_i32 = i32(arith.index_cast(_ty("i32"), for0.induction_variable))
                    o_cur = [for0.inner_iter_args[j] for j in range_constexpr(8)]
                    rm_cur = f32(for0.inner_iter_args[8])
                    rs_cur = f32(for0.inner_iter_args[9])
                    o_nxt, rm_nxt, rs_nxt = _db_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                    scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
                pre_fast_state = [for0.results[k] for k in range_constexpr(10)]
            else:
                pre_fast_state = init_state

            lb1 = arith.index_cast(ir.IndexType.get(), _i32(0))
            ub1 = arith.index_cast(ir.IndexType.get(), _raw(n_pairs))
            st1 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for1 = scf.ForOp(lb1, ub1, st1, pre_fast_state)
            with ir.InsertionPoint(for1.body):
                p_i32 = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
                o_cur = [for1.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for1.inner_iter_args[8])
                rs_cur = f32(for1.inner_iter_args[9])
                s0 = (
                    (p_i32 << i32(1))
                    if const_expr(not has_window)
                    else (s_fast_start + (p_i32 << i32(1)))
                )
                ks0 = key_begin + (s0 << i32(6))
                o_mid, rm_mid, rs_mid = _db_half_step(ks0, o_cur, rm_cur, rs_cur, 0, 1)
                o_nxt, rm_nxt, rs_nxt = _db_half_step(
                    ks0 + i32(64), o_mid, rm_mid, rs_mid, 1, 0
                )
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
            mid_state = [for1.results[k] for k in range_constexpr(10)]

            # Edge loop: K[s], V[s] ALREADY in slot 0 and barrier-synced!
            lb2 = arith.index_cast(ir.IndexType.get(), _raw(edge_start))
            ub2 = arith.index_cast(ir.IndexType.get(), _raw(n_steps))
            st2 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for2 = scf.ForOp(lb2, ub2, st2, mid_state)
            with ir.InsertionPoint(for2.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for2.induction_variable))
                o_cur = [for2.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for2.inner_iter_args[8])
                rs_cur = f32(for2.inner_iter_args[9])
                o_nxt, rm_nxt, rs_nxt = _db_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])

            final_o = [for2.results[j] for j in range_constexpr(8)]
            final_sum = f32(for2.results[9])

        # ===================================================================
        # PIPELINE C: `br256_pp` (64 KiB LDS FA3 2-Wavegroup Ping-Pong!)
        #   grp = wave & 1 (2 grp0 + 2 grp1 waves per SIMD!)
        #   Carries packed `p_ops[0..3]` (ONLY 16 VGPRs vs 37 -> 0 spills!)
        #   Half-step A: grp0 PURE P@V[t] (prio 1) || grp1 Q@K[t]^T+Softmax (prio 0)
        #   Half-step B: grp0 Q@K[t+1]^T+Softmax (prio 0) || grp1 PURE P@V[t] (prio 1)
        # ===================================================================
        else:
            def _softmax_full_trunc(
                s_vecs,
                o_vecs_in,
                run_max: fx.Float32,
                run_sum: fx.Float32,
                key_start: fx.Int32,
                is_fast: bool,
            ):
                """Full 1-op `trunc_shft` softmax -> compact `4 x v4i32` `p_ops` (16 VGPRs)."""
                neg_inf = _neg_inf_f32()
                scores = []
                tile_max = neg_inf
                for st in range_constexpr(4):
                    st_s = []
                    base_k = key_start + i32(st * 16) + (h << i32(3))
                    for e in range_constexpr(8):
                        sv = f32(llvm.extractelement(s_vecs[st], _i32(e)))
                        if const_expr(not is_fast and not skip_causal_mut):
                            k_pos = base_k + i32(e)
                            if const_expr(has_window):
                                in_b = (k_pos <= _row_last_key()) & (k_pos >= _row_first_key())
                            else:
                                in_b = k_pos <= _row_last_key()
                            sv = in_b.select(sv, neg_inf)
                        st_s.append(sv)
                        tile_max = _fmax(tile_max, sv)
                    scores.append(st_s)

                tile_max = _fmax(tile_max, _xhalf_f32(tile_max, _peer_bperm())) * scale_log2
                move_max = tile_max > (run_max + f32(_MAX_SLACK))
                new_max = move_max.select(tile_max, run_max)
                safe_max = (new_max == neg_inf).select(f32(0.0), new_max)
                rescale = _exp2(run_max - safe_max)
                need_resc = _ballot_i32(rescale != f32(1.0)) != i32(0)

                o_rescaled_if = scf.IfOp(_raw(need_resc), [_vec(8, "f32")] * 8, has_else=True)
                with ir.InsertionPoint(o_rescaled_if.then_block):
                    scf.YieldOp([_scale_v8f32(o_vecs_in[j], rescale) for j in range_constexpr(8)])
                with ir.InsertionPoint(o_rescaled_if.else_block):
                    scf.YieldOp(list(o_vecs_in))
                o_vecs = [o_rescaled_if.results[j] for j in range_constexpr(8)]

                neg_safe_sh = f32(_TRUNC_EXP_SHIFT) - safe_max
                tile_sum = f32(0.0)
                p_ops = []
                for st in range_constexpr(4):
                    v4 = llvm.mlir_undef(_vec(4, "i32"))
                    for j in range_constexpr(4):
                        pr0 = _exp2(_fma(scores[st][2 * j], scale_log2, neg_safe_sh))
                        pr1 = _exp2(_fma(scores[st][2 * j + 1], scale_log2, neg_safe_sh))
                        tile_sum = tile_sum + pr0 + pr1
                        w = _perm_b32(
                            llvm.bitcast(_ty("i32"), _raw(pr1)),
                            llvm.bitcast(_ty("i32"), _raw(pr0)),
                            0x07060302,
                        )
                        v4 = llvm.insertelement(v4, w, _i32(j))
                    _sched_barrier(0)
                    p_ops.append(v4)
                new_sum = run_sum * rescale + tile_sum + _xhalf_f32(tile_sum, _peer_bperm())
                return o_vecs, new_max, new_sum, p_ops

            def _compute_pv_pure_pipelined(slot: int, o_vecs_in, p_ops):
                """100% PURE 2-wide pipelined `ds_load_b128` P@V (0 VALU/TRANS!)."""
                o_vecs = list(o_vecs_in)
                vt_base = slot * SLOT_STRIDE + VT_REL_BASE

                def _load_v_pair(idx: int):
                    st = idx >> 2
                    pair = idx & 3
                    j0 = pair * 2
                    j1 = j0 + 1
                    return (
                        _lds_load_v4(lds_ptr, _vt_rd_off((st ^ j0) & 3), vt_base + j0 * 2048),
                        _lds_load_v4(lds_ptr, _vt_rd_off((st ^ j1) & 3), vt_base + j1 * 2048),
                    )

                v0, v1 = _load_v_pair(0)
                nv0, nv1 = _load_v_pair(1)
                _sched_group(0x0100, 4, 0)
                for idx in range_constexpr(16):
                    st = idx >> 2
                    j0 = (idx & 3) * 2
                    j1 = j0 + 1
                    o_vecs[j0] = _wmma_bf16_g12(v0, p_ops[st], o_vecs[j0])
                    o_vecs[j1] = _wmma_bf16_g12(v1, p_ops[st], o_vecs[j1])
                    _sched_group(0x0008, 2, 0)
                    v0, v1 = nv0, nv1
                    if const_expr(idx < 14):
                        nv0, nv1 = _load_v_pair(idx + 2)
                        _sched_group(0x0100, 2, 0)
                return o_vecs

            is_grp0 = _readfirstlane(wave & i32(1)) == i32(0)
            np_raw = (n_fast - i32(1)) >> i32(1)
            n_pairs = (np_raw > i32(0)).select(np_raw, i32(0))
            has_pp = n_pairs > i32(0)
            edge_start = has_pp.select(
                s_fast_start + (n_pairs << i32(1)) + i32(1), s_fast_start
            )

            # Compact 14-item Ping-Pong state: O(8) + rm,rs(2) + p_ops(4) = ONLY 82 VGPRs!
            pp_types = (
                [_vec(8, "f32")] * 8
                + [_ty("f32"), _ty("f32")]
                + [_vec(4, "i32")] * 4
            )

            def _pp_step(st_in, ks: fx.Int32, cur_slot: int, nxt_slot: int):
                o_cur = [st_in[j] for j in range_constexpr(8)]
                rm_cur = f32(st_in[8])
                rs_cur = f32(st_in[9])
                h_p = [st_in[10 + k] for k in range_constexpr(4)]

                pg_nxt = _sload_page_id(bt_buf, _lpage_for(ks + i32(64)))
                rsrc_nxt = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg_nxt
                )
                k_nxt = _issue_k_from_rsrc(rsrc_nxt)

                # Phase A: grp0 runs PURE PV[t] (prio 1) || grp1 runs QK[t]+Softmax (prio 0)
                # Stage `k_nxt` -> disjoint `slot[ns].K` right after QK/PV (BEFORE Softmax!)
                # so `k_nxt` (8 VGPRs) dies before `_softmax_full_trunc` -> 0 spills!
                phA = scf.IfOp(_raw(is_grp0), pp_types, has_else=True)
                with ir.InsertionPoint(phA.then_block):
                    _s_setprio(1)
                    o_a = _compute_pv_pure_pipelined(cur_slot, o_cur, h_p)
                    _s_setprio(0)
                    _stage_k(k_nxt, nxt_slot)
                    scf.YieldOp(
                        o_a + [_raw(rm_cur), _raw(rs_cur)] + [_zero_v4i32() for _ in range_constexpr(4)]
                    )
                with ir.InsertionPoint(phA.else_block):
                    _s_setprio(0)
                    s_v = _compute_qk_pipelined(cur_slot)
                    _stage_k(k_nxt, nxt_slot)
                    _sched_barrier(0)
                    o_1, rm_1, rs_1, p_1 = _softmax_full_trunc(
                        s_v, o_cur, rm_cur, rs_cur, ks, True
                    )
                    _sched_barrier(0)
                    scf.YieldOp(o_1 + [_raw(rm_1), _raw(rs_1)] + p_1)
                o_a = [phA.results[j] for j in range_constexpr(8)]
                rm_a = f32(phA.results[8])
                rs_a = f32(phA.results[9])
                h_p_a = [phA.results[10 + k] for k in range_constexpr(4)]

                # Mid Barrier + issue V[t+1]
                _split_barrier_arrive(_strip_barrier)
                v_nxt = _issue_v_from_rsrc(rsrc_nxt)
                _split_barrier_wait(_strip_barrier)

                # Phase B: grp0 runs QK[t+1]+Softmax (prio 0) || grp1 runs PURE PV[t] (prio 1)
                # Stage `v_nxt` -> disjoint `slot[ns].VT` right after QK/PV -> 0 spills!
                phB = scf.IfOp(_raw(is_grp0), pp_types, has_else=True)
                with ir.InsertionPoint(phB.then_block):
                    _s_setprio(0)
                    s_v = _compute_qk_pipelined(nxt_slot)
                    _stage_v(v_nxt, nxt_slot)
                    _sched_barrier(0)
                    o_0, rm_0, rs_0, p_0 = _softmax_full_trunc(
                        s_v, o_a, rm_a, rs_a, ks + i32(64), True
                    )
                    _sched_barrier(0)
                    scf.YieldOp(o_0 + [_raw(rm_0), _raw(rs_0)] + p_0)
                with ir.InsertionPoint(phB.else_block):
                    _s_setprio(1)
                    o_b = _compute_pv_pure_pipelined(cur_slot, o_a, h_p_a)
                    _s_setprio(0)
                    _stage_v(v_nxt, nxt_slot)
                    scf.YieldOp(
                        o_b + [_raw(rm_a), _raw(rs_a)] + [_zero_v4i32() for _ in range_constexpr(4)]
                    )

                # End Barrier
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)
                return [phB.results[k] for k in range_constexpr(14)]

            def _pp_edge_step(s_i32: fx.Int32, o_cur, rm_cur: fx.Float32, rs_cur: fx.Float32):
                ks = key_begin + (s_i32 << i32(6))
                kn = _issue_k_edge(ks)
                vn = _issue_v_edge(ks)
                _stage_k(kn, 0)
                _stage_v(vn, 0)
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)

                s_vecs = _compute_qk_pipelined(0)
                _sched_barrier(0)
                o_nxt, rm_nxt, rs_nxt, p_e = _softmax_full_trunc(
                    s_vecs, o_cur, rm_cur, rs_cur, ks, False
                )
                _sched_barrier(0)
                o_nxt = _compute_pv_pure_pipelined(0, o_nxt, p_e)
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)
                return o_nxt, rm_nxt, rs_nxt

            if const_expr(has_window):
                lb0 = arith.index_cast(ir.IndexType.get(), _i32(0))
                ub0 = arith.index_cast(ir.IndexType.get(), _raw(s_fast_start))
                st0 = arith.index_cast(ir.IndexType.get(), _i32(1))
                for0 = scf.ForOp(lb0, ub0, st0, init_state)
                with ir.InsertionPoint(for0.body):
                    s_i32 = i32(arith.index_cast(_ty("i32"), for0.induction_variable))
                    o_cur = [for0.inner_iter_args[j] for j in range_constexpr(8)]
                    rm_cur = f32(for0.inner_iter_args[8])
                    rs_cur = f32(for0.inner_iter_args[9])
                    o_nxt, rm_nxt, rs_nxt = _pp_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                    scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])
                pre_fast_state = [for0.results[k] for k in range_constexpr(10)]
            else:
                pre_fast_state = init_state

            pp_if = scf.IfOp(
                _raw(has_pp), [_vec(8, "f32")] * 8 + [_ty("f32"), _ty("f32")], has_else=True
            )
            with ir.InsertionPoint(pp_if.then_block):
                ks_pp0 = (
                    key_begin
                    if const_expr(not has_window)
                    else (key_begin + (s_fast_start << i32(6)))
                )
                pg0 = _sload_page_id(bt_buf, _lpage_for(ks_pp0))
                rsrc0 = _make_rsrc_for_page(
                    kv_p, kv_head_off_64, page_stride_bytes, pg0
                )
                k0 = _issue_k_from_rsrc(rsrc0)
                v0 = _issue_v_from_rsrc(rsrc0)
                _stage_k(k0, 0)
                _stage_v(v0, 0)
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)

                init_o = [pre_fast_state[j] for j in range_constexpr(8)]
                init_rm = f32(pre_fast_state[8])
                init_rs = f32(pre_fast_state[9])
                z_p = [_zero_v4i32() for _ in range_constexpr(4)]
                stag_if = scf.IfOp(_raw(is_grp0), pp_types, has_else=True)
                with ir.InsertionPoint(stag_if.then_block):
                    s_v = _compute_qk_pipelined(0)
                    _sched_barrier(0)
                    o_0, rm_0, rs_0, p_0 = _softmax_full_trunc(
                        s_v, init_o, init_rm, init_rs, ks_pp0, True
                    )
                    _sched_barrier(0)
                    scf.YieldOp(o_0 + [_raw(rm_0), _raw(rs_0)] + p_0)
                with ir.InsertionPoint(stag_if.else_block):
                    scf.YieldOp(
                        init_o + [_raw(init_rm), _raw(init_rs)] + z_p
                    )
                st0 = [stag_if.results[k] for k in range_constexpr(14)]

                lb1 = arith.index_cast(ir.IndexType.get(), _i32(0))
                ub1 = arith.index_cast(ir.IndexType.get(), _raw(n_pairs))
                st1 = arith.index_cast(ir.IndexType.get(), _i32(1))
                for1 = scf.ForOp(lb1, ub1, st1, st0)
                with ir.InsertionPoint(for1.body):
                    p_i32 = i32(arith.index_cast(_ty("i32"), for1.induction_variable))
                    ks0 = ks_pp0 + (p_i32 << i32(7))
                    st_mid = _pp_step(
                        [for1.inner_iter_args[k] for k in range_constexpr(14)],
                        ks0,
                        0,
                        1,
                    )
                    st_nxt = _pp_step(st_mid, ks0 + i32(64), 1, 0)
                    scf.YieldOp(st_nxt)

                o_d = [for1.results[j] for j in range_constexpr(8)]
                rm_d = f32(for1.results[8])
                rs_d = f32(for1.results[9])
                hp_d = [for1.results[10 + k] for k in range_constexpr(4)]
                ks_drain = ks_pp0 + (n_pairs << i32(7))

                dr_if = scf.IfOp(
                    _raw(is_grp0),
                    [_vec(8, "f32")] * 8 + [_ty("f32"), _ty("f32")],
                    has_else=True,
                )
                with ir.InsertionPoint(dr_if.then_block):
                    o_0 = _compute_pv_pure_pipelined(0, o_d, hp_d)
                    scf.YieldOp(o_0 + [_raw(rm_d), _raw(rs_d)])
                with ir.InsertionPoint(dr_if.else_block):
                    s_v = _compute_qk_pipelined(0)
                    _sched_barrier(0)
                    o_1, rm_1, rs_1, p_1 = _softmax_full_trunc(
                        s_v, o_d, rm_d, rs_d, ks_drain, True
                    )
                    _sched_barrier(0)
                    o_1 = _compute_pv_pure_pipelined(0, o_1, p_1)
                    scf.YieldOp(o_1 + [_raw(rm_1), _raw(rs_1)])
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)
                scf.YieldOp([dr_if.results[k] for k in range_constexpr(10)])
            with ir.InsertionPoint(pp_if.else_block):
                scf.YieldOp(pre_fast_state)
            mid_state = [pp_if.results[k] for k in range_constexpr(10)]

            # Edge loop `edge_start .. n_steps - 1` (slot 0)
            lb2 = arith.index_cast(ir.IndexType.get(), _raw(edge_start))
            ub2 = arith.index_cast(ir.IndexType.get(), _raw(n_steps))
            st2 = arith.index_cast(ir.IndexType.get(), _i32(1))
            for2 = scf.ForOp(lb2, ub2, st2, mid_state)
            with ir.InsertionPoint(for2.body):
                s_i32 = i32(arith.index_cast(_ty("i32"), for2.induction_variable))
                o_cur = [for2.inner_iter_args[j] for j in range_constexpr(8)]
                rm_cur = f32(for2.inner_iter_args[8])
                rs_cur = f32(for2.inner_iter_args[9])
                o_nxt, rm_nxt, rs_nxt = _pp_edge_step(s_i32, o_cur, rm_cur, rs_cur)
                scf.YieldOp(o_nxt + [_raw(rm_nxt), _raw(rs_nxt)])

            final_o = [for2.results[j] for j in range_constexpr(8)]
            final_sum = f32(for2.results[9])

        # Epilogue: cancel `2^+0.003904` bias ONCE via `final_sum * 0.99729763`
        # and store coalesced IEEE RNE BF16 output (0 LDS epilogue!)
        ep_qt = _q_tok()
        ep_if = scf.IfOp(_raw(ep_qt < num_tokens), [], has_else=False)
        with ir.InsertionPoint(ep_if.then_block):
            adj_sum = final_sum * f32(_TRUNC_SUM_SCALE)
            inv_l = (adj_sum > f32(0.0)).select(_rcp(adj_sum), f32(0.0))
            ep_qh = (kv_head << i32(4)) + (lane & i32(15))
            out_row_64 = (
                i64(_raw(ep_qt)) * i64(num_q_heads) + i64(_raw(ep_qh))
            ) * i64(256)
            for j in range_constexpr(8):
                vals = [
                    f32(llvm.extractelement(final_o[j], _i32(e))) * inv_l
                    for e in range_constexpr(8)
                ]
                v4_bf = _pack_v8f32_to_v4i32_bf16(vals)
                off_b = out_row_64 + i64(_raw((i32(j * 16) + ((lane >> i32(4)) << i32(3))) << i32(1)))
                llvm.store(v4_bf, _gep64(out_p, off_b), alignment=16)
            scf.YieldOp([])

    @flyc.jit
    def launch(
        q_t: fx.Tensor,
        kv_t: fx.Tensor,
        bt_t: fx.Tensor,
        out_t: fx.Tensor,
        seqlens_t: fx.Tensor,
        num_tokens: fx.Int32,
        scale_log2: fx.Float32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            q_t, kv_t, bt_t, out_t, seqlens_t, num_tokens, scale_log2
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 8}
    return functools.partial(_run_compiled, launch)
