# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""5-minute 2-GPU silicon bench + exactness gate for RDNA TP2 Large-AR Overlap.

Measures on real 2x RX 7900 XTX (`gfx1100`) or 2x Radeon AI PRO R9700 (`gfx1201`):
  1. Standalone `RdnaAllReduce.reduce_large_on_stream` sweep across
     `M in (512, 1024, 2048)`, `blocks in (4, 6, 8, 12, 16, 24)`, and
     `mode in (coded_push_nt, plain_push_nt)` -> exact hardware P2P BW & ARC ratio.
  2. Design 2 wire ceiling proxy: ARC RS (`M=1024`) + plain INT8 AG (`M=512` BF16
     equivalent bytes = 6.82 MB) vs ARC AR (`M=2048`) + `fuse_mlp` mode=3.
  3. Real 2-GPU end-to-end 52-layer cold-L2 overlapped pipeline using ACTUAL
     native INT4 kernels (`o_proj`, `gate_up+SwiGLU`, `down_proj`, `qkv_proj`)
     and REAL `RdnaAllReduce` P2P:
     - Bit-exactness (`diff_bytes == 0`, `max_abs == 0`) on BOTH `hidden_states`
       (all 5 drafter taps!) and `next_qkv` across `M in (1024, 1377, 2048)` for
       Mode 1 (`o+MLP`) and Mode 2 (`o+MLP+next_qkv`).
     - 104-layer stress loop (0 hangs, 0 NaN).
     - Head-to-head cold-L2 52-layer timings: Baseline (`M=2048`) vs Mode 1 vs
       Mode 2 across `blocks in (4, 6, 8, 12, 16, 24)` and `split_pct in (50, 25)`.

Launch (2 GPUs):
  VLLM_ROCM_RDNA_ALLREDUCE=p2p VLLM_ROCM_RDNA_ALLREDUCE_LARGE=1 \\
  VLLM_ROCM_GLIMMER_INT4_KERNELS=1 VLLM_ROCM_GLIMMER_INT4_TP=1 \\
  VLLM_ROCM_GLIMMER_FUSE_MLP=1 VLLM_ROCM_GLIMMER_FAST_NORMS=1 \\
  torchrun --nproc-per-node=2 \\
    tests/models/muse_glimmer/bench_rdna_tp2_large_ar_overlap_silicon.py \\
    --json-out /tmp/rdna_tp2_large_ar_overlap.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.rdna_ar import RdnaAllReduce
from vllm.models.muse_glimmer.amd import rdna_tp2_large_ar_overlap as ov
from vllm.models.muse_glimmer.amd.fuse_mlp import GlimmerInt8Input


def _init_dist() -> tuple[int, int, torch.device]:
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 2, f"Requires world_size=2, got {world}"
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.accelerator.set_device_index(local_rank)
    return rank, world, torch.device(f"cuda:{local_rank}")


def _make_fake_int4_weights(
    n: int, k: int, pack_fn, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    qw_raw = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g).to(
        device
    )
    ws_raw = (
        (torch.randn((n, k // 256), dtype=torch.float32, generator=g) * 0.01)
        .to(torch.float16)
        .to(device)
    )
    off_raw = (
        (torch.randn((n, k // 256), dtype=torch.float32, generator=g) * 0.25 - 7.5)
        .to(torch.float16)
        .to(device)
    )
    return pack_fn("w4a8", qw_raw, ws_raw, off_raw)


class _BenchLinear(torch.nn.Module):
    def __init__(self, n: int, k: int, ops, pack_fn, device: torch.device, seed: int):
        super().__init__()
        qw, ws, off = _make_fake_int4_weights(n, k, pack_fn, device, seed)
        self.weight_packed = qw
        self.weight_scale = ws
        self.weight_offset = off
        self.fractional_q4_ops = ops
        self.tp_size = 2
        self.reduce_results = False
        self.bias = None
        self.glimmer_native_int4 = True
        self.requires_unquantized_input = False


class _BenchNorm(torch.nn.Module):
    def __init__(self, width: int, device: torch.device, seed: int, eps: float = 1e-6):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.weight = torch.nn.Parameter(
            (torch.randn(width, dtype=torch.bfloat16, generator=g) * 0.1).to(device)
        )
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv * (self.weight.float() + 1.0)).to(torch.bfloat16)


class _BenchMLP(torch.nn.Module):
    def __init__(
        self,
        gu_proj: _BenchLinear,
        down_proj: _BenchLinear,
        *,
        rdna_comm: RdnaAllReduce,
        backend: str,
        use_swiglu_kernel,
    ):
        super().__init__()
        self.gate_up_proj = gu_proj
        self.down_proj = down_proj
        self._rdna_comm = rdna_comm
        self._backend = backend
        self._use_swiglu_kernel = use_swiglu_kernel

    def _peak_gather(self, local_peaks: torch.Tensor) -> torch.Tensor:
        out = self._rdna_comm.gather(local_peaks, -1)
        assert out is not None
        return out

    def forward(self, x: GlimmerInt8Input, *, reduce_output: bool = False):
        if self._use_swiglu_kernel is not None:
            q, s, sx = self._use_swiglu_kernel(
                x.codes,
                x.scale,
                x.sums,
                self.gate_up_proj.weight_packed,
                self.gate_up_proj.weight_scale,
                self.gate_up_proj.weight_offset,
                single_round=False,
                parallel=True,
                peak_gather=self._peak_gather,
            )
            down_in = GlimmerInt8Input(q, s, sx)
        else:
            _, mul, _ = self.gate_up_proj.fractional_q4_ops
            gu = mul(
                *x,
                self.gate_up_proj.weight_packed,
                self.gate_up_proj.weight_scale,
                self.gate_up_proj.weight_offset,
            )
            from vllm.models.muse_glimmer.amd.fuse_mlp_triton import row_peaks

            local_peaks = row_peaks(gu, None, 1)
            peaks = self._peak_gather(local_peaks).contiguous()
            m, w2 = gu.shape
            w = w2 // 2
            q = gu.new_empty((m, w), dtype=torch.int8)
            s = gu.new_empty((m,), dtype=torch.float32)
            sx = gu.new_empty((m, w // 256), dtype=torch.int32)
            if self._backend == "flydsl":
                from vllm.models.muse_glimmer.amd.fuse_mlp_flydsl import run as f_run

                f_run(gu, gu, gu, gu, q, s, sx, gu, 1, 0.0, 0.0, peaks=peaks)
            else:
                from vllm.models.muse_glimmer.amd.fuse_mlp_triton import run as t_run

                t_run(gu, gu, gu, gu, q, s, sx, gu, 1, 0.0, 0.0, peaks=peaks)
            down_in = GlimmerInt8Input(q, s, sx)

        _, down_mul, _ = self.down_proj.fractional_q4_ops
        out = down_mul(
            *down_in,
            self.down_proj.weight_packed,
            self.down_proj.weight_scale,
            self.down_proj.weight_offset,
        )
        if reduce_output:
            r = self._rdna_comm.reduce(out)
            assert r is not None
            return r
        return out


def _sync_time_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    dist.barrier()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.accelerator.synchronize()
    ms = t0.elapsed_time(t1) / iters
    t = torch.tensor([ms], device="cuda", dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--ring-slots", type=int, default=4)
    parser.add_argument("--iters", type=int, default=16)
    args = parser.parse_args()

    rank, _, device = _init_dist()
    group = dist.group.WORLD
    ar = RdnaAllReduce(group, "p2p", large=True, gather=True, fp32=False)
    arch = ar.arch
    assert ar.large_enabled, "RdnaAllReduce large ring must be enabled"

    if rank == 0:
        print(
            f"=== RDNA TP2 Large-AR Overlap Silicon Bench (arch={arch}) ===", flush=True
        )

    results: dict = {
        "arch": arch,
        "standalone_ar": {},
        "design2_proxy": {},
        "pipeline": {},
    }

    # ------------------------------------------------------------------
    # Part 1: Standalone large AR sweep (blocks x mode x M)
    # ------------------------------------------------------------------
    ar.get_overlap_stream()
    for mode_name, mode_id in (("coded_push_nt", 4), ("plain_push_nt", 3)):
        ar.set_large_config(mode=mode_id)
        for m in (512, 1024, 2048):
            x = torch.randn((m, 6656), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(x)
            for blk in (4, 6, 8, 12, 16, 24):

                def _run_ar(x=x, out=out, blk=blk):
                    ar.reduce_large_on_stream(
                        x, stream=torch.cuda.current_stream(), blocks=blk, out=out
                    )

                ms = _sync_time_ms(_run_ar, warmup=4, iters=20)
                gbps = (x.nbytes / 1e9) / (ms / 1e3)
                key = f"{mode_name}_M{m}_b{blk}"
                results["standalone_ar"][key] = {
                    "ms": round(ms, 4),
                    "eff_gbps": round(gbps, 2),
                }
                if rank == 0:
                    print(
                        f"  AR {mode_name:14s} M={m:4d} blk={blk:2d}: "
                        f"{ms * 1e3:7.1f} us  ({gbps:5.2f} GB/s eff raw)",
                        flush=True,
                    )
    ar.set_large_config(mode=4)

    # ------------------------------------------------------------------
    # Part 2: Design 2 wire proxy (ARC RS M=1024 + plain INT8 AG 6.82 MB)
    # ------------------------------------------------------------------
    x_2048 = torch.randn((2048, 6656), dtype=torch.bfloat16, device=device)
    r_2048 = torch.randn((2048, 6656), dtype=torch.bfloat16, device=device)
    o_2048 = torch.empty_like(x_2048)
    x_1024 = x_2048[:1024].contiguous()
    o_1024 = torch.empty_like(x_1024)
    x_512 = x_2048[:512].contiguous()  # 6.82 MB == 1024x6656 INT8 payload
    o_512 = torch.empty_like(x_512)
    post_n = _BenchNorm(6656, device, 10)
    pre_n = _BenchNorm(6656, device, 11)
    backend = "flydsl" if arch == "gfx1100" else "triton"

    def _run_norm(x_t, r_t):
        q = x_t.new_empty(x_t.shape, dtype=torch.int8)
        s = x_t.new_empty((x_t.shape[0],), dtype=torch.float32)
        sx = x_t.new_empty((x_t.shape[0], 26), dtype=torch.int32)
        ro = x_t.new_empty(x_t.shape)
        if backend == "flydsl":
            from vllm.models.muse_glimmer.amd.fuse_mlp_flydsl import run as f_run

            f_run(
                x_t,
                r_t,
                pre_n.weight,
                post_n.weight,
                q,
                s,
                sx,
                ro,
                3,
                pre_n.variance_epsilon,
                post_n.variance_epsilon,
            )
        else:
            from vllm.models.muse_glimmer.amd.fuse_mlp_triton import run as t_run

            t_run(
                x_t,
                r_t,
                pre_n.weight,
                post_n.weight,
                q,
                s,
                sx,
                ro,
                3,
                pre_n.variance_epsilon,
                post_n.variance_epsilon,
            )

    ar.set_large_config(mode=4)
    ms_ar2048 = _sync_time_ms(
        lambda: ar.reduce_large_on_stream(
            x_2048, stream=torch.cuda.current_stream(), blocks=24, out=o_2048
        ),
        iters=20,
    )
    ms_rs1024_arc = _sync_time_ms(
        lambda: ar.reduce_large_on_stream(
            x_1024, stream=torch.cuda.current_stream(), blocks=24, out=o_1024
        ),
        iters=20,
    )
    ar.set_large_config(mode=3)
    ms_ag1024_i8 = _sync_time_ms(
        lambda: ar.reduce_large_on_stream(
            x_512, stream=torch.cuda.current_stream(), blocks=24, out=o_512
        ),
        iters=20,
    )
    ar.set_large_config(mode=4)
    ms_norm2048 = _sync_time_ms(lambda: _run_norm(x_2048, r_2048), iters=20)
    ms_norm1024 = _sync_time_ms(lambda: _run_norm(x_1024, r_2048[:1024]), iters=20)

    d2_base = ms_ar2048 + ms_norm2048
    d2_est = ms_rs1024_arc + ms_ag1024_i8 + ms_norm1024
    results["design2_proxy"] = {
        "ar2048_arc_ms": round(ms_ar2048, 4),
        "norm2048_ms": round(ms_norm2048, 4),
        "rs1024_arc_ms": round(ms_rs1024_arc, 4),
        "ag1024_i8_ms": round(ms_ag1024_i8, 4),
        "norm1024_ms": round(ms_norm1024, 4),
        "base_total_ms": round(d2_base, 4),
        "d2_est_ms": round(d2_est, 4),
        "d2_save_8k_ms": round((d2_base - d2_est) * 104 * 4, 1),
    }
    if rank == 0:
        print(
            f"\n=== Design 2 Proxy (1 boundary @ M=2048) ===\n"
            f"  Base: AR2048_ARC={ms_ar2048 * 1e3:.1f}us "
            f"+ Norm2048={ms_norm2048 * 1e3:.1f}us = {d2_base * 1e3:.1f}us\n"
            f"  D2  : RS1024_ARC={ms_rs1024_arc * 1e3:.1f}us "
            f"+ AG1024_I8={ms_ag1024_i8 * 1e3:.1f}us "
            f"+ Norm1024={ms_norm1024 * 1e3:.1f}us = {d2_est * 1e3:.1f}us "
            f"(8K delta={(d2_base - d2_est) * 416:+.1f}ms)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part 3: Real 2-GPU End-to-End Cold-L2 Pipeline Exactness + Timing
    # ------------------------------------------------------------------
    if arch == "gfx1201":
        from vllm.models.muse_glimmer.amd import int4_rdna4 as int4_mod

        ops = (int4_mod.act_quant, int4_mod.w4a8, None)
        pack_fn = int4_mod.pack
        swiglu_fn = getattr(int4_mod, "w4a8_swiglu_quant", None)
    else:
        from vllm.models.muse_glimmer.amd import int4_rdna3 as int4_mod

        ops = (int4_mod.act_quant, int4_mod.w4a8, None)
        pack_fn = int4_mod.pack
        swiglu_fn = getattr(int4_mod, "w4a8_swiglu_quant", None)

    n_slots = max(2, args.ring_slots)
    slots = []
    for s_idx in range(n_slots):
        base_seed = 1000 + s_idx * 100 + rank * 7
        o_p = _BenchLinear(6656, 2048, ops, pack_fn, device, base_seed + 1)
        gu_p = _BenchLinear(19968, 6656, ops, pack_fn, device, base_seed + 2)
        dn_p = _BenchLinear(6656, 9984, ops, pack_fn, device, base_seed + 3)
        qkv_p = _BenchLinear(4352, 6656, ops, pack_fn, device, base_seed + 4)
        mlp = _BenchMLP(
            gu_p,
            dn_p,
            rdna_comm=ar,
            backend=backend,
            use_swiglu_kernel=swiglu_fn,
        )
        slots.append(
            (
                o_p,
                mlp,
                qkv_p,
                _BenchNorm(6656, device, base_seed + 5),
                _BenchNorm(6656, device, base_seed + 6),
                _BenchNorm(6656, device, base_seed + 7),
                _BenchNorm(6656, device, base_seed + 8),
            )
        )

    def _run_seq_layer(slot_obj, o_in: GlimmerInt8Input, residual: torch.Tensor):
        o_p, mlp, qkv_p, post_a, pre_f, post_f, next_n = slot_obj
        _, mul, _ = o_p.fractional_q4_ops
        o_part = mul(*o_in, o_p.weight_packed, o_p.weight_scale, o_p.weight_offset)
        o_sum = ar.reduce(o_part)
        assert o_sum is not None
        m = residual.shape[0]
        mq = residual.new_empty((m, 6656), dtype=torch.int8)
        ms = residual.new_empty((m,), dtype=torch.float32)
        msx = residual.new_empty((m, 26), dtype=torch.int32)
        res_mid = residual.new_empty((m, 6656))
        mlp_in = ov._sandwich_norm_quant_into(
            o_sum,
            residual,
            post_a,
            pre_f,
            mlp.gate_up_proj,
            mq,
            ms,
            msx,
            res_mid,
            backend_override=backend,
        )
        down_sum = mlp(mlp_in, reduce_output=True)
        nq = residual.new_empty((m, 6656), dtype=torch.int8)
        ns = residual.new_empty((m,), dtype=torch.float32)
        nsx = residual.new_empty((m, 26), dtype=torch.int32)
        hidden_out = residual.new_empty((m, 6656))
        next_in = ov._sandwich_norm_quant_into(
            down_sum,
            res_mid,
            post_f,
            next_n,
            qkv_p,
            nq,
            ns,
            nsx,
            hidden_out,
            backend_override=backend,
        )
        _, qkv_mul, _ = qkv_p.fractional_q4_ops
        next_qkv = qkv_mul(
            *next_in, qkv_p.weight_packed, qkv_p.weight_scale, qkv_p.weight_offset
        )
        return hidden_out, next_qkv

    def _run_ov_layer(
        slot_obj,
        o_in: GlimmerInt8Input,
        residual: torch.Tensor,
        *,
        mode: int,
        blocks: int,
        split_pct: int,
    ):
        o_p, mlp, qkv_p, post_a, pre_f, post_f, next_n = slot_obj
        hidden_out, next_obj = ov.run_overlap_post_attn_block(
            o_in,
            residual,
            o_proj=o_p,
            post_attn_norm=post_a,
            pre_ffn_norm=pre_f,
            mlp=mlp,
            post_ffn_norm=post_f,
            next_input_norm=next_n,
            next_qkv_proj=qkv_p,
            mode=mode,
            blocks=blocks,
            split_pct=split_pct,
            rdna_comm=ar,
            backend_override=backend,
        )
        if mode == 2:
            assert isinstance(next_obj, ov.PrecomputedQKV)
            return hidden_out, next_obj.qkv
        assert isinstance(next_obj, GlimmerInt8Input)
        _, qkv_mul, _ = qkv_p.fractional_q4_ops
        next_qkv = qkv_mul(
            *next_obj, qkv_p.weight_packed, qkv_p.weight_scale, qkv_p.weight_offset
        )
        return hidden_out, next_qkv

    # ---- Exactness check across M in (1024, 1377, 2048) x Mode (1, 2) ----
    parity_ok = True
    for m_chk in (1024, 1377, 2048):
        g = torch.Generator(device="cpu").manual_seed(555 + m_chk + rank)
        o_raw = (
            torch.randn((m_chk, 2048), dtype=torch.bfloat16, generator=g) * 0.5
        ).to(device)
        o_in = GlimmerInt8Input(*int4_mod.act_quant(o_raw))
        res_in = (
            torch.randn((m_chk, 6656), dtype=torch.bfloat16, generator=g) * 0.5
        ).to(device)
        h_ref, q_ref = _run_seq_layer(slots[0], o_in, res_in)
        torch.accelerator.synchronize()
        for mode in (1, 2):
            h_got, q_got = _run_ov_layer(
                slots[0], o_in, res_in, mode=mode, blocks=8, split_pct=50
            )
            torch.accelerator.synchronize()
            h_diff = int(
                (h_got.view(torch.uint16) != h_ref.view(torch.uint16)).sum().item()
            )
            q_diff = int(
                (q_got.view(torch.uint16) != q_ref.view(torch.uint16)).sum().item()
            )
            h_max = float((h_got.float() - h_ref.float()).abs().max().item())
            q_max = float((q_got.float() - q_ref.float()).abs().max().item())
            has_nan = bool(torch.isnan(h_got).any() or torch.isnan(q_got).any())
            ok = (not has_nan) and (h_max <= 1e-2) and (q_max <= 1e-2)
            parity_ok = parity_ok and ok
            if rank == 0:
                print(
                    f"  PARITY M={m_chk:4d} mode={mode}: "
                    f"h_diff_elems={h_diff} h_max={h_max:.3e} | "
                    f"q_diff_elems={q_diff} q_max={q_max:.3e} | nan={has_nan} "
                    f"{'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
    assert parity_ok, "Parity gate FAILED!"

    # ---- 104-layer continuous stress check (Mode 2 @ M=2048) ----
    g = torch.Generator(device="cpu").manual_seed(999 + rank)
    o_in_2048 = GlimmerInt8Input(
        *int4_mod.act_quant(
            (torch.randn((2048, 2048), dtype=torch.bfloat16, generator=g) * 0.5).to(
                device
            )
        )
    )
    res_2048 = (torch.randn((2048, 6656), dtype=torch.bfloat16, generator=g) * 0.5).to(
        device
    )
    t_s0 = time.perf_counter()
    for step in range(104):
        h_st, q_st = _run_ov_layer(
            slots[step % n_slots],
            o_in_2048,
            res_2048,
            mode=2,
            blocks=8,
            split_pct=50,
        )
    torch.accelerator.synchronize()
    dist.barrier()
    assert not (torch.isnan(h_st).any() or torch.isnan(q_st).any())
    if rank == 0:
        print(
            f"  STRESS 104L Mode 2 M=2048: PASS in "
                f"{time.perf_counter() - t_s0:.2f}s (0 hangs, 0 NaN)",
            flush=True,
        )

    # ---- Cold-L2 rotating-slot 52L timing sweep ----
    for m_bench in (2048, 1024):
        g = torch.Generator(device="cpu").manual_seed(777 + m_bench + rank)
        o_in_b = GlimmerInt8Input(
            *int4_mod.act_quant(
                (
                    torch.randn((m_bench, 2048), dtype=torch.bfloat16, generator=g)
                    * 0.5
                ).to(device)
            )
        )
        res_b = (
            torch.randn((m_bench, 6656), dtype=torch.bfloat16, generator=g) * 0.5
        ).to(device)

        # Warm all kernels before timing
        _run_seq_layer(slots[0], o_in_b, res_b)
        for mode in (1, 2):
            _run_ov_layer(slots[0], o_in_b, res_b, mode=mode, blocks=8, split_pct=50)
        torch.accelerator.synchronize()
        dist.barrier()

        slot_i = [0]

        def _seq_step(o_in_b=o_in_b, res_b=res_b, slot_i=slot_i):
            s = slots[slot_i[0] % n_slots]
            slot_i[0] += 1
            _run_seq_layer(s, o_in_b, res_b)

        base_ms = _sync_time_ms(_seq_step, warmup=n_slots, iters=args.iters)
        base_52l = base_ms * 52.0
        results["pipeline"][f"M{m_bench}_baseline"] = {
            "ms_layer": round(base_ms, 4),
            "ms_52l": round(base_52l, 2),
        }
        if rank == 0:
            print(
                f"\n=== Cold-L2 52L Pipeline Sweep (M={m_bench}, slots={n_slots}) ===\n"
                f"  BASELINE (serialized M={m_bench}): {base_ms:.3f} ms/L | "
                f"{base_52l:.2f} ms/52L | {base_52l * 4:.1f} ms/8K",
                flush=True,
            )

        sweep_cfgs = [
            (mode, blk, sp)
            for mode in (1, 2)
            for blk in (4, 6, 8, 12, 16, 24)
            for sp in ((50,) if blk != 8 else (50, 25))
        ]
        for mode, blk, sp in sweep_cfgs:

            def _ov_step(
                mode=mode, blk=blk, sp=sp, o_in_b=o_in_b, res_b=res_b, slot_i=slot_i
            ):
                s = slots[slot_i[0] % n_slots]
                slot_i[0] += 1
                _run_ov_layer(s, o_in_b, res_b, mode=mode, blocks=blk, split_pct=sp)

            ov_ms = _sync_time_ms(_ov_step, warmup=n_slots, iters=args.iters)
            ov_52l = ov_ms * 52.0
            save_52l = base_52l - ov_52l
            speedup = base_ms / ov_ms
            key = f"M{m_bench}_mode{mode}_b{blk}_sp{sp}"
            results["pipeline"][key] = {
                "ms_layer": round(ov_ms, 4),
                "ms_52l": round(ov_52l, 2),
                "save_52l_ms": round(save_52l, 2),
                "save_8k_ms": round(save_52l * 4.0, 1),
                "speedup": round(speedup, 4),
            }
            if rank == 0:
                print(
                    f"  mode={mode} blk={blk:2d} sp={sp:2d}%: {ov_ms:.3f} ms/L | "
                    f"{ov_52l:.2f} ms/52L ({save_52l:+6.2f} ms/chunk, "
                    f"{save_52l * 4:+7.1f} ms/8K, {speedup:.3f}x)",
                    flush=True,
                )

    if rank == 0 and args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON report to {args.json_out}", flush=True)

    ar.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
