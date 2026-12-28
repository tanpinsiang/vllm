# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""5-minute real 2-GPU silicon verification, 10,400-op HIP-graph stress test,
and paired microbenchmark for Design 2 (`VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3=1`).

Run on 2x RX 7900 XTX or 2x Radeon AI PRO R9700:
  VLLM_ROCM_RDNA_ALLREDUCE=p2p VLLM_ROCM_RDNA_ALLREDUCE_LARGE=1 \
  VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2=1 VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3=1 \
  torchrun --standalone --nproc_per_node=2 \
    tests/kernels/quantization/test_rdna_tp2_ar_v3_silicon.py
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.rdna_ar import RdnaAllReduce
from vllm.models.muse_glimmer.amd import rdna_tp2_ar_v2_flydsl as v2_mod
from vllm.models.muse_glimmer.amd import rdna_tp2_ar_v3_flydsl as v3_mod


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.detach().contiguous().reshape(-1).view(torch.uint8)
    bb = b.detach().contiguous().reshape(-1).view(torch.uint8)
    return int((ab != bb).sum().item())


def _incumbent_swq(
    comm: RdnaAllReduce,
    x: torch.Tensor,
    res: torch.Tensor,
    pw: torch.Tensor,
    prew: torch.Tensor,
):
    m = x.shape[0]
    if comm.ar_v2_supports_rows(m, fused=True):
        bufs = comm.ar_v2_buffers()
        assert bufs is not None
        my_rx, peer_tx, my_fl, peer_fl, lseq, rank, arch = bufs
        return v2_mod.rdna_ar_v2_sandwich_quant(
            x,
            my_rx,
            peer_tx,
            my_fl,
            peer_fl,
            lseq,
            res,
            pw,
            prew,
            1e-8,
            1e-5,
            rank=rank,
            arch=arch,
        )
    # Multi-user fallback (`M=64, 128` on R9700/XTX): separate AR + fused sandwich norm!
    from vllm.models.muse_glimmer.amd.fuse_mlp import fused_rms_norm_int8_quant

    reduced = comm.reduce(x)
    assert reduced is not None
    gi, r_out = fused_rms_norm_int8_quant(
        reduced, prew, 1e-5, "flydsl", residual=res, post_weight=pw, post_eps=1e-8
    )
    assert r_out is not None
    return gi, r_out


def main() -> int:
    os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2"] = "1"
    os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"] = "1"
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 2
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    group = dist.group.WORLD

    comm = RdnaAllReduce(group, mode="p2p", large=True, gather=True)
    assert comm.ar_v3_enabled and comm.ar_v2_enabled
    my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, r_id, arch = comm.ar_v3_buffers()
    assert r_id == rank

    v2_mod.warm_up_rdna_tp2_ar_v2(device, rank=rank, arch=arch)
    v3_mod.warm_up_rdna_tp2_ar_v3(device, rank=rank, arch=arch)
    torch.cuda.synchronize()
    dist.barrier()

    width = 6656
    g_shared = torch.Generator(device="cpu").manual_seed(42)
    pw = (torch.randn((width,), generator=g_shared) * 0.25).to(torch.bfloat16).to(device)
    prew = (torch.randn((width,), generator=g_shared) * 0.25).to(torch.bfloat16).to(device)

    # ------------------------------------------------------------------
    # Phase 1: Exactness (`diff_bytes == 0` for reduce & swq8w; R0==R1 for swq13w)
    # ------------------------------------------------------------------
    for m in (1, 16, 32, 64, 128):
        g_loc = torch.Generator(device="cpu").manual_seed(500 + rank * 37 + m)
        x = (torch.randn((m, width), generator=g_loc) * 2.0).to(torch.bfloat16).to(device)
        res = (torch.randn((m, width), generator=g_shared) * 1.5).to(torch.bfloat16).to(device)

        # Standalone reduce exactness vs incumbent comm.reduce (temporarily bypass v3)
        os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"] = "0"
        ref_red = comm.reduce(x)
        os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"] = "1"
        got_red = v3_mod.rdna_ar_v3_reduce(
            x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, rank=rank, arch=arch
        )
        torch.cuda.synchronize()
        assert ref_red is not None and _diff_bytes(got_red, ref_red) == 0, (
            f"rank={rank} M={m} ar_v3_reduce diff={_diff_bytes(got_red, ref_red)}"
        )

        # 8-wave SWQ bit-exactness vs ar_v2_swq on M <= 32
        if m <= 32 and comm.ar_v2_supports_rows(m, fused=True):
            gi_inc, ro_inc = _incumbent_swq(comm, x, res, pw, prew)
            gi_8w, ro_8w = v3_mod.rdna_ar_v3_sandwich_quant(
                x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
                1e-8, 1e-5, rank=rank, force_13w=False, arch=arch,
            )
            torch.cuda.synchronize()
            assert _diff_bytes(gi_8w.codes, gi_inc.codes) == 0
            assert _diff_bytes(gi_8w.scale, gi_inc.scale) == 0
            assert _diff_bytes(gi_8w.sums, gi_inc.sums) == 0
            assert _diff_bytes(ro_8w, ro_inc) == 0

        # 13-wave & 26-wave SWQ cross-rank bit-identity across M = 1..128!
        for variant in ("13w", "26w"):
            if variant == "26w" and m > 32:
                continue
            gi_v, ro_v = v3_mod.rdna_ar_v3_sandwich_quant(
                x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
                1e-8, 1e-5, rank=rank, force_variant=variant, arch=arch,
            )
            torch.cuda.synchronize()
            b_q = gi_v.codes.clone()
            b_s = gi_v.scale.clone()
            b_ro = ro_v.clone()
            dist.broadcast(b_q, src=0)
            dist.broadcast(b_s, src=0)
            dist.broadcast(b_ro, src=0)
            assert _diff_bytes(gi_v.codes, b_q) == 0, f"M={m} {variant} rank0!=rank1 codes"
            assert _diff_bytes(gi_v.scale, b_s) == 0, f"M={m} {variant} rank0!=rank1 scale"
            assert _diff_bytes(ro_v, b_ro) == 0, f"M={m} {variant} rank0!=rank1 res_out"

    dist.barrier()
    if rank == 0:
        print(
            f"[PASS] Phase 1 Exactness ({arch}): ar_v3_reduce diff==0 (M=1..128), "
            "ar_v3_swq8w diff==0 vs ar_v2_swq, ar_v3_swq13w/26w R0==R1 bit-exact!",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Phase 2: 10,000+ Op HIP-Graph Replay Stress & Microbench (M=16, 32, 64, 128)
    # ------------------------------------------------------------------
    for m in (16, 32, 64, 128):
        x = torch.randn((m, width), dtype=torch.bfloat16, device=device)
        res = torch.randn((m, width), dtype=torch.bfloat16, device=device)

        # Warmup eager before capture
        os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"] = "0"
        _incumbent_swq(comm, x, res, pw, prew)
        comm.reduce(x)
        os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"] = "1"
        if m <= 32:
            v3_mod.rdna_ar_v3_sandwich_quant(
                x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
                1e-8, 1e-5, rank=rank, force_variant="8w", arch=arch,
            )
            v3_mod.rdna_ar_v3_sandwich_quant(
                x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
                1e-8, 1e-5, rank=rank, force_variant="26w", arch=arch,
            )
        v3_mod.rdna_ar_v3_sandwich_quant(
            x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
            1e-8, 1e-5, rank=rank, force_variant="13w", arch=arch,
        )
        v3_mod.rdna_ar_v3_reduce(
            x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, rank=rank, arch=arch
        )
        torch.cuda.synchronize()
        dist.barrier()

        # Capture 1 full round = 103x SWQ + 13x standalone reduce!
        os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"] = "0"
        g_inc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_inc):
            for _ in range(103):
                out_inc_s = _incumbent_swq(comm, x, res, pw, prew)
            for _ in range(13):
                out_inc_r = comm.reduce(x)

        os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"] = "1"
        g_v3_8w = None
        g_v3_26w = None
        if m <= 32:
            g_v3_8w = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_v3_8w):
                for _ in range(103):
                    out_8w_s = v3_mod.rdna_ar_v3_sandwich_quant(
                        x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
                        1e-8, 1e-5, rank=rank, force_variant="8w", arch=arch,
                    )
                for _ in range(13):
                    out_8w_r = v3_mod.rdna_ar_v3_reduce(
                        x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, rank=rank, arch=arch
                    )
            g_v3_26w = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_v3_26w):
                for _ in range(103):
                    out_26w_s = v3_mod.rdna_ar_v3_sandwich_quant(
                        x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
                        1e-8, 1e-5, rank=rank, force_variant="26w", arch=arch,
                    )
                for _ in range(13):
                    out_26w_r = v3_mod.rdna_ar_v3_reduce(
                        x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, rank=rank, arch=arch
                    )

        g_v3_13w = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_v3_13w):
            for _ in range(103):
                out_13w_s = v3_mod.rdna_ar_v3_sandwich_quant(
                    x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, res, pw, prew,
                    1e-8, 1e-5, rank=rank, force_variant="13w", arch=arch,
                )
            for _ in range(13):
                out_13w_r = v3_mod.rdna_ar_v3_reduce(
                    x, my_rx3, peer_tx3, my_fl3, peer_fl3, lseq3, rank=rank, arch=arch
                )

        torch.cuda.synchronize()
        dist.barrier()

        iters = 90 if m == 16 else 30  # 90 * 116 = 10,440 ring-wrapping AR ops!
        for _ in range(5):
            g_inc.replay()
            if g_v3_8w is not None:
                g_v3_8w.replay()
            if g_v3_26w is not None:
                g_v3_26w.replay()
            g_v3_13w.replay()
        torch.cuda.synchronize()
        dist.barrier()

        t0 = time.perf_counter()
        for _ in range(iters):
            g_inc.replay()
        torch.cuda.synchronize()
        dist.barrier()
        inc_ms = (time.perf_counter() - t0) * 1000.0 / iters

        ms_8w = None
        if g_v3_8w is not None:
            t1 = time.perf_counter()
            for _ in range(iters):
                g_v3_8w.replay()
            torch.cuda.synchronize()
            dist.barrier()
            ms_8w = (time.perf_counter() - t1) * 1000.0 / iters
            assert _diff_bytes(out_8w_s[0].codes, out_inc_s[0].codes) == 0
            assert _diff_bytes(out_8w_s[1], out_inc_s[1]) == 0
            assert _diff_bytes(out_8w_r, out_inc_r) == 0

        t2 = time.perf_counter()
        for _ in range(iters):
            g_v3_13w.replay()
        torch.cuda.synchronize()
        dist.barrier()
        ms_13w = (time.perf_counter() - t2) * 1000.0 / iters
        assert _diff_bytes(out_13w_r, out_inc_r) == 0
        assert torch.isfinite(out_13w_s[1]).all()

        ms_26w = None
        if g_v3_26w is not None:
            t3 = time.perf_counter()
            for _ in range(iters):
                g_v3_26w.replay()
            torch.cuda.synchronize()
            dist.barrier()
            ms_26w = (time.perf_counter() - t3) * 1000.0 / iters
            assert _diff_bytes(out_26w_r, out_inc_r) == 0
            assert torch.isfinite(out_26w_s[1]).all()

        if rank == 0:
            s8 = f"v3_8w={ms_8w:.3f}ms ({inc_ms - ms_8w:+.3f}ms)" if ms_8w is not None else "v3_8w=N/A"
            s26 = f"v3_26w={ms_26w:.3f}ms ({inc_ms - ms_26w:+.3f}ms)" if ms_26w is not None else "v3_26w=N/A"
            print(
                f"[BENCH {arch} M={m:3d}] 103L SWQ + 13L Red ({iters*116} ops): "
                f"inc={inc_ms:.3f}ms  {s8}  v3_13w={ms_13w:.3f}ms ({inc_ms - ms_13w:+.3f}ms)  {s26}",
                flush=True,
            )

    comm.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
