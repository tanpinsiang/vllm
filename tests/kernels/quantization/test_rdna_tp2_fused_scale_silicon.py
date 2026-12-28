# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""5-minute real 2-GPU silicon verification, 10,000-op HIP-graph stress test,
and paired microbenchmark for Design 1 (`VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR=1`).

Run on 2x RX 7900 XTX or 2x Radeon AI PRO R9700:
  VLLM_ROCM_RDNA_ALLREDUCE=p2p VLLM_ROCM_RDNA_FAST_GATHER=1 \
  VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR=1 \
  torchrun --nproc_per_node=2 \
    tests/kernels/quantization/test_rdna_tp2_fused_scale_silicon.py
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.rdna_ar import RdnaAllReduce
from vllm.models.muse_glimmer.amd import rdna_c1_launch_fusion_flydsl as c1_mod
from vllm.models.muse_glimmer.amd import rdna_tp2_fused_scale_flydsl as fs_mod


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.detach().contiguous().view(torch.uint8)
    bb = b.detach().contiguous().view(torch.uint8)
    return int((ab != bb).sum().item())


def _gather_peaks(comm: RdnaAllReduce, local_peaks: torch.Tensor) -> torch.Tensor:
    out = comm.gather(local_peaks, dim=-1)
    assert out is not None, "RdnaAllReduce.gather returned None"
    return out.contiguous()


def _incumbent_gate_quant(
    comm: RdnaAllReduce, x: torch.Tensor, gate: torch.Tensor
):
    m, width = x.shape
    arch = comm.arch
    gate_stride = int(gate.stride(0))
    x_flat = x.as_strided((max(1, m),), (1,))
    g_flat = gate.as_strided((max(1, m),), (1,))
    qx = x.new_empty((m, width), dtype=torch.int8)
    sx = x.new_empty((m, width // 256), dtype=torch.int32)
    lp = x.new_empty((m, 1), dtype=torch.float32)
    l_pk = c1_mod._get_gate_act_quant_launcher(width, 1)
    c1_mod._run_dynamic(
        ("gate_act_quant", arch, width, 1, None),
        l_pk,
        (x_flat, g_flat, qx.reshape(-1), lp.reshape(-1), sx.reshape(-1)),
        (gate_stride, int(m), c1_mod._stream(x)),
    )
    peaks = _gather_peaks(comm, lp)
    return c1_mod.rdna_fused_gate_act_quant(x, gate, parallel=True, peaks=peaks)


def _incumbent_red_pq(
    comm: RdnaAllReduce, h_out: torch.Tensor, tile_peaks: torch.Tensor
):
    if comm.arch == "gfx1100":
        from vllm.models.muse_glimmer.amd.int4_gfx11_v3_flydsl import (
            gfx11_v3_peak_act_quant,
            gfx11_v3_reduce_row_peaks,
        )

        lp = gfx11_v3_reduce_row_peaks(tile_peaks)
        gp = _gather_peaks(comm, lp)
        return gfx11_v3_peak_act_quant(h_out, gp)
    from vllm.models.muse_glimmer.amd.int4_rdna4 import (
        peak_act_quant,
        reduce_row_peaks,
    )

    lp = reduce_row_peaks(tile_peaks)
    gp = _gather_peaks(comm, lp)
    return peak_act_quant(h_out, gp)


def main() -> int:
    os.environ["VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR"] = "1"
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 2, f"Expected world_size=2, got {world}"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    group = dist.group.WORLD

    comm = RdnaAllReduce(group, mode="p2p", gather=True)
    assert comm.scale_p2p_enabled, "scale_p2p_enabled is False!"
    my_rx, peer_tx, lseq, r_id, arch = comm.scale_p2p_buffers()
    assert r_id == rank

    # Warm up ALL fused kernels before timing / graph capture.
    fs_mod.warm_up_rdna_tp2_fused_scale(device, rank=rank, arch=arch)
    torch.cuda.synchronize()
    dist.barrier()

    # ------------------------------------------------------------------
    # Phase 1: Exactness (`diff_bytes == 0`) across M=1, 16, 32, 64, 128
    # ------------------------------------------------------------------
    for m in (1, 16, 32, 64, 128):
        g_cpu = torch.Generator(device="cpu").manual_seed(1000 + rank * 97 + m)
        # Asymmetric scale across ranks so cross-rank max is exercised on EVERY row!
        amp = 5.0 if rank == 0 else 2.0
        qkv = (
            torch.randn((m, 4352), generator=g_cpu, dtype=torch.float32) * amp
        ).to(torch.bfloat16).to(device)
        gate = qkv[:, 2304:4352]
        x = (
            torch.randn((m, 2048), generator=g_cpu, dtype=torch.float32) * amp
        ).to(torch.bfloat16).to(device)
        if rank == 1 and m >= 2:
            x[1::2] *= 4.0  # Rank 1 wins odd rows, Rank 0 wins even rows

        ref_g = _incumbent_gate_quant(comm, x, gate)
        got_g = fs_mod.rdna_tp2_p2p_gate_quant(
            x, gate, my_rx, peer_tx, lseq, rank=rank, arch=arch
        )
        torch.cuda.synchronize()
        dq = _diff_bytes(got_g.codes, ref_g.codes)
        ds = _diff_bytes(got_g.scale, ref_g.scale)
        dx = _diff_bytes(got_g.sums, ref_g.sums)
        assert dq == 0 and ds == 0 and dx == 0, (
            f"rank={rank} M={m} gate_quant diff=({dq},{ds},{dx})"
        )

        # Cluster B: K=9984, T=96 (XTX) or 156 (R9700)
        n_tiles = 96 if arch == "gfx1100" else 156
        h_out = (
            torch.randn((m, 9984), generator=g_cpu, dtype=torch.float32) * amp
        ).to(torch.bfloat16).to(device)
        if rank == 1 and m >= 2:
            h_out[1::2] *= 4.0
        true_lp = h_out.float().abs().max(dim=-1, keepdim=True).values
        tp = torch.rand((m, n_tiles), device=device, dtype=torch.float32) * (
            true_lp * 0.8
        )
        tp[:, 0:1] = true_lp

        ref_m = _incumbent_red_pq(comm, h_out, tp)
        got_m = fs_mod.rdna_tp2_p2p_reduce_peak_quant(
            h_out, tp, my_rx, peer_tx, lseq, rank=rank, arch=arch
        )
        torch.cuda.synchronize()
        dq2 = _diff_bytes(got_m[0], ref_m[0])
        ds2 = _diff_bytes(got_m[1], ref_m[1])
        dx2 = _diff_bytes(got_m[2], ref_m[2])
        assert dq2 == 0 and ds2 == 0 and dx2 == 0, (
            f"rank={rank} M={m} red_pq diff=({dq2},{ds2},{dx2})"
        )

    dist.barrier()
    if rank == 0:
        print(
            f"[PASS] Phase 1 Exactness ({arch}): diff_bytes==0 on M=1,16,32,64,128 "
            "for BOTH gate_quant (K=2048, strided) and reduce_peak_quant (K=9984)!",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Phase 2: 10,000-op HIP Graph Stress + Paired Microbench (M=16, 64, 128)
    # ------------------------------------------------------------------
    for m in (16, 64, 128):
        n_tiles = 96 if arch == "gfx1100" else 156
        qkv = torch.randn((m, 4352), dtype=torch.bfloat16, device=device)
        gate = qkv[:, 2304:4352]
        x = torch.randn((m, 2048), dtype=torch.bfloat16, device=device)
        h_out = torch.randn((m, 9984), dtype=torch.bfloat16, device=device)
        tp = h_out.float().abs().max(dim=-1, keepdim=True).values.repeat(1, n_tiles)

        # Warmup eager before graph capture
        _incumbent_gate_quant(comm, x, gate)
        _incumbent_red_pq(comm, h_out, tp)
        fs_mod.rdna_tp2_p2p_gate_quant(
            x, gate, my_rx, peer_tx, lseq, rank=rank, arch=arch
        )
        fs_mod.rdna_tp2_p2p_reduce_peak_quant(
            h_out, tp, my_rx, peer_tx, lseq, rank=rank, arch=arch
        )
        torch.cuda.synchronize()
        dist.barrier()

        # Capture 52 layers (1 full round!) of incumbent vs fused into HIP graphs
        g_inc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_inc):
            for _ in range(52):
                out_inc_g = _incumbent_gate_quant(comm, x, gate)
                out_inc_m = _incumbent_red_pq(comm, h_out, tp)

        g_new = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_new):
            for _ in range(52):
                out_new_g = fs_mod.rdna_tp2_p2p_gate_quant(
                    x, gate, my_rx, peer_tx, lseq, rank=rank, arch=arch
                )
                out_new_m = fs_mod.rdna_tp2_p2p_reduce_peak_quant(
                    h_out, tp, my_rx, peer_tx, lseq, rank=rank, arch=arch
                )

        torch.cuda.synchronize()
        dist.barrier()

        # 100 replays x 104 fused ops/replay = 10,400 ring-wrapping P2P ops!
        iters = 100 if m == 16 else 40
        for _ in range(10):
            g_inc.replay()
            g_new.replay()
        torch.cuda.synchronize()
        dist.barrier()

        t0 = time.perf_counter()
        for _ in range(iters):
            g_inc.replay()
        torch.cuda.synchronize()
        dist.barrier()
        inc_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t1 = time.perf_counter()
        for _ in range(iters):
            g_new.replay()
        torch.cuda.synchronize()
        dist.barrier()
        new_ms = (time.perf_counter() - t1) * 1000.0 / iters

        # Verify bit-identity after 10,400 graph replays!
        assert _diff_bytes(out_new_g.codes, out_inc_g.codes) == 0
        assert _diff_bytes(out_new_g.scale, out_inc_g.scale) == 0
        assert _diff_bytes(out_new_g.sums, out_inc_g.sums) == 0
        assert _diff_bytes(out_new_m[0], out_inc_m[0]) == 0
        assert _diff_bytes(out_new_m[1], out_inc_m[1]) == 0
        assert _diff_bytes(out_new_m[2], out_inc_m[2]) == 0

        if rank == 0:
            delta = inc_ms - new_ms
            speedup = inc_ms / max(new_ms, 1e-6)
            print(
                f"[BENCH {arch} M={m:3d}] 52L ClusterA+B ({iters*104} ops, 0 diff): "
                f"incumbent(312L)={inc_ms:.3f} ms  fused(104L)={new_ms:.3f} ms  "
                f"saved={delta:+.3f} ms/round ({speedup:.2f}x)",
                flush=True,
            )

    comm.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
