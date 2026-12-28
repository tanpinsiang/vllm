# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""20-second Strix Halo (`gfx1151`, 20 WGPs / 40 CUs) silicon
head-to-head benchmark for Long-Context Global Decode & Tree-Verify v2 vs
`shared_kv_rdna_v2` and shipped `ROCM_RDNA_ATTN` HIP decode.

Tests ALL 5 pure-FlyDSL designs (`db_qs`, `hix2_split_qs`, `db_bc32_qpin`,
`db_qpin`, `hix2_reused`) x Strix 20-WGP split sweep (`20, 32, 40, 60, 80`) at
`32K` & `128K`, BOTH `bs=64` (Strix `PAGE64`) & `bs=16`, heavy-tailed BF16
activations, scrambled HND page tables, `rel_l2` vs exact FP32 GPU reference,
50x HIP-graph replay, and `0` late JIT!

Usage (on Strix Halo inside serving venv):
  python3 tests/models/muse_glimmer/bench_strix_long_decode_v2_silicon.py
  python3 tests/models/muse_glimmer/bench_strix_long_decode_v2_silicon.py --block-sizes 64
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from vllm.v1.attention.ops.rocm_rdna_hip import (
    KVLayout,
    load,
    make_scratch,
    variant_for,
)
from vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl import (
    VALID_STRIX_DECODE_VARIANTS,
    get_compile_count,
    strix_long_decode_attn_v2,
)


def _make_heavy_tail(shape: tuple[int, ...], *, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float32) * 0.35
    spikes = (torch.rand(shape, generator=g) < 0.015).to(torch.float32)
    x = x + spikes * (torch.randn(shape, generator=g, dtype=torch.float32) * 2.5)
    return x.to(torch.bfloat16).to(device)


def _make_branching_tree(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    parents = [-1, 0, 1, 2, 3, 4, 1, 6, 7, 2, 9, 10, 0, 12, 13, 3]
    paths = torch.zeros((16, 17), dtype=torch.int32)
    tree_rows = torch.zeros((16, 2), dtype=torch.int32)
    masks: list[int] = []
    for row in range(16):
        chain: list[int] = []
        cur = row
        while cur != -1:
            chain.append(cur)
            cur = parents[cur]
        chain.reverse()
        paths[row, 0] = len(chain) - 1
        mask = 0
        for idx, node in enumerate(chain):
            paths[row, 1 + idx] = node
            mask |= 1 << node
        tree_rows[row, 0] = mask
        tree_rows[row, 1] = len(chain) - 1
        masks.append(mask)
    return paths.to(device), tree_rows.to(device), masks


def _time_fn(fn, *, warmup: int = 6, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters  # ms


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


@torch.no_grad()
def _gpu_exact_decode_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    seq_len: int,
    scale: float,
    anc_masks: list[int] | None,
) -> torch.Tensor:
    m, hq, d = q.shape
    hkv, bs = kv_cache.shape[1], kv_cache.shape[2]
    gqa = hq // hkv
    prefix = seq_len - m
    qf = q.to(torch.float32)
    run_max = torch.full((m, hq), float("-inf"), dtype=torch.float32, device=q.device)
    run_sum = torch.zeros((m, hq), dtype=torch.float32, device=q.device)
    run_o = torch.zeros((m, hq, d), dtype=torch.float32, device=q.device)
    bt_flat = bt.reshape(-1)
    chunk_pages = max(64, 4096 // bs)
    n_pages = (seq_len + bs - 1) // bs

    for p0 in range(0, n_pages, chunk_pages):
        p1 = min(n_pages, p0 + chunk_pages)
        pgs = bt_flat[p0:p1]
        kv_ch = kv_cache[pgs]
        k_ch = kv_ch[..., :d].permute(1, 0, 2, 3).reshape(hkv, -1, d).to(torch.float32)
        v_ch = kv_ch[..., d:].permute(1, 0, 2, 3).reshape(hkv, -1, d).to(torch.float32)
        k_start = p0 * bs
        k_len = min(seq_len - k_start, k_ch.shape[1])
        k_ch = k_ch[:, :k_len, :]
        v_ch = v_ch[:, :k_len, :]
        k_pos = torch.arange(k_start, k_start + k_len, device=q.device)

        if k_start + k_len > prefix:
            mask = torch.zeros((m, k_len), dtype=torch.bool, device=q.device)
            mask[:, k_pos < prefix] = True
            for row in range(m):
                am = anc_masks[row] if anc_masks is not None else ((1 << (row + 1)) - 1)
                for off in range(m):
                    if (am >> off) & 1:
                        mask[row] |= k_pos == (prefix + off)
        else:
            mask = None

        for h in range(hkv):
            q_h = qf[:, h * gqa : (h + 1) * gqa, :].reshape(m * gqa, d)
            sc = ((q_h @ k_ch[h].t()) * scale).view(m, gqa, k_len)
            if mask is not None:
                sc = sc.masked_fill(~mask.unsqueeze(1), float("-inf"))
            tmax = sc.max(dim=-1).values
            nmax = torch.maximum(run_max[:, h * gqa : (h + 1) * gqa], tmax)
            safe_nmax = torch.where(torch.isinf(nmax), torch.zeros_like(nmax), nmax)
            alpha = torch.exp(run_max[:, h * gqa : (h + 1) * gqa] - safe_nmax)
            p = torch.exp(sc - safe_nmax.unsqueeze(-1))
            p = torch.where(torch.isinf(sc), torch.zeros_like(p), p)
            run_sum[:, h * gqa : (h + 1) * gqa] = (
                run_sum[:, h * gqa : (h + 1) * gqa] * alpha + p.sum(dim=-1)
            )
            pv = torch.einsum("mgk,kd->mgd", p, v_ch[h])
            run_o[:, h * gqa : (h + 1) * gqa, :] = (
                run_o[:, h * gqa : (h + 1) * gqa, :] * alpha.unsqueeze(-1) + pv
            )
            run_max[:, h * gqa : (h + 1) * gqa] = nmax

    return (run_o / run_sum.clamp_min(1e-12).unsqueeze(-1)).to(torch.bfloat16)


def bench_block_size(device: torch.device, block_size: int, splits_grid: tuple[int, ...]) -> None:
    hkv, hq = 2, 32
    scale = 1.0 / math.sqrt(128.0)
    paths, tree_rows, anc_masks = _make_branching_tree(device)
    max_seq = 131072
    n_pages = (max_seq + block_size - 1) // block_size + 4
    kv = _make_heavy_tail((n_pages, hkv, block_size, 256), seed=100 + block_size, device=device)
    q = _make_heavy_tail((16, hq, 128), seed=200 + block_size, device=device)
    perm = torch.randperm(
        n_pages, generator=torch.Generator().manual_seed(300 + block_size), dtype=torch.int32
    )
    bt = perm.unsqueeze(0).to(device)
    out = torch.empty_like(q)

    hip_var = variant_for(hq, hkv, 128, 16, block_size, KVLayout.HND, 0, torch.bfloat16, False)
    hip_mod = load(hip_var) if hip_var is not None else None
    hip_scratch = make_scratch(hip_var, device, 0) if hip_var is not None else None

    try:
        from vllm.v1.attention.ops.shared_kv_rdna_v2_flydsl import (
            shared_kv_rdna_v2_attention,
            supports_shared_kv_v2,
        )

        kv_v = kv.transpose(1, 2)
        k_v, v_v = kv_v.split(128, dim=-1)
        has_skv2 = supports_shared_kv_v2(q, k_v, v_v, out, max_query_len=16)
    except Exception:
        has_skv2 = False
        k_v = v_v = None

    for seq_len in (32768, 131072):
        sl = torch.tensor([seq_len], dtype=torch.int32, device=device)
        flops = 4.0 * 16 * hq * seq_len * 128
        kv_bytes = float(seq_len) * hkv * 256 * 2
        ref_tree = _gpu_exact_decode_ref(q, kv, bt, seq_len, scale, anc_masks)
        print(f"\n--- Strix Halo (32Q/2KV) bs={block_size} M=16 seq_len={seq_len} (tree paths) ---")
        print(
            f"{'kernel':36s} {'us/L':>8s} {'ms/13L':>8s} {'TF/s':>6s} {'GB/s':>6s} "
            f"{'rel_l2':>8s} {'graph50':>8s} {'jit':>4s}"
        )

        if hip_mod is not None and hip_scratch is not None:
            def _run_hip():
                hip_mod.decode_attn(
                    q, kv, bt, out, *hip_scratch, sl, scale, None, tree_rows=tree_rows
                )
            ms_hip = _time_fn(_run_hip)
            rl2_h = _rel_l2(out, ref_tree)
            print(
                f"{'HIP_shipped (' + hip_var.name + ')':36s} "
                f"{ms_hip*1e3:8.2f} {ms_hip*13:8.3f} {flops/(ms_hip*1e9):6.2f} "
                f"{kv_bytes/(ms_hip*1e6):6.1f} {rl2_h:8.5f} {'n/a':>8s} {0:4d}"
            )

        if has_skv2:
            def _run_skv2():
                shared_kv_rdna_v2_attention(
                    q, k_v, v_v, sl, bt, out, scale=scale, window=-1, paths=paths, max_query_len=16
                )
            ms_sk = _time_fn(_run_skv2)
            rl2_sk = _rel_l2(out, ref_tree)
            print(
                f"{'shared_kv_rdna_v2':36s} "
                f"{ms_sk*1e3:8.2f} {ms_sk*13:8.3f} {flops/(ms_sk*1e9):6.2f} "
                f"{kv_bytes/(ms_sk*1e6):6.1f} {rl2_sk:8.5f} {'n/a':>8s} {0:4d}"
            )

        for var in VALID_STRIX_DECODE_VARIANTS:
            for sp in splits_grid:
                strix_long_decode_attn_v2(
                    q, kv, bt, out, sl, scale, paths=paths, variant=var, num_splits=sp
                )
                torch.cuda.synchronize()
                rl2 = _rel_l2(out, ref_tree)
                c0 = get_compile_count()
                ms = _time_fn(
                    lambda: strix_long_decode_attn_v2(
                        q, kv, bt, out, sl, scale, paths=paths, variant=var, num_splits=sp
                    )
                )
                late_jit = get_compile_count() - c0
                g_status = "-"
                if sp in (20, 40):
                    g = torch.cuda.CUDAGraph()
                    out_g = torch.empty_like(q)
                    with torch.cuda.graph(g):
                        strix_long_decode_attn_v2(
                            q, kv, bt, out_g, sl, scale, paths=paths, variant=var, num_splits=sp
                        )
                    for _ in range(50):
                        g.replay()
                    torch.cuda.synchronize()
                    g_diff = float((out_g.float() - out.float()).abs().max())
                    g_status = "PASS" if g_diff == 0.0 else f"DIFF({g_diff:.1e})"
                assert rl2 < 3e-3, f"Accuracy fail {var} sp={sp}: rel_l2={rl2}"
                assert late_jit == 0, f"Late JIT {var} sp={sp}: {late_jit}"
                print(
                    f"{f'v2:{var} sp={sp}':36s} "
                    f"{ms*1e3:8.2f} {ms*13:8.3f} {flops/(ms*1e9):6.2f} "
                    f"{kv_bytes/(ms*1e6):6.1f} {rl2:8.5f} {g_status:>8s} {late_jit:4d}"
                )

        if seq_len == 32768:
            strix_long_decode_attn_v2(
                q, kv, bt, out, sl, scale, tree_rows=tree_rows, variant="hix2_split_qs"
            )
            torch.cuda.synchronize()
            rl2_tr = _rel_l2(out, ref_tree)
            ref_c = _gpu_exact_decode_ref(q, kv, bt, seq_len, scale, None)
            strix_long_decode_attn_v2(q, kv, bt, out, sl, scale, variant="hix2_split_qs")
            torch.cuda.synchronize()
            rl2_c = _rel_l2(out, ref_c)
            print(f"  [parity check hix2_split_qs] tree_rows rel_l2={rl2_tr:.5f}, causal rel_l2={rl2_c:.5f}")
            assert rl2_tr < 3e-3 and rl2_c < 3e-3

    del kv, q, bt, out
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block-sizes", type=int, nargs="+", default=[64, 16])
    ap.add_argument("--splits", type=int, nargs="+", default=[20, 32, 40, 60, 80])
    args = ap.parse_args()
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"Device: {props.name} ({getattr(props, 'gcnArchName', '')}), CUs={props.multi_processor_count}")
    t0 = time.time()
    for bs in args.block_sizes:
        bench_block_size(device, bs, tuple(args.splits))
    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
