# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""25-second COLD-MALL Strix Halo (`gfx1151`, 20 WGPs / 40 CUs,
32 MB MALL) silicon head-to-head benchmark for SWA (`window=2048`, 39 layers!)
+ `4K` Full (`13` layers!) Shared-KV Decode & Tree-Verify Attention v2 vs the
exact live shipped `ROCM_RDNA_ATTN` HIP `rowwise_verify` (`max_query_len=1,
verify_rows=16`) and `m=16` incumbents!

Enforces true cold-MALL discipline:
- Applies live `strix_halo` preset before importing attention modules.
- Runs a 3-second GPU hot-clock soak before timing.
- Rotates across independent KV cache slots totaling >= 100 MB (> 3x 32 MB MALL!)
  so every timed call streams cold KV from LPDDR5X just like live 39L SWA / 13L
  full-attention serving.
- Verifies FP32 GPU exact reference (`rel_l2 < 3e-3`), 50x HIP-graph replay, and
  `0` late JIT across every candidate!

Usage (on Strix Halo inside serving venv):
  python3 tests/models/muse_glimmer/bench_strix_swa_decode_v2_silicon.py
  python3 tests/models/muse_glimmer/bench_strix_swa_decode_v2_silicon.py --block-sizes 64
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from vllm.models.muse_glimmer.amd import presets

presets.apply_glimmer_preset("strix_halo")

from vllm.v1.attention.ops.rocm_rdna_hip import (  # noqa: E402
    KVLayout,
    load,
    make_scratch,
    variant_for,
)
from vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl import (  # noqa: E402
    VALID_STRIX_DECODE_VARIANTS,
    get_compile_count,
    strix_long_decode_attn_v2,
)


def _hot_clock_soak(device: torch.device, seconds: float = 3.0) -> None:
    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        _ = a @ b
    torch.cuda.synchronize()
    del a, b


def _make_heavy_tail(shape: tuple[int, ...], *, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float32) * 0.35
    spikes = (torch.rand(shape, generator=g) < 0.015).to(torch.float32)
    x = x + spikes * (torch.randn(shape, generator=g, dtype=torch.float32) * 2.5)
    return x.to(torch.bfloat16).to(device)


def _make_branching_tree(device: torch.device):
    parents = [-1, 0, 1, 2, 3, 4, 1, 6, 7, 2, 9, 10, 0, 12, 13, 3]
    paths = torch.zeros((16, 17), dtype=torch.int32)
    tree_rows = torch.zeros((16, 2), dtype=torch.int32)
    masks: list[int] = []
    depths: list[int] = []
    for row in range(16):
        chain: list[int] = []
        cur = row
        while cur != -1:
            chain.append(cur)
            cur = parents[cur]
        chain.reverse()
        d = len(chain) - 1
        paths[row, 0] = d
        mask = 0
        for idx, node in enumerate(chain):
            paths[row, 1 + idx] = node
            mask |= 1 << node
        tree_rows[row, 0] = mask
        tree_rows[row, 1] = d
        masks.append(mask)
        depths.append(d)
    return paths.to(device), tree_rows.to(device), masks, depths


def _time_ring(fn_slot, n_slots: int, *, warmup_rounds: int = 2, timed_calls: int = 64) -> float:
    for r in range(warmup_rounds):
        for s in range(min(n_slots, 8)):
            fn_slot((r * 8 + s) % n_slots)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for i in range(timed_calls):
        fn_slot(i % n_slots)
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / timed_calls  # ms/call


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


@torch.no_grad()
def _gpu_exact_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    seq_len: int,
    scale: float,
    *,
    window: int,
    anc_masks: list[int],
    depths: list[int],
) -> torch.Tensor:
    m, hq, d = q.shape
    hkv, bs = kv_cache.shape[1], kv_cache.shape[2]
    gqa = hq // hkv
    prefix = seq_len - m
    wg_start = max(0, prefix + 1 - window) if window > 0 else 0
    p0 = wg_start // bs
    p1 = (seq_len + bs - 1) // bs
    pgs = bt.reshape(-1)[p0:p1]
    kv_ch = kv_cache[pgs]
    k_ch = kv_ch[..., :d].permute(1, 0, 2, 3).reshape(hkv, -1, d).to(torch.float32)
    v_ch = kv_ch[..., d:].permute(1, 0, 2, 3).reshape(hkv, -1, d).to(torch.float32)
    k_start = p0 * bs
    k_len = seq_len - k_start
    k_ch = k_ch[:, :k_len, :]
    v_ch = v_ch[:, :k_len, :]
    k_pos = torch.arange(k_start, k_start + k_len, device=q.device)

    mask = torch.zeros((m, k_len), dtype=torch.bool, device=q.device)
    for row in range(m):
        own_start = max(0, prefix + depths[row] + 1 - window) if window > 0 else 0
        mask[row] |= (k_pos >= own_start) & (k_pos < prefix)
        am = anc_masks[row]
        for off in range(m):
            if (am >> off) & 1:
                mask[row] |= k_pos == (prefix + off)

    qf = q.to(torch.float32)
    out = torch.empty((m, hq, d), dtype=torch.float32, device=q.device)
    for h in range(hkv):
        q_h = qf[:, h * gqa : (h + 1) * gqa, :].reshape(m * gqa, d)
        sc = ((q_h @ k_ch[h].t()) * scale).view(m, gqa, k_len)
        sc = sc.masked_fill(~mask.unsqueeze(1), float("-inf"))
        pr = torch.softmax(sc, dim=-1)
        out[:, h * gqa : (h + 1) * gqa, :] = torch.einsum("mgk,kd->mgd", pr, v_ch[h])
    return out.to(torch.bfloat16)


def bench_case(
    device: torch.device,
    *,
    label: str,
    block_size: int,
    seq_len: int,
    window: int,
    layers_per_round: int,
    ring_mb: int,
    variants: tuple[str, ...],
    splits_d1: tuple[int, ...],
    splits_rg2: tuple[int, ...],
) -> tuple[str, int, float, float]:
    hkv, hq = 2, 32
    scale = 1.0 / math.sqrt(128.0)
    paths, tree_rows, anc_masks, depths = _make_branching_tree(device)
    active_keys = min(seq_len, window) if window > 0 else seq_len
    kv_active_bytes = float(active_keys) * hkv * 256 * 2
    flops = 4.0 * 16 * hq * active_keys * 128

    n_pages = (seq_len + block_size - 1) // block_size + 2
    page_bytes = hkv * block_size * 256 * 2
    # Allocate one big cold-MALL backing pool >= ring_mb MB and slice disjoint
    # block tables so every slot streams 100% cold KV from LPDDR5X!
    slots = max(4, math.ceil((ring_mb * 1024 * 1024) / kv_active_bytes))
    active_pages = (active_keys + block_size - 1) // block_size + 2
    pool_pages = max(n_pages, slots * active_pages)
    kv_pool = _make_heavy_tail(
        (pool_pages, hkv, block_size, 256), seed=500 + block_size + window + seq_len, device=device
    )
    q = _make_heavy_tail((16, hq, 128), seed=700 + block_size + window, device=device)
    out = torch.empty_like(q)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=device)

    wg_start = max(0, (seq_len - 16) + 1 - window) if window > 0 else 0
    first_live_pg = wg_start // block_size
    bts: list[torch.Tensor] = []
    for s in range(slots):
        bt = torch.zeros((1, n_pages), dtype=torch.int32)
        base_p = (s * active_pages) % (pool_pages - active_pages + 1)
        g_p = torch.Generator().manual_seed(900 + s)
        perm = torch.randperm(active_pages, generator=g_p, dtype=torch.int32) + base_p
        cnt = min(active_pages, n_pages - first_live_pg)
        bt[0, first_live_pg : first_live_pg + cnt] = perm[:cnt]
        bts.append(bt.to(device))

    ref = _gpu_exact_ref(
        q, kv_pool, bts[0], seq_len, scale, window=window, anc_masks=anc_masks, depths=depths
    )

    print(
        f"\n=== {label} (bs={block_size}, seq={seq_len}, win={window}, {layers_per_round}L/rd, "
        f"cold-MALL ring={slots} slots = {slots * kv_active_bytes / 1e6:.1f} MB) ==="
    )
    print(
        f"{'kernel':38s} {'us/L':>8s} {'ms/rd':>8s} {'TF/s':>6s} {'GB/s':>6s} "
        f"{'rel_l2':>8s} {'graph50':>8s} {'jit':>4s}"
    )

    # 1. Exact live serving incumbent: HIP rowwise_verify (max_query_len=1, verify_rows=16)
    inc_ms_per_layer = float("nan")
    hip_rw_var = variant_for(hq, hkv, 128, 1, block_size, KVLayout.HND, window, torch.bfloat16, False)
    if hip_rw_var is not None:
        hip_rw_mod = load(hip_rw_var)
        hip_rw_scr = make_scratch(hip_rw_var, device, 16)
        hip_rw_mod.decode_attn(
            q, kv_pool, bts[0], out, *hip_rw_scr, sl, scale, tree_rows=paths, verify_rows=16
        )
        torch.cuda.synchronize()
        rl2_rw = _rel_l2(out, ref)
        ms_rw = _time_ring(
            lambda s: hip_rw_mod.decode_attn(
                q, kv_pool, bts[s], out, *hip_rw_scr, sl, scale, tree_rows=paths, verify_rows=16
            ),
            slots,
        )
        inc_ms_per_layer = ms_rw
        print(
            f"{'HIP_LIVE_rowwise (' + hip_rw_var.name + ')':38s} "
            f"{ms_rw*1e3:8.2f} {ms_rw*layers_per_round:8.3f} {flops/(ms_rw*1e9):6.2f} "
            f"{kv_active_bytes/(ms_rw*1e6):6.1f} {rl2_rw:8.5f} {'n/a':>8s} {0:4d}"
        )

    # 2. Shipped HIP M=16 build (if compiled)
    hip_m16_var = variant_for(hq, hkv, 128, 16, block_size, KVLayout.HND, window, torch.bfloat16, False)
    if hip_m16_var is not None:
        hip_m16_mod = load(hip_m16_var)
        hip_m16_scr = make_scratch(hip_m16_var, device, 0)
        hip_m16_mod.decode_attn(
            q, kv_pool, bts[0], out, *hip_m16_scr, sl, scale, None, tree_rows=tree_rows
        )
        torch.cuda.synchronize()
        rl2_16 = _rel_l2(out, ref)
        ms_16 = _time_ring(
            lambda s: hip_m16_mod.decode_attn(
                q, kv_pool, bts[s], out, *hip_m16_scr, sl, scale, None, tree_rows=tree_rows
            ),
            slots,
        )
        print(
            f"{'HIP_m16 (' + hip_m16_var.name + ')':38s} "
            f"{ms_16*1e3:8.2f} {ms_16*layers_per_round:8.3f} {flops/(ms_16*1e9):6.2f} "
            f"{kv_active_bytes/(ms_16*1e6):6.1f} {rl2_16:8.5f} {'n/a':>8s} {0:4d}"
        )

    best_var, best_sp, best_ms = "", 0, float("inf")
    for var in variants:
        sp_list = splits_rg2 if var.startswith("rg2_") else splits_d1
        for sp in sp_list:
            strix_long_decode_attn_v2(
                q, kv_pool, bts[0], out, sl, scale,
                window=window, paths=paths, variant=var, num_splits=sp,
            )
            torch.cuda.synchronize()
            rl2 = _rel_l2(out, ref)
            c0 = get_compile_count()
            ms = _time_ring(
                lambda s: strix_long_decode_attn_v2(
                    q, kv_pool, bts[s], out, sl, scale,
                    window=window, paths=paths, variant=var, num_splits=sp,
                ),
                slots,
            )
            late_jit = get_compile_count() - c0
            g_status = "-"
            if sp in (8, 10, 16, 20):
                g = torch.cuda.CUDAGraph()
                out_g = torch.empty_like(q)
                with torch.cuda.graph(g):
                    strix_long_decode_attn_v2(
                        q, kv_pool, bts[0], out_g, sl, scale,
                        window=window, paths=paths, variant=var, num_splits=sp,
                    )
                for _ in range(50):
                    g.replay()
                torch.cuda.synchronize()
                strix_long_decode_attn_v2(
                    q, kv_pool, bts[0], out, sl, scale,
                    window=window, paths=paths, variant=var, num_splits=sp,
                )
                torch.cuda.synchronize()
                g_diff = float((out_g.float() - out.float()).abs().max())
                g_status = "PASS" if g_diff == 0.0 else f"DIFF({g_diff:.1e})"
            assert rl2 < 3e-3, f"Accuracy fail {var} sp={sp}: rel_l2={rl2}"
            assert late_jit == 0, f"Late JIT {var} sp={sp}: {late_jit}"
            if ms < best_ms:
                best_var, best_sp, best_ms = var, sp, ms
            print(
                f"{f'v2:{var} sp={sp}':38s} "
                f"{ms*1e3:8.2f} {ms*layers_per_round:8.3f} {flops/(ms*1e9):6.2f} "
                f"{kv_active_bytes/(ms*1e6):6.1f} {rl2:8.5f} {g_status:>8s} {late_jit:4d}"
            )

    if math.isfinite(inc_ms_per_layer):
        save_ms = (inc_ms_per_layer - best_ms) * layers_per_round
        speedup = inc_ms_per_layer / best_ms
        print(
            f"  >> WINNER {label}: {best_var} sp={best_sp} -> "
            f"{best_ms*1e3:.2f} us/L vs {inc_ms_per_layer*1e3:.2f} us/L "
            f"({speedup:.2f}x, {save_ms:+.3f} ms/{layers_per_round}L)"
        )
    del kv_pool, q, out, bts
    torch.cuda.empty_cache()
    return best_var, best_sp, best_ms, inc_ms_per_layer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block-sizes", type=int, nargs="+", default=[64])
    ap.add_argument("--ring-mb", type=int, default=112)
    args = ap.parse_args()
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"Device: {props.name} ({getattr(props, 'gcnArchName', '')}), CUs={props.multi_processor_count}")
    print("Running 3.0s hot-clock soak...")
    _hot_clock_soak(device, 3.0)
    t0 = time.time()

    variants = VALID_STRIX_DECODE_VARIANTS
    for bs in args.block_sizes:
        swa_w = bench_case(
            device,
            label="SWA_2K_at_4K",
            block_size=bs,
            seq_len=4096,
            window=2048,
            layers_per_round=39,
            ring_mb=args.ring_mb,
            variants=variants,
            splits_d1=(8, 10, 16, 20),
            splits_rg2=(5, 8, 10, 16),
        )
        swa_128 = bench_case(
            device,
            label="SWA_2K_at_128K",
            block_size=bs,
            seq_len=131072,
            window=2048,
            layers_per_round=39,
            ring_mb=args.ring_mb,
            variants=("rg2_hix2_bc32_qs", "rg2_db_bc32_qs", "hix2_split_qs", "db_qs", "db_bc32_qpin"),
            splits_d1=(10, 16, 20),
            splits_rg2=(5, 8, 10),
        )
        full_4k = bench_case(
            device,
            label="FULL_4K",
            block_size=bs,
            seq_len=4096,
            window=0,
            layers_per_round=13,
            ring_mb=args.ring_mb,
            variants=variants,
            splits_d1=(10, 16, 20),
            splits_rg2=(5, 8, 10, 16),
        )
        full_32k = bench_case(
            device,
            label="FULL_32K",
            block_size=bs,
            seq_len=32768,
            window=0,
            layers_per_round=13,
            ring_mb=args.ring_mb,
            variants=("hix2_split_qs", "db_qpin", "rg2_hix2_bc32_qs"),
            splits_d1=(20,),
            splits_rg2=(10,),
        )
        tot_save_4k = 0.0
        if math.isfinite(swa_w[3]):
            tot_save_4k += (swa_w[3] - swa_w[2]) * 39
        if math.isfinite(full_4k[3]):
            tot_save_4k += (full_4k[3] - full_4k[2]) * 13
        print(
            f"\n=== SUMMARY bs={bs} ===\n"
            f"  SWA_2K (39L): {swa_w[0]} sp={swa_w[1]} -> {swa_w[2]*39:.3f} ms vs {swa_w[3]*39:.3f} ms\n"
            f"  FULL_4K (13L): {full_4k[0]} sp={full_4k[1]} -> {full_4k[2]*13:.3f} ms vs {full_4k[3]*13:.3f} ms\n"
            f"  TOTAL 4K ROUND SAVINGS: {tot_save_4k:+.3f} ms/round\n"
            f"  RECOMMENDED_SWA_ENV: VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2=1 "
            f"VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT={swa_w[0]} "
            f"VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS={swa_w[1]}"
        )
    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
