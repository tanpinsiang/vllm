# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark BF16 Glimmer attention on ROCm with HIP graphs and a strict JIT gate."""

import argparse
import os
import statistics
import sys
from collections.abc import Callable
from functools import partial

import torch

from vllm import envs
from vllm.triton_utils import HAS_TRITON
from vllm.utils import jit_monitor
from vllm.v1.attention.ops import glimmer_gfx950_shared_kv_attn_flydsl as shared
from vllm.v1.attention.ops.glimmer_row_attention import row_attention
from vllm.v1.attention.ops.triton_unified_attention import unified_attention

BLOCK = 32
HEAD_SIZE = 128
Q_HEADS = 32
KV_HEADS = 2
SCALE = HEAD_SIZE**-0.5
SEGMENTS = (16, 32, 64)
DRAFT_LENGTHS = (2048, 8192, 32960, 59000, 131072)
PARITY_LENGTHS = (1, 16, 32, 64, 512, *DRAFT_LENGTHS)
ABS_LIMIT = 1e-3
SWA_LEN = 32960
WINDOW = 2048
Launch = Callable[[torch.Tensor], None]


def _rand(shape) -> torch.Tensor:
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


def _int(data) -> torch.Tensor:
    return torch.tensor(data, dtype=torch.int32, device="cuda")


def _page_count(length: int) -> int:
    return (length + BLOCK - 1) // BLOCK


def _block_tables(length: int, *, window: int | None = None) -> list[torch.Tensor]:
    pages = _page_count(length)
    # Rotate at least 256 MiB of K+V reads. A window only needs disjoint tail pages.
    stride = pages if window is None else _page_count(window + 16) + 1
    page_bytes = BLOCK * KV_HEADS * HEAD_SIZE * 2 * 2
    rotations = (256 * 1024**2 + stride * page_bytes - 1) // (stride * page_bytes)
    return [
        torch.arange(start, start + pages, dtype=torch.int32, device="cuda")[None]
        for start in range(0, rotations * stride, stride)
    ]


def _kv_cache(pages: int) -> tuple[torch.Tensor, torch.Tensor]:
    packed = _rand((pages, KV_HEADS, BLOCK, 2 * HEAD_SIZE))
    return packed.transpose(1, 2).split(HEAD_SIZE, dim=-1)


def _draft_launches(q, k, v, starts, lengths, max_q, max_k):
    # The mixed replay has five request slots, including padding.
    split_k_threshold = max(64, lengths.numel() * max_q)

    def call(table, *, out, segments=0, partials=(None, None, None)):
        unified_attention(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=starts,
            max_seqlen_q=max_q,
            seqused_k=lengths,
            max_seqlen_k=max_k,
            softmax_scale=SCALE,
            causal=False,
            window_size=(-1, -1),
            block_table=table,
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            seq_threshold_3D=split_k_threshold if segments else None,
            num_par_softmax_segments=segments or None,
            softmax_segm_output=partials[0],
            softmax_segm_max=partials[1],
            softmax_segm_expsum=partials[2],
        )

    arms = {0: partial(call, out=torch.empty_like(q))}
    for segments in SEGMENTS:
        # Exact row capacity keeps the requested split count on RDNA launchers.
        shape = (q.size(0), Q_HEADS, segments)
        partials = tuple(
            q.new_full(size, torch.nan, dtype=torch.float32)
            for size in ((*shape, HEAD_SIZE), shape, shape)
        )
        arms[segments] = partial(
            call, out=torch.empty_like(q), segments=segments, partials=partials
        )
    return arms


def _metrics(ref, out) -> tuple[float, float]:
    delta = out.float() - ref.float()
    max_abs = delta.abs().max().item()
    rel_l2 = (delta.norm() / ref.float().norm().clamp_min(1e-12)).item()
    return max_abs, rel_l2


def _diff_bytes(ref, out) -> int:
    return int(torch.count_nonzero(ref.view(torch.uint8) != out.view(torch.uint8)))


def _time(launch: Launch, tables: list[torch.Tensor], samples: int) -> float:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for table in tables:
            launch(table)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    graph.replay()
    times = []
    for _ in range(samples):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / len(tables))
    return statistics.median(times)


def _draft_cases(k, v, tables_by_len):
    cases = []
    for width in (1, 8, 16):
        q = _rand((width, Q_HEADS, HEAD_SIZE))
        starts = _int([0, width])
        for length in PARITY_LENGTHS:
            if length < width:
                continue
            lengths = _int([length])
            arms = _draft_launches(q, k, v, starts, lengths, width, length)
            tables = tables_by_len.get(length)
            if tables is None:
                tables = [
                    torch.arange(_page_count(length), device="cuda", dtype=torch.int32)[
                        None
                    ]
                ]
            cases.append((width, length, arms, tables))
    return cases


def _make_padded_case(k, v):
    # Mixed q=16/8/1, a zero-width request, a zero-KV padded request with 16
    # staged q rows, and extra output rows beyond query_start_loc[-1].
    starts = _int([0, 16, 24, 24, 25, 41])
    lengths = _int([32960, 16, 0, 1, 0])
    q = _rand((44, Q_HEADS, HEAD_SIZE))
    pages = _page_count(32960)
    tables = torch.arange(pages, dtype=torch.int32, device="cuda").repeat(5, 1)
    return lengths, tables, _draft_launches(q, k, v, starts, lengths, 16, 32960)


def _check_padded_graph(lengths, table, arms) -> bool:
    lengths.fill_(1)
    candidate = arms[64]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate(table)
    lengths.copy_(_int([32960, 16, 0, 1, 0]))
    ref = arms[0].keywords["out"]
    out = candidate.keywords["out"]
    maxima = candidate.keywords["partials"][1]
    maxima.fill_(torch.nan)
    ref.fill_(42)
    out.fill_(42)
    graph.replay()
    arms[0](table)
    max_abs, rel_l2 = _metrics(ref[:25], out[:25])
    untouched = bool((out[25:] == 42).all() & (ref[25:] == 42).all())
    scratch_untouched = bool(maxima.isnan().all())
    print(
        f"draft mixed graph {max_abs=:.7g} {rel_l2=:.7g} "
        f"padded_untouched={untouched} {scratch_untouched=}"
    )
    return scratch_untouched and untouched and max_abs < ABS_LIMIT


def _tree_paths():
    ancestors = [[0]]
    for row in range(1, 16):
        ancestors.append([*ancestors[(row - 1) // 2], row])
    paths = [[len(path) - 1, *path, *([16] * (16 - len(path)))] for path in ancestors]
    return _int(paths), ancestors


def _swa_case(k, v):
    q = _rand((16, Q_HEADS, HEAD_SIZE))
    lengths = _int([SWA_LEN])
    paths, ancestors = _tree_paths()
    row_out, shared_out = torch.empty_like(q), torch.empty_like(q)

    def row(table):
        row_attention(
            q, k, v, lengths, table, row_out, SCALE, WINDOW - 1, 0.0, None, paths
        )

    def flydsl(table):
        shared.gfx950_shared_kv_attention(
            q, k, v, lengths, table, shared_out, SCALE, window=WINDOW - 1, paths=paths
        )

    return q, ancestors, row_out, shared_out, row, flydsl


def _swa_exactness(q, ancestors, tree_out, k, v, table):
    # Use a separate copy of the first table's pages. Pack each ancestor path
    # contiguously at the same logical positions read by the tree kernel.
    pages = table.size(1)
    packed = torch.cat((k[:pages], v[:pages]), dim=-1).transpose(1, 2).contiguous()
    chain_k, chain_v = packed.transpose(1, 2).split(HEAD_SIZE, dim=-1)
    prefix = SWA_LEN - q.size(0)
    ar_out = torch.empty_like(q)
    chain_out = torch.empty_like(q)
    chain_full = torch.empty_like(q)
    chain_q = torch.empty_like(q)
    chain_len = _int([SWA_LEN])
    for row, ancestors_row in enumerate(ancestors):
        indices = torch.tensor(ancestors_row, device="cuda")
        depth = len(ancestors_row) - 1
        for src, dst in ((k, chain_k), (v, chain_v)):
            for offset, physical in enumerate(ancestors_row):
                src_page, src_slot = divmod(prefix + physical, BLOCK)
                dst_page, dst_slot = divmod(prefix + offset, BLOCK)
                dst[dst_page, dst_slot].copy_(src[src_page, src_slot])
        chain_q[: depth + 1].copy_(q.index_select(0, indices))
        chain_q[depth + 1 :].zero_()
        ar_len = _int([prefix + depth + 1])
        shared.gfx950_shared_kv_attention(
            q[row : row + 1],
            chain_k,
            chain_v,
            ar_len,
            table,
            ar_out[row : row + 1],
            SCALE,
            window=WINDOW - 1,
        )
        shared.gfx950_shared_kv_attention(
            chain_q,
            chain_k,
            chain_v,
            chain_len,
            table,
            chain_full,
            SCALE,
            window=WINDOW - 1,
        )
        chain_out[row].copy_(chain_full[depth])

    ar_diff = _diff_bytes(ar_out, tree_out)
    chain_diff = _diff_bytes(chain_out, tree_out)
    print(
        f"swa bitwise parity ar_tree_diff_bytes={ar_diff} "
        f"chain_tree_diff_bytes={chain_diff}"
    )
    return ar_diff == chain_diff == 0


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=int, default=7, help="HIP graph replays per arm"
    )
    parser.add_argument(
        "--draft-only", action="store_true", help="skip gfx950-only SWA"
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if torch.version.hip is None or not torch.cuda.is_available() or not HAS_TRITON:
        parser.error("a ROCm-enabled PyTorch build and a visible AMD GPU are required")
    gpu = torch.cuda.get_device_properties(0)
    if not args.draft_only and not gpu.gcnArchName.startswith("gfx950"):
        parser.error("SWA requires gfx950. Use --draft-only on other chips.")
    os.environ.setdefault("VLLM_ROCM_GLIMMER_DFLASH_TRITON_3D_ATTN", "1")
    if not envs.VLLM_ROCM_GLIMMER_DFLASH_TRITON_3D_ATTN or envs.VLLM_BATCH_INVARIANT:
        parser.error("enable the DFlash 3D flag and disable batch invariance")
    print(
        f"gpu={gpu.name} arch={gpu.gcnArchName} "
        f"python={sys.version.split()[0]} dtype=bf16"
    )
    torch.manual_seed(0)
    tables_by_len = {length: _block_tables(length) for length in DRAFT_LENGTHS}
    swa_tables = _block_tables(SWA_LEN, window=WINDOW) if not args.draft_only else []
    needed = max(int(tables[-1][0, -1]) + 1 for tables in tables_by_len.values())
    if swa_tables:
        needed = max(needed, int(swa_tables[-1][0, -1]) + 1)
    k, v = _kv_cache(needed)
    cases = _draft_cases(k, v, tables_by_len)
    padded = _make_padded_case(k, v)

    print("warming Triton attention", flush=True)
    for _, _, arms, tables in cases:
        for launch in arms.values():
            launch(tables[0])
    for launch in padded[2].values():
        launch(padded[1])

    if swa_tables:
        print("warming FlyDSL SWA and row attention", flush=True)
        swa = _swa_case(k, v)
        shared.warm_up_gfx950_shared_kv_attention(
            torch.device("cuda"),
            page_sizes=(BLOCK,),
            windows=(WINDOW - 1,),
            m_list=(1, 16),
            tree_modes=(0, 1),
            include_direct=False,
        )
        swa[-2](swa_tables[0])
    torch.accelerator.synchronize()
    jit_monitor.activate(mode="error", verbose=True)
    if swa_tables and not jit_monitor._flydsl_hook_installed:
        raise RuntimeError("FlyDSL JIT monitor could not be installed")

    failed = not _check_padded_graph(*padded)
    for width, length, arms, tables in cases:
        for launch in arms.values():
            launch(tables[0])
        timing = width == 16 and length in DRAFT_LENGTHS
        base_us = _time(arms[0], tables, args.samples) if timing else None
        arms[0](tables[0])
        reference = arms[0].keywords["out"]
        for segments in SEGMENTS:
            candidate = arms[segments]
            candidate(tables[0])
            max_abs, rel_l2 = _metrics(reference, candidate.keywords["out"])
            failed |= not max_abs < ABS_LIMIT
            times = ""
            if base_us is not None:
                us = _time(candidate, tables, args.samples)
                times = (
                    f" 2d_us/call={base_us:.3f} 3d_us/call={us:.3f}"
                    f" saved_us/round={(base_us - us) * 5:.3f}"
                )
            print(
                f"draft q={width} kv={length} {segments=} "
                f"max_abs_diff={max_abs:.7g} {rel_l2=:.7g}{times}"
            )

    if swa_tables:
        q, ancestors, row_out, shared_out, row, flydsl = swa
        row(swa_tables[0])
        flydsl(swa_tables[0])
        max_abs, _ = _metrics(row_out, shared_out)
        diff_bytes = _diff_bytes(row_out, shared_out)
        failed |= not max_abs < ABS_LIMIT
        failed |= not _swa_exactness(q, ancestors, shared_out, k, v, swa_tables[0])
        base_us = _time(row, swa_tables, args.samples)
        us = _time(flydsl, swa_tables, args.samples)
        splits = shared.default_num_splits(1, KV_HEADS, has_window=True)
        print(
            f"swa q=16 kv={SWA_LEN} window={WINDOW} {splits=} {diff_bytes=} "
            f"max_abs_diff={max_abs:.7g} row_us/call={base_us:.3f} "
            f"shared_us/call={us:.3f} saved_us/round={(base_us - us) * 39:.3f}"
        )
    print("late_jit=0")
    if failed:
        raise SystemExit("Attention parity gate failed")


if __name__ == "__main__":
    main()
