# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Glimmer BF16 parity and HIP graph replay. Run with python -m from repo root."""

import argparse
import json

import torch

from tests.models.muse_glimmer.bench_rdna_dflash_qkv import (
    EPS,
    capture,
    difference,
    stock,
    timings,
)
from vllm.models.muse_glimmer.common.kernels import apply_packed_gate, boundary_norm
from vllm.utils import jit_monitor
from vllm.v1.attention.ops.glimmer_batch_verify import _merge_prefix


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def eager_norm(x, weight, eps):
    a = x.float()
    inv = torch.rsqrt(a.square().mean(-1, True) + eps)
    return (a * inv * weight).bfloat16()


def norms(rows):
    x, r, mlp = rand(3, rows, 6656)
    first, post = rand(2, 6656)
    final = torch.randn(6656, device=x.device)

    rms_eps, post_eps = 1e-5, 1e-8

    def baseline():
        inp = eager_norm(x, first.float() + 1, rms_eps)
        state = r + eager_norm(mlp, post.float() + 1, post_eps)
        return inp, state, eager_norm(state, final, rms_eps)

    def fused():
        _, inp = boundary_norm(x, first, rms_eps)
        return inp, *boundary_norm(mlp, post, post_eps, r, final, rms_eps)

    return baseline, fused, {"first": 0, "state": 0, "final": 0}


def merge(rows):
    shape = (rows, 32, 32)
    partial = torch.randn(*shape, 128, device="cuda")
    stats = torch.randn(*shape, 2, device="cuda")
    stats[..., 1].abs_()
    counts = torch.arange(rows, device="cuda", dtype=torch.int32) % 33
    counts[0] = 32
    gate = rand(rows, 8704)[:, 4608:]
    old, new = rand(2, rows, 32, 128)

    def run(out, g):
        _merge_prefix[(rows * 32,)](
            partial,
            stats,
            counts,
            out,
            32,
            128,
            4096,
            128,
            32,
            Gate=g,
            GATE_STRIDE=g.stride(0) if g is not None else 0,
            num_warps=4,
        )

    def baseline():
        run(old, None)
        return (apply_packed_gate(old.flatten(1), gate, inplace=True),)

    def fused():
        run(new, gate)
        return (new.flatten(1),)

    return baseline, fused, {"gate": 0}


def drafter(rows, table, page_size):
    from vllm.models.muse_glimmer.amd import dflash_qknorm_rope_kv_flydsl as kernel

    x = rand(rows, 6144)
    qw, kw = rand(2, 128)
    pos = torch.arange(rows, device=x.device) + 4096
    blocks = rows // page_size + 2
    slots = torch.randperm(blocks * page_size, device=x.device)[:rows]
    slots[3::7] = -1
    kv = rand(blocks, page_size, 8, 256).transpose(1, 2)
    other = kv.clone()
    scale = torch.ones((), device=x.device)
    args = x, qw, kw, table, pos, slots
    kernel.warmup(qw, kw, table, 32, EPS)

    def baseline():
        q = stock(*args, kv, 32, scale)
        return q, kv[..., :128], kv[..., 128:]

    def fused():
        q = kernel.insert(*args, other, 32, EPS)
        return q, other[..., :128], other[..., 128:]

    return baseline, fused, {"q": 1, "k": 1, "v": 0}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 32, 64])
    parser.add_argument("--page-size", type=int, choices=(16, 32, 64), default=32)
    parser.add_argument("--boundary-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(355)
    print(torch.cuda.get_device_name(), torch.__version__, args, "us [stock, fused]")
    with torch.cuda.stream(torch.cuda.Stream()):
        phase = torch.arange(4096 + max(args.rows), device="cuda")[:, None] * (
            1e6 ** (-torch.arange(64, device="cuda") / 64.0)
        )
        table = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
        flush = torch.zeros(512 << 20, device="cuda", dtype=torch.uint8)
        cases = {}
        for rows in args.rows:
            cases[rows, "boundary"] = norms(rows)
            if not args.boundary_only:
                cases[rows, "merge"] = merge(rows)
                cases[rows, "draft"] = drafter(rows, table, args.page_size)
        for base, fused, _ in cases.values():
            base()
            fused()
        torch.accelerator.synchronize()
        jit_monitor.activate(mode="error", verbose=True)
        if not args.boundary_only and not jit_monitor._flydsl_hook_installed:
            raise RuntimeError("FlyDSL JIT monitor could not be installed")
        for (rows, name), (base, fused, limits) in cases.items():
            ga, expected = capture(base, 1)
            gb, actual = capture(fused, 1)
            diffs = {}
            for key, a, b in zip(limits, actual, expected, strict=True):
                diff = diffs[key] = difference(a, b)
                if diff["ulp"] > limits[key] or (not limits[key] and diff["bytes"]):
                    raise AssertionError((rows, name, key, diff))
            cold = timings((ga, gb), flush, 1)
            warm = timings((capture(base, 16)[0], capture(fused, 16)[0]), None, 16)
            print(
                json.dumps(
                    dict(rows=rows, op=name, diff=diffs, cold_us=cold, warm_us=warm)
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
