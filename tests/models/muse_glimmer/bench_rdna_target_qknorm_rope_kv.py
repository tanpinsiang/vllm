# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-card HIP graph parity and latency for both target TP shard sizes."""

import json
import time

import torch

from tests.models.muse_glimmer.bench_rdna_dflash_qkv import capture, difference, timings
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.muse_glimmer.amd import target_qknorm_rope_kv_flydsl as fused
from vllm.models.muse_glimmer.common.kernels import fused_weightless_qk_norm_rope
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)

ROWS = (1, 16, 32, 64)
EPS = 1e-5
Q_SCALE = 3.87


def stock(x, pos, rope, hq, slots, kv, scale):
    hk = hq // 16
    q, k = fused_weightless_qk_norm_rope(x, pos, rope, hq, hk, EPS, Q_SCALE)
    v = x[:, -hk * 128 :]
    kc, vc = kv.transpose(1, 2).chunk(2, -1)
    triton_reshape_and_cache_flash(
        k.view(-1, hk, 128), v.view(-1, hk, 128), kc, vc, slots, "auto", scale, scale
    )
    return q


def run(m, hq, rope, flush):
    hk = hq // 16
    packed = torch.randn(m, 2 * (hq + hk) * 128, device="cuda", dtype=torch.bfloat16)
    x, gate = packed.split([(hq + 2 * hk) * 128, hq * 128], dim=-1)
    gate_before = gate.clone()
    ids = torch.arange(m, device="cuda")
    pos = ids + 1024
    pages = torch.randperm(9, device="cuda")
    slots = pages[ids // 16] * 16 + ids % 16
    scale = torch.ones((), device="cuda")
    kv = packed.new_full((9, hk, 16, 256), 19)
    layer = torch.nn.Module()
    layer.register_buffer("kv_cache", kv.clone())
    ctx = ForwardContext({"target": layer}, {"target": None}, {"target": slots})

    def baseline():
        return stock(x, pos, rope, hq, slots, kv, scale)

    def merged():
        return torch.ops.vllm.glimmer_rdna_target_qk_cache(
            x, pos, rope, hq, hk, EPS, Q_SCALE, "target"
        )

    with override_forward_context(ctx):
        baseline()
        merged()
        ga, qa = capture(baseline, 1)
        gb, qb = capture(merged, 1)
        for i in range(8):
            x.normal_()
            pos.add_(1)
            slots.copy_(pages[(ids // 16 + i) % 9] * 16 + ids % 16)
            slots[i % 5 :: 5] = -1
            kv.fill_(19)
            layer.kv_cache.fill_(19)
            ga.replay()
            gb.replay()
            for name, got, want in (("q", qb, qa), ("kv", layer.kv_cache, kv)):
                diff = difference(got, want)
                if diff["bytes"] or diff["ulp"]:
                    raise AssertionError((hq, m, rope is not None, i, name, diff))
        assert torch.equal(gate, gate_before)
        slots.copy_(pages[ids // 16] * 16 + ids % 16)
        cold = timings((ga, gb), flush, 1)
        warm = timings((capture(baseline, 32)[0], capture(merged, 32)[0]), None, 32)
    print(
        json.dumps(
            dict(
                tp=32 // hq,
                rows=m,
                has_rope=rope is not None,
                diff_bytes=0,
                max_ulp=0,
                cold_us=cold,
                warm_us=warm,
            )
        ),
        flush=True,
    )
    return warm


@torch.inference_mode()
def main():
    started = time.monotonic()
    torch.manual_seed(105)
    print(torch.cuda.get_device_name(), torch.__version__, "median us [stock, fused]")
    with torch.cuda.stream(torch.cuda.Stream()):
        freq = torch.arange(2048, device="cuda")[:, None] * (
            1e6 ** (-torch.arange(64, device="cuda") / 64.0)
        )
        table = torch.cat([freq.cos(), freq.sin()], dim=1).bfloat16()
        flush = torch.zeros(128 * 1024 * 1024, device="cuda", dtype=torch.uint8)
        for hq in (32, 16):
            fused.warmup(table.device, hq, EPS, Q_SCALE)
            warmed = set(fused._compiled)
            for m in ROWS:
                swa = run(m, hq, table, flush)
                full = run(m, hq, None, flush)
                assert set(fused._compiled) == warmed, "late FlyDSL compilation"
                estimate = [39 * a + 13 * b for a, b in zip(swa, full)]
                print(f"tp={32 // hq} M={m} estimated 52-layer warm us {estimate}")
    print("PASS", "seconds", time.monotonic() - started)


if __name__ == "__main__":
    main()
