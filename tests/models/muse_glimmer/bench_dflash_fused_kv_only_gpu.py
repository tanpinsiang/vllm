# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MI355X DFlash2 projection ABBA benchmark on already normalized BF16 states."""

import argparse
import os
from statistics import mean

import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.models.muse_glimmer.amd import nvfp4

ROWS = (1, 16, 32, 48, 49, 64, 65, 200, 256, 384, 1024, 2048, 8192, 10416)
SWITCH = "VLLM_ROCM_GLIMMER_DFLASH_FUSED_KV_ONLY"


@override_parallel_groups(SingleRankGroup())
def make_projs(device, k=6656, head_dim=128, scale=1.0):
    quant = nvfp4._GlimmerAssistantConfig("W4A16_NVFP4", True)
    projs = []
    for i in range(5):
        with torch.device(device):
            p = QKVParallelLinear(
                k,
                head_dim,
                32,
                8,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=quant,
                disable_tp=True,
                prefix=f"layers.{i}.self_attn.qkv_proj",
            )
        p.weight.random_(256)
        p.weight_scale.view(torch.uint8).random_(0x20, 0x50)
        # Different maxima, including layers where Q sets the KV scale.
        scales = p.weight_scale_2.new_tensor([0.00137, 0.00083, 0.00101])
        p.weight_scale_2.copy_(scales.roll(i) * ((i + 1) * scale))
        p.input_scale.copy_(scales.flip(0) * (i + 2))
        p.quant_method.process_weights_after_loading(p)
        projs.append(p)
    return projs


def incumbent(projs, x):
    return torch.stack(
        [p(x)[0][:, p.logical_widths[0] :] for p in projs], dim=1
    ).flatten(1)


def jit_count():
    from vllm.models.muse_glimmer.amd import (
        nvfp4_m16_v4_flydsl as v4,
    )
    from vllm.models.muse_glimmer.amd import (
        nvfp4_midm_flydsl as mid,
    )
    from vllm.models.muse_glimmer.amd import (
        nvfp4_v2_flydsl as v2,
    )
    from vllm.models.muse_glimmer.amd import (
        nvfp4_v3_flydsl as v3,
    )

    builders = (
        mid._build_s2_gemm,
        mid._build_pp8_gemm,
        mid.build_nvfp4_midm_reduce,
        v2.build_nvfp4_v2_kernel,
        v2.build_nvfp4_v2_reduce,
        v3.build_nvfp4_v3_gemm,
        v3.build_nvfp4_v3_fused_sk_gemm,
        v3.build_nvfp4_v3_reduce,
        v4.build_nvfp4_m16_v4_gemm,
    )
    kernels = (nvfp4._unpack, nvfp4._gemv, nvfp4._gemm, nvfp4._reduce)
    return sum(f.cache_info().misses for f in builders) + sum(
        len(cache[0]) for f in kernels for cache in f.device_caches.values()
    )


def time_us(graph, repeats, slots):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (repeats * slots)


def measure(ring, m, repeats):
    x = torch.randn(m, 6656, device="cuda", dtype=torch.bfloat16)

    def run(arm):
        return [incumbent(projs, x) if arm == "A" else kv(x) for projs, kv in ring]

    for arm in "AB":
        run(arm)
    reference = run("A")
    candidate = run("B")
    diff = (
        torch.stack(
            [
                (a.float() - b.float()).abs().max()
                for a, b in zip(reference, candidate, strict=True)
            ]
        )
        .max()
        .item()
    )
    if diff != 0:
        print(f"M={m} max_abs_diff={diff} FAILED eager parity", flush=True)
        return False
    before = jit_count()
    graphs = {}
    for arm in "AB":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = run(arm)
        for _ in range(2):
            graph.replay()
            for expected, actual in zip(reference, outputs, strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        graphs[arm] = graph, outputs
    samples = [time_us(graphs[arm][0], repeats, len(ring)) for arm in "ABBA"]
    a, b = mean((samples[0], samples[3])), mean(samples[1:3])
    # Replay a captured projection after replacing both rows and layer scales.
    if m in (16, 200, 384):
        projs, kv = ring[0]
        kv.refill(ring[1][0])
        graphs["B"][0].replay()
        torch.testing.assert_close(graphs["B"][1][0], reference[1], atol=0, rtol=0)
        kv.refill(projs)
    late = jit_count() - before
    print(
        f"M={m} max_abs_diff=0 late_jit={late} ABBA_us={samples} "
        f"A={a:.2f} B={b:.2f} us/call speedup={a / b:.3f}x",
        flush=True,
    )
    return late == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rows", type=int, nargs="+", default=ROWS)
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("requires a ROCm MI355X")
    props = torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith("gfx950"):
        parser.error(f"requires gfx950, got {props.gcnArchName}")
    print(props, torch.__version__, torch.version.hip)
    print(
        {
            k: v
            for k, v in os.environ.items()
            if k.startswith("VLLM_ROCM_GLIMMER") and ("NVFP4" in k or k == SWITCH)
        }
    )
    torch.manual_seed(42)
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        # Eight independent KV weight sets exceed 256 MiB even in packed form.
        ring = []
        for slot in range(8):
            projs = make_projs("cuda", scale=1 + slot / 10)
            kv = nvfp4.DFlashKVProjection.create(projs, [4096] * 5)
            assert kv is not None, f"set {SWITCH}=1"
            if kv._fused_kv_weight is not None:
                for p, rows in zip(projs, kv._fused_kv_weight.chunk(5), strict=True):
                    assert torch.equal(rows, p._glimmer_bf16_weight[4096:])
            ring.append((projs, kv))
        nvfp4.warmup_nvfp4_linears([*ring[0][0], ring[0][1]], max(args.rows))
        failures = [m for m in args.rows if not measure(ring, m, args.repeats)]
        if failures:
            raise SystemExit(f"parity or late JIT failure at M={failures}")


if __name__ == "__main__":
    main()
