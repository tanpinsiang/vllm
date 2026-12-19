# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold HIP graph replay of the packed MXFP8 trunk on gfx1151.

Compare the integrated dispatch to both the panel path and the older
GEMV/expand path. Require identical decode output through 16 rows.
"""

import argparse
import math
from collections import defaultdict

import torch
from bench_rdna_mxfp8_linear import TRUNK, measure

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear.mxfp8 import rdna
from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import flydsl_gemv

TP2 = {
    (2560, 3072): 8,
    (3072, 2048): 36,
    (512, 3072): 8,
    (2048, 3072): 28,
    (6144, 3072): 4,
    (3072, 6144): 4,
}


def legacy(x, layer):
    w, s = layer.weight, layer.weight_scale
    if x.shape[0] <= 16:
        return flydsl_gemv(x, w, s)
    dense = torch.empty_like(w, dtype=torch.bfloat16)
    rdna._expand_weights[(w.numel() // rdna._BLOCK_K,)](
        w.view(torch.uint8), s, dense, rdna._BLOCK_K
    )
    return torch.nn.functional.linear(x, dense)


def joint(x, layer, panels):
    m = x.shape[0]
    if panels and hasattr(layer, "panel_weight") and 8 <= m <= 48:
        return rdna.rdna_gemv(x, layer.panel_weight, layer.panel_scale, panel=True)
    if m <= 16 or rdna._use_skinny_gemm(m, *layer.weight.shape, head=False):
        return rdna.rdna_gemv(x, layer.weight, layer.weight_scale)
    return legacy(x, layer)


def benchmark(n, k, rows, repeats):
    count = math.ceil((256 << 20) / (n * k * 33 / 32))
    kernel = rdna.RdnaMxfp8LinearKernel(rdna.Mxfp8LinearLayerConfig((n, k)))
    layers = []
    for _ in range(count):
        layer = torch.nn.Module()
        q = torch.randint(256, (n, k), device="cuda", dtype=torch.uint8)
        q.masked_fill_((q & 127) == 127, 0)
        s = torch.randint(115, 130, (n, k // 32), device="cuda", dtype=torch.uint8)
        layer.weight = torch.nn.Parameter(
            q.view(torch.float8_e4m3fn), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
        kernel.process_weights_after_loading(layer)
        layers.append(layer)

    panel = n < 12288 and hasattr(layer, "panel_weight")
    verified = rdna._WMMA_ROWS.get((q.device, n, k, None, panel), set())
    assert verified == set(rdna._wmma_rows(n, k, panel)), (n, k, verified)
    print(
        f"{n}x{k} copies={count} verified={len(verified)} "
        f"panels={hasattr(layer, 'panel_weight')}"
    )
    x_all = torch.randn(48, k, device="cuda", dtype=torch.bfloat16)
    ref = kernel.apply_weights(layers[0], x_all)
    for m in rows:
        x = x_all[:m]
        variants = {
            "legacy": lambda i, x=x: legacy(x, layers[i]),
            "row": lambda i, x=x: joint(x, layers[i], False),
            "joint": lambda i, x=x: joint(x, layers[i], True),
            "dispatch": lambda i, x=x: kernel.apply_weights(layers[i], x),
        }
        outputs = {name: fn(0).view(torch.int16) for name, fn in variants.items()}
        actual = outputs["dispatch"]
        diff = (outputs["joint"] != actual).sum().item()
        if m in verified:
            assert torch.equal(actual, ref[:m].view(torch.int16)), (n, k, m)
        if m <= 16 or m not in verified:
            assert diff == 0, (n, k, m)
        ms = measure(variants, count, repeats)
        print(
            f"M={m} "
            + " ".join(f"{key}={t:.6f}" for key, t in ms.items())
            + f" diff={diff}"
        )
        yield m, ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        choices=range(1, 49),
        default=[8, 12, 16, 17, 24, 32, 48],
    )
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    torch.manual_seed(345)
    print(torch.cuda.get_device_name(), torch.__version__)
    totals = defaultdict(lambda: defaultdict(float))
    config = VllmConfig(additional_config={"rdna_mxfp8_panels": True})
    with set_current_vllm_config(config), torch.cuda.stream(torch.cuda.Stream()):
        for shape in dict.fromkeys([*TRUNK, *TP2]):
            for m, ms in benchmark(*shape, args.rows, args.repeats):
                for tp, calls in enumerate((TRUNK, TP2), 1):
                    for name, t in ms.items():
                        totals[tp, m][name] += t * calls.get(shape, 0)
    for (tp, m), ms in sorted(totals.items()):
        print(f"TP{tp} M={m} " + " ".join(f"{key}={t:.4f}" for key, t in ms.items()))


if __name__ == "__main__":
    main()
