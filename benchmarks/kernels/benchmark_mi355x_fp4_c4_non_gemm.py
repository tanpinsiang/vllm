# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-cache HIP graph comparison of Glimmer's two sandwich norms."""

import math
import statistics
from functools import partial
from unittest.mock import patch

import torch

from vllm.models.muse_glimmer.amd import sandwich_mxfp4_v2_flydsl as sw
from vllm.models.muse_glimmer.common.kernels import (
    _sandwich_norm_kernel,
    fused_sandwich_norm,
)

_WIDTH = 6656
_CALLS = 52


def _inputs(rows):
    rounds = math.ceil(512 * 2**20 / (_CALLS * rows * _WIDTH * 4))
    count = rounds * _CALLS
    x, residual = torch.randn(
        2, count, rows, _WIDTH, dtype=torch.bfloat16, device="cuda"
    )
    post, pre = torch.randn(2, count, _WIDTH, dtype=torch.bfloat16, device="cuda")
    post.mul_(0.25)
    pre.mul_(0.25)
    x[0, 0].zero_()
    return list(zip(x, residual, post, pre, strict=True))


def _outputs(fn, inputs, scales):
    result = []
    for i, args in enumerate(inputs):
        kwargs = {} if scales is None else {"out_scales_buf": scales[i]}
        result.extend(fn(*args, 1e-6, 1e-6, **kwargs))
    return result


def _bytes(outputs):
    return torch.cat([t.view(torch.uint8).flatten() for t in outputs])


def _check(ref, got):
    diff = int((_bytes(ref) != _bytes(got)).sum().item())

    # Relative error is meaningful for the BF16 outputs only. Compare all
    # packed FP4 bytes and shuffled scales, including sentinel padding, above.
    def bf16(out):
        return torch.cat(
            [t.flatten() for t in out if t.dtype == torch.bfloat16]
        ).float()

    a, b = bf16(ref), bf16(got)
    rel = ((a - b).norm() / a.norm()).item()
    if diff or rel != 0:
        raise AssertionError(f"{diff=} {rel=}")
    return diff, rel


def _time(graph, rounds):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(10):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / (10 * rounds)


def _pair(inputs, quantize):
    import flydsl.compiler as flyc

    if quantize:
        incumbent = sw.sandwich_norm_mxfp4_v2_flydsl
        candidate = partial(incumbent, decode=True)
        scales = torch.full(
            (len(inputs), 256, 208), 0xA5, device="cuda", dtype=torch.uint8
        )
        buffers = (scales, scales.clone())
    else:
        incumbent, candidate = fused_sandwich_norm, sw.decode_norm
        buffers = (None, None)

    arms = (incumbent, candidate)
    eager = [_outputs(fn, inputs[:1], buf) for fn, buf in zip(arms, buffers)]
    diff, rel = _check(*eager)
    graphs = [torch.cuda.CUDAGraph() for _ in arms]
    outputs = []
    with (
        patch.object(flyc, "compile", wraps=flyc.compile) as fly_jit,
        patch.object(
            _sandwich_norm_kernel, "compile", wraps=_sandwich_norm_kernel.compile
        ) as triton_jit,
    ):
        for graph, fn, buf in zip(graphs, arms, buffers):
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                outputs.append(_outputs(fn, inputs, buf))
        for graph in graphs:
            graph.replay()
        reference = _bytes(outputs[0])
        for _ in range(50):
            for graph, out in zip(graphs, outputs):
                graph.replay()
                if not torch.equal(reference, _bytes(out)):
                    raise AssertionError("HIP graph replay differs from incumbent")

        rounds = len(inputs) // _CALLS
        times = [[], []]
        for i in range(10):
            for j in (i % 2, 1 - i % 2):
                times[j].append(_time(graphs[j], rounds))
        late_jit = fly_jit.call_count + triton_jit.call_count
        if late_jit:
            raise AssertionError(f"{late_jit=}")
    old, new = map(statistics.median, times)
    print(
        f"{'MXFP4' if quantize else 'BF16'} diff_bytes={diff} rel_l2={rel} "
        f"graph=50/50 late_jit={late_jit} incumbent_ms={old:.5f} "
        f"candidate_ms={new:.5f} saved_ms={old - new:.5f}",
        flush=True,
    )
    return old - new


@torch.inference_mode()
def main():
    props = torch.cuda.get_device_properties(0)
    if not torch.version.hip or props.gcnArchName.split(":")[0] != "gfx950":
        raise RuntimeError("requires gfx950")
    print(props, torch.__version__, torch.version.hip, "preload", sw.preload_enabled())
    torch.manual_seed(1024)
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows in (16, 32, 48, 64):
            inputs = _inputs(rows)
            mib = len(inputs) * rows * _WIDTH * 4 / 2**20
            print(f"M={rows} calls/round={_CALLS} input_ring_MiB={mib:.1f}")
            bf = _pair(inputs, False)
            mx = _pair(inputs, True)
            print(f"M={rows} saved_ms_52_mx_51_bf={mx + bf * 51 / 52:.5f}")


if __name__ == "__main__":
    main()
