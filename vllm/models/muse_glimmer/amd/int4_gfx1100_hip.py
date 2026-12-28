# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream-ordered launch binding for the experimental gfx1100 LDS kernel."""

import ctypes
from functools import cache

import torch


@cache
def _launch(path: str):
    func = ctypes.CDLL(path).glimmer_gfx1100_largem
    func.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    )
    func.restype = ctypes.c_int
    return func


def wmma(qx, xs, sums, weights, scales, offsets, *, path, tile, a16=False):
    m, k = qx.shape
    n = scales.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    status = _launch(path)(
        *(tensor.data_ptr() for tensor in (qx, xs, sums, weights, scales, offsets, out)),
        m, n, k, tile, int(a16), torch.cuda.current_stream(qx.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"Glimmer gfx1100 LDS WMMA launch failed: {status}")
    return out
