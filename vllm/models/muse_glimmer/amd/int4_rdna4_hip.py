# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream-ordered launches for the optional gfx1201 Glimmer extension."""

from ctypes import CDLL, c_int, c_void_p
from functools import cache
from pathlib import Path

import torch

_DRAFTER_SHAPES = {
    (6144, 6656),
    (6656, 4096),
    (39936, 6656),
    (6656, 19968),
    (6656, 33280),
    (10240, 6656),
    (3072, 6656),
    (6656, 2048),
    (19968, 6656),
    (6656, 9984),
    (3328, 33280),
    (5120, 6656),
}


@cache
def _library():
    path = Path(__file__).with_name("rdna4_hip_largem.so")
    lib = CDLL(str(path))
    lib.g109_target.argtypes = [c_void_p] * 7 + [c_int] * 5 + [c_void_p]
    lib.g109_draft.argtypes = [c_void_p] * 5 + [c_int] * 4 + [c_void_p]
    return lib


def w4a8(qx, xs, sx, qw, ws, offset, segment):
    m, k = qx.shape
    n = ws.shape[0]
    if (n, k) not in ((202048, 6656), (101024, 6656)) or not 512 <= m <= 2048:
        return None
    if not qx.is_contiguous() or qx.data_ptr() % 16:
        return None
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    status = _library().g109_target(
        *(a.data_ptr() for a in (qx, xs, sx, qw, ws, offset, out)),
        m,
        n,
        k,
        segment,
        9,
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"gfx1201 Glimmer W4A8 launch failed ({status})")
    return out


def w4a16(x, qw, ws, offset):
    m, k = x.shape
    n = ws.shape[0]
    if m < 32 or (n, k) not in _DRAFTER_SHAPES:
        return None
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    variant = 5 if m <= 32 else 3 if m <= 96 else 7
    out = x.new_empty((m, n))
    status = _library().g109_draft(
        *(a.data_ptr() for a in (x, qw, ws, offset, out)),
        m,
        n,
        k,
        variant,
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"gfx1201 Glimmer W4A16 launch failed ({status})")
    return out
