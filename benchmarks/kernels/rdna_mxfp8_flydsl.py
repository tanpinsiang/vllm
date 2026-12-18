# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL comparison for the gfx1151 MXFP8 and output head benchmark."""

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
    flydsl_gemv as _flydsl_gemv,
)


def flydsl_gemv(x, w, s, bias=None):
    out = _flydsl_gemv(x, w, s, bias)
    assert out is not None
    return out
