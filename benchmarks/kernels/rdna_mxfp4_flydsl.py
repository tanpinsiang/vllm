# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL comparison kernel for the gfx1151 Nano projection benchmark."""

from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4_flydsl import (
    flydsl_decode_matmul,
)


def launch(a, w, s, out, ids, weights, down, clamp: float = 16.0):
    assert flydsl_decode_matmul(a, w, s, out, ids, weights, clamp, down)
