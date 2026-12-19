# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-order sparse FP8 MQA decode on CDNA4."""

from functools import cache
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.system_utils import set_env_var

logger = init_logger(__name__)


@cache
@set_env_var("PYTORCH_ROCM_ARCH", "gfx950")
def load_gfx950_mqa():
    try:
        from torch.utils.cpp_extension import load

        ext = load(
            name="vllm_sparse_mqa_gfx950",
            sources=[str(Path(__file__).with_suffix(".hip"))],
            extra_cuda_cflags=["-O3", "-fno-math-errno"],
        )
    except (OSError, RuntimeError, ImportError):
        logger.warning("Could not build gfx950 sparse MQA, using Triton", exc_info=True)
        return None
    logger.info("Using gfx950 HIP sparse MQA for FP8 decode")
    return ext.sparse_mqa_fp8_gfx950_fwd


def hip_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    *,
    topk_length: torch.Tensor,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kernel = load_gfx950_mqa()
    assert kernel is not None
    result = kernel(
        q, kv, indices, sm_scale, topk_length, out, num_compute_units(q.device.index)
    )
    return result[0], result[1], result[2]
