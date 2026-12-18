# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the RDNA FP8 prefill logits kernel against the existing fallback."""

import pytest
import torch

from vllm.platforms import current_platform


def _rdna_available() -> bool:
    if not (current_platform.is_rocm() and torch.cuda.is_available()):
        return False
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return arch in {"gfx1151", "gfx1201"}


pytestmark = pytest.mark.skipif(
    not _rdna_available(), reason="Requires gfx1151 or gfx1201"
)


@pytest.mark.parametrize(
    ("m", "n"),
    [(17, 4097), (1024, 4096), (256, 16384), (64, 65536), (32, 130000)],
)
def test_rdna_fp8_mqa_logits(m: int, n: int):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        fp8_mqa_logits_torch,
    )
    from vllm.v1.attention.ops.rocm_rdna_mqa_logits import (
        try_rdna_fp8_mqa_logits,
    )

    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    dtype = torch.float8_e4m3fn
    q = torch.randn(m, 4, 128, device=device).to(dtype)
    k = torch.randn(n, 128, device=device).to(dtype)
    scale = torch.rand(n, 1, device=device)
    weights = torch.randn(m, 4, device=device)
    lo = torch.arange(m, device=device, dtype=torch.int32).remainder(17)
    hi = torch.arange(n - m + 1, n + 1, device=device, dtype=torch.int32)

    expected = fp8_mqa_logits_torch(q, (k, scale), weights, lo, hi)
    actual = try_rdna_fp8_mqa_logits(q, (k, scale), weights, lo, hi)
    assert actual is not None
    assert torch.equal(torch.isfinite(actual), torch.isfinite(expected))
    valid = torch.isfinite(expected)
    torch.testing.assert_close(actual[valid], expected[valid], rtol=1e-5, atol=1e-4)
    expected_topk = expected.topk(2048, dim=-1)
    actual_topk = actual.topk(2048, dim=-1)
    # Equal scores at the cutoff can have different valid top-k indices.
    # Compare the selected reference scores exactly, allowing tied indices.
    selected_scores = (
        expected.gather(-1, actual_topk.indices).sort(dim=-1, descending=True).values
    )
    assert torch.equal(selected_scores, expected_topk.values)

    # Different head counts must retain the existing fallback.
    assert try_rdna_fp8_mqa_logits(q[:, :2], (k, scale), weights[:, :2], lo, hi) is None
