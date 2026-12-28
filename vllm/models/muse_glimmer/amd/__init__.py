# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def supports_rdna_qk_cache_page_size(kv_cache: torch.Tensor) -> bool:
    # Profiling before cache binding performs no KV writes.
    return kv_cache.numel() == 0 or (
        kv_cache.ndim == 4 and kv_cache.shape[2] in (16, 32, 64)
    )
