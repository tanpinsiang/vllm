# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 implementation for AMD CDNA4 and RDNA."""

from vllm.platforms import current_platform


def is_rdna() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx115x, on_gfx1100, on_rdna4

    return on_gfx1100() or on_gfx115x() or on_rdna4()


def verify_device() -> None:
    if not current_platform.is_rocm():
        raise NotImplementedError("AMD Mistral Large 5 requires ROCm")
    from vllm.platforms.rocm import on_gfx950

    if not (on_gfx950() or is_rdna()):
        raise NotImplementedError(
            "Mistral Large 5 on ROCm requires gfx950, gfx1100, gfx115x or gfx120x."
        )
