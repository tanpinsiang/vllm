# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preload FlyDSL kernel arguments into SGPRs on gfx950.

FlyDSL applies `llvm_options` when a launcher compiles, so the hints belong on
the `@flyc.jit` launcher. Around the kernel declaration they have no effect.
gfx11 and gfx12.0 have no preload hardware and ignore the option.
"""

import inspect

from vllm import envs

# Optional override for unit tests; when None, read VLLM_ROCM_GLIMMER_KARG_PRELOAD.
ENABLED: bool | None = None
# 16 user SGPRs less the kernarg pointer: the first 14 argument dwords fit.
OPTIONS = {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}


def enabled() -> bool:
    if ENABLED is not None:
        return ENABLED
    return envs.VLLM_ROCM_GLIMMER_KARG_PRELOAD


def preload_kernargs(launch, *, force: bool | None = None):
    """Decorates a `@flyc.jit` launcher; merges into any existing `llvm_options`."""
    if enabled() if force is None else force:
        options = {**OPTIONS, **launch.compile_hints.get("llvm_options", {})}
        launch.compile_hints["llvm_options"] = options
    return launch


def kernargs_first(*names, force: bool | None = None):
    """Decorates a `@flyc.kernel` function: the launch passes `names` first.

    Only 14 dwords are preloaded, and a wave that needs any other argument
    waits for a scalar load. Name what the first data loads need; outputs can
    come last. Launch the kernel with keyword arguments.
    """

    def order(func):
        if enabled() if force is None else force:
            sig = inspect.signature(func)
            rest = dict(sig.parameters)
            first = [rest.pop(name) for name in names]
            func.__signature__ = sig.replace(parameters=[*first, *rest.values()])
        return func

    return order
