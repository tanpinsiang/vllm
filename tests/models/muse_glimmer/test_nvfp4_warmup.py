# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only: the NVFP4 linear warmup compiles every kernel variant that serving
can pick. The kernels are replaced by recorders over meta tensors."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.muse_glimmer.amd import nvfp4

pytestmark = pytest.mark.cpu_test

# (outputs, inputs) of the released target and assistant at one GPU.
SHAPES = {
    "qkv_and_gate": (8704, 6656),
    "o_proj": (6656, 4096),
    "gate_up_proj": (39936, 6656),
    "down_proj": (6656, 19968),
    "lm_head": (202048, 6656),
    "draft_qkv": (6144, 6656),
    "draft_fc": (6656, 33280),
    # Two GPUs.
    "tp2_qkv": (2304, 6656),
    "tp2_o_proj": (6656, 2048),
    "tp2_gate_up_proj": (19968, 6656),
    "tp2_down_proj": (6656, 9984),
    "tp2_lm_head": (101024, 6656),
}
# Positional arguments that are not part of the compiled kernel (do_not_specialize).
ROW_ARGS = {"_gemm": 5, "_reduce": 3}


@pytest.fixture
def compiled(monkeypatch):
    keys: set[tuple] = set()

    class Recorder:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, _grid):
            def launch(*args, **kwargs):
                consts = tuple(
                    a
                    for i, a in enumerate(args)
                    if not isinstance(a, torch.Tensor) and i != ROW_ARGS.get(self.name)
                )
                keys.add((self.name, consts, tuple(sorted(kwargs.items()))))

            return launch

    for name in ("_gemv", "_unpack", "_gemm", "_reduce"):
        monkeypatch.setattr(nvfp4, name, Recorder(name))
    monkeypatch.setattr(
        torch, "mm", lambda x, w, out_dtype: x.new_empty((len(x), w.shape[1]))
    )
    monkeypatch.setattr(nvfp4.triton, "cdiv", lambda a, b: -(-a // b), raising=False)
    monkeypatch.setattr(
        nvfp4.triton,
        "next_power_of_2",
        lambda n: 1 << (n - 1).bit_length(),
        raising=False,
    )
    return keys


def _layer(shape):
    n, k = shape
    kernel = object.__new__(nvfp4._GlimmerNvFp4Kernel)
    return SimpleNamespace(
        quant_method=SimpleNamespace(kernel=kernel),
        weight=torch.empty(n, k // 2, dtype=torch.uint8, device="meta"),
        weight_scale=torch.empty(n, k // 16, dtype=torch.uint8, device="meta"),
        weight_global_scale=torch.empty(1, device="meta"),
    )


def _serve(layer, rows):
    x = torch.empty(
        rows, 2 * layer.weight.shape[1], dtype=torch.bfloat16, device="meta"
    )
    nvfp4._linear(x, layer.weight, layer.weight_scale, layer.weight_global_scale)


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("max_rows", [100, 300, 8192])
def test_warmup_covers_every_row_count(compiled, shape, max_rows):
    layer = _layer(shape)
    assert nvfp4.warmup_nvfp4_linears([layer, layer], max_rows) == 1
    warmed = set(compiled)
    assert warmed
    for rows in range(1, min(max_rows, 512) + 1):
        compiled.clear()
        _serve(layer, rows)
        assert compiled <= warmed, f"{rows} rows compile {compiled - warmed}"


def test_warmup_skips_other_layers(compiled):
    other = SimpleNamespace(quant_method=SimpleNamespace(kernel=object()))
    assert nvfp4.warmup_nvfp4_linears([other, torch.nn.Identity()], 8192) == 0
    assert not compiled
