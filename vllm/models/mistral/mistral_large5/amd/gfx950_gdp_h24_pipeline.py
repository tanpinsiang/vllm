# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Striped gfx950 GDP prefill for one 8K TP1 sequence.

Stage A (chunk preparation) runs in stripes on an auxiliary stream. Stage B
(the serial scan) runs one launch per stripe on the current stream, after that
stripe's preparation. The FP32 state is carried through the sequence's own
slot; only the last stripe writes the real convolution state.
"""

import flydsl.expr as fx
import torch

from . import gfx950_gdp_fused as pf6

_TOKENS = 8192
_HEADS = 24
_CHUNKS = _TOKENS * pf6._U // pf6._BT  # 384
STRIPES = 8


class _Plan:
    def __init__(self, device: torch.device, stripes: int):
        per = _CHUNKS // stripes
        bounds = [i * per for i in range(stripes + 1)]
        self.stripes = list(zip(bounds[:-1], bounds[1:]))
        self.aux = torch.cuda.Stream(device)
        self.start = torch.cuda.Event()
        self.ready = [torch.cuda.Event() for _ in self.stripes]
        # Per stripe: step_starts [64a, 64b] (plus the sequence's base step,
        # added on the device) and chunk_offsets [a, b].
        self.step_offs = torch.tensor(
            [[a * pf6._BT, b * pf6._BT] for a, b in self.stripes],
            dtype=torch.int32,
            device=device,
        )
        self.steps = torch.empty_like(self.step_offs)
        self.chunk_offs = torch.tensor(self.stripes, dtype=torch.int32, device=device)
        self.has_state = torch.ones(1, dtype=torch.uint8, device=device)
        self.conv_scratch: dict[tuple, torch.Tensor] = {}

    def scratch(self, conv_state: torch.Tensor) -> torch.Tensor:
        key = (conv_state.shape[1:], conv_state.stride())
        buf = self.conv_scratch.get(key)
        if buf is None:
            buf = torch.empty_like(conv_state[:1])
            self.conv_scratch[key] = buf
        return buf


_PLANS: dict[tuple[int, int], _Plan] = {}


def _plan(device: torch.device, stripes: int) -> _Plan:
    key = (device.index, stripes)
    if key not in _PLANS:
        _PLANS[key] = _Plan(device, stripes)
    return _PLANS[key]


def gdp_prefill_h24_pipeline(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    prefill_slots: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    output: torch.Tensor,
    step_starts: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets: torch.Tensor,
    eps: float = 1e-6,
    stripes: int = STRIPES,
) -> torch.Tensor:
    """Same contract and bytes as `gdp_prefill_fused_gfx950`."""
    if not (
        mixed_qkv.is_cuda
        and mixed_qkv.shape[0] == _TOKENS
        and g.shape[1] == _HEADS
        and query_start_loc.numel() == 2
        and chunk_indices.shape[0] == _CHUNKS
        and _CHUNKS % stripes == 0
        and (_CHUNKS // stripes) % 6 == 0
    ):
        return pf6.gdp_prefill_fused_gfx950(
            mixed_qkv, conv_weight, conv_state, g, beta, ssm_state,
            prefill_slots, has_initial_state, query_start_loc, output,
            step_starts, chunk_indices, chunk_offsets, eps,
        )  # fmt: skip
    p = _plan(mixed_qkv.device, stripes)
    slots = prefill_slots.to(torch.int64)
    first_state = has_initial_state.view(torch.uint8).contiguous()
    cu = step_starts.to(torch.int32)
    ci = chunk_indices.to(torch.int32)
    ws = pf6._get_workspace(mixed_qkv.device, _CHUNKS, _HEADS)
    packet = _HEADS * pf6._PACKET_I32
    main = torch.cuda.current_stream(mixed_qkv.device)
    scratch = p.scratch(conv_state)

    # The auxiliary stream starts after all prior work on the main stream,
    # including the previous call's scans that read the shared workspace.
    p.start.record(main)
    p.aux.wait_event(p.start)
    aux = fx.Stream(p.aux)
    with torch.cuda.stream(p.aux):
        torch.add(p.step_offs, cu[:1], out=p.steps)
    for (a, b), ready in zip(p.stripes, p.ready):
        pf6._launch_stage_a(
            mixed_qkv, conv_weight, conv_state, g, beta, slots, first_state,
            cu, ci[a:b], ws[a * packet :], eps, aux,
        )  # fmt: skip
        ready.record(p.aux)

    last = len(p.stripes) - 1
    for i, ready in enumerate(p.ready):
        main.wait_event(ready)
        cs = conv_state if i == last else scratch
        pf6._launch_stage_b(
            mixed_qkv, cs, ws, ssm_state, output, slots,
            first_state if i == 0 else p.has_state, p.steps[i],
            p.chunk_offs[i], _HEADS, cs.stride(0) if i == last else 0,
            fx.Stream(main),
        )  # fmt: skip
    return output
