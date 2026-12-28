# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged BF16/FP16 reference attention and transactional tree KV compaction."""

import torch

from .tree import DeviceDraftTree, DraftTree


def visibility(
    tree: DraftTree | DeviceDraftTree, context: int, window: int, device, first: int = 0
) -> torch.Tensor:
    """Ancestors are indexed by physical row, while the window follows depth."""
    width = len(tree.tokens)
    rows = torch.arange(width, device=device)
    depths = torch.as_tensor(tree.depths, device=device)
    bits = torch.as_tensor(tree.ancestors, dtype=torch.long, device=device)
    mask = (bits[:, None] & (1 << rows)) != 0
    earlier = torch.ones((width, context - first), dtype=torch.bool, device=device)
    if window:
        earlier &= torch.arange(first, context, device=device)[None, :] >= (
            context + depths[:, None] - window + 1
        )
        mask &= depths[None, :] >= depths[:, None] - window + 1
    return torch.cat((earlier, mask), dim=1)


def paged_rows(pages: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
    page_size = pages.shape[1]
    return pages[slot_ids // page_size, slot_ids % page_size]


def tree_attention(
    query: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    block_table: torch.Tensor,
    context: int,
    tree: DraftTree | DeviceDraftTree,
    scale: float,
    window: int = 0,
) -> torch.Tensor:
    """Reference for backends exposing logical [page, token, KV head, dim] views."""
    first = max(0, context - window + 1) if window else 0
    offsets = torch.arange(first, context + len(tree.tokens), device=query.device)
    block_size = key_pages.shape[1]
    blocks = block_table[offsets // block_size].long()
    slots = blocks * block_size + offsets % block_size
    key = paged_rows(key_pages, slots)
    value = paged_rows(value_pages, slots)
    mask = visibility(tree, context, window, query.device, first)
    grouped = query.unflatten(1, (key.shape[1], -1)).float()
    scores = torch.einsum("qhgd,khd->hgqk", grouped, key.float()) * scale
    probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    out = torch.einsum("hgqk,khd->qhgd", probs, value.float())
    return out.flatten(1, 2).to(query.dtype)


def compact_paged_rows(
    pages: torch.Tensor, tree_slots: torch.Tensor, accepted_rows: torch.Tensor
) -> None:
    """Gather before writing, so a destination can alias a source safely."""
    if pages.ndim == 4 and _can_compact_gfx950(pages, accepted_rows):
        from .tree_gfx950 import compact

        compact(pages, tree_slots, accepted_rows)
        return
    block_size = pages.shape[1]
    destination = tree_slots[: accepted_rows.numel()]
    source = tree_slots.index_select(0, accepted_rows)
    retained = paged_rows(pages, source)
    pages[destination // block_size, destination % block_size] = retained


def compact_hidden_rows(hidden: torch.Tensor, accepted_rows: torch.Tensor) -> None:
    if hidden.ndim == 2 and _can_compact_gfx950(hidden, accepted_rows):
        from .tree_gfx950 import compact

        compact(hidden, None, accepted_rows)
        return
    retained = hidden.index_select(0, accepted_rows)
    hidden[: retained.shape[0]].copy_(retained)


def _batched_global_rows(
    accepted_local_rows: torch.Tensor, num_reqs: int, rows_per_req: int
) -> torch.Tensor:
    """Convert per-request local `[B * R]` indices into global `[B * R]` indices."""
    total = num_reqs * rows_per_req
    offsets = (
        torch.arange(num_reqs, device=accepted_local_rows.device, dtype=torch.long)
        * rows_per_req
    ).repeat_interleave(rows_per_req)
    return accepted_local_rows[:total].long() + offsets


def compact_batched_paged_rows(
    pages: torch.Tensor,
    tree_slots: torch.Tensor,
    accepted_local_rows: torch.Tensor,
    num_reqs: int,
    rows_per_req: int,
) -> None:
    """Compact `B` disjoint segmented trees' paged KV rows safely."""
    total = num_reqs * rows_per_req
    global_rows = _batched_global_rows(accepted_local_rows, num_reqs, rows_per_req)
    destination = tree_slots[:total]
    source = tree_slots.index_select(0, global_rows)
    valid = (destination >= 0) & (source >= 0)
    if not bool(valid.any().item()):
        return
    dst_v = destination[valid]
    src_v = source[valid]
    block_size = pages.shape[1]
    retained = paged_rows(pages, src_v)
    pages[dst_v // block_size, dst_v % block_size] = retained


def compact_batched_hidden_rows(
    hidden: torch.Tensor,
    accepted_local_rows: torch.Tensor,
    num_reqs: int,
    rows_per_req: int,
) -> None:
    """Compact `B` disjoint segmented trees' hidden rows safely."""
    global_rows = _batched_global_rows(accepted_local_rows, num_reqs, rows_per_req)
    retained = hidden.index_select(0, global_rows)
    hidden[: retained.shape[0]].copy_(retained)


def _dynamic_global_rows(
    accepted_local_rows: torch.Tensor, row_seg_starts: torch.Tensor
) -> torch.Tensor:
    total = row_seg_starts.numel()
    return accepted_local_rows[:total].long() + row_seg_starts.long()


def compact_dynamic_paged_rows(
    pages: torch.Tensor,
    tree_slots: torch.Tensor,
    accepted_local_rows: torch.Tensor,
    row_seg_starts: torch.Tensor,
) -> None:
    """Compact `B` variable-length segmented trees' paged KV rows safely."""
    total = row_seg_starts.numel()
    global_rows = _dynamic_global_rows(accepted_local_rows, row_seg_starts)
    destination = tree_slots[:total]
    source = tree_slots.index_select(0, global_rows)
    valid = (destination >= 0) & (source >= 0)
    if not bool(valid.any().item()):
        return
    dst_v = destination[valid]
    src_v = source[valid]
    block_size = pages.shape[1]
    retained = paged_rows(pages, src_v)
    pages[dst_v // block_size, dst_v % block_size] = retained


def compact_dynamic_hidden_rows(
    hidden: torch.Tensor,
    accepted_local_rows: torch.Tensor,
    row_seg_starts: torch.Tensor,
) -> None:
    """Compact `B` variable-length segmented trees' hidden rows safely."""
    global_rows = _dynamic_global_rows(accepted_local_rows, row_seg_starts)
    retained = hidden.index_select(0, global_rows)
    hidden[: retained.shape[0]].copy_(retained)


def _can_compact_gfx950(data: torch.Tensor, accepted_rows: torch.Tensor) -> bool:
    if data.is_cuda and accepted_rows.numel() == 16 and torch.version.hip is not None:
        from vllm.platforms.rocm import _ON_GFX950

        return _ON_GFX950
    return False
