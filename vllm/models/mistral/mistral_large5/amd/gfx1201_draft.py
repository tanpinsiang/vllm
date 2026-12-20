# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Balanced TP2 vocabulary selection for the ML5 proposal head."""

import hashlib
import json
from pathlib import Path

import torch

DRAFT_VOCAB_SHA256 = "1604bb31e7b85c5962e4d9ba65298100b7e07f9f010b82d438656d8958be0b25"


def load_draft_vocab(
    path: str, vocab_size: int, rank: int, *, expected_sha256: str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return global proposal IDs and this rank's offsets in the source shard."""
    data = Path(path).read_bytes()
    if (
        expected_sha256 is not None
        and hashlib.sha256(data).hexdigest() != expected_sha256
    ):
        raise ValueError(f"Draft vocabulary SHA256 mismatch on TP rank {rank}")
    ids = json.loads(data)
    shard = vocab_size // 2
    if (
        not isinstance(ids, list)
        or not ids
        or len(ids) % 128
        or vocab_size % 128
        or any(type(i) is not int for i in ids)
        or ids != sorted(set(ids))
        or ids[0] < 0
        or ids[-1] >= vocab_size
        or not ids[len(ids) // 2 - 1] < shard <= ids[len(ids) // 2]
    ):
        raise ValueError("Need sorted unique draft IDs, equally split across TP2.")
    global_ids = torch.tensor(ids, dtype=torch.long)
    return global_ids, global_ids.chunk(2)[rank] - rank * shard


def expand_draft_logits(
    logits: torch.Tensor, ids: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    # Preserve token IDs and the full rejection sampler layout for both
    # greedy and probabilistic drafting.
    out = logits.new_full((*logits.shape[:-1], vocab_size), -torch.inf)
    return out.index_copy_(-1, ids, logits)
