# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted in part from ZINC's prompt-lookup drafting algorithm
# (src/compute/prompt_lookup.zig and src/compute/forward_glimmer.zig):
#   MIT License — Copyright (c) 2025 ZINC Contributors
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, subject to the above copyright and permission notice.
"""Verified prompt/history lookup cascade ahead of DFlash2 drafting.

When a request's recent committed tokens repeat an earlier span in its own
history (code edits, quoted text, repeated structure), copying the continuation
avoids the neural DFlash2 query forward pass while still verifying every draft
token against the target model (100% target-exact for both greedy and sampled
decoding). On a hit, DFlash2 runs with ``num_speculative_tokens=0`` so its
context KV cache stays bit-exact in sync for seamless fallback on later misses.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu.async_utils import AsyncOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

logger = init_logger(__name__)

DEFAULT_MIN_LEN = 8
DEFAULT_MAX_LEN = 128
DEFAULT_MAX_THRESH = 64
DEFAULT_WINDOW = 1 << 17  # 131,072 tokens (matches ZINC LongCopies.window)
DEFAULT_MAX_REQS = 2

_MESSAGE_BOUNDARY_STRINGS = frozenset(
    {
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<|begin_of_text|>",
        "<|eot_id|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<start_of_turn>",
        "<end_of_turn>",
    }
)


@dataclass(frozen=True, slots=True)
class SuffixMatch:
    """An earlier occurrence of a sequence's suffix."""

    length: int
    start: int


@dataclass(frozen=True, slots=True)
class CopyHit:
    """Copied continuation produced by ``LongCopies.find``."""

    tokens: list[int]
    match_len: int
    match_start: int
    was_whole: bool


def parse_prompt_lookup_config(
    *,
    min_len_env: int = 0,
    max_reqs_env: int = 0,
) -> tuple[int, int]:
    """Resolve runtime defaults for prompt-lookup env vars (0 -> default)."""
    min_len = min_len_env if min_len_env > 0 else DEFAULT_MIN_LEN
    max_reqs = max_reqs_env if max_reqs_env > 0 else DEFAULT_MAX_REQS
    return min_len, max_reqs


def _collect_int_ids(val: Any, out: set[int]) -> None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        out.add(int(val))
    elif isinstance(val, (list, tuple, set, frozenset)):
        for item in val:
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                out.add(int(item))


def resolve_boundary_token_ids(
    model_config: ModelConfig | None = None,
    *,
    extra_boundary_ids: Iterable[int] = (),
) -> frozenset[int]:
    """Collect chat/message boundary and special control token IDs.

    Reads lightweight JSON metadata from a local tokenizer directory when
    present plus ``hf_config`` special IDs so suffix matching and copied
    continuations never cross message borders.
    """
    ids: set[int] = {int(t) for t in extra_boundary_ids if int(t) >= 0}
    if model_config is None:
        return frozenset(ids)

    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is not None:
        for attr in (
            "eos_token_id",
            "bos_token_id",
            "pad_token_id",
            "eop_token_id",
            "image_token_id",
            "video_token_id",
        ):
            _collect_int_ids(getattr(hf_config, attr, None), ids)

    tok_ref = getattr(model_config, "tokenizer", None) or getattr(
        model_config, "model", None
    )
    if isinstance(tok_ref, (str, Path)):
        tok_dir = Path(tok_ref)
        if tok_dir.is_dir():
            _extract_boundary_ids_from_dir(tok_dir, ids)

    return frozenset(ids)


def _is_boundary_token_str(content: str, is_special: bool) -> bool:
    if content in _MESSAGE_BOUNDARY_STRINGS:
        return True
    # Guard any model-specific <|...|> special delimiter (e.g. Muse chat roles
    # or tool boundaries) without blocking regular angle-bracket prose/tags.
    return bool(is_special and content.startswith("<|") and content.endswith("|>"))


def _extract_boundary_ids_from_dir(tok_dir: Path, out: set[int]) -> None:
    cfg_path = tok_dir / "tokenizer_config.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            decoder = data.get("added_tokens_decoder")
            if isinstance(decoder, dict):
                for key, entry in decoder.items():
                    if not isinstance(entry, dict):
                        continue
                    content = entry.get("content")
                    if isinstance(content, str) and _is_boundary_token_str(
                        content, bool(entry.get("special", False))
                    ):
                        try:
                            tid = int(key)
                        except (TypeError, ValueError):
                            continue
                        if tid >= 0:
                            out.add(tid)

    tok_json_path = tok_dir / "tokenizer.json"
    if tok_json_path.is_file():
        try:
            data = json.loads(tok_json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            added = data.get("added_tokens")
            if isinstance(added, list):
                for entry in added:
                    if not isinstance(entry, dict):
                        continue
                    content = entry.get("content")
                    tid = entry.get("id")
                    if (
                        isinstance(content, str)
                        and isinstance(tid, int)
                        and not isinstance(tid, bool)
                        and tid >= 0
                        and _is_boundary_token_str(
                            content, bool(entry.get("special", False))
                        )
                    ):
                        out.add(tid)


def find_suffix_match(
    seq: np.ndarray | Sequence[int],
    min_len: int,
    max_len: int = DEFAULT_MAX_LEN,
    window: int = DEFAULT_WINDOW,
    boundary_tokens: frozenset[int] | set[int] = frozenset(),
) -> SuffixMatch | None:
    """Find the longest earlier occurrence of ``seq``'s suffix.

    Matches between ``min_len`` and ``max_len`` tokens ending within the last
    ``window`` tokens before ``len(seq) - 1``. Ties prefer the most recent
    occurrence. Neither the suffix nor the match may cross any token in
    ``boundary_tokens``.
    """
    arr = seq if isinstance(seq, np.ndarray) else np.asarray(seq, dtype=np.int64)
    n = int(arr.shape[0])
    if n < 2 or min_len <= 0 or max_len < min_len or n < min_len + 1:
        return None

    last = int(arr[n - 1])
    if boundary_tokens and last in boundary_tokens:
        return None

    eff_max_len = min(max_len, n - 1)
    if boundary_tokens:
        # Clamp eff_max_len to the non-boundary suffix; any match within this
        # span automatically contains zero boundary tokens.
        tail_len = min(eff_max_len, n)
        tail = arr[n - tail_len : n]
        non_boundary = 0
        for idx in range(tail_len - 1, -1, -1):
            if int(tail[idx]) in boundary_tokens:
                break
            non_boundary += 1
        eff_max_len = min(eff_max_len, non_boundary)
        if eff_max_len < min_len:
            return None

    lo = max(0, (n - 1) - window)
    e_lo = max(lo, min_len - 1)
    e_hi = n - 2
    if e_lo > e_hi:
        return None

    if min_len >= 2:
        prev = int(arr[n - 2])
        hits = np.flatnonzero(
            (arr[e_lo : e_hi + 1] == last) & (arr[e_lo - 1 : e_hi] == prev)
        )
    else:
        hits = np.flatnonzero(arr[e_lo : e_hi + 1] == last)

    if hits.size == 0:
        return None

    best_len = 0
    best_start = -1
    # Scan newest -> oldest so strict (k > best_len) breaks ties to most recent.
    for rel in hits[::-1]:
        e = e_lo + int(rel)
        need = min_len if best_len == 0 else best_len + 1
        if e + 1 < need:
            continue
        if int(arr[e - need + 1]) != int(arr[n - need]):
            continue
        if not np.array_equal(arr[e - need + 1 : e + 1], arr[n - need : n]):
            continue
        k = need
        max_k = min(eff_max_len, e + 1)
        while k < max_k and int(arr[e - k]) == int(arr[n - 1 - k]):
            k += 1
        best_len = k
        best_start = e + 1
        if best_len == eff_max_len:
            break

    if best_len < min_len:
        return None
    return SuffixMatch(length=best_len, start=best_start)


def copy_continuation(
    seq: np.ndarray | Sequence[int],
    start: int,
    count: int,
    boundary_tokens: frozenset[int] | set[int] = frozenset(),
) -> list[int]:
    """Copy up to ``count`` tokens starting at ``start``.

    Wraps periodically into already-copied tokens when ``start + i >= len(seq)``
    (matching ZINC ``copyContinuation``) and stops before any token in
    ``boundary_tokens`` so drafts never cross message borders.
    """
    n = len(seq)
    assert 0 <= start < n, f"Invalid match start {start} for seq len {n}"
    out: list[int] = []
    for i in range(count):
        src = start + i
        tok = int(seq[src]) if src < n else out[src - n]
        if boundary_tokens and tok in boundary_tokens:
            break
        out.append(tok)
    return out


class LongCopies:
    """Adaptive suffix-threshold state machine (MIT ZINC ``LongCopies``).

    Starts at ``shortest`` (default 8). On early rejection (``right < 8``),
    doubles ``least`` up to ``max_thresh`` (64) to avoid wasting rounds on
    novel prose. Resets to ``shortest`` on a full match (``whole``) or when
    ``right >= 16``.
    """

    def __init__(
        self,
        shortest: int = DEFAULT_MIN_LEN,
        max_thresh: int = DEFAULT_MAX_THRESH,
        window: int = DEFAULT_WINDOW,
    ):
        self.shortest = max(1, int(shortest))
        self.least = self.shortest
        self.max_thresh = max(self.shortest, int(max_thresh))
        self.window = max(1, int(window))
        self.whole = False

    def find(
        self,
        seq: np.ndarray | Sequence[int],
        count: int,
        boundary_tokens: frozenset[int] | set[int] = frozenset(),
    ) -> CopyHit | None:
        if count <= 0:
            return None
        match = find_suffix_match(
            seq,
            self.least,
            DEFAULT_MAX_LEN,
            self.window,
            boundary_tokens,
        )
        if match is None:
            self.whole = False
            return None
        cont = copy_continuation(seq, match.start, count, boundary_tokens)
        min_cont = min(count, self.shortest)
        if len(cont) < min_cont:
            self.whole = False
            return None
        return CopyHit(
            tokens=cont,
            match_len=match.length,
            match_start=match.start,
            was_whole=self.whole,
        )

    def learn(self, checked: int, right: int) -> None:
        self.whole = checked > 0 and right >= checked
        if self.whole or right >= 16:
            self.least = self.shortest
        elif right < 8:
            self.least = min(2 * self.least, self.max_thresh)


class _GrowableInt32Buffer:
    """Amortized O(1) growable contiguous int32 token history on CPU."""

    __slots__ = ("_buf", "_len")

    def __init__(self, initial_tokens: Sequence[int]):
        n = len(initial_tokens)
        cap = max(256, 1 << max(0, n - 1).bit_length())
        self._buf = np.empty(cap, dtype=np.int32)
        if n > 0:
            self._buf[:n] = np.asarray(initial_tokens, dtype=np.int32)
        self._len = n

    def append(self, tokens: np.ndarray) -> None:
        m = int(tokens.shape[0])
        if m == 0:
            return
        need = self._len + m
        if need > self._buf.shape[0]:
            cap = self._buf.shape[0]
            while cap < need:
                cap *= 2
            new_buf = np.empty(cap, dtype=np.int32)
            new_buf[: self._len] = self._buf[: self._len]
            self._buf = new_buf
        self._buf[self._len : need] = tokens
        self._len = need

    def view(self) -> np.ndarray:
        return self._buf[: self._len]


@dataclass(slots=True)
class _PendingStepOutput:
    req_ids: tuple[str, ...]
    num_drafts: tuple[int, ...] | None
    sampled_token_ids: np.ndarray
    num_sampled_tokens: np.ndarray
    copy_event: Any


class PromptLookupCascade:
    """Per-request verified prompt-lookup cascade owned by ``GPUModelRunner``."""

    def __init__(
        self,
        num_speculative_steps: int,
        *,
        min_len: int = DEFAULT_MIN_LEN,
        max_reqs: int = DEFAULT_MAX_REQS,
        boundary_token_ids: frozenset[int] = frozenset(),
        window: int = DEFAULT_WINDOW,
    ):
        self.num_speculative_steps = int(num_speculative_steps)
        self.min_len = max(1, int(min_len))
        self.max_reqs = max(1, int(max_reqs))
        self.boundary_token_ids = frozenset(boundary_token_ids)
        self.window = max(1, int(window))

        self._histories: dict[str, _GrowableInt32Buffer] = {}
        self._copies: dict[str, LongCopies] = {}
        # req_id -> number of real copied tokens verified on the next step.
        self._pending_checked: dict[str, int] = {}
        self._pending_outputs: list[_PendingStepOutput] = []

        self.total_attempts: int = 0
        self.total_hits: int = 0
        self.hits_per_req: dict[str, int] = {}

    def add_request(self, req_id: str, prefill_token_ids: Sequence[int]) -> None:
        self._histories[req_id] = _GrowableInt32Buffer(prefill_token_ids)
        self._copies[req_id] = LongCopies(shortest=self.min_len, window=self.window)
        self._pending_checked.pop(req_id, None)
        self.hits_per_req[req_id] = 0

    def remove_request(self, req_id: str) -> None:
        self._histories.pop(req_id, None)
        self._copies.pop(req_id, None)
        self._pending_checked.pop(req_id, None)
        self.hits_per_req.pop(req_id, None)

    def classify_drafted_batch(
        self,
        req_ids: Sequence[str],
        num_draft_tokens_per_req: Sequence[int] | np.ndarray | None,
    ) -> tuple[bool, bool]:
        """Return ``(all_drafted_from_lookup, any_drafted_from_lookup)``.

        Only inspects requests that actually carry draft tokens on this step
        (``num_drafts > 0``). When ``all_drafted_from_lookup`` is True, the
        caller can pass ``draft_logits=None`` into ``RejectionSampler`` for
        exact one-hot draft verification without touching stale neural logits.
        """
        if not self._pending_checked or num_draft_tokens_per_req is None:
            return False, False
        any_drafted = False
        all_lookup = True
        any_lookup = False
        for req_id, num_drafts in zip(req_ids, num_draft_tokens_per_req):
            if int(num_drafts) <= 0:
                continue
            any_drafted = True
            if req_id in self._pending_checked:
                any_lookup = True
            else:
                all_lookup = False
        return (any_drafted and all_lookup), any_lookup

    def write_onehot_draft_logits(
        self,
        draft_logits: DraftLogitsCache,
        input_batch: InputBatch,
        req_draft_tokens: torch.Tensor,
    ) -> None:
        """Populate exact one-hot draft logits for lookup requests in a mixed batch."""
        num_drafts_per_req = input_batch.num_draft_tokens_per_req
        if num_drafts_per_req is None:
            return
        values = draft_logits.values
        row_mapping = draft_logits.row_mapping
        num_steps = values.shape[1]
        vocab_size = values.shape[2]
        step_arange = torch.arange(num_steps, device=values.device)
        for batch_idx, req_id in enumerate(input_batch.req_ids):
            if (
                req_id not in self._pending_checked
                or int(num_drafts_per_req[batch_idx]) <= 0
            ):
                continue
            req_state_idx = int(input_batch.idx_mapping_np[batch_idx])
            if row_mapping is None:
                row = req_state_idx
            else:
                row = int(row_mapping[req_state_idx].item())
                if row < 0:
                    continue
            values[row].fill_(-float("inf"))
            toks = req_draft_tokens[req_state_idx, :num_steps]
            valid = (toks >= 0) & (toks < vocab_size)
            safe_toks = torch.where(valid, toks, 0)
            values[row, step_arange, safe_toks] = torch.where(
                valid,
                torch.zeros(num_steps, dtype=values.dtype, device=values.device),
                values[row, step_arange, safe_toks],
            )

    def _apply_step_output(self, item: _PendingStepOutput) -> list[int]:
        num_sampled_list: list[int] = []
        num_drafts = item.num_drafts
        for i, req_id in enumerate(item.req_ids):
            n_samp = int(item.num_sampled_tokens[i])
            num_sampled_list.append(n_samp)
            pending_checked = self._pending_checked.pop(req_id, None)
            copies = self._copies.get(req_id)
            if pending_checked is not None and copies is not None:
                verified = (
                    int(num_drafts[i])
                    if num_drafts is not None and i < len(num_drafts)
                    else 0
                )
                if verified > 0 and n_samp > 0:
                    checked = min(pending_checked, verified)
                    right = min(max(0, n_samp - 1), checked)
                    copies.learn(checked, right)
            hist = self._histories.get(req_id)
            if hist is not None and n_samp > 0:
                hist.append(item.sampled_token_ids[i, :n_samp])
        return num_sampled_list

    def _drain_pending(self, *, force_sync: bool) -> None:
        if not self._pending_outputs:
            return
        remaining: list[_PendingStepOutput] = []
        for idx, item in enumerate(self._pending_outputs):
            ev = item.copy_event
            if not force_sync and ev is not None and hasattr(ev, "query"):
                if not ev.query():
                    remaining = self._pending_outputs[idx:]
                    break
            elif ev is not None and hasattr(ev, "synchronize"):
                ev.synchronize()
            self._apply_step_output(item)
        self._pending_outputs = remaining

    def step_and_try_propose(
        self,
        *,
        input_batch: InputBatch,
        async_output: AsyncOutput,
        num_spec_tokens: int,
        eligible: bool,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Update token histories and attempt a zero-neural prompt-lookup copy.

        When ``eligible`` is False or ``num_reqs > max_reqs``, queues the step's
        async output for lazy draining without any GPU-CPU synchronization.
        Returns a ``[num_reqs, num_speculative_steps]`` ``int64`` tensor on
        ``device`` if every request in ``input_batch`` hits; otherwise ``None``.
        """
        req_ids = tuple(input_batch.req_ids)
        raw_drafts = input_batch.num_draft_tokens_per_req
        num_drafts = (
            tuple(int(x) for x in raw_drafts) if raw_drafts is not None else None
        )
        cur = _PendingStepOutput(
            req_ids=req_ids,
            num_drafts=num_drafts,
            sampled_token_ids=async_output.sampled_token_ids,
            num_sampled_tokens=async_output.num_sampled_tokens_np,
            copy_event=async_output.copy_event,
        )

        can_try = (
            eligible
            and 1 <= len(req_ids) <= self.max_reqs
            and num_spec_tokens > 0
            and all(rid in self._histories for rid in req_ids)
        )
        if not can_try:
            self._drain_pending(force_sync=False)
            self._pending_outputs.append(cur)
            return None

        logger.info_once(
            "Glimmer verified prompt lookup cascade is active "
            "(min_len=%d, max_reqs=%d).",
            self.min_len,
            self.max_reqs,
        )
        self._drain_pending(force_sync=True)
        if cur.copy_event is not None and hasattr(cur.copy_event, "synchronize"):
            cur.copy_event.synchronize()
        num_sampled_list = self._apply_step_output(cur)

        # Skip non-final prefill chunks (num_sampled == 0).
        if any(n <= 0 for n in num_sampled_list):
            return None

        self.total_attempts += len(req_ids)
        hits: list[CopyHit] = []
        for req_id in req_ids:
            hist = self._histories[req_id]
            copies = self._copies[req_id]
            hit = copies.find(
                hist.view(),
                num_spec_tokens,
                self.boundary_token_ids,
            )
            if hit is None:
                return None
            hits.append(hit)

        drafts = torch.full(
            (len(req_ids), self.num_speculative_steps),
            -1,
            dtype=torch.int64,
        )
        for i, (req_id, hit) in enumerate(zip(req_ids, hits)):
            toks = hit.tokens
            k = len(toks)
            drafts[i, :k] = torch.tensor(toks, dtype=torch.int64)
            if k < num_spec_tokens:
                # Pad boundary-truncated tail with last non-boundary token;
                # target still verifies every slot, and learn() tracks only k.
                drafts[i, k:num_spec_tokens] = toks[-1]
            self._pending_checked[req_id] = k
            self.hits_per_req[req_id] = self.hits_per_req.get(req_id, 0) + 1
        self.total_hits += len(req_ids)
        return drafts.to(device=device, non_blocking=device.type != "cpu")


def warmup_prompt_lookup_rejection_kernels(
    model_runner: GPUModelRunner,
) -> int:
    """Precompile rejection-sampling Triton kernels reached on tree fallback
    or verified prompt-lookup hits so timed inference incurs zero late JIT.

    When ``VLLM_GLIMMER_TREE_DRAFT=1`` is active, the greedy kernel warmup takes
    the ``tree_round.commit()`` branch and never invokes ``rejection_sampler``
    with model-dtype (``bf16``/``fp16``) logits. In addition, an all-lookup
    hit sets ``draft_logits=None`` (``HAS_DRAFT_LOGITS=False``), which compiles
    distinct specializations of ``_compute_local_logits_stats_kernel``,
    ``_rejection_kernel``, and ``_resample_kernel`` (plus
    ``_compute_cumulative_log_p_kernel`` when block verification is enabled).

    Returns the number of ``(dtype, draft_logits_cache, skip_masked)``
    combinations warmed.
    """
    if not getattr(model_runner, "is_last_pp_rank", True):
        return 0
    rs = getattr(model_runner, "rejection_sampler", None)
    sampler = getattr(model_runner, "sampler", None)
    if rs is None or sampler is None:
        return 0
    if not (
        getattr(model_runner, "_glimmer_tree_enabled", False)
        or getattr(model_runner, "_prompt_lookup", None) is not None
    ):
        return 0
    if getattr(rs, "watermark_key", None) is not None:
        return 0

    num_spec = int(getattr(rs, "num_speculative_steps", 0))
    if num_spec <= 0:
        return 0
    vocab_size = int(getattr(model_runner, "vocab_size", 0) or 0)
    if vocab_size <= 0 and getattr(model_runner, "model_config", None) is not None:
        vocab_size = int(model_runner.model_config.get_vocab_size())
    if vocab_size <= 0:
        return 0

    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        gather_draft_sampled,
    )
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    device = model_runner.device
    num_logits = num_spec + 1
    max_reqs = max(1, int(sampler.sampling_states.temperature.gpu.shape[0]))

    # Match exact live InputBatch / InputBuffers / SamplingStates tensor dtypes
    # so Triton cache keys match runtime calls bit-for-bit.
    input_ids = torch.zeros(num_logits, dtype=torch.int32, device=device)
    positions = torch.arange(num_logits, dtype=torch.int64, device=device)
    logits_indices = torch.arange(num_logits, dtype=torch.int32, device=device)
    idx_mapping = torch.zeros(1, dtype=torch.int64, device=device)
    expanded_idx_mapping = torch.zeros(num_logits, dtype=torch.int64, device=device)
    expanded_local_pos = torch.arange(num_logits, dtype=torch.int32, device=device)
    cu_num_logits = torch.tensor([0, num_logits], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([num_logits + 16], dtype=torch.int32, device=device)
    prefill_len = torch.zeros(max_reqs, dtype=torch.int32, device=device)
    seeds = torch.zeros(max_reqs, dtype=torch.int64, device=device)
    temp_zero = torch.zeros(max_reqs, dtype=torch.float32, device=device)
    temp_one = torch.ones(max_reqs, dtype=torch.float32, device=device)
    draft_temp = torch.ones(max_reqs, dtype=torch.float32, device=device)

    draft_early_exit = getattr(model_runner, "draft_early_exit", None)
    num_drafts_buf = (
        draft_early_exit.num_drafted_per_req if draft_early_exit is not None else None
    )
    draft_sampled, pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_drafts_buf,
    )

    logits_dtypes: list[torch.dtype] = [torch.float32]
    model_dtype = getattr(model_runner, "dtype", torch.float32)
    if model_dtype != torch.float32:
        logits_dtypes.insert(0, model_dtype)

    spec_draft_logits = getattr(
        getattr(model_runner, "speculator", None), "draft_logits", None
    )
    draft_caches: list[DraftLogitsCache | None] = [None]
    if spec_draft_logits is not None:
        draft_caches.append(spec_draft_logits)

    warmed = 0
    warmed_post = False
    for logits_dtype in logits_dtypes:
        logits = torch.zeros(
            (num_logits, vocab_size), dtype=logits_dtype, device=device
        )
        temp = temp_zero if logits_dtype != torch.float32 else temp_one
        for draft_cache in draft_caches:
            for skip_masked in (False, True):
                _, num_sampled = rejection_sample(
                    logits,
                    draft_cache,
                    draft_sampled,
                    cu_num_logits,
                    pos,
                    idx_mapping,
                    expanded_idx_mapping,
                    expanded_local_pos,
                    temp,
                    seeds,
                    num_spec,
                    rs.synthetic_conditional_rates,
                    draft_temperature=draft_temp,
                    use_fp64=sampler.use_fp64_gumbel,
                    use_block_verification=rs.use_block_verification,
                    fly_window_size=rs.fly_window_size,
                    fly_entropy_threshold=rs.fly_entropy_threshold,
                    fly_entropy_top_k=rs.fly_entropy_top_k,
                    skip_masked_vocab_blocks=skip_masked,
                )
                if not warmed_post:
                    get_num_sampled_and_rejected(
                        num_sampled,
                        seq_lens,
                        cu_num_logits,
                        idx_mapping,
                        prefill_len,
                    )
                    warmed_post = True
                warmed += 1
        del logits

    if device.type != "cpu":
        torch.accelerator.synchronize()
    return warmed
