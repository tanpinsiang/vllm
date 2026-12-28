# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 drafting at a K that changes from step to step.

A toy target and a toy draft model drive the real `propose`, candidate walk,
draft-logits cache and rejection kernels. Without a GPU, run with
TRITON_INTERPRET=1.
"""

import os
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, tldevice
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
    CandidateSampler,
    DFlash2Speculator,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

INTERPRET = HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1"
pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or INTERPRET),
    reason="needs a GPU or TRITON_INTERPRET=1",
)

SPECULATOR = "vllm.v1.worker.gpu.spec_decode.dflash.speculator"
STEPS, TOP_K, VOCAB, BLOCK, MAX_LEN = 5, 4, 48, 4, 96
STALE = -7


@pytest.fixture(autouse=True)
def interpreted_libdevice(monkeypatch):
    """The Triton interpreter has no libdevice functions."""
    if INTERPRET:
        monkeypatch.setattr(tldevice, "log1p", lambda x: tl.log(1.0 + x))


class ToyDraft:
    """Drafts the target's greedy continuation of each block's anchor.

    Like the grouped convs, it finds a row's block from the block width it was
    told, so a wrong width reads another request's anchor.
    """

    def __init__(self, engine):
        self.engine, self.model, self.block = engine, self, STEPS + 1
        self.widths: list[int] = []

    def set_draft_block_size(self, block_size):
        self.block = block_size

    def __call__(self, num_tokens):
        spec = self.engine.spec
        self.widths.append(self.block)
        # The query pass writes its own K/V past the context.
        slots = spec.block_tables.slot_mappings[0][:num_tokens]
        self.engine.kv[slots[slots >= 0]] = STALE
        rows = torch.arange(num_tokens, device=slots.device)
        offset = rows % self.block
        anchor = rows - offset
        ids, pos = spec.input_buffers.input_ids, spec.input_buffers.positions
        return torch.stack([ids[anchor].long(), pos[anchor], offset], 1)

    def compute_candidates(self, hidden):
        token, pos, offset = hidden.unbind(1)
        start = token.clone(), pos.clone()
        for step in range(1, STEPS + 1):
            advanced = self.engine.greedy(token, pos + step - 1)
            token = torch.where(step <= offset, advanced, token)
        right = {
            "accept": torch.ones_like(token, dtype=torch.bool),
            "reject": torch.zeros_like(token, dtype=torch.bool),
            "natural": (start[0] * 7 + start[1] * 5 + offset * 3) % 10 < 7,
        }[self.engine.drafts]
        shift = torch.arange(TOP_K, device=token.device) + (~right).long()[:, None]
        ids = (token[:, None] + shift) % VOCAB
        unary = torch.tensor([3.0, 1.0, 0.5, 0.0], device=token.device)
        return ids, unary.expand(ids.shape[0], -1).contiguous()

    def candidate_selector(self, ids, unary, hidden, anchors):
        # The real selector is compiled for STEPS steps.
        assert ids.shape[1:] == unary.shape[1:] == (STEPS, TOP_K)
        live = self.engine.num_live
        assert torch.equal(anchors[:live].long(), hidden[:live, 0, 0].long())
        # Edges depend on the previous candidate, so the walk order matters.
        prev = torch.cat([ids[:, :1], ids[:, :-1]], 1)
        edges = 0.2 * ((prev[..., None] + ids[..., None, :]) % 3)
        return (unary[..., None, :] + edges).contiguous()

    def combine_hidden_states(self, hidden):
        return hidden

    def precompute_and_store_context_kv(self, hidden, positions, slots):
        keep = slots >= 0
        assert slots[keep].unique().numel() == keep.sum()
        self.engine.kv[slots[keep]] = hidden[keep, 0].long()


class Engine:
    """The model runner's sample -> propose loop over a first-order toy target."""

    def __init__(
        self,
        drafts,
        *,
        narrow=True,
        full_graph=True,
        temperature=0.0,
        max_reqs=4,
        seed=0,
    ):
        self.device = torch.device("cpu" if INTERPRET else current_platform.device_type)
        self.drafts, self.full_graph, self.max_reqs = drafts, full_graph, max_reqs
        rng = torch.Generator().manual_seed(seed)
        self.table = (2 * torch.randn(5, VOCAB, VOCAB, generator=rng)).to(self.device)
        self.blocks_per_req = MAX_LEN // BLOCK
        table = 1 + torch.arange(max_reqs * self.blocks_per_req, dtype=torch.int32)
        self.block_table = table.view(max_reqs, -1).to(self.device)
        self.kv = self._zeros(BLOCK * (table.numel() + 1)) + STALE
        self.temperature = torch.full((max_reqs,), temperature, device=self.device)
        self.seeds = torch.arange(max_reqs, device=self.device) * 7919 + 1
        self.last_sampled = self._zeros(max_reqs)
        self.draft_state = np.full((max_reqs, STEPS), -1)
        self.free, self.reqs = list(range(max_reqs)), {}
        self.spec = self._speculator(narrow)

    def _zeros(self, *shape, dtype=torch.int64):
        return torch.zeros(*shape, dtype=dtype, device=self.device)

    def _speculator(self, narrow):
        n, tokens = self.max_reqs, self.max_reqs * 64
        buffers = SimpleNamespace(
            input_ids=self._zeros(tokens, dtype=torch.int32),
            positions=self._zeros(tokens),
            is_padding=self._zeros(tokens, dtype=torch.bool),
            query_start_loc=self._zeros(n + 1, dtype=torch.int32),
            seq_lens=self._zeros(n, dtype=torch.int32),
        )
        widths = range(1, STEPS + 1) if narrow else [STEPS]
        spec = object.__new__(DFlash2Speculator)
        spec.__dict__.update(
            model=ToyDraft(self),
            input_buffers=buffers,
            target_input_buffers=SimpleNamespace(query_start_loc=None),
            context_positions=self._zeros(tokens),
            _context_slot_mappings=self._zeros(1, tokens) - 1,
            sample_indices=self._zeros(n * STEPS),
            sample_pos=self._zeros(n * STEPS),
            sample_idx_mapping=self._zeros(n * STEPS) - 1,
            _sample_cols={},
            temperature=self._zeros(n, dtype=torch.float32),
            seeds=self._zeros(n),
            hidden_states=self._zeros(tokens, 2),
            draft_tokens=self._zeros(n, STEPS),
            draft_logits=DraftLogitsCache(
                n,
                STEPS,
                VOCAB,
                dtype=torch.float32,
                fill=-float("inf"),
                device=self.device,
            ),
            candidate_sampler=CandidateSampler(n, STEPS, TOP_K, self.device),
            top_k=TOP_K,
            use_fp64_gumbel=False,
            draft_watermarker=None,
            shared_head_dtype=None,
            narrow_draft_block=narrow,
            _aux_staging=None,
            _num_rejected=None,
            model_state=SimpleNamespace(prepare_draft_inputs=lambda *_: False),
            query_cudagraph_manager=SimpleNamespace(run_fullgraph=self._replay),
            vllm_config=SimpleNamespace(
                parallel_config=None,
                model_config=SimpleNamespace(max_model_len=MAX_LEN),
            ),
            kv_cache_config=None,
            supports_decode_metadata_update=True,
            dp_size=1,
            dp_rank=0,
            pcp_manager=None,
            draft_kv_cache_group_id=0,
            draft_kv_cache_group_ids=[0],
            _layer_group_idx=None,
            _group_causal=False,
            attn_groups=[[SimpleNamespace(kernel_block_stride=0)]],
            block_tables=SimpleNamespace(
                slot_mappings=self._zeros(1, tokens),
                input_block_tables=[None],
                block_sizes=[BLOCK],
                cp_rank=0,
                cp_interleave=1,
            ),
            dcp_size=1,
            parallel_drafting_token_id=VOCAB - 1,
            num_query_per_req=STEPS + 1,
            decode_query_lens={k + 1: n for k in widths},
            enable_adaptive_verification=False,
            num_speculative_steps=STEPS,
            max_num_reqs=n,
            max_num_tokens=tokens,
            sample_from_anchor=False,
            context_kv_only=False,
            _run_model=lambda num_tokens, *_: spec.model(num_tokens),
            _prepare_eplb_forward=lambda *_: None,
            _map_kernel_block_tables=lambda: None,
            _build_uniform_attn_metadata=lambda **_: None,
        )
        return spec

    def _dispatch(self, _manager, num_reqs, num_tokens, uniform_token_count, **_):
        assert num_tokens == num_reqs * uniform_token_count
        if not self.full_graph:
            none = CUDAGraphMode.NONE
            return BatchExecutionDescriptor(none, num_tokens, num_reqs), None
        # The graph of a padded batch reads the padding rows too.
        n = min(1 << (num_reqs - 1).bit_length(), self.max_reqs)
        q = uniform_token_count
        return BatchExecutionDescriptor(CUDAGraphMode.FULL, n * q, n, q), None

    def _replay(self, desc):
        k = desc.uniform_token_count - 1
        self.spec._prepare_graph_forward(desc.num_reqs, k, None)
        self.spec._generate_draft(
            desc.num_reqs,
            desc.num_tokens,
            None,
            None,
            None,
            desc.cg_mode,
            num_draft_steps=k,
        )

    def logits(self, token, pos):
        return self.table[pos % 5, token]

    def greedy(self, token, pos):
        return self.logits(token, pos).argmax(-1)

    def add(self, req_id, tokens):
        self.reqs[req_id] = SimpleNamespace(
            tokens=list(tokens), done=0, slot=self.free.pop(0), num_drafts=0
        )

    def remove(self, req_id):
        """Finish or preempt: the slot and its blocks go to someone else."""
        req = self.reqs.pop(req_id)
        self.free.append(req.slot)
        self.kv[self._slots(req.slot, MAX_LEN)] = STALE
        return req.tokens

    def _slots(self, slot, length):
        pos = torch.arange(length, device=self.device)
        return self.block_table[slot, pos // BLOCK].long() * BLOCK + pos % BLOCK

    def step(self, k):
        reqs = list(self.reqs.values())
        self.num_live = len(reqs)
        lens, ids, positions, logit_rows, num_logits = [], [], [], [], []
        for r in reqs:
            drafts = self.draft_state[r.slot, : r.num_drafts].tolist()
            row = r.tokens[r.done :] + drafts
            end = len(ids) + len(row)
            logit_rows += range(end - 1 - len(drafts), end)
            num_logits.append(1 + len(drafts))
            positions += range(r.done, r.done + len(row))
            ids += row
            lens.append(len(row))

        def t(x, dtype=torch.int64):
            return torch.tensor(x, dtype=dtype, device=self.device)

        ids, positions, rows = t(ids), t(positions), t(logit_rows)
        slots = t([r.slot for r in reqs])
        counts = t(num_logits)
        sampled, num_sampled = rejection_sample(
            self.logits(ids.clamp(min=0), positions)[rows].contiguous(),
            self.spec.draft_logits,
            ids[rows],
            t([0, *np.cumsum(num_logits)], torch.int32),
            positions[rows],
            slots,
            slots.repeat_interleave(counts),
            t([i for n in num_logits for i in range(n)], torch.int32),
            self.temperature,
            self.seeds,
            STEPS,
        )
        num_rejected = counts - num_sampled
        for i, r in enumerate(reqs):
            r.done += lens[i] - int(num_rejected[i])
            r.tokens += sampled[i, : int(num_sampled[i])].tolist()
            r.num_drafts = k
            self.last_sampled[r.slot] = r.tokens[-1]

        query_start_loc = t([0, *np.cumsum(lens)], torch.int32)
        self.spec.block_tables.input_block_tables = [self.block_table[slots]]
        batch = SimpleNamespace(
            num_reqs=len(reqs),
            num_tokens=len(ids),
            num_scheduled_tokens=np.array(lens),
            seq_lens_cpu_upper_bound=torch.tensor([r.done for r in reqs]) + STEPS,
            positions=positions,
            query_start_loc=query_start_loc,
            idx_mapping=slots.to(torch.int32),
        )
        hidden = torch.stack([ids, positions], 1)
        with (
            patch(f"{SPECULATOR}.dispatch_cg_and_sync_dp", self._dispatch),
            patch(f"{SPECULATOR}.build_slot_mappings_by_layer", lambda *_: {}),
        ):
            draft = self.spec.propose(
                batch,
                {},
                {},
                hidden,
                None,
                num_sampled.to(torch.int32),
                num_rejected.to(torch.int32),
                self.last_sampled,
                self._zeros(self.max_reqs),
                self.temperature,
                self.seeds,
                num_speculative_tokens=k,
            ).clone()
        # What the model runner does with the result.
        draft[:, k:] = -1
        self.draft_state[[r.slot for r in reqs]] = draft.cpu().numpy()
        for r in reqs:
            context = self.kv[self._slots(r.slot, r.done)].tolist()
            assert context == r.tokens[: r.done], "stale or missing context K/V"
        return num_sampled.tolist(), num_logits

    def reference(self, prompt, length):
        tokens = list(prompt)
        while len(tokens) < length:
            last = torch.tensor([tokens[-1]], device=self.device)
            tokens.append(int(self.greedy(last, len(tokens) - 1)))
        return tokens


def _run(engine, k_of_batch, num_steps=26, seed=0):
    """Joins, finishes and preemptions on random steps; K follows the batch."""
    rng = random.Random(seed)
    prompts, resume, widths = {}, [], []
    for step in range(num_steps):
        if engine.free and (step % 3 == 0 or not engine.reqs):
            if resume and rng.random() < 0.7:
                engine.add(*resume.pop(0))
            else:
                req_id = len(prompts)
                prompt = [rng.randrange(VOCAB) for _ in range(rng.randint(1, 9))]
                prompts[req_id] = prompt
                engine.add(req_id, prompt)
        elif len(engine.reqs) > 1 and step % 4 == 1:
            req_id = rng.choice(list(engine.reqs))
            resume.append((req_id, engine.remove(req_id)))
        for req_id in [i for i, r in engine.reqs.items() if len(r.tokens) > 60]:
            engine.remove(req_id)
        if not engine.reqs:
            continue
        k = k_of_batch[len(engine.reqs)]
        widths.append(k)
        num_sampled, num_logits = engine.step(k)
        for got, verified in zip(num_sampled, num_logits):
            expected = {"accept": verified, "reject": 1}.get(engine.drafts, got)
            assert got == expected
        for req_id, r in engine.reqs.items():
            assert r.tokens == engine.reference(prompts[req_id], len(r.tokens))
    assert len(prompts) > 3
    return widths


@pytest.mark.parametrize("full_graph", [True, False])
@pytest.mark.parametrize("drafts", ["natural", "accept", "reject"])
def test_greedy_output_is_autoregressive_at_every_scheduled_width(drafts, full_graph):
    engine = Engine(drafts, full_graph=full_graph)
    widths = _run(engine, {1: STEPS, 2: 3, 3: 1, 4: 0})
    pairs = set(zip(widths, widths[1:]))
    # K shrank, grew, went to 0 and came back.
    assert {(a > b, a < b) for a, b in pairs} >= {(True, False), (False, True)}
    assert any(b == 0 for _, b in pairs) and any(a == 0 < b for a, b in pairs)
    # The draft pass ran at K + 1 positions, and not at all for K = 0.
    assert engine.spec.model.widths == [k + 1 for k in widths if k]


def test_full_width_block_gives_the_same_leading_drafts():
    """Without narrow_dflash_draft_block a K-step pass still drafts STEPS."""
    engine = Engine("natural", narrow=False)
    widths = _run(engine, {1: STEPS, 2: 3, 3: 1, 4: 0})
    assert engine.spec.model.widths == [STEPS + 1 for k in widths if k]


def test_draft_state_does_not_depend_on_earlier_widths():
    """After any sequence of widths, one pass leaves the same drafts and draft
    distributions as on a speculator that never drafted before."""
    engine = Engine("natural", temperature=1.0)
    for slot in range(3):
        engine.add(slot, [slot + 1, 5, 9])
    fresh_cache = DraftLogitsCache(
        4, STEPS, VOCAB, dtype=torch.float32, fill=-float("inf"), device=engine.device
    )
    for k in (STEPS, 2, STEPS, 1, 0, 3, STEPS, 4):
        engine.step(k)
        if k == 0:
            continue
        spec = engine.spec
        used = spec.draft_logits.values[:3, :k].clone()
        drafts = spec.draft_tokens[:3, :k].clone()
        cache, sampler = spec.draft_logits, spec.candidate_sampler
        spec.draft_logits = fresh_cache
        fresh_cache.values.fill_(-float("inf"))
        spec.candidate_sampler = CandidateSampler(4, STEPS, TOP_K, engine.device)
        engine._replay(
            BatchExecutionDescriptor(CUDAGraphMode.FULL, 3 * (k + 1), 3, k + 1)
        )
        assert torch.equal(drafts, spec.draft_tokens[:3, :k])
        assert torch.equal(used, fresh_cache.values[:3, :k])
        assert (used.isfinite().sum(-1) == TOP_K).all()
        spec.draft_logits, spec.candidate_sampler = cache, sampler


def test_replay_writes_no_context_rows_of_an_earlier_batch():
    """A wide graph after a small batch reads context rows the batch did not
    fill. They still hold the slots of requests that are gone, whose blocks
    another request may own by now."""
    engine = Engine("accept")
    for slot in range(4):
        engine.add(slot, [slot + 1, 5, 9])
    engine.step(STEPS)
    engine.step(0)
    engine.remove(3)
    engine.remove(2)
    engine.free.sort()
    prompt = [7, 3, 11, 2, 8, 1, 6, 4, 10, 12]
    engine.add(4, prompt)
    engine.step(STEPS)
    engine.step(1)
    tokens = engine.reqs[4].tokens
    assert tokens == engine.reference(prompt, len(tokens))


def test_sampled_output_follows_the_target_at_changing_widths():
    """Sampled tokens keep the target's distribution while K changes: compare
    the token at each position with the target's marginal."""
    num_reqs = 96 if INTERPRET else 16384
    engine = Engine("natural", temperature=1.0, max_reqs=num_reqs)
    engine.table = engine.table / 2
    for i in range(num_reqs):
        engine.add(i, [3])
    for k in (STEPS, 2, STEPS, 1, 3):
        engine.step(k)
    marginal = torch.zeros(VOCAB, dtype=torch.float64)
    marginal[3] = 1
    tokens = torch.tensor([r.tokens[:6] for r in engine.reqs.values()])
    table = engine.table.cpu().double()
    for pos in range(1, 6):
        marginal = marginal @ table[(pos - 1) % 5].softmax(-1)
        count = torch.bincount(tokens[:, pos], minlength=VOCAB).double()
        expected = marginal * num_reqs
        # Pool rare tokens so the chi-square approximation holds.
        order = expected.argsort(descending=True)
        bins = max(2, int((expected > 8).sum()))
        o = torch.cat([count[order[:bins]], count[order[bins:]].sum()[None]])
        e = torch.cat([expected[order[:bins]], expected[order[bins:]].sum()[None]])
        z = (((o - e) ** 2 / e).sum() - bins) / (2 * bins) ** 0.5
        assert z < 5, f"position {pos}: chi-square z={z:.1f}"
