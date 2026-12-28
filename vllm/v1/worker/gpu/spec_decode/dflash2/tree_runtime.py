# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING

import torch

from vllm import envs

from .tree import (
    DeviceDraftTree,
    follow_batched_device_path,
    follow_device_path,
    follow_dynamic_device_path,
    tree_allowed,
)
from .tree_attention import (
    compact_batched_hidden_rows,
    compact_batched_paged_rows,
    compact_dynamic_hidden_rows,
    compact_dynamic_paged_rows,
    compact_hidden_rows,
    compact_paged_rows,
)

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

    from .tree_dynamic import DynamicBatchedTreeBuffers
    from .tree_kernels import BatchedTreeBuffers, TreeBuffers

_TREE_ROWS = 16
DEFAULT_BATCHED_TREE_MAX_REQS = 4
DEFAULT_DYNAMIC_TREE_MAX_REQS = 8
BATCHED_TREE_MAX_TOTAL_ROWS = 64
BATCHED_TREE_SUPPORTED_ROWS = (8, 12, 16)


def parse_batched_tree_max_reqs(env_val: int = 0, *, dynamic: bool = False) -> int:
    """Resolve max concurrent requests for batched trees (<=4 uniform, <=8 dynamic)."""
    cap = DEFAULT_DYNAMIC_TREE_MAX_REQS if dynamic else DEFAULT_BATCHED_TREE_MAX_REQS
    if env_val <= 0:
        return cap
    return min(int(env_val), cap)

# Scope the custom mask to precisely one target forward. Warmups, the draft
# model and worker threads running another request see ordinary attention.
active_tree_round: ContextVar["TreeRound | None"] = ContextVar(
    "active_glimmer_tree_round", default=None
)


@cache
def rowwise_graph_paths(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The input pointer captured by native single-request verify graphs."""
    rows = torch.arange(16, device=device, dtype=torch.int32)
    chain = torch.cat((rows[:, None], rows.expand(16, 16)), dim=1)
    return chain.clone(), chain


@cache
def batched_rowwise_graph_paths(
    device: torch.device,
    rows_per_req: int,
    max_rows: int = BATCHED_TREE_MAX_TOTAL_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static `[max_rows, 17]` paths buffer captured by batched verify graphs.

    Initialized to the exact repeated causal chain for `rows_per_req` so any
    non-tree replay of a `(B, R)` graph computes exact linear causal attention.
    """
    if rows_per_req not in BATCHED_TREE_SUPPORTED_ROWS:
        raise ValueError(
            f"Unsupported batched tree rows_per_req={rows_per_req}; "
            f"expected one of {BATCHED_TREE_SUPPORTED_ROWS}"
        )
    max_reqs = max(1, max_rows // rows_per_req)
    total = max_reqs * rows_per_req
    local = torch.arange(rows_per_req, device=device, dtype=torch.int32)
    seg = torch.full((rows_per_req, 17), rows_per_req, device=device, dtype=torch.int32)
    seg[:, 0] = local
    seg[:, 1 : 1 + rows_per_req] = local.expand(rows_per_req, rows_per_req)
    chain = seg.repeat(max_reqs, 1)
    assert chain.shape == (total, 17)
    return chain.clone(), chain


def gfx950_tree_graph() -> bool:
    if torch.version.hip is None:
        return False
    from vllm.platforms.rocm import _ON_GFX950

    return _ON_GFX950


@cache
def triton_graph_rows(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    depths = torch.arange(16, device=device, dtype=torch.int32)
    chain = torch.stack(((1 << (depths + 1)) - 1, depths), dim=1)
    return chain.clone(), chain


def supports_graph_cache(layer, metadata) -> bool:
    if (
        metadata.causal is not True
        or getattr(metadata, "rswa_prefix_lens", None) is not None
    ):
        return False
    backend = layer.attn_backend.get_name()
    if backend == "FLASH_ATTN":
        return (
            metadata.num_decodes == 1
            and metadata.num_prefills == metadata.num_extends == 0
            and metadata.num_decode_tokens == 16
            and metadata.seq_lens.numel() == 1
        )
    if backend == "TRITON_ATTN" and gfx950_tree_graph():
        return metadata.max_query_len == 16 and metadata.seq_lens.numel() == 1
    return backend == "ROCM_RDNA_ATTN" and layer.impl.supports_tree_graph(
        layer.kv_cache
    )


def supports_batched_graph_cache(
    layer, metadata, num_reqs: int, rows_per_req: int
) -> bool:
    """Whether `layer` routes `(num_reqs, rows_per_req)` through FlyDSL
    shared-KV attention with `batched_rowwise_graph_paths`."""
    if (
        metadata.causal is not True
        or getattr(metadata, "rswa_prefix_lens", None) is not None
        or rows_per_req not in BATCHED_TREE_SUPPORTED_ROWS
        or num_reqs < 1
        or num_reqs * rows_per_req > BATCHED_TREE_MAX_TOTAL_ROWS
    ):
        return False
    backend = layer.attn_backend.get_name()
    if backend == "FLASH_ATTN":
        return (
            gfx950_tree_graph()
            and metadata.num_decodes == num_reqs
            and metadata.num_prefills == metadata.num_extends == 0
            and metadata.num_decode_tokens == num_reqs * rows_per_req
            and metadata.seq_lens.numel() >= num_reqs
        )
    if backend == "ROCM_RDNA_ATTN":
        return (
            metadata.max_query_len == rows_per_req
            and metadata.seq_lens.numel() == num_reqs
            and layer.impl.supports_batched_tree_graph(layer.kv_cache)
        )
    return False


def supports_dynamic_graph_cache(
    layer, metadata, num_reqs: int, total_rows: int, max_rows_per_req: int
) -> bool:
    """Whether `layer` routes a variable-length dynamic tree batch through
    FlyDSL shared-KV attention with `batched_dynamic_graph_paths`."""
    if (
        metadata.causal is not True
        or getattr(metadata, "rswa_prefix_lens", None) is not None
        or not (1 <= num_reqs <= DEFAULT_DYNAMIC_TREE_MAX_REQS)
        or not (1 <= max_rows_per_req <= _TREE_ROWS)
        or not (1 <= total_rows <= BATCHED_TREE_MAX_TOTAL_ROWS)
    ):
        return False
    backend = layer.attn_backend.get_name()
    if backend == "FLASH_ATTN":
        return (
            gfx950_tree_graph()
            and metadata.num_decodes >= num_reqs
            and metadata.num_prefills == metadata.num_extends == 0
            and metadata.num_decode_tokens >= total_rows
            and metadata.seq_lens.numel() >= num_reqs
        )
    if backend == "ROCM_RDNA_ATTN":
        return (
            1 <= metadata.max_query_len <= _TREE_ROWS
            and metadata.seq_lens.numel() >= num_reqs
            and layer.impl.supports_batched_tree_graph(layer.kv_cache)
        )
    return False


def plain_greedy(params) -> bool:
    return (
        params is not None
        and tree_allowed(1, params.temperature, True)
        and params.repetition_penalty == 1.0
        and params.presence_penalty == params.frequency_penalty == 0.0
        and params.min_tokens == 0
        and params.min_p == 0.0
        and params.top_p == 1.0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.logprobs is None
        and params.prompt_logprobs is None
        and params.thinking_token_budget is None
    )


def sampled_tree_supported(params) -> bool:
    """Whether a request can use exact sampled tree verification."""
    return (
        params is not None
        and tree_allowed(1, params.temperature, True, sampled=True)
        and not params.bad_words
        and params.logprobs is None
        and params.prompt_logprobs is None
        and not getattr(params, "logprob_token_ids", None)
        and getattr(params, "prompt_logprob_token_ids", None) is None
        and getattr(params, "structured_outputs", None) is None
        and getattr(params, "watermarking", None) is not True
    )


def supports_cache(layer) -> bool:
    backend = layer.attn_backend.get_name()
    if backend == "FLASH_ATTN":
        return (
            gfx950_tree_graph()
            and hasattr(layer.impl, "supports_row_attention_cache")
            and layer.impl.supports_row_attention_cache(layer.kv_cache)
            and layer.kv_sharing_target_layer_name is None
            and not layer.attn_backend.forward_includes_kv_cache_update
        )
    return (
        backend in {"ROCM_RDNA_ATTN", "TRITON_ATTN"}
        and layer.kv_cache.dtype in (torch.bfloat16, torch.float16)
        and layer.kv_cache.ndim == 4
        and layer.kv_cache.shape[1] == layer.num_kv_heads
        and layer.kv_cache.shape[-1] == 2 * layer.head_size
        and layer.kv_sharing_target_layer_name is None
        and not layer.attn_backend.forward_includes_kv_cache_update
        and not getattr(layer.impl, "logits_soft_cap", None)
        and isinstance(layer.impl.sliding_window, tuple)
        and getattr(layer.impl, "alibi_slopes", None) is None
        and getattr(layer.impl, "sinks", None) is None
        and not layer.impl.use_td
        and layer.impl.chunk_lookback < 0
    )


class TreeTensorParallel:
    """Share the tree and committed path before either rank updates its cache."""

    def __init__(self, group: "GroupCoordinator", device: torch.device):
        self.group = group
        if envs.VLLM_ROCM_RDNA_TP2_P2P_BROADCAST:
            rdna_comm = getattr(group.device_communicator, "rdna_comm", None)
            if rdna_comm is not None:
                rdna_comm.ensure_bcast_p2p()
        self.topology = torch.empty((4, _TREE_ROWS), dtype=torch.int64, device=device)
        self.path = torch.empty(2 * _TREE_ROWS + 1, dtype=torch.int64, device=device)
        self.batched_topology = torch.empty(
            (4, BATCHED_TREE_MAX_TOTAL_ROWS), dtype=torch.int64, device=device
        )
        self.batched_path = torch.empty(
            BATCHED_TREE_MAX_TOTAL_ROWS
            + DEFAULT_DYNAMIC_TREE_MAX_REQS * _TREE_ROWS
            + DEFAULT_DYNAMIC_TREE_MAX_REQS,
            dtype=torch.int64,
            device=device,
        )
        # Fixed CPU broadcast buffer for dynamic allocation:
        # [num_reqs, exp_toks_scaled, count_0..count_7, flat_toks(64),
        #  flat_pars(64), flat_deps(64), flat_ancs(64)] = 266 int64s.
        self._dynamic_alloc_cpu = torch.empty(
            2 + DEFAULT_DYNAMIC_TREE_MAX_REQS + 4 * BATCHED_TREE_MAX_TOTAL_ROWS,
            dtype=torch.int64,
        )
        self.cache_supported: bool | None = None

    def qualify_cache(self, supported: bool) -> bool:
        if self.cache_supported is None:
            # Rank-local cache capabilities only change on worker initialization.
            ready = torch.tensor(int(supported), device="cpu")
            torch.distributed.all_reduce(
                ready, op=torch.distributed.ReduceOp.MIN, group=self.group.cpu_group
            )
            self.cache_supported = bool(ready.item())
        return self.cache_supported

    def _broadcast(self, packed, parts, fields):
        if self.group.rank_in_group == 0:
            for output, value in zip(parts, fields, strict=True):
                output.copy_(value)
        self.group.broadcast(packed, src=0)
        if self.group.rank_in_group != 0:
            for value, source in zip(fields, parts, strict=True):
                value.copy_(source)

    def sync_tree(self, tree: DeviceDraftTree) -> None:
        self._broadcast(
            self.topology,
            self.topology.unbind(),
            (tree.tokens, tree.parents, tree.depths, tree.ancestors),
        )

    def sync_path(self, rows, tokens, count) -> None:
        self._broadcast(
            self.path,
            self.path.split((_TREE_ROWS, _TREE_ROWS, 1)),
            (rows, tokens.reshape(-1), count.reshape(-1)),
        )

    def sync_batched_tree(self, tree: DeviceDraftTree) -> None:
        total_rows = int(tree.tokens.numel())
        view = (
            self.batched_topology.view(-1)[: 4 * total_rows].view(4, total_rows)
            if envs.VLLM_ROCM_RDNA_TP2_P2P_BROADCAST
            else self.batched_topology[:, :total_rows]
        )
        self._broadcast(
            view,
            view.unbind(),
            (tree.tokens, tree.parents, tree.depths, tree.ancestors),
        )

    def sync_batched_path(
        self,
        rows: torch.Tensor,
        tokens: torch.Tensor,
        count: torch.Tensor,
        total_rows: int,
    ) -> None:
        tok_n = int(tokens.numel())
        cnt_n = int(count.numel())
        packed = self.batched_path[: total_rows + tok_n + cnt_n]
        self._broadcast(
            packed,
            packed.split((total_rows, tok_n, cnt_n)),
            (rows[:total_rows], tokens.reshape(-1), count.reshape(-1)),
        )

    def sync_dynamic_allocation(self, buffers, alloc):
        """Broadcast rank-0 dynamic allocation so all TP ranks share exact
        per-request counts, draft widths, and prefix-closed tree topology."""
        buf = self._dynamic_alloc_cpu
        max_r = DEFAULT_DYNAMIC_TREE_MAX_REQS
        max_tot = BATCHED_TREE_MAX_TOTAL_ROWS
        if self.group.rank_in_group == 0:
            buf.zero_()
            num_reqs = len(alloc.row_counts_cpu)
            buf[0] = num_reqs
            buf[1] = int(round(alloc.expected_tokens * 1_000_000.0))
            for i, c in enumerate(alloc.row_counts_cpu):
                buf[2 + i] = int(c)
            off = 0
            base_tok = 2 + max_r
            base_par = base_tok + max_tot
            base_dep = base_par + max_tot
            base_anc = base_dep + max_tot
            for toks, pars, deps, ancs in alloc._req_trees_cpu:
                n = len(toks)
                buf[base_tok + off : base_tok + off + n] = torch.tensor(
                    toks, dtype=torch.int64
                )
                buf[base_par + off : base_par + off + n] = torch.tensor(
                    pars, dtype=torch.int64
                )
                buf[base_dep + off : base_dep + off + n] = torch.tensor(
                    deps, dtype=torch.int64
                )
                buf[base_anc + off : base_anc + off + n] = torch.tensor(
                    ancs, dtype=torch.int64
                )
                off += n

        cpu_group = getattr(self.group, "cpu_group", None)
        if cpu_group is not None:
            torch.distributed.broadcast(buf, src=self.group.ranks[0], group=cpu_group)
        else:
            self.group.broadcast(buf, src=0)

        if self.group.rank_in_group == 0:
            return alloc

        num_reqs = int(buf[0].item())
        exp_tokens = float(buf[1].item()) / 1_000_000.0
        counts = [int(buf[2 + i].item()) for i in range(num_reqs)]
        base_tok = 2 + max_r
        base_par = base_tok + max_tot
        base_dep = base_par + max_tot
        base_anc = base_dep + max_tot
        req_trees = []
        off = 0
        for c in counts:
            tok_s = tuple(
                int(x) for x in buf[base_tok + off : base_tok + off + c].tolist()
            )
            par_s = tuple(
                int(x) for x in buf[base_par + off : base_par + off + c].tolist()
            )
            dep_s = tuple(
                int(x) for x in buf[base_dep + off : base_dep + off + c].tolist()
            )
            anc_s = tuple(
                int(x) for x in buf[base_anc + off : base_anc + off + c].tolist()
            )
            req_trees.append((tok_s, par_s, dep_s, anc_s))
            off += c
        return buffers.load_req_trees(req_trees, expected_tokens=exp_tokens)


@dataclass
class TreeRound:
    tree: DeviceDraftTree
    caches: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)
    buffers: (
        "TreeBuffers | BatchedTreeBuffers | DynamicBatchedTreeBuffers | None"
    ) = None
    parallel: TreeTensorParallel | None = None
    mask_rows: torch.Tensor | None = field(default=None, init=False)
    paths: torch.Tensor | None = field(default=None, init=False)
    triton_mask: bool = False
    sampled: bool = False
    num_reqs: int = 1
    rows_per_req: int = 16

    @property
    def is_dynamic(self) -> bool:
        return self.tree.is_dynamic

    @property
    def is_batched(self) -> bool:
        return self.is_dynamic or self.num_reqs > 1 or self.rows_per_req != _TREE_ROWS

    def attend(self, layer, metadata, query, key, value, cache, slots, out) -> None:
        assert supports_cache(layer)
        if self.mask_rows is None:
            self.mask_rows = torch.stack(
                (self.tree.ancestors, self.tree.depths), dim=1
            ).int()
            if envs.VLLM_ROCM_GLIMMER_ROWWISE_VERIFY or self.is_batched:
                self.paths = self.tree.rowwise_paths()
        if not (
            layer.attn_backend.get_name() == "ROCM_RDNA_ATTN"
            and layer.impl.forward_tree(
                query, cache, metadata, out, self.mask_rows, self.paths
            )
        ):
            from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

            TritonAttentionImpl.forward(
                layer.impl,
                layer,
                query,
                key,
                value,
                cache,
                metadata,
                out,
                tree_rows=self.mask_rows,
            )
        self.caches.append((cache.transpose(1, 2), slots))

    def commit(
        self,
        logits,
        hidden_states,
        aux_hidden_states,
        *,
        force_rejection=False,
        sampler=None,
        input_batch=None,
        winners=None,
    ):
        if winners is None and self.sampled:
            if sampler is None or input_batch is None:
                raise ValueError(
                    "sampled TreeRound.commit requires winners or "
                    "(sampler, input_batch)"
                )
            from .tree_sampling import sample_tree_winners

            winners = sample_tree_winners(self.tree, logits, sampler, input_batch)
        if force_rejection:
            # Each request's root already occupies its segment's slot 0. Keep
            # each root's target token and let the scheduler discard drafts.
            ref = winners if winners is not None else logits
            assert ref is not None
            b = self.num_reqs
            r = self.rows_per_req
            tokens = ref.new_full((b, r), -1, dtype=torch.long)
            if self.is_dynamic:
                assert self.tree.row_offsets is not None
                root_idx = self.tree.row_offsets[:-1].long()
                if winners is not None:
                    tokens[:, 0] = winners.index_select(0, root_idx)
                else:
                    tokens[:, 0] = logits.index_select(0, root_idx).argmax(dim=-1)
            elif winners is not None:
                tokens[:, 0] = winners[: b * r : r]
            else:
                tokens[:, 0] = logits[: b * r : r].argmax(dim=-1)
            count = ref.new_ones(b, dtype=torch.int32)
            if self.parallel is not None:
                if not self.is_batched:
                    rows = torch.arange(r, device=ref.device, dtype=torch.int32)
                    self.parallel.sync_path(rows, tokens, count)
                else:
                    total_rows = int(self.tree.tokens.numel())
                    rows = torch.zeros(total_rows, device=ref.device, dtype=torch.int32)
                    self.parallel.sync_batched_path(rows, tokens, count, total_rows)
            return tokens, count
        # Verification sees the logits from each node's own ancestral context.
        if self.is_dynamic:
            assert self.tree.row_seg_starts is not None
            total_rows = int(self.tree.tokens.numel())
            if self.buffers is not None:
                output, count = (
                    self.buffers.accept(winners=winners, num_reqs=self.num_reqs)
                    if winners is not None
                    else self.buffers.accept(logits, num_reqs=self.num_reqs)
                )
                if self.parallel is not None:
                    self.parallel.sync_batched_path(
                        self.buffers.accepted, output, count, total_rows
                    )
                if self.buffers.compact(
                    self.caches,
                    hidden_states,
                    aux_hidden_states,
                    num_reqs=self.num_reqs,
                ):
                    return output, count
                rows, tokens = self.buffers.accepted, output
            else:
                target_tokens = (
                    winners if winners is not None else logits.argmax(dim=-1)
                )
                rows, tokens, count = follow_dynamic_device_path(
                    self.tree, target_tokens
                )
                if self.parallel is not None:
                    self.parallel.sync_batched_path(rows, tokens, count, total_rows)
            for pages, slots in self.caches:
                compact_dynamic_paged_rows(
                    pages, slots, rows, self.tree.row_seg_starts
                )
            compact_dynamic_hidden_rows(hidden_states, rows, self.tree.row_seg_starts)
            for aux in aux_hidden_states or ():
                compact_dynamic_hidden_rows(aux, rows, self.tree.row_seg_starts)
            return tokens, count

        if self.is_batched:
            total_rows = int(self.tree.tokens.numel())
            if self.buffers is not None:
                output, count = (
                    self.buffers.accept(
                        winners=winners,
                        num_reqs=self.num_reqs,
                        rows_per_req=self.rows_per_req,
                    )
                    if winners is not None
                    else self.buffers.accept(
                        logits,
                        num_reqs=self.num_reqs,
                        rows_per_req=self.rows_per_req,
                    )
                )
                if self.parallel is not None:
                    self.parallel.sync_batched_path(
                        self.buffers.accepted, output, count, total_rows
                    )
                if self.buffers.compact(
                    self.caches,
                    hidden_states,
                    aux_hidden_states,
                    num_reqs=self.num_reqs,
                    rows_per_req=self.rows_per_req,
                ):
                    return output, count
                rows, tokens = self.buffers.accepted, output
            else:
                target_tokens = (
                    winners if winners is not None else logits.argmax(dim=-1)
                )
                rows, tokens, count = follow_batched_device_path(
                    self.tree, target_tokens
                )
                if self.parallel is not None:
                    self.parallel.sync_batched_path(rows, tokens, count, total_rows)
            for pages, slots in self.caches:
                compact_batched_paged_rows(
                    pages, slots, rows, self.num_reqs, self.rows_per_req
                )
            compact_batched_hidden_rows(
                hidden_states, rows, self.num_reqs, self.rows_per_req
            )
            for aux in aux_hidden_states or ():
                compact_batched_hidden_rows(
                    aux, rows, self.num_reqs, self.rows_per_req
                )
            return tokens, count

        if self.buffers is not None:
            output, count = (
                self.buffers.accept(winners=winners)
                if winners is not None
                else self.buffers.accept(logits)
            )
            if self.parallel is not None:
                self.parallel.sync_path(self.buffers.accepted, output, count)
            if self.buffers.compact(self.caches, hidden_states, aux_hidden_states):
                return output, count
            rows, tokens = self.buffers.accepted, output[0]
        else:
            target_tokens = winners if winners is not None else logits.argmax(dim=-1)
            rows, tokens, count = follow_device_path(self.tree, target_tokens)
        if envs.VLLM_ROCM_GLIMMER_BATCHED_COMPACT and gfx950_tree_graph():
            from .tree_compact_flydsl import batched_compact_tree

            if batched_compact_tree(
                self.caches, hidden_states, aux_hidden_states, rows, count
            ):
                return tokens.unsqueeze(0), count
        for pages, slots in self.caches:
            compact_paged_rows(pages, slots, rows)
        compact_hidden_rows(hidden_states, rows)
        for aux in aux_hidden_states or ():
            compact_hidden_rows(aux, rows)
        # Slots after the committed prefix are rejected by the ordinary
        # scheduler length update, just as for a rejected chain suffix.
        return tokens.unsqueeze(0), count
