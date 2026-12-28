# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention for gfx1150..gfx1153, and RDNA4 and gfx1100 (opt-in there).

Decodes of up to MAX_M query tokens per sequence run
csrc/rocm/rdna_decode_attn.cu, other batches
csrc/rocm/rdna_prefill_attn.cu, on TRITON_ATTN's KV cache. Anything
the kernels do not support runs TRITON_ATTN.

VLLM_ROCM_RDNA_ATTN_GLIMMER=1 adds Muse Glimmer's shapes: gfx1100, the
2,048-token window, 16-token verification under CUDA graphs and the DFlash2
drafter's bidirectional block, whose mask is the multimodal range of all keys.
"""

import os
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import torch
from torch.nn import functional as F

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.rocm_rdna_hip import (
    MAX_M,
    MAX_M_GLIMMER,
    PREFILL_MIN_M,
    SUPPORTED_HEAD_SIZES,
    KernelVariant,
    KVLayout,
    expected_kv_cache_strides,
    load,
    load_prefill,
    make_prefill_scratch,
    make_scratch,
    max_decode_tokens,
    plan_prefill,
    prefill_batch_variant_for,
    prefill_target_workgroups,
    prefill_variant_for,
    prefill_variants,
    scratch_bytes,
    supports_padded_decode,
    supports_rowwise_batch,
    supports_rowwise_decode,
    supports_tree_decode,
    variant_for,
)
from vllm.v1.kv_cache_interface import KVCacheLayout, KVQuantMode

if TYPE_CHECKING:
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.kv_cache_interface import KVCacheSpec

capture_native_verify = ContextVar("capture_native_verify", default=False)
allow_long_decode_v2_capture = ContextVar(
    "allow_long_decode_v2_capture", default=True
)

logger = init_logger(__name__)


def _on_supported_gpu() -> bool:
    """gfx1150..gfx1153, or RDNA4 and gfx1100 (opt-in only there)."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx115x, on_gfx1100, on_rdna4

    return (
        on_gfx115x()
        or on_rdna4()
        or (on_gfx1100() and envs.VLLM_ROCM_RDNA_ATTN_GLIMMER)
    )


# A kernel and its scratch buffers.
_Built = tuple[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]

_ROWWISE_SCRATCH: dict[
    tuple[KernelVariant, torch.device, int], tuple[torch.Tensor, ...]
] = {}

# Split-KV scratch shared by all layers; each launch leaves the counters zeroed.
# A larger batch than the budget holds runs on Triton.
_SCRATCH: dict[tuple[KernelVariant, torch.device], tuple[int, Any]] = {}
_SCRATCH_BUDGET = 64 * 1024**2


def _scratch_budget_bytes() -> int:
    mb = int(envs.VLLM_ROCM_RDNA_ATTN_SCRATCH_MB)
    if mb <= 0 or mb == 64:
        return _SCRATCH_BUDGET
    return mb * 1024**2
_PREFILL_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
# The decode kernel's multimodal ranges, a row [count, start0, end0, ...] per
# request, per device. The metadata builder rewrites them every step, so CUDA
# graphs replay the current ones.
MM_RANGES_CAPACITY = 32
_MM_RANGES: dict[tuple[torch.device, int], torch.Tensor] = {}


def mm_ranges_buffer(device: torch.device, rows: int) -> torch.Tensor:
    if (device, rows) not in _MM_RANGES:
        _MM_RANGES[device, rows] = torch.zeros(
            rows, 1 + 2 * MM_RANGES_CAPACITY, dtype=torch.int32, device=device
        )
    return _MM_RANGES[device, rows]


# A non-causal batch's ranges per (device, rows), for the decode and the prefill
# kernel: one range of all keys per request, which each kernel cuts at S.
_NON_CAUSAL_RANGES: dict[
    tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]
] = {}


def non_causal_ranges(
    device: torch.device, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if (device, rows) not in _NON_CAUSAL_RANGES:
        last = torch.iinfo(torch.int32).max
        decode = torch.zeros(
            rows, 1 + 2 * MM_RANGES_CAPACITY, dtype=torch.int32, device=device
        )
        decode[:, 0], decode[:, 2] = 1, last
        prefill = torch.zeros(rows, 1, 2, dtype=torch.int32, device=device)
        prefill[..., 1] = last
        _NON_CAUSAL_RANGES[device, rows] = decode, prefill
    return _NON_CAUSAL_RANGES[device, rows]


# Side stream for a mixed batch's decodes, per device.
_SIDE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    if device not in _SIDE_STREAMS:
        _SIDE_STREAMS[device] = torch.cuda.Stream(device)
    return _SIDE_STREAMS[device]


def mm_query_overlap(md: CommonAttentionMetadata) -> tuple[bool, int]:
    """How the step's query tokens sit in its multimodal ranges.

    Returns:
        (whether a query token's range has later keys, which only the
        bidirectional mask shows; how far back the farthest in-range query
        token reaches into its range, -1 if none is in one). Ranges are
        inclusive; start >= end is empty.

    """
    ranges = md.mm_req_doc_ranges
    if not ranges:
        return False, -1
    seq_lens = md.seq_lens_cpu_upper_bound
    if seq_lens is None:
        return True, 1 << 30
    starts = md.query_start_loc_cpu
    future_keys, reach = False, -1
    for req_idx, spans in ranges.items():
        end = int(seq_lens[req_idx])
        begin = end - int(starts[req_idx + 1] - starts[req_idx])
        for start, stop in spans:
            if start >= stop:
                continue
            # The in-range query tokens: max(start, begin) .. min(stop, end - 1).
            first, last = max(start, begin), min(stop, end - 1)
            if first <= last:
                future_keys |= first < last
                reach = max(reach, last - start)
    return future_keys, reach


def mm_decode_ranges(
    md: CommonAttentionMetadata,
) -> list[list[tuple[int, int]]] | None:
    """Per request the decode kernel may serve (at most MAX_M query tokens),
    its non-empty ranges that may hold one of its query tokens; none for the
    others, which run on the prefill kernel.

    The kernel only bounds the mask of query tokens, so the others change
    nothing. On async spec-decode rows seq_lens_cpu_upper_bound may overshoot
    by the rejected drafts, M - 1 while the draft count holds, so the span is
    widened by M - 1; at most 2M - 1 disjoint ranges then remain. None if the
    model has no ranges.
    """
    if md.mm_req_doc_ranges is None:
        return None
    starts = md.query_start_loc_cpu
    per_request: list[list[tuple[int, int]]] = [[] for _ in range(len(starts) - 1)]
    for i, ranges in md.mm_req_doc_ranges.items():
        m = int(starts[i + 1] - starts[i])
        if m > max_decode_tokens():
            continue
        spans = [(s, e) for s, e in ranges if s < e]
        if md.seq_lens_cpu_upper_bound is not None:
            end = int(md.seq_lens_cpu_upper_bound[i])
            spans = [(s, e) for s, e in spans if s <= end - 1 and e >= end - 2 * m + 1]
        per_request[i] = spans
    return per_request


@dataclass
class RocmRdnaMetadata(TritonAttentionMetadata):
    """Triton's metadata plus the host's copy of the batch for the prefill
    plan."""

    query_start_loc_cpu: torch.Tensor | None = None
    # Upper bounds; they only balance the plan.
    seq_lens_cpu: torch.Tensor | None = None
    # Leading decodes of one query length.
    num_decodes: int = 0
    num_decode_tokens: int = 0
    # (window, first sequence) -> (build, host plan, device plan, head group,
    # query starts); the host plan outlives its non-blocking upload.
    plans: dict = field(default_factory=dict)
    # mm_query_overlap of the step.
    mm_future_keys: bool = False
    mm_reach: int = -1
    # The step's ranges for the decode kernel (mm_ranges_buffer); None if the
    # model has none or they do not fit.
    mm_ranges_decode: torch.Tensor | None = None


class RocmRdnaMetadataBuilder(TritonAttentionMetadataBuilder):
    """Triton's builder, decodes first and counted. CUDA graphs only for
    uniform decode batches: a prefill plan follows the host."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        if self.reorder_batch_threshold is not None:
            self.reorder_batch_threshold = min(
                self.reorder_batch_threshold, max_decode_tokens()
            )
        self._mm_rows = self.vllm_config.scheduler_config.max_num_seqs

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> RocmRdnaMetadata:
        md = super().build(common_prefix_len, common_attn_metadata, fast_build)
        num_decodes = num_decode_tokens = 0
        if self.reorder_batch_threshold is not None:
            num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold,
                require_uniform=True,
            )
        future_keys, reach = mm_query_overlap(common_attn_metadata)
        return RocmRdnaMetadata(
            **{f.name: getattr(md, f.name) for f in fields(TritonAttentionMetadata)},
            query_start_loc_cpu=common_attn_metadata.query_start_loc_cpu,
            seq_lens_cpu=common_attn_metadata.seq_lens_cpu_upper_bound,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            mm_future_keys=future_keys,
            mm_reach=reach,
            mm_ranges_decode=self._mm_ranges_decode(common_attn_metadata),
        )

    def _mm_ranges_decode(self, md: CommonAttentionMetadata) -> torch.Tensor | None:
        """Write mm_decode_ranges to mm_ranges_buffer, a row per request."""
        per_request = mm_decode_ranges(md)
        if per_request is None:
            return None
        buf = mm_ranges_buffer(self.device, self._mm_rows)
        if len(per_request) > buf.shape[0] or any(
            len(spans) > MM_RANGES_CAPACITY for spans in per_request
        ):
            # A replayed CUDA graph must not read an earlier step's ranges.
            buf[:, 0].fill_(0)
            return None
        rows = torch.zeros(len(per_request), buf.shape[1], dtype=torch.int32)
        for i, spans in enumerate(per_request):
            if spans:
                rows[i, 0] = len(spans)
                rows[i, 1 : 1 + 2 * len(spans)] = torch.tensor(spans).flatten()
        buf[: len(per_request)].copy_(rows, non_blocking=True)
        return buf


class RocmRdnaAttentionBackend(TritonAttentionBackend):
    """TRITON_ATTN with the RDNA kernels."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
    ]

    @staticmethod
    def get_name() -> str:
        return "ROCM_RDNA_ATTN"

    @staticmethod
    def get_impl_cls() -> type["RocmRdnaAttentionImpl"]:
        return RocmRdnaAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[RocmRdnaMetadataBuilder]:
        return RocmRdnaMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # Sizes without a built kernel run on Triton.
        return [32, 64, 80, 96, 128, 160, 192, 224, 256, 512]

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in cls.get_supported_head_sizes()

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: "KVCacheSpec | None" = None,
    ) -> list[int | MultipleOf]:
        from vllm.platforms.rocm import on_gfx1100

        if envs.VLLM_ROCM_RDNA_ATTN_GLIMMER and on_gfx1100():
            return [16]
        return TritonAttentionBackend.get_supported_kernel_block_sizes(kv_cache_spec)

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        # The kernels are built for 16-token pages, or 32 where a model's KV
        # groups double the page; at the default 64 most shapes have
        # no build and every call runs on Triton.
        return 16

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return envs.VLLM_ROCM_RDNA_ATTN_GLIMMER

    @classmethod
    def supports_rswa(cls) -> bool:
        return False

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_compute_capability(cls, capability: "DeviceCapability") -> bool:
        return _on_supported_gpu()

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The kernels address a page as [H, N, K|V].
        return (KVCacheLayout.LBHNC,)


def _can_verify_glimmer_rows(query_len: int, seq_len: int) -> bool:
    """Keep prefix-free short warmups on prefill while retaining the tree graph."""
    return query_len == MAX_M_GLIMMER or seq_len > query_len


class RocmRdnaAttentionImpl(TritonAttentionImpl):
    """Runs the RDNA kernels when they support the call, else Triton."""

    # The sliding window covers max_model_len: without the window's builds,
    # full attention's serve it.
    _window_covers_seqs = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm.platforms.rocm import on_gfx1100

        self._glimmer_gfx1100 = envs.VLLM_ROCM_RDNA_ATTN_GLIMMER and on_gfx1100()
        self._glimmer_join_native = (
            self._glimmer_gfx1100
            and envs.VLLM_ROCM_RDNA_ATTN_GLIMMER_PREFILL
            and envs.VLLM_ROCM_GLIMMER_JOIN_NATIVE
        )
        self._variant: KernelVariant | None = None
        self._built: _Built | None = None
        self._rejected: str | None = None
        # Call counters for tests and tools.
        self.kernel_calls = 0
        self.fallback_calls = 0
        vllm_config = get_current_vllm_config_or_none()
        self._max_seqs = (
            vllm_config.scheduler_config.max_num_seqs if vllm_config is not None else 1
        )
        # Sequences the batched scratch holds.
        self._cap = 0
        # A causal window no shorter than the longest sequence is full attention.
        model_config = getattr(vllm_config, "model_config", None)
        self._window_covers_seqs = (
            model_config is not None
            and self.sliding_window[1] == 0
            and self.sliding_window[0] + 1 >= model_config.max_model_len
        )

    def _reject(self, reason: str) -> None:
        """Log why this call falls back to Triton."""
        if self._rejected != reason:
            self._rejected = reason
            logger.info_once(
                "ROCM_RDNA_ATTN falling back to Triton: %s",
                reason,
                scope="local",
            )

    def _served_window(self, kwargs: dict) -> int | None:
        """The sliding window in keys (0: none), or None if unsupported."""
        if kwargs["alibi_slopes"] is not None or kwargs["sinks"] is not None:
            self._reject("alibi/sinks unsupported")
            return None
        non_causal = (
            kwargs["causal"] is False
            and envs.VLLM_ROCM_RDNA_ATTN_GLIMMER
            and kwargs["mm_prefix_range"] is not None
        )
        if kwargs["softcap"] or not (non_causal or kwargs["causal"]):
            self._reject("softcap or non-causal unsupported")
            return None
        # vLLM passes a causal window of w keys as (w - 1, 0).
        window = kwargs["window_size"]
        win = 0
        if window is not None and window[0] >= 0:
            if window[1] != 0:
                self._reject(f"only causal sliding windows, got {window}")
                return None
            win = window[0] + 1
            # The kernels do not bound later keys by the window.
            if non_causal and kwargs["max_seqlen_q"] > win:
                self._reject("non-causal queries longer than the window")
                return None
        if kwargs.get("rswa_prefix_lens") is not None:
            self._reject("rswa unsupported")
            return None
        if kwargs.get("chunk_lookback", -1) >= 0:
            self._reject("chunk lookback unsupported")
            return None
        # Not the descales: unquantized, they are a 1.0 broadcast.
        if kwargs["kv_quant_mode"] != KVQuantMode.NONE:
            self._reject(f"KV quant mode {kwargs['kv_quant_mode']!r} unsupported")
            return None
        # The kernels bound a multimodal range's earlier keys by the window, as
        # the clamp does. Unclamped, a query token farther than the window into
        # its range also sees the range's first keys.
        if (
            win
            and not kwargs.get("mm_prefix_clamp")
            and kwargs.get("mm_reach", -1) >= win
        ):
            self._reject("unclamped multimodal range reaches past the window")
            return None
        return win

    def _served_tensors(
        self, kv_cache: torch.Tensor, kwargs: dict, head_sizes: tuple[int, ...] | None
    ) -> bool:
        """Whether the kernels support these tensors."""
        dtype = kwargs["q"].dtype
        if dtype not in (torch.float16, torch.bfloat16):
            self._reject(f"kernel is fp16 or bf16 only, got {dtype}")
            return False
        # Q is strided when RoPE runs in place on the QKV projection.
        if not (kwargs["q"].is_contiguous() and kwargs["out"].is_contiguous()):
            self._reject("query or output is not contiguous")
            return False
        if kv_cache.dtype != dtype:
            self._reject(f"KV cache is {kv_cache.dtype}, query is {dtype}")
            return False
        if head_sizes is not None and self.head_size not in head_sizes:
            self._reject(f"head_size {self.head_size} not built")
            return False
        if self.num_heads % self.num_kv_heads:
            self._reject("q heads must divide evenly over kv heads")
            return False
        if kv_cache.shape[2] % 16:
            self._reject(f"block size {kv_cache.shape[2]} is not a multiple of 16")
            return False
        return True

    def _prepare(self, kv_cache: torch.Tensor, **kwargs) -> _Built | None:
        """The decode kernel and its scratch, or None to fall back."""
        win = self._served_window(kwargs)
        if win is None:
            return None
        # The decode kernel reads the ranges from mm_ranges_decode; without it,
        # causal is right unless a query token's range has later keys.
        if kwargs.get("mm_future_keys") and kwargs.get("mm_ranges_decode") is None:
            self._reject("decode: multimodal ranges with later keys do not fit")
            return None
        nseq = kwargs["seqused_k"].shape[0]
        max_query_len = kwargs["max_seqlen_q"]
        if kwargs["q"].shape[0] != nseq * max_query_len:
            self._reject("sequences of unequal query length")
            return None
        if max_query_len > max_decode_tokens():
            self._reject(
                f"{max_query_len} query tokens, more than {max_decode_tokens()}"
            )
            return None
        if not self._served_tensors(kv_cache, kwargs, SUPPORTED_HEAD_SIZES):
            return None

        # Logical KV cache order is (num_blocks, num_kv_heads, block_size, 2*hs).
        q = kwargs["q"]
        build_m = max_query_len
        if (
            (
                self._glimmer_gfx1100
                or (
                    envs.VLLM_ROCM_GLIMMER_INT4_TP
                    and self.num_heads == 16
                    and self.num_kv_heads in (1, 4)
                )
            )
            and MAX_M < max_query_len < MAX_M_GLIMMER
            and kwargs["causal"] is True
            and kwargs.get("mm_ranges_decode") is None
            and supports_padded_decode()
        ):
            build_m = MAX_M_GLIMMER
        shape = (
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            build_m,
            kv_cache.shape[2],
            KVLayout.NHD if kv_cache.stride(1) < kv_cache.stride(2) else KVLayout.HND,
        )
        variant = variant_for(*shape, win, q.dtype, nseq > 1)
        if variant is None and nseq == 1 and envs.VLLM_ROCM_GLIMMER_STRIX_PAGE64:
            # The page-64 registry includes intermediate query counts in its
            # batched table. Its scratch and strides also support a batch of one.
            variant = variant_for(*shape, win, q.dtype, True)
        if variant is None and win and self._window_covers_seqs:
            variant = variant_for(*shape, 0, q.dtype, nseq > 1)
        if variant is None:
            self._reject(
                f"no HIP decode build for {shape}, window={win}, "
                f"nseq={nseq}, dtype={q.dtype}"
            )
            return None
        expected = expected_kv_cache_strides(variant)
        actual = (kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2))
        if actual != expected:
            self._reject(f"KV strides {actual} != {expected} for this layout")
            return None

        if self._variant != variant:
            module = load(variant)
            if module is None:
                self._reject(f"{variant.name} is unavailable")
                return None
            key = (variant, q.device)
            if key not in _SCRATCH:
                cap = 1
                if variant.batched:
                    per_seq = scratch_bytes(variant)
                    cap = min(
                        self._max_seqs,
                        max(1, _scratch_budget_bytes() // per_seq),
                    )
                _SCRATCH[key] = (
                    cap,
                    make_scratch(variant, q.device, cap if variant.batched else 0),
                )
            self._cap, scratch = _SCRATCH[key]
            self._built = (module, scratch)
            self._variant = variant
        if nseq > self._cap:
            self._reject(f"{nseq} sequences, the decode scratch holds {self._cap}")
            return None
        return self._built

    def _serve_xtx_long_decode_v2(
        self,
        kv_cache: torch.Tensor,
        args: dict,
        *,
        max_seq_len: int,
        paths: torch.Tensor | None = None,
        tree_rows: torch.Tensor | None = None,
    ) -> bool:
        if not envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2:
            return False
        win = args["window_size"]
        windowed = win is not None and win[0] >= 0
        if windowed:
            if (
                not envs.VLLM_ROCM_GLIMMER_XTX_DECODE_ATTN_V3_SWA
                or tuple(win) != (2047, 0)
            ):
                return False
        elif capture_native_verify.get():
            return False
        from vllm.platforms.rocm import on_gfx1100

        if not on_gfx1100():
            return False
        if (
            args["causal"] is not True
            or args["alibi_slopes"] is not None
            or args["sinks"] is not None
            or float(args["softcap"] or 0.0) != 0.0
            or args.get("mm_ranges_decode") is not None
            or args.get("mm_future_keys")
            or args.get("rswa_prefix_lens") is not None
            or args.get("chunk_lookback", -1) >= 0
            or args["kv_quant_mode"] != KVQuantMode.NONE
        ):
            return False
        q, out = args["q"], args["out"]
        nseq = args["seqused_k"].shape[0]
        m = args["max_seqlen_q"]
        if (
            nseq != 1
            or not (1 <= m <= MAX_M_GLIMMER)
            or q.shape[0] != m
            or q.dtype != torch.bfloat16
            or kv_cache.dtype != torch.bfloat16
            or not (q.is_contiguous() and out.is_contiguous())
        ):
            return False
        if (
            kv_cache.ndim != 4
            or self.head_size != 128
            or self.num_kv_heads not in (1, 2)
            or self.num_heads != 16 * self.num_kv_heads
            or kv_cache.shape[1] != self.num_kv_heads
            or kv_cache.shape[2] not in (16, 64)
            or kv_cache.shape[-1] != 256
        ):
            return False
        bs = kv_cache.shape[2]
        hnd = (bs * self.num_kv_heads * 256, bs * 256, 256)
        if (kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)) != hnd:
            return False
        min_seq = envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_MIN_SEQ
        capturing = torch.cuda.is_current_stream_capturing()
        if not windowed and min_seq > 0:
            if capturing:
                if not allow_long_decode_v2_capture.get():
                    return False
            elif max_seq_len < min_seq:
                return False
        from vllm.v1.attention.ops.xtx_long_decode_attn_v2_flydsl import (
            is_xtx_long_decode_attn_v2_supported,
            resolve_xtx_decode_plan,
            xtx_long_decode_attn_v2,
        )

        if not is_xtx_long_decode_attn_v2_supported(q.device):
            return False
        mode = envs.VLLM_ROCM_GLIMMER_XTX_DECODE_ATTN_V3
        if (windowed or mode) and self.num_kv_heads == 2 and m == 16 and bs == 16:
            from vllm.v1.attention.ops.xtx_decode_attn_v3_flydsl import (
                FULL_PLANS,
                supports_xtx_decode_v3,
                xtx_decode_attn_v3,
            )

            tensors = (q, kv_cache, args["block_table"], out, args["seqused_k"])
            if supports_xtx_decode_v3(*tensors, paths=paths, tree_rows=tree_rows):
                plan = "window" if windowed else FULL_PLANS[mode]
                logger.info_once("XTX FlyDSL decode attention v3 (%s) is active.", plan)
                xtx_decode_attn_v3(
                    *tensors,
                    args["softmax_scale"],
                    paths=paths,
                    tree_rows=tree_rows,
                    plan=plan,
                )
                return True
        if windowed:
            return False
        eff_seq = 0 if capturing else int(max_seq_len)
        vname, splits = resolve_xtx_decode_plan(self.num_kv_heads, max_seq_len=eff_seq)
        logger.info_once(
            "XTX FlyDSL long-context decode attention v2 (%s, sp=%d) is active.",
            vname,
            splits,
        )
        xtx_long_decode_attn_v2(
            q,
            kv_cache,
            args["block_table"],
            out,
            args["seqused_k"],
            args["softmax_scale"],
            paths=paths,
            tree_rows=tree_rows,
            variant=vname,
            num_splits=splits,
            max_seq_len=eff_seq,
        )
        return True

    def _serve_strix_long_decode_v2(
        self,
        kv_cache: torch.Tensor,
        args: dict,
        *,
        max_seq_len: int,
        paths: torch.Tensor | None = None,
        tree_rows: torch.Tensor | None = None,
    ) -> bool:
        use_long = bool(envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2)
        use_swa = bool(envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2)
        if (not use_long and not use_swa) or capture_native_verify.get():
            return False
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151():
            return False
        if (
            args["causal"] is not True
            or args["alibi_slopes"] is not None
            or args["sinks"] is not None
            or float(args["softcap"] or 0.0) != 0.0
            or args.get("mm_ranges_decode") is not None
            or args.get("mm_future_keys")
            or args.get("rswa_prefix_lens") is not None
            or args.get("chunk_lookback", -1) >= 0
            or args["kv_quant_mode"] != KVQuantMode.NONE
        ):
            return False
        win = args["window_size"]
        window_keys = 0
        if win is not None and win[0] >= 0:
            if not use_swa or win[1] != 0:
                return False
            window_keys = int(win[0]) + 1
            if window_keys < MAX_M_GLIMMER:
                return False
        q, out = args["q"], args["out"]
        nseq = args["seqused_k"].shape[0]
        m = args["max_seqlen_q"]
        if (
            nseq != 1
            or not (1 <= m <= MAX_M_GLIMMER)
            or q.shape[0] != m
            or q.dtype != torch.bfloat16
            or kv_cache.dtype != torch.bfloat16
            or not (q.is_contiguous() and out.is_contiguous())
        ):
            return False
        if (
            kv_cache.ndim != 4
            or self.head_size != 128
            or self.num_kv_heads not in (1, 2)
            or self.num_heads != 16 * self.num_kv_heads
            or kv_cache.shape[1] != self.num_kv_heads
            or kv_cache.shape[2] not in (16, 64)
            or kv_cache.shape[-1] != 256
        ):
            return False
        bs = kv_cache.shape[2]
        hnd = (bs * self.num_kv_heads * 256, bs * 256, 256)
        if (kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)) != hnd:
            return False
        capturing = torch.cuda.is_current_stream_capturing()
        allow_v2_cap = allow_long_decode_v2_capture.get()
        if window_keys == 0:
            allow_full = False
            if use_long:
                min_seq = envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_MIN_SEQ
                if min_seq <= 0 or (
                    (capturing and allow_v2_cap)
                    or (not capturing and max_seq_len >= min_seq)
                ):
                    allow_full = True
            if not allow_full and use_swa:
                swa_full_min = envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_FULL_MIN_SEQ
                if swa_full_min >= 0 and (
                    swa_full_min == 0
                    or (capturing and allow_v2_cap)
                    or (not capturing and max_seq_len >= swa_full_min)
                ):
                    allow_full = True
            if not allow_full:
                return False
        from vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl import (
            is_strix_long_decode_attn_v2_supported,
            resolve_strix_decode_plan,
            strix_long_decode_attn_v2,
        )

        if not is_strix_long_decode_attn_v2_supported(q.device):
            return False
        eff_seq = 0 if capturing else int(max_seq_len)
        vname, splits = resolve_strix_decode_plan(
            self.num_kv_heads, max_seq_len=eff_seq, window=window_keys
        )
        if window_keys > 0:
            logger.info_once(
                "Strix FlyDSL SWA decode attention v2 (%s, sp=%d, win=%d) is active.",
                vname,
                splits,
                window_keys,
            )
        else:
            logger.info_once(
                "Strix FlyDSL long-context decode attention v2 (%s, sp=%d) is active.",
                vname,
                splits,
            )
        strix_long_decode_attn_v2(
            q,
            kv_cache,
            args["block_table"],
            out,
            args["seqused_k"],
            args["softmax_scale"],
            window=window_keys,
            paths=paths,
            tree_rows=tree_rows,
            variant=vname,
            num_splits=splits,
            max_seq_len=eff_seq,
        )
        return True

    def _serve_rdna_shared_kv_v2(
        self,
        kv_cache: torch.Tensor,
        args: dict,
        *,
        max_seq_len: int,
        paths: torch.Tensor | None = None,
        tree_rows: torch.Tensor | None = None,
        query_starts: torch.Tensor | None = None,
        force_batched_tree: bool = False,
    ) -> bool:
        if (
            not envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2
            or capture_native_verify.get()
        ):
            return False
        if (
            args["causal"] is not True
            or args["alibi_slopes"] is not None
            or args.get("mm_ranges_decode") is not None
            or args.get("mm_future_keys")
            or args.get("rswa_prefix_lens") is not None
            or args.get("chunk_lookback", -1) >= 0
            or args["kv_quant_mode"] != KVQuantMode.NONE
        ):
            return False
        win = args["window_size"]
        win_left = -1
        if win is not None and win[0] >= 0:
            # Non-batched-tree decode keeps 2K SWA on native HIP decode;
            # batched/dynamic trees route SWA to v2 instead of slow v1.
            if not force_batched_tree or win[1] != 0:
                return False
            win_left = int(win[0])
        max_seqs = int(envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS)
        if (
            not force_batched_tree
            and max_seqs > 0
            and int(args["seqused_k"].shape[0]) > max_seqs
        ):
            return False
        min_seq = envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ
        if (
            not force_batched_tree
            and min_seq > 0
            and not torch.cuda.is_current_stream_capturing()
            and max_seq_len < min_seq
        ):
            return False
        if kv_cache.ndim != 4 or kv_cache.shape[-1] != 2 * self.head_size:
            return False
        from vllm.platforms.rocm import on_gfx1100

        if on_gfx1100() and not force_batched_tree:
            qualified = {(2, 16): 131072, (2, 64): 131072}.get(
                (kv_cache.shape[1], kv_cache.shape[2])
            )
            if qualified is None or (
                not torch.cuda.is_current_stream_capturing() and max_seq_len < qualified
            ):
                return False
        kv_v = kv_cache.transpose(1, 2)
        key_cache, value_cache = kv_v.split(self.head_size, dim=-1)
        from vllm.v1.attention.ops.shared_kv_rdna_v2_flydsl import (
            default_num_splits_v2,
            detect_rdna_arch,
            shared_kv_rdna_v2_attention,
            supports_shared_kv_v2,
        )

        if not supports_shared_kv_v2(
            args["q"],
            key_cache,
            value_cache,
            args["out"],
            max_query_len=args["max_seqlen_q"],
        ):
            return False
        v2_splits: int | None = None
        if force_batched_tree:
            nseq = max(1, int(args["seqused_k"].shape[0]))
            if nseq > 1:
                arch = detect_rdna_arch(args["q"].device)
                kv_heads = int(key_cache.shape[2])
                has_win = win_left >= 0
                base_splits = default_num_splits_v2(arch, kv_heads, has_win)
                if has_win:
                    div = max(1, nseq // 2)
                    v2_splits = max(4, (base_splits + div - 1) // div)
                else:
                    v2_splits = max(4, (base_splits + nseq - 1) // nseq)
        shared_kv_rdna_v2_attention(
            args["q"],
            key_cache,
            value_cache,
            args["seqused_k"],
            args["block_table"],
            args["out"],
            scale=args["softmax_scale"],
            window=win_left,
            softcap=float(args["softcap"] or 0.0),
            sinks=args["sinks"],
            paths=paths,
            tree_rows=tree_rows,
            query_starts=query_starts,
            max_query_len=args["max_seqlen_q"],
            num_splits=v2_splits,
        )
        return True

    def _serve_rdna_shared_kv(
        self,
        kv_cache: torch.Tensor,
        args: dict,
        *,
        max_seq_len: int,
        paths: torch.Tensor | None = None,
        tree_rows: torch.Tensor | None = None,
        query_starts: torch.Tensor | None = None,
        force_batched_tree: bool = False,
    ) -> bool:
        if (
            not (envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN or force_batched_tree)
            or capture_native_verify.get()
        ):
            return False
        if (
            args["causal"] is not True
            or args["alibi_slopes"] is not None
            or args.get("mm_ranges_decode") is not None
            or args.get("mm_future_keys")
            or args.get("rswa_prefix_lens") is not None
            or args.get("chunk_lookback", -1) >= 0
            or args["kv_quant_mode"] != KVQuantMode.NONE
        ):
            return False
        win = args["window_size"]
        from vllm.platforms.rocm import on_gfx1151

        # Keep the short-context routes on their existing reductions on Strix.
        if (
            not force_batched_tree
            and on_gfx1151()
            and (args["max_seqlen_q"] != MAX_M_GLIMMER or (win and win[0] >= 0))
        ):
            return False
        win_left = -1
        if win is not None and win[0] >= 0:
            if win[1] != 0:
                return False
            win_left = int(win[0])
        min_seq = envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_MIN_SEQ
        if (
            not force_batched_tree
            and min_seq > 0
            and not torch.cuda.is_current_stream_capturing()
            and max_seq_len < min_seq
        ):
            return False
        if kv_cache.ndim != 4 or kv_cache.shape[-1] != 2 * self.head_size:
            return False
        kv_v = kv_cache.transpose(1, 2)
        key_cache, value_cache = kv_v.split(self.head_size, dim=-1)
        from vllm.v1.attention.ops.glimmer_rdna_shared_kv_attn_flydsl import (
            rdna_shared_kv_attention,
            supports_rdna_shared_kv_attention,
        )

        if not supports_rdna_shared_kv_attention(
            args["q"],
            key_cache,
            value_cache,
            args["out"],
            max_query_len=args["max_seqlen_q"],
        ):
            return False
        rdna_shared_kv_attention(
            args["q"],
            key_cache,
            value_cache,
            args["seqused_k"],
            args["block_table"],
            args["out"],
            scale=args["softmax_scale"],
            window=win_left,
            softcap=float(args["softcap"] or 0.0),
            sinks=args["sinks"],
            paths=paths,
            tree_rows=tree_rows,
            query_starts=query_starts,
            max_query_len=args["max_seqlen_q"],
        )
        return True

    def supports_batched_tree_graph(self, kv_cache: torch.Tensor) -> bool:
        """Whether FlyDSL shared-KV attention can serve batched segmented trees
        for this layer's KV cache (both Full and SWA layers on RDNA3/3.5/4)."""
        return (
            self._kv_quant_mode == KVQuantMode.NONE
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.ndim == 4
            and kv_cache.shape[2] in (16, 32, 64)
            and kv_cache.shape[-1] == 2 * self.head_size
            and self.head_size == 128
            and self.num_heads == 16 * self.num_kv_heads
            and (self.sliding_window[0] < 0 or self.sliding_window[1] == 0)
            and self.alibi_slopes is None
            and self.chunk_lookback < 0
        )

    def supports_tree_graph(self, kv_cache: torch.Tensor) -> bool:
        if (
            envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2
            and self._kv_quant_mode == KVQuantMode.NONE
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.ndim == 4
            and kv_cache.shape[1] in (1, 2)
            and kv_cache.shape[2] in (16, 64)
            and kv_cache.shape[-1] == 2 * self.head_size
            and self.head_size == 128
            and self.num_heads == 16 * self.num_kv_heads
            and self.sliding_window[0] < 0
        ):
            from vllm.platforms.rocm import on_gfx1100

            if on_gfx1100():
                return True
        stx_full_ok = (
            envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2
            or (
                envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2
                and envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_FULL_MIN_SEQ >= 0
            )
        ) and self.sliding_window[0] < 0
        stx_swa_ok = (
            envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2
            and self.sliding_window[0] >= 0
            and self.sliding_window[1] == 0
            and self.sliding_window[0] + 1 >= MAX_M_GLIMMER
        )
        if (
            (stx_full_ok or stx_swa_ok)
            and self._kv_quant_mode == KVQuantMode.NONE
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.ndim == 4
            and kv_cache.shape[1] in (1, 2)
            and kv_cache.shape[2] in (16, 64)
            and kv_cache.shape[-1] == 2 * self.head_size
            and self.head_size == 128
            and self.num_heads == 16 * self.num_kv_heads
        ):
            from vllm.platforms.rocm import on_gfx1151

            if on_gfx1151():
                return True
        if (
            envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2
            and self._kv_quant_mode == KVQuantMode.NONE
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.ndim == 4
            and kv_cache.shape[2] in (16, 32, 64)
            and kv_cache.shape[-1] == 2 * self.head_size
            and self.head_size == 128
            and self.num_heads == 16 * self.num_kv_heads
            and self.sliding_window[0] < 0
        ):
            return True
        if (
            envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN
            and self._kv_quant_mode == KVQuantMode.NONE
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.ndim == 4
            and kv_cache.shape[2] in (16, 32, 64)
            and kv_cache.shape[-1] == 2 * self.head_size
            and self.head_size == 128
            and self.num_heads == 16 * self.num_kv_heads
            and (self.sliding_window[0] < 0 or self.sliding_window[1] == 0)
        ):
            return True
        if not (
            envs.VLLM_ROCM_RDNA_ATTN_GLIMMER
            and supports_rowwise_decode()
            and supports_tree_decode()
            and self._kv_quant_mode == KVQuantMode.NONE
        ):
            return False
        layout = (
            KVLayout.NHD if kv_cache.stride(1) < kv_cache.stride(2) else KVLayout.HND
        )
        window = max(0, self.sliding_window[0] + 1)
        if window and self.sliding_window[1] != 0:
            return False
        variant = variant_for(
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            1,
            kv_cache.shape[2],
            layout,
            window,
            kv_cache.dtype,
            False,
        )
        return (
            variant is not None
            and not variant.dot_product
            and kv_cache.stride()[:3] == expected_kv_cache_strides(variant)
        )

    def _serve_rowwise_verify(
        self,
        kv_cache: torch.Tensor,
        args: dict,
        paths: torch.Tensor | None = None,
    ) -> bool:
        q, out = args["q"], args["out"]
        batch = args["seqused_k"].shape[0] > 1
        if batch and (paths is not None or not supports_rowwise_batch()):
            return False
        one = dict(
            args,
            q=q[:1],
            out=out[:1],
            seqused_k=args["seqused_k"][:1],
            block_table=args["block_table"][:1],
            max_seqlen_q=1,
        )
        built = self._prepare(kv_cache, **one)
        variant = self._variant
        if (
            built is None
            or variant is None
            or (paths is not None and variant.dot_product)
        ):
            return False
        module, _ = built
        rows = MAX_M_GLIMMER * (self._max_seqs if batch else 1)
        key = (variant, q.device, rows)
        scratch = _ROWWISE_SCRATCH.get(key)
        if scratch is None:
            scratch = make_scratch(variant, q.device, rows)
            _ROWWISE_SCRATCH[key] = scratch
        module.decode_attn(
            q,
            kv_cache,
            args["block_table"],
            out,
            *scratch,
            args["seqused_k"],
            args["softmax_scale"],
            tree_rows=paths,
            verify_rows=args["max_seqlen_q"],
            **({"rowwise_batch": True} if batch else {}),
        )
        return True

    def forward_tree(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        md: TritonAttentionMetadata,
        output: torch.Tensor,
        tree_rows: torch.Tensor,
        paths: torch.Tensor | None = None,
    ) -> bool:
        is_dyn_tree = bool(
            envs.VLLM_GLIMMER_BATCHED_TREE
            and envs.VLLM_GLIMMER_BATCHED_TREE_DYNAMIC_BUDGET
        )
        is_batched_tree_call = (
            envs.VLLM_GLIMMER_BATCHED_TREE
            and (
                (is_dyn_tree and 1 <= md.max_query_len <= MAX_M_GLIMMER)
                or (
                    not is_dyn_tree
                    and md.max_query_len in (8, 12, 16)
                    and (md.seq_lens.shape[0] > 1 or md.max_query_len in (8, 12))
                )
            )
            and query.shape[0] <= 64
        )
        use_uniform_tree_q = (
            query.shape[0] == md.seq_lens.shape[0] * md.max_query_len
            and not is_dyn_tree
        )
        tree_query_starts = None if use_uniform_tree_q else md.query_start_loc
        if (
            not (
                supports_tree_decode()
                or envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2
                or envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2
                or envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN
                or envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2
                or is_batched_tree_call
            )
            or (md.max_query_len != MAX_M_GLIMMER and not is_batched_tree_call)
        ):
            return False
        args = {
            "q": query,
            "out": output,
            "seqused_k": md.seq_lens,
            "block_table": md.block_table,
            "max_seqlen_q": md.max_query_len,
            "softmax_scale": self.scale,
            "causal": md.causal,
            "window_size": self.sliding_window,
            "alibi_slopes": self.alibi_slopes,
            "sinks": self.sinks,
            "softcap": self.logits_soft_cap,
            "mm_prefix_range": None,
            "rswa_prefix_lens": md.rswa_prefix_lens,
            "chunk_lookback": self.chunk_lookback,
            "kv_quant_mode": self._kv_quant_mode,
        }
        if self._serve_xtx_long_decode_v2(
            kv_cache,
            args,
            max_seq_len=md.max_seq_len,
            paths=paths,
            tree_rows=tree_rows,
        ):
            self.kernel_calls += 1
            return True
        if self._serve_strix_long_decode_v2(
            kv_cache,
            args,
            max_seq_len=md.max_seq_len,
            paths=paths,
            tree_rows=tree_rows,
        ):
            self.kernel_calls += 1
            return True
        if self._serve_rdna_shared_kv_v2(
            kv_cache,
            args,
            max_seq_len=md.max_seq_len,
            paths=paths,
            tree_rows=tree_rows,
            query_starts=tree_query_starts,
            force_batched_tree=is_batched_tree_call,
        ):
            logger.info_once("RDNA FlyDSL shared-KV v2 tree verification is active.")
            self.kernel_calls += 1
            return True
        if self._serve_rdna_shared_kv(
            kv_cache,
            args,
            max_seq_len=md.max_seq_len,
            paths=paths,
            tree_rows=tree_rows,
            query_starts=tree_query_starts,
            force_batched_tree=is_batched_tree_call,
        ):
            logger.info_once("RDNA FlyDSL shared-KV tree verification is active.")
            self.kernel_calls += 1
            return True
        if is_batched_tree_call:
            return False
        if (
            paths is not None
            and supports_rowwise_decode()
            and self._serve_rowwise_verify(kv_cache, args, paths)
        ):
            logger.info_once("RDNA row-wise tree verification is active.")
            self.kernel_calls += 1
            return True
        built = self._prepare(kv_cache, **args)
        if built is None or self._variant is None or self._variant.dot_product:
            return False
        logger.info_once("RDNA WMMA ancestor-masked verification is active.")
        self.kernel_calls += 1
        self._launch(built, kv_cache, args, tree_rows=tree_rows)
        return True

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The kernels when they can serve the call, else Triton's forward."""
        if (
            attn_metadata is None
            or output_scale is not None
            or output_block_scale is not None
        ):
            # Profiling and quantized output: Triton's.
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        assert isinstance(attn_metadata, RocmRdnaMetadata)
        n = attn_metadata.num_actual_tokens
        mm = layer.use_mm_prefix
        args = {
            "q": query[:n],
            "out": output[:n],
            "seqused_k": attn_metadata.seq_lens,
            "block_table": attn_metadata.block_table,
            "max_seqlen_q": attn_metadata.max_query_len,
            "softmax_scale": self.scale,
            "causal": attn_metadata.causal,
            "window_size": self.sliding_window,
            "alibi_slopes": self.alibi_slopes,
            "sinks": self.sinks,
            "softcap": self.logits_soft_cap,
            "mm_prefix_range": attn_metadata.mm_prefix_range_tensor if mm else None,
            "mm_future_keys": mm and attn_metadata.mm_future_keys,
            "mm_reach": attn_metadata.mm_reach if mm else -1,
            "mm_ranges_decode": attn_metadata.mm_ranges_decode if mm else None,
            "mm_prefix_clamp": getattr(layer, "mm_prefix_clamp_sliding_window", False),
            "rswa_prefix_lens": attn_metadata.rswa_prefix_lens,
            "chunk_lookback": self.chunk_lookback,
            "kv_quant_mode": self._kv_quant_mode,
        }
        nseq = attn_metadata.seq_lens.shape[0]
        max_query_len = attn_metadata.max_query_len
        if (
            attn_metadata.causal is False
            and envs.VLLM_ROCM_RDNA_ATTN_GLIMMER
            and args["mm_prefix_range"] is None
        ):
            args["mm_ranges_decode"], args["mm_prefix_range"] = non_causal_ranges(
                query.device, nseq
            )
            args["mm_future_keys"] = True
        if (
            os.getenv("GL15_ROCM_ONE_ROW_VERIFY") == "1"
            and nseq == 1
            and 1 < n == max_query_len <= 8
            and self.num_kv_heads == 2
            and args["causal"] is True
            and not args["mm_future_keys"]
        ):
            row = dict(args, max_seqlen_q=1, q=args["q"][:1], out=args["out"][:1])
            row["seqused_k"] = (args["seqused_k"] - (n - 1)).clamp_min_(1)
            built = self._prepare(kv_cache, **row)
            if built is not None:
                logger.info_once(
                    "Glimmer parity diagnostic uses native one-row target attention"
                )
                self._launch(built, kv_cache, row)
                for i in range(1, n):
                    row["q"] = args["q"][i : i + 1]
                    row["out"] = args["out"][i : i + 1]
                    row["seqused_k"] = (args["seqused_k"] - (n - i - 1)).clamp_min_(1)
                    self._launch(built, kv_cache, row)
                self.kernel_calls += n
                return output
        uniform = n == nseq * max_query_len
        batched_tree_paths = None
        dynamic_tree_varlen = False
        if (
            envs.VLLM_GLIMMER_TREE_DRAFT
            and envs.VLLM_GLIMMER_BATCHED_TREE
            and 1 <= max_query_len <= MAX_M_GLIMMER
            and n <= 64
            and args["causal"] is True
            and not args["mm_future_keys"]
            and args["mm_ranges_decode"] is None
            and not capture_native_verify.get()
        ):
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
                batched_rowwise_graph_paths,
                parse_batched_tree_max_reqs,
            )

            is_dyn = bool(envs.VLLM_GLIMMER_BATCHED_TREE_DYNAMIC_BUDGET)
            max_batched_reqs = parse_batched_tree_max_reqs(
                envs.VLLM_GLIMMER_BATCHED_TREE_MAX_REQS, dynamic=is_dyn
            )
            if is_dyn and nseq >= 1:
                from vllm.v1.worker.gpu.spec_decode.dflash2.tree_dynamic import (
                    batched_dynamic_graph_paths,
                )

                batched_tree_paths = batched_dynamic_graph_paths(query.device)
                dynamic_tree_varlen = True
            elif (
                not is_dyn
                and uniform
                and max_query_len in (8, 12, 16)
                and (nseq > 1 or max_query_len in (8, 12))
                and 1 <= nseq <= max_batched_reqs
            ):
                b_paths, _ = batched_rowwise_graph_paths(query.device, max_query_len)
                batched_tree_paths = b_paths[:n]
        use_uniform_q = uniform and not dynamic_tree_varlen
        if (
            envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2
            and uniform
            and nseq == 1
            and 1 <= max_query_len <= MAX_M_GLIMMER
            and args["causal"] is True
            and not args["mm_future_keys"]
            and args["mm_ranges_decode"] is None
        ):
            shared_paths = None
            if envs.VLLM_GLIMMER_TREE_DRAFT and max_query_len == MAX_M_GLIMMER:
                from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
                    rowwise_graph_paths,
                )

                shared_paths, _ = rowwise_graph_paths(query.device)
            if self._serve_xtx_long_decode_v2(
                kv_cache,
                args,
                max_seq_len=attn_metadata.max_seq_len,
                paths=shared_paths,
            ):
                self.kernel_calls += 1
                return output
        if (
            (
                envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2
                or envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2
            )
            and uniform
            and nseq == 1
            and 1 <= max_query_len <= MAX_M_GLIMMER
            and args["causal"] is True
            and not args["mm_future_keys"]
            and args["mm_ranges_decode"] is None
        ):
            shared_paths = None
            if envs.VLLM_GLIMMER_TREE_DRAFT and max_query_len == MAX_M_GLIMMER:
                from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
                    rowwise_graph_paths,
                )

                shared_paths, _ = rowwise_graph_paths(query.device)
            if self._serve_strix_long_decode_v2(
                kv_cache,
                args,
                max_seq_len=attn_metadata.max_seq_len,
                paths=shared_paths,
            ):
                self.kernel_calls += 1
                return output
        if (
            envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2
            and 1 <= max_query_len <= MAX_M_GLIMMER
            and args["causal"] is True
            and not args["mm_future_keys"]
            and args["mm_ranges_decode"] is None
        ):
            shared_paths = batched_tree_paths
            if (
                shared_paths is None
                and nseq == 1
                and envs.VLLM_GLIMMER_TREE_DRAFT
                and max_query_len == MAX_M_GLIMMER
            ):
                from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
                    rowwise_graph_paths,
                )

                shared_paths, _ = rowwise_graph_paths(query.device)
            if self._serve_rdna_shared_kv_v2(
                kv_cache,
                args,
                max_seq_len=attn_metadata.max_seq_len,
                paths=shared_paths,
                query_starts=None if use_uniform_q else attn_metadata.query_start_loc,
                force_batched_tree=batched_tree_paths is not None,
            ):
                logger.info_once("RDNA FlyDSL shared-KV v2 attention is active.")
                self.kernel_calls += 1
                return output
        if (
            (
                envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN
                or batched_tree_paths is not None
            )
            and 1 <= max_query_len <= MAX_M_GLIMMER
            and args["causal"] is True
            and not args["mm_future_keys"]
            and args["mm_ranges_decode"] is None
        ):
            shared_paths = batched_tree_paths
            if (
                shared_paths is None
                and nseq == 1
                and envs.VLLM_GLIMMER_TREE_DRAFT
                and max_query_len == MAX_M_GLIMMER
            ):
                from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
                    rowwise_graph_paths,
                )

                shared_paths, _ = rowwise_graph_paths(query.device)
            if self._serve_rdna_shared_kv(
                kv_cache,
                args,
                max_seq_len=attn_metadata.max_seq_len,
                paths=shared_paths,
                query_starts=None if use_uniform_q else attn_metadata.query_start_loc,
                force_batched_tree=batched_tree_paths is not None,
            ):
                logger.info_once("RDNA FlyDSL shared-KV attention is active.")
                self.kernel_calls += 1
                return output
        join_rowwise = (
            self._glimmer_join_native
            and supports_rowwise_batch()
            and (self.num_heads, self.num_kv_heads, self.head_size) == (32, 2, 128)
            and query.dtype == torch.bfloat16
        )
        if (
            envs.VLLM_ROCM_GLIMMER_ROWWISE_VERIFY
            and uniform
            and (nseq == 1 or join_rowwise)
            and (max_query_len > 1 or (join_rowwise and nseq > 1))
            and max_query_len <= MAX_M_GLIMMER
            # A short prompt with no prefix is prefill. The 16-row graph
            # retains the verifier recorded for its fixed capture shape.
            and (
                join_rowwise
                or _can_verify_glimmer_rows(max_query_len, attn_metadata.max_seq_len)
            )
            and args["causal"] is True
            and args["mm_ranges_decode"] is None
            and supports_rowwise_decode()
        ):
            paths = None
            if (
                nseq == 1
                and envs.VLLM_GLIMMER_TREE_DRAFT
                and max_query_len == MAX_M_GLIMMER
            ):
                from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
                    rowwise_graph_paths,
                )

                paths, _ = rowwise_graph_paths(query.device)
            if self._serve_rowwise_verify(kv_cache, args, paths):
                self.kernel_calls += 1
                return output
        if uniform and max_query_len <= max_decode_tokens():
            # Decode: every sequence the same M.
            built = self._prepare(kv_cache, **args)
            if built is not None:
                self.kernel_calls += 1
                self._launch(built, kv_cache, args)
                return output
        if (
            nseq > 1
            and join_rowwise
            and envs.VLLM_ROCM_GLIMMER_ROWWISE_VERIFY
            and args["causal"] is True
            and not args["mm_future_keys"]
            and args["mm_ranges_decode"] is None
            and not torch.cuda.is_current_stream_capturing()
            and self._serve_glimmer_join(kv_cache, attn_metadata, args)
        ):
            self.kernel_calls += 1
            return output
        if self._glimmer_gfx1100:
            if self._glimmer_join_native:
                # A joined prompt must keep the leading decode tokens on the
                # decode kernel. Only the prompt suffix needs the prefill plan.
                mixed = (
                    args["causal"] is True
                    and not args["mm_future_keys"]
                    and self._serve_mixed(kv_cache, attn_metadata, args)
                )
                if mixed or self._serve_prefill(kv_cache, attn_metadata, args):
                    logger.info_once("ROCM_RDNA_ATTN Glimmer native join is active.")
                    self.kernel_calls += 1
                    return output
            elif (
                envs.VLLM_ROCM_RDNA_ATTN_GLIMMER_PREFILL
                and nseq == 1
                and attn_metadata.causal is True
                and max_query_len >= PREFILL_MIN_M
                and self._serve_prefill(kv_cache, attn_metadata, args)
            ):
                logger.info_once(
                    "ROCM_RDNA_ATTN gfx1100 causal prompt kernel is active."
                )
                self.kernel_calls += 1
                return output
        elif (
            (max_query_len > MAX_M or not uniform)
            and (
                self._serve_mixed(kv_cache, attn_metadata, args)
                or self._serve_prefill(kv_cache, attn_metadata, args)
            )
        ):
            self.kernel_calls += 1
            return output
        if self._glimmer_join_native:
            self._reject(
                f"Glimmer join: no native route for {nseq} requests, "
                f"max_query_len={max_query_len}, page={kv_cache.shape[2]}"
            )
        self.fallback_calls += 1
        return super().forward(
            layer, query, key, value, kv_cache, attn_metadata, output
        )

    def _serve_glimmer_join(
        self, kv_cache: torch.Tensor, md: RocmRdnaMetadata, args: dict
    ) -> bool:
        """Use each request's solo decode or prefill schedule in a mixed step."""
        starts = md.query_start_loc_cpu
        lengths = md.seq_lens_cpu
        if (
            starts is None
            or lengths is None
            or starts.numel() != args["seqused_k"].numel() + 1
            or lengths.numel() < args["seqused_k"].numel()
        ):
            return False
        offsets = starts.tolist()
        seq_lens = lengths[: len(offsets) - 1].tolist()
        for i, (start, stop, seq_len) in enumerate(
            zip(offsets[:-1], offsets[1:], seq_lens, strict=True)
        ):
            row_args = dict(
                args,
                q=args["q"][start:stop],
                out=args["out"][start:stop],
                seqused_k=args["seqused_k"][i : i + 1],
                block_table=args["block_table"][i : i + 1],
                max_seqlen_q=stop - start,
            )
            if stop - start <= MAX_M_GLIMMER:
                if not self._serve_rowwise_verify(kv_cache, row_args):
                    return False
                continue
            launch = self._prepare_prefill(
                kv_cache, md, row_args, first=i, max_seq_len=seq_len
            )
            if launch is None:
                return False
            launch()
        return True

    def _serve_mixed(
        self, kv_cache: torch.Tensor, md: TritonAttentionMetadata, kwargs: dict
    ) -> bool:
        """Leading decodes on the decode kernel, the rest on the prefill
        kernel; False if a kernel cannot take its part."""
        nd = getattr(md, "num_decodes", 0)
        ndt = getattr(md, "num_decode_tokens", 0)
        nseq = kwargs["seqused_k"].shape[0]
        if not 0 < nd < nseq or torch.cuda.is_current_stream_capturing():
            return False
        decodes, prefills = dict(kwargs), dict(kwargs)
        for k in ("q", "out"):
            decodes[k], prefills[k] = kwargs[k][:ndt], kwargs[k][ndt:]
        for k in ("seqused_k", "block_table"):
            decodes[k], prefills[k] = kwargs[k][:nd], kwargs[k][nd:]
        starts = getattr(md, "query_start_loc_cpu", None)
        if starts is not None and starts.numel() > nd:
            dec_lens = starts[1 : nd + 1] - starts[:nd]
            decode_max_q = int(dec_lens.max().item())
            decode_uniform = bool((dec_lens == decode_max_q).all().item())
        else:
            decode_max_q = max(1, ndt // nd)
            decode_uniform = ndt == nd * decode_max_q
        decodes["max_seqlen_q"] = decode_max_q
        rowwise = (
            decode_uniform
            and self._glimmer_join_native
            and envs.VLLM_ROCM_GLIMMER_ROWWISE_VERIFY
            and supports_rowwise_batch()
            and decodes["causal"] is True
            and decodes["mm_ranges_decode"] is None
            and decode_max_q <= MAX_M_GLIMMER
        )
        shared_kv_eligible = (
            1 <= decode_max_q <= MAX_M_GLIMMER
            and ndt <= 64
            and decodes["causal"] is True
            and decodes["mm_ranges_decode"] is None
            and not decodes.get("mm_future_keys")
            and (
                not decode_uniform
                or envs.VLLM_GLIMMER_BATCHED_TREE
                or envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN
            )
            and self.supports_batched_tree_graph(kv_cache)
        )
        # Avoid calling _prepare() (which logs a Triton fallback warning) for
        # ragged dynamic decode spans or non-power-of-two query lengths (e.g.
        # q_len=3, 10) when FlyDSL shared-KV serves them natively.
        prefer_shared_kv = shared_kv_eligible and (
            not decode_uniform or decode_max_q not in (1, 2, 4, 8, 16)
        )
        built = None
        if not rowwise and not prefer_shared_kv:
            built = self._prepare(kv_cache, **decodes)
        use_shared_kv = not rowwise and built is None and shared_kv_eligible
        if not rowwise and built is None and not use_shared_kv:
            return False
        launch_prefills = self._prepare_prefill(kv_cache, md, prefills, first=nd)
        if launch_prefills is None:
            return False
        if rowwise:
            # These requests can reuse the same row-wise scratch on one stream.
            if not self._serve_rowwise_verify(kv_cache, decodes):
                return False
            launch_prefills()
            return True
        if use_shared_kv:
            q_starts = None if decode_uniform else md.query_start_loc[: nd + 1]
            served = self._serve_rdna_shared_kv_v2(
                kv_cache,
                decodes,
                max_seq_len=md.max_seq_len,
                paths=None,
                query_starts=q_starts,
                force_batched_tree=True,
            ) or self._serve_rdna_shared_kv(
                kv_cache,
                decodes,
                max_seq_len=md.max_seq_len,
                paths=None,
                query_starts=q_starts,
                force_batched_tree=True,
            )
            if not served:
                return False
            launch_prefills()
            return True
        # Decodes on a side stream fill the SIMDs a narrow prefill leaves.
        main = torch.cuda.current_stream()
        side = _side_stream(main.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            assert built is not None
            self._launch(built, kv_cache, decodes)
        launch_prefills()
        main.wait_stream(side)
        return True

    def _serve_prefill(
        self, kv_cache: torch.Tensor, md: RocmRdnaMetadata, kwargs: dict
    ) -> bool:
        """Run the prefill kernel; False if it cannot serve the call."""
        launch = self._prepare_prefill(kv_cache, md, kwargs)
        if launch is None:
            return False
        launch()
        return True

    def _prepare_prefill(
        self,
        kv_cache: torch.Tensor,
        md: TritonAttentionMetadata,
        kwargs: dict,
        first: int = 0,
        max_seq_len: int | None = None,
    ) -> Callable[[], None] | None:
        """The prefill launch for the sequences from `first` on, or None.

        Not under CUDA-graph capture: the launch depends on the host's M and S.
        """
        if torch.cuda.is_current_stream_capturing():
            return None
        win = self._served_window(kwargs)
        if win is None or not self._served_tensors(kv_cache, kwargs, None):
            return None
        block_size = kv_cache.shape[2]
        kv_row = 2 * self.head_size
        hnd = (block_size * self.num_kv_heads * kv_row, block_size * kv_row, kv_row)
        if (kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)) != hnd:
            self._reject("prefill: KV cache is not the packed HND layout")
            return None
        q, out = kwargs["q"], kwargs["out"]
        hq, hkv, d = self.num_heads, self.num_kv_heads, self.head_size
        if (
            win
            and self._window_covers_seqs
            and prefill_variant_for(
                hq, hkv, d, block_size, KVLayout.HND, win, q.dtype, PREFILL_MIN_M
            )
            is None
        ):
            win = 0
        m = q.shape[0]
        nseq = kwargs["seqused_k"].shape[0]
        # A batch, or fewer tokens than the first build serves: a plan.
        planned = nseq > 1 or m < PREFILL_MIN_M
        # Ranges whose query tokens see no later keys leave the mask causal.
        mm_ranges = kwargs["mm_prefix_range"] if kwargs.get("mm_future_keys") else None
        if mm_ranges is not None:
            mm_ranges = mm_ranges[first : first + nseq] if planned else mm_ranges[first]
        if (
            (
                (win == 0 and envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2)
                or (win == 2048 and envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2)
            )
            and not planned
            and kwargs["causal"] is True
            and mm_ranges is None
            and q.dtype == torch.bfloat16
            and d == 128
            and hq == 16 * hkv
            and hkv in (1, 2)
            and block_size in (16, 64)
            and m >= 256
        ):
            from vllm.v1.attention.ops.rdna4_prefill_attn_v2_flydsl import (
                is_rdna4_prefill_attn_v2_supported,
                rdna4_prefill_attn_v2,
            )

            if is_rdna4_prefill_attn_v2_supported(q.device):
                if win == 0:
                    logger.info_once(
                        "RDNA4 FlyDSL prefill attention v2 (%s) is active.",
                        envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE,
                    )
                else:
                    logger.info_once(
                        "RDNA4 FlyDSL prefill SWA v2 (%s, win=%d) is active.",
                        envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE,
                        win,
                    )
                bt = kwargs["block_table"]
                seqlens = kwargs["seqused_k"]
                scale = kwargs["softmax_scale"]
                return lambda: rdna4_prefill_attn_v2(
                    q, kv_cache, bt, out, seqlens, scale, window=win
                )
        if (
            (
                (win == 0 and envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2)
                or (win == 2048 and envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_SWA_V2)
            )
            and not planned
            and kwargs["causal"] is True
            and mm_ranges is None
            and q.dtype == torch.bfloat16
            and d == 128
            and hq == 16 * hkv
            and hkv in (1, 2)
            and block_size in (16, 64)
            and m >= 128
        ):
            from vllm.v1.attention.ops.xtx_prefill_attn_v2_flydsl import (
                is_xtx_prefill_attn_v2_supported,
                resolve_xtx_prefill_variant,
                xtx_prefill_attn_v2,
            )

            if is_xtx_prefill_attn_v2_supported(q.device):
                vname = resolve_xtx_prefill_variant(m, hkv)
                if win == 0:
                    logger.info_once(
                        "XTX FlyDSL prefill attention v2 (%s) is active.",
                        vname,
                    )
                else:
                    logger.info_once(
                        "XTX FlyDSL prefill SWA v2 (%s, win=%d) is active.",
                        vname,
                        win,
                    )
                bt = kwargs["block_table"]
                seqlens = kwargs["seqused_k"]
                scale = kwargs["softmax_scale"]
                return lambda: xtx_prefill_attn_v2(
                    q, kv_cache, bt, out, seqlens, scale, window=win
                )
        if (
            (
                (win == 0 and envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2)
                or (win == 2048 and envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2)
            )
            and not planned
            and kwargs["causal"] is True
            and mm_ranges is None
            and q.dtype == torch.bfloat16
            and d == 128
            and hq == 16 * hkv
            and hkv in (1, 2)
            and block_size in (16, 64)
            and m >= 128
        ):
            from vllm.v1.attention.ops.strix_prefill_attn_v2_flydsl import (
                is_strix_prefill_attn_v2_supported,
                resolve_strix_prefill_variant,
                strix_prefill_attn_v2,
            )

            if is_strix_prefill_attn_v2_supported(q.device):
                vname = resolve_strix_prefill_variant(m)
                if win == 0:
                    logger.info_once(
                        "Strix FlyDSL prefill attention v2 (%s) is active.",
                        vname,
                    )
                else:
                    logger.info_once(
                        "Strix FlyDSL prefill SWA v2 (%s, win=%d) is active.",
                        vname,
                        win,
                    )
                bt = kwargs["block_table"]
                seqlens = kwargs["seqused_k"]
                scale = kwargs["softmax_scale"]
                return lambda: strix_prefill_attn_v2(
                    q, kv_cache, bt, out, seqlens, scale, window=win, variant=vname
                )
        if planned:
            # The host's copy must be this step's.
            starts = getattr(md, "query_start_loc_cpu", None)
            if (
                starts is None
                or starts.shape[0] != first + nseq + 1
                or int(starts[-1]) - int(starts[first]) != m
            ):
                self._reject("prefill batch without the host's query starts")
                return None
        if planned:
            variant, plan, head_group, starts = self._plan(
                cast(RocmRdnaMetadata, md), block_size, win, first, q
            )
        else:
            variant = prefill_variant_for(
                hq, hkv, d, block_size, KVLayout.HND, win, q.dtype, m
            )
        module = load_prefill(variant) if variant is not None else None
        if variant is None or module is None:
            self._reject(
                f"prefill of {m} query tokens: no build in _rocm_C for "
                f"{hq}/{hkv}/{d} window {win} page {block_size} {q.dtype}"
            )
            return None
        # Sized for every build of the shape.
        shape = (hq, hkv, d, block_size, win, q.dtype)
        scratch_key = (shape, q.device)
        scratch = _PREFILL_SCRATCH.get(scratch_key)
        if scratch is None or scratch[1].numel() < 2 * variant.scratch_rows(q.device):
            scratch = make_prefill_scratch(
                [*prefill_variants(*shape), variant], q.device
            )
            _PREFILL_SCRATCH[scratch_key] = scratch
        args = (
            q,
            kv_cache,
            kwargs["block_table"],
            out,
            *scratch,
            kwargs["seqused_k"],
        )
        if not planned:
            # Only sizes the KV split.
            return lambda: module.prefill_attn(
                *args,
                max(md.max_seq_len if max_seq_len is None else max_seq_len, m),
                kwargs["softmax_scale"],
                mm_ranges,
            )
        if not plan.shape[0]:
            return lambda: None
        return lambda: module.prefill_attn(
            *args,
            md.max_seq_len,
            kwargs["softmax_scale"],
            mm_ranges,
            plan=plan,
            query_start_loc=starts,
            head_group=head_group,
        )

    def _plan(
        self,
        md: RocmRdnaMetadata,
        block_size: int,
        win: int,
        first: int,
        q: torch.Tensor,
    ) -> tuple[Any, torch.Tensor, int, torch.Tensor]:
        """This step's build, plan, head group and device query starts for the
        sequences from `first` on; made by the first layer, shared by the
        rest."""
        key = (win, first)
        cached = md.plans.get(key)
        if cached is None:
            assert md.query_start_loc_cpu is not None
            base = int(md.query_start_loc_cpu[first])
            starts = (md.query_start_loc_cpu[first:] - base).numpy()
            nseq = starts.shape[0] - 1
            seq_lens = (
                md.seq_lens_cpu[first : first + nseq].numpy()
                if md.seq_lens_cpu is not None
                else np.full(nseq, md.max_seq_len)
            )
            variant, head_group = prefill_batch_variant_for(
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                block_size,
                KVLayout.HND,
                win,
                q.dtype,
                starts,
                seq_lens,
            )
            plan = device_plan = None
            if variant is not None:
                plan, head_group = plan_prefill(
                    starts,
                    seq_lens,
                    variant,
                    win,
                    prefill_target_workgroups(q.device),
                    head_group,
                )
                plan = torch.from_numpy(plan).pin_memory()
                device_plan = plan.to(q.device, non_blocking=True)
            cached = md.plans[key] = (
                variant,
                plan,
                device_plan,
                head_group,
                md.query_start_loc[first:] - base if first else md.query_start_loc,
            )
        variant, _, device_plan, head_group, device_starts = cached
        return variant, device_plan, head_group, device_starts

    def _launch(
        self,
        built: _Built,
        kv_cache: torch.Tensor,
        kwargs: dict,
        *,
        tree_rows: torch.Tensor | None = None,
    ) -> None:
        module, (acc, softmax_max, softmax_sum, arrivals) = built
        assert self._variant is not None
        q, out = kwargs["q"], kwargs["out"]
        m = kwargs["max_seqlen_q"]
        pad = self._variant.max_query_len - m
        if pad:
            # The kernel anchors its last query at the last key.
            q = F.pad(q.view(-1, m, *q.shape[1:]), (0, 0, 0, 0, pad, 0))
            q = q.flatten(0, 1)
            kernel_out = torch.empty_like(q)
        else:
            kernel_out = out
        # Called directly: this runs under CUDA-graph capture.
        options = {"query_padding": pad} if pad else {}
        if tree_rows is not None:
            options["tree_rows"] = tree_rows
        module.decode_attn(
            q,
            kv_cache,
            kwargs["block_table"],
            kernel_out,
            acc,
            softmax_max,
            softmax_sum,
            arrivals,
            # A device tensor, so CUDA graphs follow the sequence length.
            kwargs["seqused_k"],
            kwargs["softmax_scale"],
            kwargs.get("mm_ranges_decode"),
            **options,
        )
        if pad:
            out.view(-1, m, *out.shape[1:]).copy_(
                kernel_out.view(-1, m + pad, *out.shape[1:])[:, pad:]
            )
