# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal suffix assist for greedy MTP drafts (VLLM_MISTRAL_MTP_SUFFIX_ASSIST=1).

After the ordinary MTP steps, each greedy request looks up the latest earlier
occurrence of its last `SUFFIX_LEN` committed tokens inside the last
`WINDOW` committed tokens. When the first MTP draft equals the token that
followed that occurrence, draft tokens 2..K are replaced with the tokens that
followed it. The target verifies the updated proposals. Sampled, padded,
prefilling and too-short rows keep the original drafts.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)

SUFFIX_LEN = 8
WINDOW = 256


@triton.jit
def _mtp_suffix_assist_kernel(
    draft_tokens_ptr,  # *int64 [num_reqs, draft_stride]  (in/out)
    draft_stride,
    token_ids_ptr,  # *int32 [max_num_reqs, token_stride]  committed history
    token_stride,
    total_len_ptr,  # *int32 [max_num_reqs]
    idx_mapping_ptr,  # *int64 [num_reqs]
    temperature_ptr,  # *fp32 [max_num_reqs]
    num_sampled_ptr,  # *int32 [num_reqs]
    max_model_len,
    S: tl.constexpr,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b)
    if req < 0:
        return
    if tl.load(num_sampled_ptr + b) <= 0:
        return
    if tl.load(temperature_ptr + req) != 0.0:
        return
    T = tl.load(total_len_ptr + req).to(tl.int64)
    if (T < S + K) | (max_model_len < T):
        return
    row = token_ids_ptr + req * token_stride

    # Candidate q = end (exclusive) of an earlier copy of the suffix. The
    # copy and its continuation lie in the committed window H[lo:T],
    # lo = max(T - WINDOW, 0): lo + S <= q <= T - K.
    q_hi = T - K
    q_lo = tl.maximum(T - WINDOW, 0) + S
    best = tl.full((), -1, tl.int64)
    for start in tl.static_range(0, WINDOW, BLOCK):
        q = q_lo + start + tl.arange(0, BLOCK).to(tl.int64)
        ok = q <= q_hi
        for j in tl.static_range(0, S):
            want = tl.load(row + (T - S + j))
            got = tl.load(row + (q - S + j), mask=ok, other=-1)
            ok = ok & (got == want)
        best = tl.maximum(best, tl.max(tl.where(ok, q, -1), axis=0))
    if best < 0:
        return

    k = tl.arange(0, K_PO2)
    cont = tl.load(row + best + k, mask=k < K, other=0).to(tl.int64)
    first = tl.sum(tl.where(k == 0, cont, 0))
    d0 = tl.load(draft_tokens_ptr + b * draft_stride)
    if d0 != first:
        return
    tl.store(draft_tokens_ptr + b * draft_stride + k, cont, mask=(k >= 1) & (k < K))


def mtp_suffix_assist(
    draft_tokens: torch.Tensor,  # [num_reqs, K] int64, modified in place
    token_ids: torch.Tensor,  # [max_num_reqs, max_model_len] int32
    total_len: torch.Tensor,  # [max_num_reqs] int32
    idx_mapping: torch.Tensor,  # [num_reqs] int64
    temperature: torch.Tensor,  # [max_num_reqs] fp32
    num_sampled: torch.Tensor,  # [num_reqs] int32
    window: int = WINDOW,
) -> None:
    num_reqs, k = draft_tokens.shape
    if num_reqs == 0 or k < 2:
        return
    block = min(window, 256)
    assert window % block == 0
    _mtp_suffix_assist_kernel[(num_reqs,)](
        draft_tokens,
        draft_tokens.stride(0),
        token_ids,
        token_ids.stride(0),
        total_len,
        idx_mapping,
        temperature,
        num_sampled,
        token_ids.shape[1],
        S=SUFFIX_LEN,
        K=k,
        K_PO2=triton.next_power_of_2(k),
        WINDOW=window,
        BLOCK=block,
    )


class SuffixMTPSpeculator(MTPSpeculator):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: "RequestState",
    ):
        super().__init__(vllm_config, device)
        self.req_states = req_states
        # The draft temperature can be zero on a sampled request.
        self.target_temperature: torch.Tensor | None = None
        logger.info(
            "MTP suffix assist on: %s, suffix %d, window %d",
            type(self).__name__,
            SUFFIX_LEN,
            WINDOW,
        )

    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler):
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        self.target_temperature = sampler.sampling_states.temperature.gpu

    def propose(self, input_batch, *args: Any, **kwargs: Any) -> torch.Tensor:
        draft_tokens = super().propose(input_batch, *args, **kwargs)
        if self.target_temperature is not None and not kwargs.get("dummy_run"):
            mtp_suffix_assist(
                draft_tokens,
                self.req_states.all_token_ids.gpu,
                self.req_states.total_len.gpu,
                self.idx_mapping[: input_batch.num_reqs],
                self.target_temperature,
                kwargs["num_sampled"] if "num_sampled" in kwargs else args[4],
            )
        return draft_tokens
