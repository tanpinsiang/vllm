# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, shape-exact BF16 GEMM dispatch for the gfx950 Glimmer cache."""

import csv
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class Plan:
    backend: str
    preshuffle: bool
    solution: int
    split_k: int
    kernel: str


@cache
def read_plans(path: str) -> dict[tuple[int, int], dict[int, Plan]]:
    plans: dict[tuple[int, int], dict[int, Plan]] = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            if row["selected"] != "1":
                continue
            if (
                row["gfx"] != "gfx950"
                or int(row["cu_num"]) != 256
                or row["dtype"] != "torch.bfloat16"
                or row["outdtype"] != "torch.bfloat16"
                or any(row[key] != "False" for key in ("bias", "scaleAB"))
            ):
                raise ValueError(f"Unsupported Glimmer BF16 tuning row: {row}")
            m, n, k = (int(row[x]) for x in ("M", "N", "K"))
            plan = Plan(
                row["libtype"],
                row["bpreshuffle"] == "True",
                int(row["solidx"]),
                int(row["splitK"] or "0"),
                row["kernelName"],
            )
            if plan.backend not in (
                "asm",
                "hipblaslt",
                "opus",
                "ck",
                "triton",
                "tunable",
            ) or (plan.preshuffle and plan.backend not in ("asm", "hipblaslt")):
                raise ValueError(f"Unsupported Glimmer BF16 plan: {plan}")
            group = plans.setdefault((n, k), {})
            if m in group:
                raise ValueError(f"Duplicate Glimmer BF16 plan for {(m, n, k)}")
            group[m] = plan
    return plans


@cache
def init_hipblaslt() -> None:
    import aiter

    aiter.hipb_create_extension()


@cache
def init_tunable(path: str) -> None:
    torch.cuda.tunable.enable(True)
    torch.cuda.tunable.tuning_enable(False)
    if not torch.cuda.tunable.read_file(path):
        raise ValueError(f"Could not load Glimmer TunableOp results from {path}")


def bind(layer: torch.nn.Module, weight: torch.Tensor) -> None:
    path = envs.VLLM_ROCM_GLIMMER_INT4_BF16_TUNED_CSV
    if path is None:
        raise ValueError("VLLM_ROCM_GLIMMER_INT4_BF16_TUNED_CSV is required")
    plans = read_plans(path).get(tuple(weight.shape), {})
    if any(plan.backend == "hipblaslt" for plan in plans.values()):
        init_hipblaslt()
    if any(plan.backend == "tunable" for plan in plans.values()):
        tunable_path = envs.VLLM_ROCM_GLIMMER_INT4_BF16_TUNABLE_CSV
        if tunable_path is None:
            raise ValueError("VLLM_ROCM_GLIMMER_INT4_BF16_TUNABLE_CSV is required")
        init_tunable(tunable_path)
    if any(plan.preshuffle for plan in plans.values()):
        from aiter.ops.shuffle import shuffle_weight

        layer.register_buffer(
            "glimmer_bf16_shuffled", shuffle_weight(weight), persistent=False
        )
    layer.glimmer_bf16_tuned_plans = plans
    if plans:
        logger.info_once(
            "Glimmer tuned BF16 N=%d K=%d with %d row counts",
            weight.shape[0],
            weight.shape[1],
            len(plans),
        )


def linear(x: torch.Tensor, weight: torch.Tensor, plan: Plan) -> torch.Tensor:
    import aiter

    if plan.backend == "asm":
        out = x.new_empty((x.shape[0], weight.shape[0]))
        return aiter.gemm_a16w16_asm(
            x,
            weight,
            out,
            splitK=plan.split_k,
            kernelName=plan.kernel,
            bpreshuffle=plan.preshuffle,
        )
    if plan.backend == "hipblaslt":
        return aiter.hipb_mm(
            x, weight.T, plan.solution, out_dtype=x.dtype, bpreshuffle=plan.preshuffle
        )
    if plan.backend == "opus":
        return aiter.gemm_a16w16_opus(
            x,
            weight,
            kernelId=None if plan.solution < 0 else plan.solution,
            splitK=plan.split_k,
        )
    if plan.backend == "ck":
        from aiter.ops.batched_gemm_op_bf16 import batched_gemm_bf16_CK

        return batched_gemm_bf16_CK(x[None], weight[None])[0]
    if plan.backend == "triton":
        from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

        return gemm_a16w16(x, weight)
    return F.linear(x, weight)
