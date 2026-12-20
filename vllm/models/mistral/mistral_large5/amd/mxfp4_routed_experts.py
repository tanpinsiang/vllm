# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 packed MXFP4 experts on ROCm."""

from collections.abc import Callable, Hashable
from functools import partial
from importlib import import_module
from typing import Any, cast
from weakref import WeakMethod

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
    _FP8_MAX,
    _TINY,
    _quant_mxfp8_tile,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    mxfp4_mxfp8_moe_quant_config,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.online.mxfp4 import (
    _quantize_mxfp4_moe_weight,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload.layerwise import (
    get_layerwise_info,
    initialize_online_processing,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.models.mistral.mistral_large5.amd import is_rdna
from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2
from vllm.models.mistral.mistral_large5.amd.rdna_decode import (
    GFX950,
    GFX1151,
    GFX1201,
    INVARIANT,
    MAX_DECODE_TOKENS,
)
from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import (
    _activate,
    rdna_mxfp4_experts,
    reduce_experts,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

MX_BLOCK = 32


@triton.jit
def _load_shuffled(W, S, row, k, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # AITER packs 16 rows of FP4 bytes and 32 rows of E8M0 scales per tile.
    wr = row // 16 + tl.arange(0, BN // 16)
    wc = k * (BK * 8) + tl.arange(0, BK * 8)
    w = tl.load(W + wr[:, None] * (K * 8) + wc[None, :])
    w = w.reshape(BN // 16, BK // 32, 16, 16).permute(0, 2, 1, 3)
    sr = row // 32 + tl.arange(0, BN // 32)
    sc = k * BK + tl.arange(0, BK)
    s = tl.load(S + sr[:, None] * K + sc[None, :])
    s = s.reshape(BN // 32, BK // 256, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2)
    return w.reshape(BN, BK // 2), s.reshape(BN, BK // 32)


@triton.jit
def _expert_gemm(
    A,
    A_SCALE,
    W,
    W_SCALE,
    OUT,
    OUT_SCALE,
    SORTED_IDS,
    EXPERT_IDS,
    NUM_PADDED,
    ROUTE_IDS,
    ROUTE_WEIGHTS,
    NUM_ROUTES,
    CLAMP,
    STRIDE_ASM,
    STRIDE_ASK,
    FP8_MAX: tl.constexpr,
    TINY: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A_DIV: tl.constexpr,
    APPLY_WEIGHTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SHUFFLED: tl.constexpr = False,
):
    pm, pn = tl.program_id(0), tl.program_id(1)
    if SORTED_IDS is None:
        # At low occupancy almost every route needs its own expert tile.
        r = tl.where(tl.arange(0, BM) == 0, pm, NUM_ROUTES).to(tl.int64)
        e = tl.maximum(tl.load(ROUTE_IDS + pm), 0).to(tl.int64)
    else:
        if pm * BM >= tl.load(NUM_PADDED):
            return
        r = tl.load(SORTED_IDS + pm * BM + tl.arange(0, BM)).to(tl.int64)
        e = tl.load(EXPERT_IDS + pm).to(tl.int64)
    live = r < NUM_ROUTES
    n = pn * BN + tl.arange(0, BN)
    ak = tl.arange(0, BK)
    wk = tl.arange(0, BK // 2)
    sk = tl.arange(0, BK // 32)
    ar = r // A_DIV
    wr = e * N + n
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(tl.cdiv(K, BK)):
        ka = k * BK + ak
        kw = k * (BK // 2) + wk
        ks = k * (BK // 32) + sk
        if A_SCALE is None:
            # One route per tile. Quantize its single row before broadcasting.
            x = tl.load(A + (pm // A_DIV) * K + ka, ka < K, other=0)
            q, s = _quant_mxfp8_tile(x[None, :], FP8_MAX, TINY)
            a = tl.broadcast_to(q, (BM, BK))
            a_s = tl.broadcast_to(s, (BM, BK // 32))
        else:
            a = tl.load(
                A + ar[:, None] * K + ka[None, :],
                live[:, None] & (ka[None, :] < K),
                other=0,
            )
            a_s = tl.load(
                A_SCALE + ar[:, None] * STRIDE_ASM + ks[None, :] * STRIDE_ASK,
                live[:, None] & (ks[None, :] < K // 32),
                other=127,
            )
        if SHUFFLED:
            w, w_s = _load_shuffled(W, W_SCALE, e * N + pn * BN, k, K, BN, BK)
        else:
            w = tl.load(
                W + wr[:, None] * (K // 2) + kw[None, :],
                (n[:, None] < N) & (kw[None, :] < K // 2),
                other=0,
            )
            w_s = tl.load(
                W_SCALE + wr[:, None] * (K // 32) + ks[None, :],
                (n[:, None] < N) & (ks[None, :] < K // 32),
                other=127,
            )
        acc = tl.dot_scaled(a, a_s, "e4m3", w.T, w_s, "e2m1", acc=acc)

    if APPLY_WEIGHTS:
        p = tl.load(ROUTE_WEIGHTS + r, live, other=0.0)
        route = tl.load(ROUTE_IDS + r, live, other=-1)
        acc = tl.where(route[:, None] >= 0, acc * p[:, None], 0.0)
    elif CLAMP is not None:
        acc = _activate(acc, CLAMP)
    if OUT_SCALE is not None:
        q, s = _quant_mxfp8_tile(acc.to(tl.bfloat16), FP8_MAX, TINY)
        ns = pn * (BN // 32) + tl.arange(0, BN // 32)
        tl.store(
            OUT_SCALE + r[:, None] * (N // 32) + ns[None, :],
            s,
            live[:, None] & (ns[None, :] < N // 32),
        )
        acc = q.to(tl.uint8, bitcast=True)
    tl.store(OUT + r[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


def _validate_pair(
    weight: torch.Tensor, scale: torch.Tensor, experts: int, n: int, k: int
) -> None:
    if (
        k % MX_BLOCK
        or weight.shape != (experts, n, k // 2)
        or scale.shape != (experts, n, k // MX_BLOCK)
        or weight.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or weight.device != scale.device
        or weight.is_meta
        or not weight.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError(
            "Expected paired contiguous MXFP4 bytes (E, N, K/2) and "
            "E8M0 scale bytes (E, N, K/32)"
        )


def _checked_weight_loader(weight_loader, tp_size: int, packed: bool):
    resolve_loader = WeakMethod(weight_loader)

    def checked_loader(
        param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
    ):
        is_scale = "weight_scale" in weight_name
        if packed and is_scale and loaded_weight.dtype == torch.float8_e8m0fnu:
            loaded_weight = loaded_weight.view(torch.uint8)
        expected_dtype = torch.uint8 if packed else torch.bfloat16
        if loaded_weight.dtype != expected_dtype:
            raise ValueError(
                f"{weight_name} must be {expected_dtype} in the checkpoint"
            )
        # The checkpoint's expert matrices are unsharded. w1 shards its output
        # axis; w2 shards its input axis in units of bytes or E8M0 blocks.
        n, k = param.shape[-2:]
        expected = (n * tp_size, k) if shard_id == "w1" else (n, k * tp_size)
        if loaded_weight.ndim == 3:
            expected = (param.shape[0], *expected)
        if loaded_weight.shape != expected:
            raise ValueError(
                f"{weight_name} has shape {tuple(loaded_weight.shape)}, "
                f"expected {expected}"
            )
        loader = resolve_loader()
        assert loader is not None
        return loader(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=return_success,
        )

    return checked_loader


def fused_mxfp4_experts(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
    *,
    output: torch.Tensor | None = None,
    shuffled: bool = False,
) -> torch.Tensor:
    """Run one TP shard. Only the caller reduces across TP ranks."""
    tokens, hidden = x.shape
    num_experts, intermediate, _ = w1.shape
    if not tokens:
        return torch.empty_like(x) if output is None else output
    topk = topk_ids.shape[1]
    routes = tokens * topk
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    fuse_activation = x.dtype == torch.bfloat16
    decode = tokens <= MAX_DECODE_TOKENS and fuse_activation
    if shuffled and decode:
        from .mxfp4_routed_experts_flydsl import fused_mxfp4_experts_flydsl

        return fused_mxfp4_experts_flydsl(
            x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale, output=output
        )
    if (
        GFX950
        and not decode
        and fuse_activation
        and shuffled
        and envs.VLLM_MISTRAL_GFX950_MOE_PREFILL == "flydsl"
        and (num_experts, hidden, topk) == (512, 768, 10)
        and intermediate in (2048, 4096)
        and clamp_scale == 16.0
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
    ):
        from .mxfp4_prefill_flydsl_gfx950 import fused_mxfp4_experts_prefill_flydsl

        return fused_mxfp4_experts_prefill_flydsl(
            x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale, output=output
        )
    # Share the route ordering, but tune (N, K, warps) per projection.
    if tokens >= 4096:
        block_m, up_tile, down_tile = 128, (256, 256, 4), (256, 256, 8)
    elif tokens >= 1024:
        block_m, up_tile, down_tile = 64, (256, 256, 4), (128, 256, 8)
    elif decode:
        block_m = 16
        if routes == 80:
            up_tile = down_tile = (128, 256, 4)
        else:
            up_tile = (64, 256, 4 if routes < 80 else 2)
            down_tile = (64, 512, 4)
    else:
        block_m = 16 if tokens <= 64 else 32
        up_tile = down_tile = (64, 256 if shuffled else 128, 4)
    if decode and routes <= 80:
        sorted_ids = expert_ids = num_padded = None
        blocks = routes
    else:
        # Map masked routes to expert zero and emit explicit zeros in GEMM2.
        sorted_ids, expert_ids, num_padded = moe_align_block_size(
            topk_ids.clamp_min(0), block_m, num_experts, pad_sorted_ids=True
        )
        blocks = expert_ids.numel()

    # Quantize the clamped W1 result once, before the W2 tiles fan out.
    act_scale = (
        x.new_empty((routes, intermediate // 32), dtype=torch.uint8)
        if GFX950 and decode
        else None
    )

    def gemm(a, w, scale, n, k, a_div, apply_weights, out_dtype):
        if apply_weights and act_scale is not None:
            q, a_scale = a, act_scale
        elif sorted_ids is None:
            q, a_scale = a.contiguous(), None
        else:
            q, s = mxfp8_e4m3_quantize(a.contiguous())
            q, a_scale = q.view(torch.uint8), s.view(torch.uint8)
        out = torch.empty((routes, n), dtype=out_dtype, device=a.device)
        block_n, block_k, warps = down_tile if apply_weights else up_tile
        _expert_gemm[(blocks, triton.cdiv(n, block_n))](
            q,
            a_scale,
            w,
            scale,
            out,
            None if apply_weights else act_scale,
            sorted_ids,
            expert_ids,
            num_padded,
            topk_ids,
            topk_weights,
            routes,
            clamp_scale if fuse_activation and not apply_weights else None,
            *(a_scale.stride() if a_scale is not None else (0, 0)),
            _FP8_MAX,
            _TINY,
            n,
            k,
            a_div,
            apply_weights,
            block_m,
            block_n,
            block_k,
            SHUFFLED=shuffled,
            num_warps=warps,
            num_stages=2,
        )
        return out

    dtype = x.dtype if act_scale is None else torch.uint8
    act = gemm(x, w1, s1, intermediate, hidden, topk, False, dtype)
    if not fuse_activation:
        act = clamped_relu2(act, clamp_scale, round_clamp=True)
    down = gemm(act, w2, s2, hidden, intermediate, 1, True, torch.float32)
    return reduce_experts(down, x, topk, output, decode)


class MistralMxfp4TritonExperts(TritonExperts):
    run_experts: Callable[..., torch.Tensor] = staticmethod(fused_mxfp4_experts)

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950()

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.CLAMPED_RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            moe_parallel_config.dp_size == moe_parallel_config.pcp_size == 1
            and not moe_parallel_config.is_sequence_parallel
            and not moe_parallel_config.use_ep
            and not moe_parallel_config.enable_eplb
        )

    @staticmethod
    def supports_lora() -> bool:
        return False

    @staticmethod
    def _supports_expert_bias() -> bool:
        return False

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceNoOP:
        return TopKWeightAndReduceNoOP()

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        assert expert_map is None and not apply_router_weight_on_input
        clamp = self.moe_config.activation_clamped_relu2_limit
        assert clamp is not None
        s1, s2 = self.w1_scale, self.w2_scale
        assert s1 is not None and s2 is not None
        self.run_experts(
            hidden_states, w1, s1, w2, s2, topk_ids, topk_weights, clamp, output=output
        )


class MistralMxfp4FlydslExperts(MistralMxfp4TritonExperts):
    run_experts = staticmethod(partial(fused_mxfp4_experts, shuffled=True))


class MistralMxfp4RdnaExperts(MistralMxfp4TritonExperts):
    run_experts = staticmethod(rdna_mxfp4_experts)

    @staticmethod
    def _supports_current_device() -> bool:
        return is_rdna()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key is None


class MistralMxfp4Mxfp8BF16MoEMethod(OnlineMoEMethodBase):
    """Packed uint8 transport, or online BF16 -> MXFP4 with CPU staging."""

    activation_quant_key: QuantKey | None = kMxfp8Dynamic

    def __init__(self, *, moe: FusedMoEConfig, packed: bool = False) -> None:
        super().__init__(moe)
        self.packed = packed
        self.decode_w2: tuple[torch.Tensor, torch.Tensor] | None = None
        self.experts_cls = MistralMxfp4TritonExperts
        if is_rdna():
            self.experts_cls = MistralMxfp4RdnaExperts
            self.activation_quant_key = None
        if moe.moe_backend not in ("auto", "triton"):
            raise ValueError(
                "ROCm ML5 MXFP4 experts require moe_backend=auto or triton"
            )
        if moe.has_bias or moe.in_dtype != torch.bfloat16 or moe.w13_num_shards != 1:
            raise ValueError("ROCm ML5 MXFP4 requires bias-free non-gated BF16 experts")
        cls = self.experts_cls
        supported, reason = cls.is_supported_config(
            cls, moe, kMxfp4Static, self.activation_quant_key, moe.activation_format
        )
        if not supported:
            raise NotImplementedError(f"ROCm ML5 MXFP4 experts: {reason}")

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        hidden, intermediate = hidden_size, intermediate_size_per_partition
        if hidden % MX_BLOCK or intermediate % MX_BLOCK:
            raise ValueError(
                "ML5 MXFP4 latent and TP-local intermediate dimensions must "
                "be divisible by 32"
            )
        if self.requantization_source is None:
            extra_weight_attrs["weight_loader"] = _checked_weight_loader(
                extra_weight_attrs["weight_loader"],
                self.moe.moe_parallel_config.tp_size,
                self.packed,
            )
        if not self.packed:
            super().create_weights(
                layer,
                num_experts,
                hidden,
                intermediate,
                params_dtype,
                **extra_weight_attrs,
            )
            get_layerwise_info(layer).stage_on_cpu = self.requantization_source is None
        else:
            layer.num_experts = num_experts
            layer.orig_dtype = params_dtype
            layer.w13_input_scale = layer.w2_input_scale = None
            for name, n, k in (
                ("w13", intermediate, hidden),
                ("w2", hidden, intermediate),
            ):
                for suffix, width in (
                    ("weight", k // 2),
                    ("weight_scale", k // MX_BLOCK),
                ):
                    p = torch.nn.Parameter(
                        torch.empty(
                            num_experts, n, width, device="meta", dtype=torch.uint8
                        ),
                        requires_grad=False,
                    )
                    layer.register_parameter(f"{name}_{suffix}", p)
                    set_weight_attrs(p, extra_weight_attrs)
                    if suffix == "weight_scale":
                        cast("Any", p).quant_method = "block"
            initialize_online_processing(layer)
        layer.weight_block_size = [1, MX_BLOCK]

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        if self.activation_quant_key is None:
            return mxfp4_w4a16_moe_quant_config(
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale
            )
        return mxfp4_mxfp8_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            is_scale_swizzled=False,
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        info = get_layerwise_info(layer)
        if (
            info.loaded_weights
            and info.load_numel_total is not None
            and info.load_numel < info.load_numel_total
        ):
            raise ValueError(
                f"Incomplete ML5 experts: loaded {info.load_numel} of "
                f"{info.load_numel_total} checkpoint elements"
            )
        if not self.packed:
            w1, w2 = self.get_weights_for_quantization(layer)
            if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16 or w1.is_meta:
                raise ValueError("Online ML5 MXFP4 requires materialized BF16 experts")
            for name, weight in (("w13", w1), ("w2", w2)):
                packed, scale = _quantize_mxfp4_moe_weight(weight)
                replace_parameter(layer, f"{name}_weight", packed.view(torch.uint8))
                replace_parameter(
                    layer, f"{name}_weight_scale", scale.view(torch.uint8)
                )
            self.release_requantization_source_weights(layer)

        e, h, i = (
            layer.num_experts,
            self.moe.hidden_dim,
            self.moe.intermediate_size_per_partition,
        )
        _validate_pair(layer.w13_weight, layer.w13_weight_scale, e, i, h)
        _validate_pair(layer.w2_weight, layer.w2_weight_scale, e, h, i)
        run_k_major = None
        if (
            GFX950
            and self.moe.moe_backend == "auto"
            and (e, h, self.moe.experts_per_token) == (512, 768, 10)
            and i in (2048, 4096)
        ):
            try:
                from .mxfp4_routed_experts_flydsl import preshuffle_expert_weights
            except ImportError:
                pass
            else:
                names = (
                    "w13_weight",
                    "w13_weight_scale",
                    "w2_weight",
                    "w2_weight_scale",
                )
                packed = preshuffle_expert_weights(*(getattr(layer, n) for n in names))
                for name, tensor in zip(names, packed, strict=True):
                    replace_parameter(layer, name, tensor)
                self.experts_cls = MistralMxfp4FlydslExperts
        elif (
            GFX1151
            and envs.VLLM_MISTRAL_GFX1151_W2_ZSKIP
            and self.moe.moe_backend == "auto"
            and (e, h, self.moe.experts_per_token) == (512, 768, 10)
            and i == 4096
        ):
            try:
                from .rdna_mxfp4_zskip_gfx1151 import repack_w2_k_major
            except ImportError:
                pass
            else:
                # Preserve the original row-major tensors for prefill and keep
                # captured decode addresses stable on layerwise reload.
                decode_pair = repack_w2_k_major(layer.w2_weight, layer.w2_weight_scale)
                if self.decode_w2 is None:
                    self.decode_w2 = decode_pair
                else:
                    for dst, src in zip(self.decode_w2, decode_pair, strict=True):
                        dst.copy_(src)
                init_logger(__name__).info_once("Using gfx1151 K-major W2 zero-skip")
        elif (
            GFX1201
            and INVARIANT
            and (
                envs.VLLM_MISTRAL_GFX1201_W2_ZSKIP
                or envs.VLLM_MISTRAL_GFX1201_W2_ZSKIP_ALLWIDTH
            )
            and self.moe.moe_parallel_config.tp_size == 2
            and self.moe.moe_backend == "auto"
            and (e, h, i, self.moe.experts_per_token) == (512, 768, 2048, 10)
        ):
            all_widths = envs.VLLM_MISTRAL_GFX1201_W2_ZSKIP_ALLWIDTH
            if all_widths and envs.VLLM_MISTRAL_GFX1201_W2_ZSKIP:
                raise ValueError("Select only one gfx1201 W2 zero-skip implementation")
            module = (
                ".rdna_mxfp4_zskip_gfx1201_allwidth"
                if all_widths
                else ".rdna_mxfp4_zskip_gfx1201"
            )
            try:
                kernel = import_module(module, __package__)
            except ImportError as exc:
                init_logger(__name__).warning_once(
                    "gfx1201 K-major W2 unavailable, keeping row-major weights: %s", exc
                )
            else:
                # K-major replaces W2, so both decode and prefill must use it.
                run_k_major = kernel.rdna_mxfp4_experts_zskip_gfx1201
                weight, scale = kernel.repack_w2_k_major(
                    layer.w2_weight, layer.w2_weight_scale
                )
                replace_parameter(layer, "w2_weight", weight)
                replace_parameter(layer, "w2_weight_scale", scale)
                init_logger(__name__).info_once(
                    "Using gfx1201 K-major W2 zero-skip from %s", module
                )
        # On reload, layerwise processing copies into the original kernel tensors.
        # Keep the existing kernel's scale pointers bound to that storage.
        if self.moe_kernel is None:
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            experts = self.experts_cls(self.moe, self.moe_quant_config)
            if self.decode_w2 is not None:
                experts.run_experts = partial(
                    rdna_mxfp4_experts, decode_w2=self.decode_w2
                )
            elif run_k_major is not None:
                experts.run_experts = run_k_major
            self.moe_kernel = mk.FusedMoEKernel(
                MoEPrepareAndFinalizeNoDPEPModular(),
                experts,
            )
        layer._already_called_process_weights_after_loading = True


ML5_MXFP4_MOE_METHODS = (MistralMxfp4Mxfp8BF16MoEMethod,)


class MistralLarge5RocmQuantConfig(ModelOptMxFp8Config):
    """Use packed experts and retain ModelOpt MXFP8 linear exclusions."""

    def __init__(self, mxfp8_linears: bool, exclude_modules: list[str]) -> None:
        super().__init__(True, None, exclude_modules)
        self.mxfp8_linears = mxfp8_linears

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral_large5"

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MistralLarge5RocmQuantConfig":
        exclude_modules = ["*lm_head", "*output", *config.get("exclude_modules", [])]
        if not config.get("quantize_indexer_q_projection", False):
            exclude_modules.append("*self_attn.indexer.wq_b")
        return cls(config["mxfp8_linears"], exclude_modules)

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: dict[str, Any], user_quant: str | None, hf_config: Any = None
    ) -> None:
        # The Mistral parser tags ML5 explicitly. Do not claim other ModelOpt models.
        return None

    def routed_expert_weight_key(self) -> QuantKey:
        return kMxfp4Static

    def get_linear_format(self, prefix: str) -> Hashable:
        return super().get_linear_format(prefix) if self.mxfp8_linears else None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            return MistralMxfp4Mxfp8BF16MoEMethod(moe=layer.moe_config, packed=True)
        if not self.mxfp8_linears and isinstance(layer, LinearBase | ParallelLMHead):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)
