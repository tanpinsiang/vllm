# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 serving of ML5 modules stored without FP8 weight scales in MXFP8 checkpoints.

ML5 checkpoints keep DeltaNet mixers and latent-MoE projections in BF16 without
exporting `qscale_weight` for them (earlier conversions scaled them). Because
`params.json` does not distinguish between the two, this inspects the
checkpoint's safetensors headers once during config verification and appends
unscaled modules to `ModelOptMxFp8Config.exclude_modules`.
"""

import json
from pathlib import Path

import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION,
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.transformers_utils.repo_utils import (
    get_hf_file_to_dict,
    hf_api,
    list_repo_files,
)
from vllm.transformers_utils.runai_utils import is_runai_obj_uri, list_safetensors

logger = init_logger(__name__)

_DELTA_NET_PROJECTIONS = ("attention.wo_gate", "attention.w_beta", "attention.w_decay")
_LATENT_PROJECTIONS = ("routed_expert_down_proj", "routed_expert_up_proj")
_LOAD_FORMATS_WITHOUT_CHECKPOINT = ("sharded_state", "runai_streamer_sharded")
_CONSOLIDATED_INDEX = "consolidated.safetensors.index.json"
_MODEL_INDEX = "model.safetensors.index.json"
_LOCAL_PATH_PREFIXES = ("/", "\\", "./", "../", ".\\", "..\\", "~")


def _is_mxfp8_hf_quant_dict(qcfg: object) -> bool:
    if not isinstance(qcfg, dict):
        return False
    if qcfg.get("quant_method") != "modelopt":
        return False
    quant_section = qcfg.get("quantization")
    return (
        isinstance(quant_section, dict) and quant_section.get("quant_algo") == "MXFP8"
    )


def exclude_ml5_modules_without_fp8_scales(vllm_config: VllmConfig) -> None:
    """Add ML5 modules without FP8 weight scales to `exclude_modules`.

    `VllmConfig.try_verify_and_update_config` runs before `quant_config` is
    constructed from `hf_config.quantization_config`, so this updates the raw
    `hf_config` quantization dict when present as well as any already-built
    `ModelOptMxFp8Config`.
    """
    model_config = vllm_config.model_config
    if model_config is None:
        return
    hf_config = model_config.hf_config
    text_config = getattr(hf_config, "text_config", hf_config)

    quant_config = vllm_config.quant_config
    if (
        isinstance(quant_config, MistralBf16Mxfp4Mxfp8RoutedExpertsConfig)
        or model_config.quantization == ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION
    ):
        return
    has_built_mxfp8 = isinstance(quant_config, ModelOptMxFp8Config)
    hf_qcfg = getattr(hf_config, "quantization_config", None)
    text_qcfg = getattr(text_config, "quantization_config", None)
    has_hf_mxfp8 = _is_mxfp8_hf_quant_dict(hf_qcfg) or _is_mxfp8_hf_quant_dict(
        text_qcfg
    )
    if not (has_built_mxfp8 or has_hf_mxfp8):
        return

    load_format = vllm_config.load_config.load_format
    if (
        getattr(text_config, "hybrid_layer_pattern", None) is None
        or load_format in _LOAD_FORMATS_WITHOUT_CHECKPOINT
    ):
        return
    checkpoint = model_config.model_weights or model_config.model
    revision = getattr(model_config, "revision", None)
    download_dir = getattr(vllm_config.load_config, "download_dir", None)
    try:
        tensor_names = _read_tensor_names(
            checkpoint, revision=revision, download_dir=download_dir
        )
    except (FileNotFoundError, ImportError):
        if load_format == "dummy":
            logger.info(
                "No consolidated safetensors in %s: keeping params.json's layout",
                checkpoint,
            )
            return
        raise
    trunk_names = frozenset(
        name for name in tensor_names if not name.startswith("mtp_")
    )
    layer_prefix = (
        "model.layers" if text_config is hf_config else "language_model.model.layers"
    )
    modules = _modules_without_fp8_scales(
        trunk_names,
        text_config.layer_types,
        layer_prefix,
    )
    if not modules:
        return

    logger.info(
        "Serving %s in BF16: %s has no FP8 weight scales for them",
        modules,
        checkpoint,
    )
    if has_built_mxfp8:
        assert isinstance(quant_config, ModelOptMxFp8Config)
        existing = set(quant_config.exclude_modules)
        quant_config.exclude_modules.extend(m for m in modules if m not in existing)
    for qcfg in (hf_qcfg, text_qcfg):
        if _is_mxfp8_hf_quant_dict(qcfg):
            assert isinstance(qcfg, dict)
            excl = qcfg["quantization"].setdefault("exclude_modules", [])
            existing = set(excl)
            excl.extend(m for m in modules if m not in existing)


def exclude_ml5_draft_latent_projections_without_fp8_scales(
    quant_config: QuantizationConfig | None,
    draft_model_config: ModelConfig,
    load_format: str,
    download_dir: str | None = None,
) -> None:
    """Serve an ML5 draft head's latent-MoE projections in BF16 when unscaled."""
    if not isinstance(quant_config, ModelOptMxFp8Config) or isinstance(
        quant_config, MistralBf16Mxfp4Mxfp8RoutedExpertsConfig
    ):
        return
    if load_format in _LOAD_FORMATS_WITHOUT_CHECKPOINT:
        return
    hf_config = draft_model_config.hf_config
    text_config = getattr(hf_config, "text_config", hf_config)
    if not getattr(text_config, "moe_latent_size", None):
        return
    checkpoint = draft_model_config.model_weights or draft_model_config.model
    revision = getattr(draft_model_config, "revision", None)
    try:
        tensor_names = _read_tensor_names(
            checkpoint, revision=revision, download_dir=download_dir
        )
    except (FileNotFoundError, ImportError):
        if load_format == "dummy":
            return
        raise
    head_names = (
        frozenset(name for name in tensor_names if name.startswith("mtp_"))
        or tensor_names
    )
    if not _has_fp8_weight_scales(head_names, _LATENT_PROJECTIONS):
        modules = [f"*{projection}" for projection in _LATENT_PROJECTIONS]
        existing = set(quant_config.exclude_modules)
        added = [m for m in modules if m not in existing]
        if added:
            logger.info(
                "Serving the draft's %s in BF16: %s has no FP8 weight scales for them",
                added,
                checkpoint,
            )
            quant_config.exclude_modules.extend(added)


def _modules_without_fp8_scales(
    tensor_names: frozenset[str], layer_types: list[str], layer_prefix: str
) -> list[str]:
    """Return ModelOpt `exclude_modules` patterns for unscaled ML5 modules."""
    modules: list[str] = []
    if not _has_fp8_weight_scales(tensor_names, _DELTA_NET_PROJECTIONS):
        modules.extend(
            f"{layer_prefix}.{i}.self_attn.*"
            for i, layer_type in enumerate(layer_types)
            if layer_type == "linear_attention"
        )
    if not _has_fp8_weight_scales(tensor_names, _LATENT_PROJECTIONS):
        modules.extend(f"*{projection}" for projection in _LATENT_PROJECTIONS)
    return modules


def _has_fp8_weight_scales(
    tensor_names: frozenset[str], modules: tuple[str, ...]
) -> bool:
    """Whether the checkpoint has FP8 weight scales for all weights of `modules`."""
    weights = {
        name
        for name in tensor_names
        if name.endswith(tuple(f".{module}.weight" for module in modules))
    }
    if not weights:
        return False
    scaled = {
        weight
        for weight in weights
        if weight.removesuffix("weight") + "qscale_weight" in tensor_names
        or weight.removesuffix("weight") + "weight_scale" in tensor_names
    }
    if scaled and scaled != weights:
        raise ValueError(
            f"The checkpoint has FP8 weight scales for {len(scaled)} of its "
            f"{len(weights)} {modules} weights, e.g. not for "
            f"{min(weights - scaled)}: they must all be scaled or none"
        )
    return bool(scaled)


def _select_safetensors_paths(
    paths: list[str], *, top_level_only: bool = False
) -> list[str]:
    """Prefer Mistral `consolidated*.safetensors` over auxiliary `.safetensors`."""
    candidates = [p for p in paths if "/" not in p] if top_level_only else paths
    consolidated = [
        p
        for p in candidates
        if Path(p).name.startswith("consolidated")
        and Path(p).name.endswith(".safetensors")
    ]
    if consolidated:
        return consolidated
    return [p for p in candidates if Path(p).name.endswith(".safetensors")]


def _looks_like_local_path(checkpoint: str, checkpoint_path: Path) -> bool:
    return (
        checkpoint_path.is_absolute()
        or checkpoint.startswith(_LOCAL_PATH_PREFIXES)
        or checkpoint.endswith(("/", "\\", ".safetensors"))
        or "\\" in checkpoint
        or checkpoint.count("/") > 1
        or ".." in checkpoint_path.parts
    )


def _tensor_names_from_index(data: object) -> frozenset[str] | None:
    if isinstance(data, dict):
        weight_map = data.get("weight_map")
        if (
            isinstance(weight_map, dict)
            and weight_map
            and all(isinstance(k, str) for k in weight_map)
        ):
            return frozenset(weight_map)
    return None


def _read_index_file(index_path: Path) -> frozenset[str] | None:
    if not index_path.is_file():
        return None
    try:
        with open(index_path, encoding="utf-8") as f:
            return _tensor_names_from_index(json.load(f))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        logger.debug("Ignoring unreadable safetensors index %s", index_path)
        return None


def _read_safetensors_headers(paths: list[str]) -> frozenset[str]:
    from safetensors import safe_open

    tensor_names: set[str] = set()
    for path in paths:
        with safe_open(path, framework="pt") as f:
            tensor_names.update(f.keys())
    return frozenset(tensor_names)


def _read_local_tensor_names(
    checkpoint_dir: Path, *, consolidated_only: bool = False
) -> frozenset[str]:
    """Read tensor names from a local checkpoint directory.

    Precedence keeps Mistral consolidated shards ahead of HuggingFace index/files
    in dual-format directories:
      1. `consolidated.safetensors.index.json`
      2. `consolidated*.safetensors` headers
      3. `model.safetensors.index.json`
      4. `*.safetensors` headers
    """
    names = _read_index_file(checkpoint_dir / _CONSOLIDATED_INDEX)
    if names is not None:
        return names

    consolidated = sorted(
        str(p)
        for p in checkpoint_dir.iterdir()
        if p.is_file()
        and p.name.startswith("consolidated")
        and p.name.endswith(".safetensors")
    )
    if consolidated:
        return _read_safetensors_headers(consolidated)

    if consolidated_only:
        raise FileNotFoundError(
            f"No consolidated safetensors files in {checkpoint_dir}"
        )

    names = _read_index_file(checkpoint_dir / _MODEL_INDEX)
    if names is not None:
        return names

    other = sorted(
        str(p)
        for p in checkpoint_dir.iterdir()
        if p.is_file() and p.name.endswith(".safetensors")
    )
    if other:
        return _read_safetensors_headers(other)

    raise FileNotFoundError(f"No safetensors files in {checkpoint_dir}")


def _read_hf_index_tensor_names(
    checkpoint: str,
    index_name: str,
    revision: str | None,
    download_dir: str | None = None,
) -> frozenset[str] | None:
    from huggingface_hub.errors import HFValidationError

    try:
        if download_dir is not None:
            api = hf_api()
            try:
                index_path = api.hf_hub_download(
                    checkpoint,
                    index_name,
                    revision=revision,
                    cache_dir=download_dir,
                    local_files_only=True,
                )
            except HFValidationError:
                raise
            except Exception as exc:
                logger.debug(
                    "Local HF index cache lookup failed for %s/%s: %s",
                    checkpoint,
                    index_name,
                    exc,
                )
                index_path = api.hf_hub_download(
                    checkpoint,
                    index_name,
                    revision=revision,
                    cache_dir=download_dir,
                )
            return _read_index_file(Path(index_path))
        data = get_hf_file_to_dict(index_name, checkpoint, revision=revision)
    except HFValidationError:
        raise FileNotFoundError(f"No safetensors files in {checkpoint}") from None
    except Exception as exc:
        logger.debug(
            "Ignoring unreadable HF index %s in %s: %s", index_name, checkpoint, exc
        )
        return None
    return _tensor_names_from_index(data)


def _list_hf_repo_files(checkpoint: str, revision: str | None) -> list[str] | None:
    from huggingface_hub.errors import HFValidationError

    try:
        return list_repo_files(checkpoint, revision=revision)
    except HFValidationError:
        raise FileNotFoundError(f"No safetensors files in {checkpoint}") from None
    except Exception as exc:
        logger.debug("Could not list HF repo files for %s: %s", checkpoint, exc)
        return None


def _read_hf_remote_headers(
    checkpoint: str,
    revision: str | None,
    repo_files: list[str],
    *,
    consolidated_only: bool = False,
) -> frozenset[str] | None:
    """Read top-level remote safetensors headers via HTTP Range requests."""
    shard_files = _select_safetensors_paths(sorted(repo_files), top_level_only=True)
    if consolidated_only:
        shard_files = [
            f for f in shard_files if Path(f).name.startswith("consolidated")
        ]
    if not shard_files:
        return None

    api = hf_api()
    tensor_names: set[str] = set()
    try:
        for filename in shard_files:
            meta = api.parse_safetensors_file_metadata(
                checkpoint, filename, revision=revision
            )
            tensor_names.update(meta.tensors.keys())
    except Exception as exc:
        logger.debug(
            "Could not read remote safetensors headers for %s: %s", checkpoint, exc
        )
        return None
    return frozenset(tensor_names) if tensor_names else None


def _read_modelscope_tensor_names(
    checkpoint: str,
    revision: str | None = None,
    download_dir: str | None = None,
) -> frozenset[str]:
    from modelscope.hub.snapshot_download import snapshot_download

    steps: tuple[tuple[list[str], bool, bool], ...] = (
        ([_CONSOLIDATED_INDEX], False, True),
        (["consolidated*.safetensors"], True, True),
        ([_MODEL_INDEX], False, False),
        (["*.safetensors"], True, False),
    )
    for patterns, local_only, consolidated_only in steps:
        try:
            resolved = snapshot_download(
                model_id=checkpoint,
                revision=revision,
                cache_dir=download_dir,
                allow_patterns=patterns,
                local_files_only=local_only,
            )
        except Exception as exc:
            logger.debug(
                "ModelScope snapshot lookup failed for %s (%s): %s",
                checkpoint,
                patterns,
                exc,
            )
            resolved = None
        if resolved and Path(resolved).is_dir():
            try:
                return _read_local_tensor_names(
                    Path(resolved), consolidated_only=consolidated_only
                )
            except FileNotFoundError:
                continue
    raise FileNotFoundError(f"No safetensors files in {checkpoint}")


def _read_hf_tensor_names(
    checkpoint: str,
    revision: str | None = None,
    download_dir: str | None = None,
) -> frozenset[str]:
    if envs.VLLM_USE_MODELSCOPE:
        return _read_modelscope_tensor_names(
            checkpoint, revision=revision, download_dir=download_dir
        )

    # 1. Consolidated index JSON (instant; works offline from cache or online).
    names = _read_hf_index_tensor_names(
        checkpoint, _CONSOLIDATED_INDEX, revision, download_dir=download_dir
    )
    if names is not None:
        return names

    # 2. Cached local consolidated shards, then remote consolidated headers.
    try:
        resolved = hf_api().snapshot_download(
            checkpoint,
            revision=revision,
            cache_dir=download_dir,
            allow_patterns=["consolidated*.safetensors"],
            local_files_only=True,
        )
    except Exception as exc:
        logger.debug(
            "Local HF cache consolidated lookup failed for %s: %s", checkpoint, exc
        )
        resolved = None
    if resolved and Path(resolved).is_dir():
        try:
            return _read_local_tensor_names(Path(resolved), consolidated_only=True)
        except FileNotFoundError:
            pass

    repo_files = _list_hf_repo_files(checkpoint, revision)
    if repo_files:
        names = _read_hf_remote_headers(
            checkpoint, revision, repo_files, consolidated_only=True
        )
        if names is not None:
            return names

    # 3. HF model.safetensors.index.json, then cached/remote *.safetensors.
    names = _read_hf_index_tensor_names(
        checkpoint, _MODEL_INDEX, revision, download_dir=download_dir
    )
    if names is not None:
        return names

    try:
        resolved = hf_api().snapshot_download(
            checkpoint,
            revision=revision,
            cache_dir=download_dir,
            allow_patterns=["*.safetensors"],
            local_files_only=True,
        )
    except Exception as exc:
        logger.debug("Local HF cache lookup failed for %s: %s", checkpoint, exc)
        resolved = None
    if resolved and Path(resolved).is_dir():
        try:
            return _read_local_tensor_names(Path(resolved))
        except FileNotFoundError:
            pass

    if repo_files:
        names = _read_hf_remote_headers(
            checkpoint, revision, repo_files, consolidated_only=False
        )
        if names is not None:
            return names

    raise FileNotFoundError(f"No safetensors files in {checkpoint}")


def _read_tensor_names(
    checkpoint: str,
    revision: str | None = None,
    download_dir: str | None = None,
) -> frozenset[str]:
    """Read tensor names from local, HF Hub, or object-storage checkpoints."""
    if not checkpoint or not checkpoint.strip():
        raise FileNotFoundError(f"No safetensors files in {checkpoint!r}")

    if is_runai_obj_uri(checkpoint):
        paths = _select_safetensors_paths(list_safetensors(path=checkpoint))
        if not paths:
            raise FileNotFoundError(f"No safetensors files in {checkpoint}")

        from runai_model_streamer.safetensors_streamer import safetensors_pytorch

        from vllm.model_executor.model_loader.weight_utils import SafetensorsStreamer

        with SafetensorsStreamer() as streamer:
            metadata_by_file = safetensors_pytorch.prepare_request(
                streamer.file_streamer, paths, None, discover_ranks=False
            )
        return frozenset(
            tensor.name for _, tensors, _ in metadata_by_file for tensor in tensors
        )

    checkpoint_path = Path(checkpoint).expanduser()
    if checkpoint_path.is_dir():
        return _read_local_tensor_names(checkpoint_path)
    if checkpoint_path.is_file():
        if checkpoint_path.suffix == ".safetensors":
            return _read_safetensors_headers([str(checkpoint_path)])
        raise FileNotFoundError(f"No safetensors files in {checkpoint}")

    if _looks_like_local_path(checkpoint, checkpoint_path):
        raise FileNotFoundError(f"No safetensors files in {checkpoint}")

    return _read_hf_tensor_names(
        checkpoint, revision=revision, download_dir=download_dir
    )
