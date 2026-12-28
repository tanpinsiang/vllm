# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alpha-aware lossless mid-M hipBLASLt GEMM path for MI355X NVFP4 BF16 cache.

Uses the mi-g1-05 cold-selected (cache-evicted) hipBLASLt solution table with
FP32 accumulation and native FP32 scalar ``alpha`` epilogue before BF16 output
rounding, matching ``torch.addmm(zero, a, cached.T, beta=0, alpha=alpha)`` to
``rel_l2 <= 1e-4`` while avoiding rocBLAS PostGSU split-K overhead.
"""

from __future__ import annotations

import contextlib
import csv
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import uuid
from functools import lru_cache
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

logger = init_logger(__name__)

_AMD_DIR = Path(__file__).resolve().parent
_DEFAULT_CSV = _AMD_DIR / "fp4_midm_bf16_hipblaslt_tuned.csv"
_CC_SOURCE = _AMD_DIR / "nvfp4_scaled_hipblaslt.cc"
_WORKSPACE_BYTES = 256 * 1024 * 1024
_MAX_REL_L2 = 1e-4

_VALID_MODES = ("cold", "warm")
_WORKSPACES: dict[torch.device, torch.Tensor] = {}
_VALIDATED_PLANS: dict[tuple[str, str], dict[tuple[int, int], dict[int, int]]] = {}


def default_csv_path() -> Path:
    """Return the bundled mi-g1-05 trimmed hipBLASLt solution CSV path."""
    return _DEFAULT_CSV


def resolved_csv_path(csv_path: str | None = None) -> Path:
    """Resolve the active CSV path from explicit arg, env var, or bundle."""
    raw = (
        csv_path
        if csv_path is not None
        else envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_CSV
    )
    if raw:
        return Path(raw)
    return _DEFAULT_CSV


def resolved_mode(mode: str | None = None) -> str:
    """Resolve ``cold`` (default) or ``warm`` selection mode."""
    raw = mode if mode is not None else envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_MODE
    val = (raw or "cold").strip().lower()
    if val not in _VALID_MODES:
        raise ValueError(
            f"Unsupported VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_MODE={raw!r}; "
            f"expected one of {_VALID_MODES}"
        )
    return val


def _parse_int_solution(raw: str | None) -> int | None:
    if raw is None:
        return None
    val = raw.strip()
    if not val or not val.isdigit():
        return None
    sol = int(val)
    return sol if sol > 0 else None


@lru_cache(maxsize=8)
def load_nvfp4_bf16_plans(
    csv_path: str | None = None,
    mode: str | None = None,
) -> dict[tuple[int, int], dict[int, int]]:
    """Load validated ``(N, K) -> {M: solution_id}`` plans from CSV.

    Supports both the bundled trimmed ``fp4_midm_bf16_hipblaslt_tuned.csv`` and
    raw ``mi-g1-05/glimmer_fp4_midm_bf16_tuned.csv`` schemas. Only strictly
    faster (``tuned_us < incumbent_us``), lossless (``rel_l2 <= 1e-4``)
    ``hipBLASLt`` rows are included; non-winning or ``rocBLAS`` rows are omitted
    so callers keep the exact ``torch.addmm`` fallback.
    """
    path = resolved_csv_path(csv_path)
    sel_mode = resolved_mode(mode)
    if not path.is_file():
        raise FileNotFoundError(
            f"Glimmer NVFP4 BF16 tuned hipBLASLt CSV not found: {path}"
        )

    best_by_mnk: dict[tuple[int, int, int], tuple[int, str, int]] = {}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            return {}
        fields = set(reader.fieldnames)
        for row in reader:
            if (
                row.get("gfx") != "gfx950"
                or row.get("dtype") != "torch.bfloat16"
                or row.get("outdtype") != "torch.bfloat16"
            ):
                continue
            m = int(row["M"])
            n = int(row["N"])
            k = int(row["K"])
            calls = int(row.get("calls_per_round") or "1")
            proj = row.get("projection") or ""

            if sel_mode == "cold":
                sol = _parse_int_solution(row.get("cold_solution"))
                if sol is None:
                    continue
                inc_us = float(row["cold_incumbent_us"])
                tun_us = float(row["cold_tuned_us"])
                err = float(row["cold_rel_l2"])
            else:
                if "warm_solution" in fields:
                    sol = _parse_int_solution(row.get("warm_solution"))
                    if sol is None:
                        continue
                    inc_us = float(row["warm_incumbent_us"])
                    tun_us = float(row["warm_tuned_us"])
                    err = float(row["warm_rel_l2"])
                else:
                    if row.get("libtype") != "hipblaslt":
                        continue
                    sol = _parse_int_solution(row.get("solidx"))
                    if sol is None:
                        continue
                    inc_us = float(row["incumbent_us"])
                    tun_us = float(row["tuned_us"])
                    err = float(row["err_ratio"])

            if not (tun_us < inc_us and err <= _MAX_REL_L2):
                continue

            mnk = (m, n, k)
            prev = best_by_mnk.get(mnk)
            if prev is None or (calls, -ord(proj[0]) if proj else 0) > (
                prev[0],
                -ord(prev[1][0]) if prev[1] else 0,
            ):
                best_by_mnk[mnk] = (calls, proj, sol)

    plans: dict[tuple[int, int], dict[int, int]] = {}
    for (m, n, k), (_, _, sol) in sorted(best_by_mnk.items()):
        plans.setdefault((n, k), {})[m] = sol
    return plans


def get_nvfp4_bf16_plans_for_shape(
    n: int,
    k: int,
    *,
    csv_path: str | None = None,
    mode: str | None = None,
) -> dict[int, int]:
    """Return a mutable per-shape ``{M: solution_id}`` mapping shared across layers."""
    path_str = str(resolved_csv_path(csv_path))
    sel_mode = resolved_mode(mode)
    cache_key = (path_str, sel_mode)
    table = _VALIDATED_PLANS.get(cache_key)
    if table is None:
        raw = load_nvfp4_bf16_plans(path_str, sel_mode)
        table = {nk: dict(m_map) for nk, m_map in raw.items()}
        _VALIDATED_PLANS[cache_key] = table
    return table.get((n, k), {})


def _rocm_home() -> Path:
    try:
        from torch.utils.cpp_extension import ROCM_HOME

        if ROCM_HOME:
            return Path(ROCM_HOME)
    except Exception:
        pass
    return Path(os.environ.get("ROCM_HOME", "/opt/rocm"))


def _resolve_compiler(rocm_home: Path) -> str:
    hipcc = rocm_home / "bin" / "hipcc"
    if hipcc.is_file():
        return str(hipcc)
    found = shutil.which("hipcc") or shutil.which("g++") or shutil.which("c++")
    if found:
        return found
    return "hipcc"


def _cache_so_path(source: Path, compiler: str, rocm_home: Path) -> Path | None:
    cache_root = (
        os.environ.get("TORCH_EXTENSIONS_DIR")
        or os.environ.get("VLLM_CACHE_ROOT")
        or os.environ.get("XDG_CACHE_HOME")
    )
    if not cache_root:
        return None
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update(compiler.encode("utf-8"))
    digest.update(str(rocm_home).encode("utf-8"))
    cache_dir = Path(cache_root) / "glimmer_nvfp4_scaled_lt"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"nvfp4_scaled_lt_{digest.hexdigest()[:16]}.so"


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.glimmer_nvfp4_lt_init.argtypes = []
    lib.glimmer_nvfp4_lt_init.restype = ctypes.c_int

    lib.glimmer_nvfp4_lt_has_solution.argtypes = [ctypes.c_int]
    lib.glimmer_nvfp4_lt_has_solution.restype = ctypes.c_int

    lib.glimmer_nvfp4_lt_prepare_shape.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.glimmer_nvfp4_lt_prepare_shape.restype = ctypes.c_int

    lib.glimmer_nvfp4_lt_run.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_float,
    ]
    lib.glimmer_nvfp4_lt_run.restype = ctypes.c_int
    return lib


@lru_cache(maxsize=1)
def _load_scaled_lt_lib() -> ctypes.CDLL:
    rocm_home = _rocm_home()
    compiler = _resolve_compiler(rocm_home)
    rocm_inc = rocm_home / "include"
    rocm_lib = rocm_home / "lib"

    cmd_base = [
        compiler,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-D__HIP_PLATFORM_AMD__",
        f"-I{rocm_inc}",
        f"-L{rocm_lib}",
        f"-Wl,-rpath,{rocm_lib}",
        str(_CC_SOURCE),
        "-lhipblaslt",
        "-lamdhip64",
        "-o",
    ]

    cached_so = _cache_so_path(_CC_SOURCE, compiler, rocm_home)
    if cached_so is not None:
        if not cached_so.exists():
            tmp_so = cached_so.with_name(
                f"{cached_so.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            )
            try:
                subprocess.run([*cmd_base, str(tmp_so)], check=True)
                os.replace(tmp_so, cached_so)
            except Exception:
                with contextlib.suppress(OSError):
                    tmp_so.unlink(missing_ok=True)
                raise
        lib = ctypes.CDLL(str(cached_so))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            so = str(Path(tmp) / "nvfp4_scaled_lt.so")
            subprocess.run([*cmd_base, so], check=True)
            lib = ctypes.CDLL(so)

    _bind_lib(lib)
    rc = int(lib.glimmer_nvfp4_lt_init())
    if rc != 0:
        raise RuntimeError(f"glimmer_nvfp4_lt_init failed with status {rc}")
    return lib


def _get_workspace(device: torch.device) -> torch.Tensor:
    ws = _WORKSPACES.get(device)
    if ws is None:
        ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        _WORKSPACES[device] = ws
    return ws


def _scaled_hipblaslt_impl(
    a: torch.Tensor,
    weight: torch.Tensor,
    alpha: float,
    solution: int,
) -> torch.Tensor:
    m, k = a.shape
    n = weight.shape[0]
    out = a.new_empty((m, n))
    lib = _load_scaled_lt_lib()
    ws = _get_workspace(a.device)
    stream = torch.cuda.current_stream(a.device).cuda_stream
    rc = int(
        lib.glimmer_nvfp4_lt_run(
            m,
            n,
            k,
            int(solution),
            weight.data_ptr(),
            a.data_ptr(),
            out.data_ptr(),
            ws.data_ptr(),
            ws.nbytes,
            stream,
            float(alpha),
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"glimmer_nvfp4_lt_run failed (status={rc}, m={m}, n={n}, k={k}, "
            f"solution={solution})"
        )
    return out


def _scaled_hipblaslt_fake(
    a: torch.Tensor,
    weight: torch.Tensor,
    alpha: float,
    solution: int,
) -> torch.Tensor:
    del alpha, solution
    return a.new_empty((a.shape[0], weight.shape[0]))


direct_register_custom_op(
    "glimmer_nvfp4_scaled_hipblaslt",
    _scaled_hipblaslt_impl,
    fake_impl=_scaled_hipblaslt_fake,
)
run_scaled_hipblaslt = eager_bypass_custom_op(
    "glimmer_nvfp4_scaled_hipblaslt",
    _scaled_hipblaslt_impl,
)


def warmup_nvfp4_bf16_tuned_shapes(
    shape_entries: list[tuple[torch.Tensor, float, dict[int, int]]],
    max_rows: int,
) -> int:
    """Precompile wrapper, verify IDs, prepare descriptors, and prime hipBLASLt.

    Called during ``warmup_nvfp4_linears`` before graph capture and before the
    JIT monitor arms so serving experiences literal 0 timed JIT compiles.
    Returns the number of warmed ``(M, N, K)`` pairs.
    """
    if not shape_entries:
        return 0
    lib = _load_scaled_lt_lib()
    warmed = 0
    dropped = 0
    for cached_weight, alpha, solutions in shape_entries:
        if not solutions:
            continue
        n, k = int(cached_weight.shape[0]), int(cached_weight.shape[1])
        device = cached_weight.device
        _get_workspace(device)
        for m in sorted(list(solutions.keys())):
            sol = solutions[m]
            if not lib.glimmer_nvfp4_lt_has_solution(int(sol)):
                logger.warning(
                    "Glimmer NVFP4 BF16 hipBLASLt solution %d missing for "
                    "(M=%d, N=%d, K=%d); falling back to torch.addmm",
                    sol,
                    m,
                    n,
                    k,
                )
                solutions.pop(m, None)
                dropped += 1
                continue
            if m > max_rows:
                continue
            rc = int(lib.glimmer_nvfp4_lt_prepare_shape(m, n, k))
            if rc != 0:
                logger.warning(
                    "Glimmer NVFP4 BF16 prepare_shape failed (rc=%d) for "
                    "(M=%d, N=%d, K=%d); falling back to torch.addmm",
                    rc,
                    m,
                    n,
                    k,
                )
                solutions.pop(m, None)
                dropped += 1
                continue
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
            run_scaled_hipblaslt(x, cached_weight, alpha, sol)
            warmed += 1
    logger.info(
        "Glimmer NVFP4 BF16 hipBLASLt tuned warmup complete: mode=%s "
        "warmed=%d dropped=%d csv=%s",
        resolved_mode(),
        warmed,
        dropped,
        resolved_csv_path(),
    )
    return warmed
