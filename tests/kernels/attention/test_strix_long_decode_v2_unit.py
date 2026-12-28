# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & ABI regression tests for Strix Halo full + SWA decode attention v2."""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
OPS_DIR = REPO_ROOT / "vllm" / "v1" / "attention" / "ops"


def _load_mod():
    pkg_ver = types.ModuleType("packaging.version")
    pkg_ver.Version = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s)))
    pkg = types.ModuleType("packaging")
    pkg.version = pkg_ver
    sys.modules.setdefault("packaging", pkg)
    sys.modules.setdefault("packaging.version", pkg_ver)

    for mod_name, path in [
        ("vllm", [str(REPO_ROOT / "vllm")]),
        ("vllm.v1", [str(REPO_ROOT / "vllm" / "v1")]),
        ("vllm.v1.attention", [str(REPO_ROOT / "vllm" / "v1" / "attention")]),
        ("vllm.v1.attention.ops", [str(OPS_DIR)]),
        ("vllm.platforms", [str(REPO_ROOT / "vllm" / "platforms")]),
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = path
            sys.modules[mod_name] = m

    envs = types.ModuleType("vllm.envs")
    envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2 = False
    envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_MIN_SEQ = 16384
    envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_SPLITS = 0
    envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_VARIANT = "auto"
    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2 = False
    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_FULL_MIN_SEQ = 0
    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS = 0
    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT = "auto"
    sys.modules["vllm.envs"] = envs
    sys.modules["vllm"].envs = envs
    sys.modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_rocm=lambda: True
    )
    sys.modules["vllm.platforms.rocm"] = types.SimpleNamespace(
        on_gfx1151=lambda: True,
        on_gfx1100=lambda: False,
        on_gfx1201=lambda: False,
    )

    spec = importlib.util.spec_from_file_location(
        "vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl",
        str(OPS_DIR / "strix_long_decode_attn_v2_flydsl.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, envs


def test_plan_resolution_full_and_swa():
    mod, envs = _load_mod()
    assert mod.resolve_strix_decode_plan(2, max_seq_len=0, window=0) == ("hix2_split_qs", 20)
    assert mod.resolve_strix_decode_plan(2, max_seq_len=32768, window=0) == ("hix2_split_qs", 20)
    assert mod.resolve_strix_decode_plan(2, max_seq_len=131072, window=0) == ("db_qpin", 20)
    assert mod.resolve_strix_decode_plan(2, max_seq_len=4096, window=2048) == ("rg2_hix2_bc32_qs", 10)
    assert mod.resolve_strix_decode_plan(2, max_seq_len=131072, window=2048) == ("rg2_hix2_bc32_qs", 10)
    assert mod.resolve_strix_decode_plan(2, max_seq_len=4096, window=2048, variant="hix2_split_qs") == (
        "hix2_split_qs",
        16,
    )

    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT = "db_qs"
    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS = 12
    assert mod.resolve_strix_decode_plan(2, max_seq_len=4096, window=2048) == ("db_qs", 12)
    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT = "auto"
    envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS = 0
    print("UNIT test_plan_resolution_full_and_swa PASS")


def test_compact_scratch_buckets():
    mod, _ = _load_mod()
    assert mod._scratch_split_bucket(5) == 10
    assert mod._scratch_split_bucket(10) == 10
    assert mod._scratch_split_bucket(16) == 20
    assert mod._scratch_split_bucket(20) == 20
    assert mod._scratch_split_bucket(32) == 32
    assert mod._scratch_split_bucket(40) == 96
    print("UNIT test_compact_scratch_buckets PASS")


def test_pointer_only_abi_gt_4gib_kv_swa_and_rg2():
    os.environ["FLYDSL_GPU_ARCH"] = "gfx1151"
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    mod, _ = _load_mod()
    # >2^31-1 elements BF16 KV cache (2,457,600,000 elems = 4.58 GiB)
    big_kv = torch.empty((75000, 2, 64, 256), dtype=torch.bfloat16, device="meta")
    assert big_kv.numel() > 2**31 - 1
    q = torch.empty((16, 32, 128), dtype=torch.bfloat16, device="meta")
    bt = torch.empty((75000,), dtype=torch.int32, device="meta")
    tree = torch.empty((16 * 17,), dtype=torch.int32, device="meta")
    sl = torch.empty((1,), dtype=torch.int32, device="meta")
    op = torch.empty((16, 32, 10, 128), dtype=torch.float32, device="meta")
    mp = torch.empty((16, 32, 10), dtype=torch.float32, device="meta")
    lp = torch.empty((16, 32, 10), dtype=torch.float32, device="meta")
    for var in ("rg2_hix2_bc32_qs", "rg2_db_bc32_qs", "hix2_split_qs", "db_qs"):
        launch, _ = mod._build_strix_decode_s1(var, 2, 64, 1, True)
        wrapped = [flyc.from_torch_tensor(t) for t in (q, big_kv, bt, tree, sl, op, mp, lp)]
        c = flyc.compile(
            launch, *wrapped, 16, 10, 10, 10, 2048, 0.125, 10, 2, 2, fx.Stream(0)
        )
        assert c is not None
    print("UNIT test_pointer_only_abi_gt_4gib_kv_swa_and_rg2 PASS")


def test_env_alphabetical_and_default_off():
    src = (REPO_ROOT / "vllm" / "envs.py").read_text()
    for name in (
        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2",
        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_FULL_MIN_SEQ",
        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS",
        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT",
    ):
        assert name in src, f"Missing {name} in vllm/envs.py"
    # Verify strict alphabetical order around the new block
    p_pre = src.index("VLLM_ROCM_GLIMMER_STRIX_PREFILL_LDS: bool")
    p_swa = src.index("VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2: bool = False")
    p_til = src.index("VLLM_ROCM_GLIMMER_STRIX_TILES: bool")
    assert p_pre < p_swa < p_til
    print("UNIT test_env_alphabetical_and_default_off PASS")


if __name__ == "__main__":
    test_plan_resolution_full_and_swa()
    test_compact_scratch_buckets()
    test_env_alphabetical_and_default_off()
    test_pointer_only_abi_gt_4gib_kv_swa_and_rg2()
    print("ALL 4 UNIT TESTS PASS")
