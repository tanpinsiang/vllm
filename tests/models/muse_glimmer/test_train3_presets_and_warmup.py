# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Train 3 presets, warmup dispatch, envs, and FlyDSL guards."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import pytest
import regex as re

REPO_ROOT = Path(__file__).resolve().parents[3]
AMD_DIR = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd"
ENVS_PATH = REPO_ROOT / "vllm" / "envs.py"
PRESETS_PATH = AMD_DIR / "presets.py"
WARMUP_DISPATCH_PATH = AMD_DIR / "warmup_dispatch.py"
GPU_WARMUP_PATH = REPO_ROOT / "vllm" / "v1" / "worker" / "gpu" / "warmup.py"


def _load_module_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_envs_ast() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (type_checking_entries, env_dict_entries) from vllm/envs.py."""
    tree = ast.parse(ENVS_PATH.read_text())
    tc_entries: list[tuple[str, str]] = []
    ev_entries: list[tuple[str, str]] = []
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(
                    stmt.target, ast.Name
                ):
                    default_src = ast.unparse(stmt.value) if stmt.value else ""
                    tc_entries.append((stmt.target.id, default_src))
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "environment_variables"
        ):
            assert isinstance(node.value, ast.Dict)
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    ev_entries.append((k.value, ast.unparse(v)))
    return tc_entries, ev_entries


class TestGlimmerPresets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.presets = _load_module_by_path("_test_glimmer_presets", PRESETS_PATH)
        _, ev_entries = _parse_envs_ast()
        cls.all_vllm_env_keys = {k for k, _ in ev_entries}

    def test_expected_eight_presets_exist(self) -> None:
        expected = {
            "mi355x_fp4",
            "mi355x_int4",
            "mi355x_bf16",
            "r9700_tp1",
            "r9700_tp2",
            "xtx_tp1",
            "xtx_tp2",
            "strix",
        }
        self.assertEqual(set(self.presets.PRESET_NAMES), expected)
        self.assertEqual(set(self.presets.GLIMMER_PRESETS.keys()), expected)
        self.assertEqual(set(self.presets.RECOMMENDED_SERVE_ARGS.keys()), expected)

    def test_empty_preset_is_noop(self) -> None:
        self.assertEqual(self.presets.resolve_preset(""), {})
        self.assertEqual(self.presets.resolve_preset("   "), {})
        env = {"EXISTING": "val"}
        applied = self.presets.apply_glimmer_preset(environ=env)
        self.assertEqual(applied, {})
        self.assertEqual(env, {"EXISTING": "val"})

    def test_case_insensitive_and_copy_isolation(self) -> None:
        resolved = self.presets.resolve_preset("  MI355X_FP4 ")
        self.assertEqual(resolved, self.presets.GLIMMER_PRESETS["mi355x_fp4"])
        resolved["VLLM_ROCM_USE_AITER"] = "mutated"
        self.assertEqual(
            self.presets.GLIMMER_PRESETS["mi355x_fp4"]["VLLM_ROCM_USE_AITER"], "1"
        )

    def test_unknown_preset_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.presets.resolve_preset("nonexistent_chip")
        msg = str(ctx.exception)
        for name in self.presets.PRESET_NAMES:
            self.assertIn(name, msg)

    def test_explicit_env_overrides_preset(self) -> None:
        env = {
            "VLLM_ROCM_GLIMMER_PRESET": "mi355x_bf16",
            "VLLM_ROCM_GLIMMER_BATCHED_COMPACT": "0",
            "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH": "16",
        }
        applied = self.presets.apply_glimmer_preset(environ=env)
        self.assertNotIn("VLLM_ROCM_GLIMMER_BATCHED_COMPACT", applied)
        self.assertNotIn(
            "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH", applied
        )
        self.assertEqual(env["VLLM_ROCM_GLIMMER_BATCHED_COMPACT"], "0")
        self.assertEqual(
            env["VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH"], "16"
        )
        self.assertEqual(env["VLLM_ROCM_GLIMMER_BF16_MATCH_VERIFY_ROWS"], "1")
        self.assertEqual(env["VLLM_ROCM_GLIMMER_FUSE_QK_CACHE"], "1")

    def test_all_presets_apply_and_only_use_registered_vllm_keys(self) -> None:
        known_env_keys = self.all_vllm_env_keys | {
            "AITER_CONFIG_GEMM_A4W4",
            "AITER_CONFIG_GEMM_BF16",
            "FLYDSL_RUNTIME_ENABLE_CACHE",
            "HIP_FORCE_DEV_KERNARG",
        }
        forbidden_substrings = (
            "NVFP4_MXFP8_GEMM",
            "FUSED_FP8_E8M0_SHUFFLED",
            "NVFP4_LMHEAD_V5",
            "FUSED_FP8_QUANT",
            "MXFP8_INCLUDE_DRAFTER",
            "FLYDSL_APPLY_GATE",
            "FLYDSL_QK_ROPE_CACHE",
            "MI355X_FLYDSL_SANDWICH_NORM",
            "MI355X_FLYDSL_BF16_GEMM",
            "FUSED_SANDWICH_MXFP4_QUANT",
            "RDNA_FUSED_QK_ROPE_CACHE",
            "RDNA_FAST_DRAFTER_GEMM",
            "XTX_PREFILL_W4A8",
        )
        for name in self.presets.PRESET_NAMES:
            env: dict[str, str] = {"VLLM_ROCM_GLIMMER_PRESET": name}
            applied = self.presets.apply_glimmer_preset(environ=env)
            if name == "r9700_tp1":
                self.assertEqual(env.get("VLLM_ROCM_RDNA_ATTN_SCRATCH_MB"), "128")
            self.assertGreater(len(applied), 10, f"Preset {name} unexpectedly empty")
            self.assertEqual(applied, self.presets.GLIMMER_PRESETS[name])
            for k, v in applied.items():
                self.assertEqual(env[k], v)
                self.assertIn(
                    k,
                    known_env_keys,
                    f"Preset {name} references unknown environment key {k}",
                )
                for bad in forbidden_substrings:
                    self.assertNotIn(
                        bad, k, f"Preset {name} contains forbidden key {k}"
                    )

    def test_fp4_tuning_is_scoped_to_mi355x_fp4(self) -> None:
        split_key = "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_32K"
        midm_key = "VLLM_ROCM_GLIMMER_NVFP4_MIDM_SPEC"
        bf16_key = "AITER_CONFIG_GEMM_BF16"
        fp4_csv = AMD_DIR / "bf16_glimmer_tuned_conv1664.csv"
        bf16_csv = AMD_DIR / "glimmer_bf16_v3_plus_2rows.csv"
        for name in self.presets.PRESET_NAMES:
            with self.subTest(preset=name):
                preset = self.presets.resolve_preset(name)
                if name in ("mi355x_fp4", "mi355x_int4"):
                    self.assertEqual(preset[split_key], "256")
                else:
                    self.assertNotIn(split_key, preset)
                if name == "mi355x_fp4":
                    self.assertEqual(
                        preset[midm_key],
                        "min_m=64;max_m=256;256x6656x4096=64x64_1x4w_s2",
                    )
                    self.assertEqual(Path(preset[bf16_key]), fp4_csv)
                    self.assertTrue(fp4_csv.is_file())
                else:
                    self.assertNotIn(midm_key, preset)
                    if name == "mi355x_bf16":
                        self.assertEqual(Path(preset[bf16_key]), bf16_csv)
                    else:
                        self.assertNotIn(bf16_key, preset)

    def test_chip_specific_policy_invariants(self) -> None:
        fp4 = self.presets.resolve_preset("mi355x_fp4")
        self.assertEqual(fp4["HIP_FORCE_DEV_KERNARG"], "1")
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["mi355x_fp4"]["block_size"],
            "32",
        )
        self.assertIn("AITER_CONFIG_GEMM_A4W4", fp4)
        self.assertTrue(Path(fp4["AITER_CONFIG_GEMM_A4W4"]).is_file())
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_BATCHED_COMPACT"], "1")
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_MI355X_FUSED_SANDWICH_MXFP4_V2"], "1")
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4"], "1")
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM"], "1")
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE"], "1")
        self.assertEqual(
            fp4["VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC"],
            "+32=nh32_w1x2_la_c2",
        )
        # Critical (mi-g1-33): K1 FUSED_GATE_O_PROJ must stay strictly OFF!
        self.assertEqual(
            fp4.get("VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ", "0"), "0"
        )
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1"], "1")
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM"], "1")
        self.assertEqual(fp4["VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_MODE"], "cold")
        self.assertEqual(fp4["VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME"], "1")
        self.assertEqual(fp4["VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE"], "1")
        self.assertEqual(fp4["VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE"], "ze")
        self.assertEqual(fp4["VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA"], "0.25")
        # Critical (mi-g2-87 / mi-g5-41 / mi-g7-56): VLLM_ROCM_USE_AITER_RMSNORM
        # defaults to True in vllm/envs.py, so mi355x_fp4 must explicitly set "0".
        self.assertEqual(fp4["VLLM_ROCM_USE_AITER_RMSNORM"], "0")
        self.assertNotIn("VLLM_ROCM_GLIMMER_MI355X_NVFP4_MXFP8_GEMM", fp4)

        int4 = self.presets.resolve_preset("mi355x_int4")
        self.assertEqual(int4["HIP_FORCE_DEV_KERNARG"], "1")
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_INT4_BF16_A8_ACT"], "1")
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_INT4_BF16_HEAD"], "0")
        for kernel, pinned_bucket in (
            ("GATE_QUANT", "384:mw4_r2"),
            ("PEAK_QUANT_V3", "512:r8_c13_nt"),
            ("SANDWICH_QUANT", "512:off"),
        ):
            prefix = f"VLLM_ROCM_GLIMMER_MI355X_INT4_{kernel}"
            switch = prefix if kernel == "PEAK_QUANT_V3" else f"{prefix}_FLYDSL"
            self.assertEqual(int4[switch], "1")
            self.assertIn(pinned_bucket, int4[f"{prefix}_SPEC"].split(";"))
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8"], "1")
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3"], "d12")
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2"], "1")
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ"], "1")
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3"], "1")
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5"], "1")
        self.assertEqual(int4.get("VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4", "0"), "0")
        self.assertEqual(
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5_SPEC"],
            "min_m=192;max_m=640;head=off;"
            "gu:256=off;gu:384=128x128h_2x4w_v5i8;"
            "gu:512=128x64h_2x2w_v5i8;gu:640=160x128h_2x4w_v5i8;"
            "dn:256=off;dn:384=128x256_2x4w_v5i8_sk3;"
            "dn:512=256x128_4x2w_v5i8_sk2;dn:640=160x256_2x4w_v5i8_sk2;"
            "qkv:256=off;qkv:384=128x256_2x4w_v5i8_sk2;"
            "qkv:512=off;qkv:640=off;"
            "o:256=64x128_2x2w_v5i8_sk1;o:384=64x128_2x2w_v5i8_sk1;"
            "o:512=off;o:640=off",
        )
        self.assertIn(
            "min_m=192;max_m=768;head=on;gu:224=96x128h_1x4w_u4",
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC"],
        )
        self.assertIn(
            "dn:256=off;dn:384=off;dn:512=128x128_1x4w_u4_sk2;"
            "dn:640=64x128_1x4w_u4_sk3",
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC"],
        )
        self.assertIn(
            "head:256=64x128_1x4w_u4_sk1;head:384=64x128_1x4w_u4_sk1;"
            "head:512=64x128_1x4w_u4_sk1;head:640=128x128_1x4w_u4_sk1;"
            "gu:320=off;dn:320=off;qkv:320=off;o:320=off;"
            "head:320=64x128_1x4w_u4_sk1",
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC"],
        )
        self.assertIn(
            "qkv:640=64x128_1x4w_s2_sk1",
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC"],
        )
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["mi355x_int4"]["block_size"],
            "64",
        )
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["mi355x_int4"][
                "num_speculative_tokens_per_batch_size"
            ],
            "[[1,1,15],[2,4,12],[5,32,7],[33,64,5],[65,128,3]]",
        )
        for non_int4 in (
            "mi355x_fp4",
            "mi355x_bf16",
            "r9700_tp1",
            "r9700_tp2",
            "xtx_tp1",
            "xtx_tp2",
            "strix",
        ):
            self.assertNotIn(
                "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3",
                self.presets.resolve_preset(non_int4),
            )
        self.assertEqual(int4["VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME"], "1")
        self.assertEqual(int4["VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE"], "1")
        self.assertEqual(int4["VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE"], "ze")
        self.assertEqual(int4["VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA"], "0.25")
        self.assertIn(
            "qkv:8192=160x256_2x4w_d12a_b40i8_lds_sk1",
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC"],
        )
        self.assertIn(
            "o:2048=256x128_4x2w_d12ai8_lds_sk1",
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC"],
        )
        self.assertIn(
            "gu:8192=128x128h_2x4w_d12ai8_lds",
            int4["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC"],
        )
        self.assertEqual(int4["VLLM_ROCM_GLIMMER_INT4_BF16_MIN_M"], "999999")
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["mi355x_int4"][
                "max_num_batched_tokens"
            ],
            "32768",
        )
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["mi355x_bf16"][
                "max_num_batched_tokens"
            ],
            "32768",
        )
        self.assertNotIn("VLLM_ROCM_GLIMMER_INT4_BF16_TUNED", int4)

        bf16 = self.presets.resolve_preset("mi355x_bf16")
        self.assertEqual(bf16["HIP_FORCE_DEV_KERNARG"], "1")
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["mi355x_bf16"]["block_size"],
            "64",
        )
        self.assertIn("AITER_CONFIG_GEMM_BF16", bf16)
        bf16_csv = Path(bf16["AITER_CONFIG_GEMM_BF16"])
        self.assertTrue(bf16_csv.is_file())
        self.assertEqual(bf16_csv.name, "glimmer_bf16_v3_plus_2rows.csv")
        import hashlib
        import json

        self.assertEqual(
            hashlib.sha256(bf16_csv.read_bytes()).hexdigest(),
            "cbde9b081232654f7304c3f95cdf2c9930e6e4e0a02b4f7f94c84fe68d4d64c6",
        )
        bf16_cc = json.loads(
            self.presets.RECOMMENDED_SERVE_ARGS["mi355x_bf16"]["compilation_config"]
        )
        self.assertEqual(bf16_cc["max_decode_cudagraph_capture_requests"], 256)
        self.assertEqual(bf16_cc["max_decode_cudagraph_capture_tokens"], 1024)
        self.assertEqual(
            bf16_cc["decode_cudagraph_capture_request_sizes"],
            [1, 4, 8, 16, 32, 64, 128, 256],
        )
        self.assertEqual(bf16["VLLM_ROCM_GLIMMER_BF16_AITER_SWIGLU"], "1")
        self.assertEqual(bf16["VLLM_ROCM_USE_AITER_RMSNORM"], "1")
        self.assertEqual(bf16["VLLM_ROCM_GLIMMER_FUSE_QK_CACHE"], "1")
        self.assertEqual(bf16["VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE"], "1")
        self.assertEqual(bf16["VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE"], "ze")
        self.assertEqual(bf16["VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA"], "0.25")
        self.assertNotIn("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", bf16)

        for r97 in ("r9700_tp1", "r9700_tp2"):
            cfg = self.presets.resolve_preset(r97)
            self.assertEqual(cfg["VLLM_ROCM_GLIMMER_R9700_LARGEM_V6"], "1")
            self.assertEqual(cfg["VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2"], "1")
            self.assertEqual(cfg["VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2"], "1")
            self.assertEqual(cfg["VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS"], "1")
            self.assertEqual(
                cfg["VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ"], "32768"
            )
            self.assertEqual(cfg["VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV"], "1")
            self.assertNotIn("VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2", cfg)
            self.assertNotIn("VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5", cfg)
            self.assertNotIn("VLLM_ROCM_GLIMMER_R9700_W4A8_V5", cfg)
        r97_1 = self.presets.resolve_preset("r9700_tp1")
        drain_rows = (52, 56, 60)
        bw_drain_ops = ("gu", "down", "qkv", "o", "lmhead", "draft_gu")
        bw_drain_pins = ",".join(
            f"tp1_{op}:m{m}=off" for m in drain_rows for op in bw_drain_ops
        )
        self.assertEqual(r97_1["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1"], "1")
        self.assertEqual(
            r97_1["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC"],
            f"{bw_drain_pins},"
            "tp1_gu:32=ldsx_sw_32x32_m2n2_h0,tp1_down:32=ldsx_32x32_m2n2_d3_h1,"
            "tp1_qkv:32=ldsx_32x64_m2n4_d2_h0,tp1_o:32=ldsx_32x32_m2n2_d2_h1,"
            "tp1_lmhead:28=ldsx_32x128_m2n8_d2_h0,tp1_lmhead:32=ldsx_32x128_m2n8_d2_h0,"
            "tp1_gu:m48=off,tp1_down:m48=off,tp1_qkv:m48=off,tp1_o:m48=off,"
            "tp1_lmhead:m48=off,tp1_draft_gu:m48=off,"
            "tp1_gu:m64=off,tp1_down:m64=off,tp1_qkv:m64=off,tp1_o:m64=off,"
            "tp1_lmhead:m64=off,tp1_draft_gu:m64=off",
        )
        self.assertEqual(r97_1["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU"], "1")
        self.assertEqual(
            r97_1["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC"],
            "tp1_gu:32=off,tp1_gu:48=off,tp1_gu:64=swg_64x64_f4m1n4_d1_h0",
        )
        self.assertEqual(r97_1["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2"], "1")
        self.assertEqual(
            r97_1["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC"].split(","),
            [f"tp1_gu:{m}=pwg2_64x128_f2m2n8_d1_gn1_h0" for m in (*drain_rows, 64)]
            + ["tp1_gu=off"],
        )
        self.assertEqual(r97_1["HIP_FORCE_DEV_KERNARG"], "1")
        self.assertEqual(r97_1["VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR"], "1")
        self.assertEqual(r97_1["VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2"], "1")
        self.assertEqual(r97_1["VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE"], "auto")
        # Critical: ZE stays explicitly OFF on r9700_tp1 (r97-g0-18/32 -1.60%).
        self.assertEqual(r97_1["VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE"], "0")
        self.assertNotIn("VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA", r97_1)
        # r97-g1-85 B2 verified TP1 MIDM_V1 pins (M=32/192 off, gu/down:128 off).
        self.assertEqual(r97_1["VLLM_ROCM_GLIMMER_R9700_MIDM_V1"], "1")
        tp1_spec = r97_1["VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC"]
        self.assertEqual(len(tp1_spec.split(",")), 36)
        for m in drain_rows:
            self.assertIn(
                f"tp1_gu:{m}=alds_sw_32x128_w8_gn4,"
                f"tp1_down:{m}=alds_32x256_w8_p2_gn4,"
                f"tp1_qkv:{m}=alds_32x128_w8_p1_gn4,"
                f"tp1_o:{m}=alds_32x256_w8_p2_gn4",
                tp1_spec,
            )
        self.assertIn(
            "tp1_gu:32=off,tp1_down:32=off,tp1_qkv:32=off,tp1_o:32=off", tp1_spec
        )
        self.assertIn("tp1_gu:48=alds_sw_32x128_w8_gn4", tp1_spec)
        self.assertIn("tp1_down:64=alds_32x256_w8_p2_gn4", tp1_spec)
        self.assertIn("tp1_gu:128=off,tp1_down:128=off", tp1_spec)
        self.assertIn("tp1_qkv:128=qp_32x128_w8_p1_gn4", tp1_spec)
        self.assertIn("tp1_o:128=qp_32x64_w4_p1_gn4", tp1_spec)
        self.assertIn(
            "tp1_gu:192=off,tp1_down:192=off,tp1_qkv:192=off,tp1_o:192=off", tp1_spec
        )

        r97_2 = self.presets.resolve_preset("r9700_tp2")
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B"], "1")
        v6b_spec = r97_2["VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC"].split(",")
        self.assertEqual(len(v6b_spec), 16)
        self.assertIn("tp2_gu:1024=pipe_gu_64x128_u2_sxc_gn8", v6b_spec)
        self.assertEqual(r97_2["VLLM_ROCM_RDNA_ALLREDUCE_LARGE"], "1")
        self.assertEqual(r97_2["HIP_FORCE_DEV_KERNARG"], "0")
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_R9700_MIDM_V1"], "1")
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2"], "1")
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE"], "auto")
        self.assertEqual(r97_2["VLLM_ROCM_RDNA_ALLREDUCE"], "p2p")
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["r9700_tp2"]["max_num_batched_tokens"],
            "2048",
        )
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["r9700_tp2"][
                "num_speculative_tokens_per_batch_size"
            ],
            "[[1,1,15],[2,4,7],[5,8,7],[9,16,5]]",
        )
        self.assertIn(
            "tp2_gu:32=alds_sw_32x128_w8_gn4",
            r97_2["VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC"],
        )
        self.assertIn(
            "tp2_o:192=alds_32x256_w8_p2_gn4",
            r97_2["VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC"],
        )
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR"], "1")
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"], "1")
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP"], "1")
        self.assertEqual(r97_2["VLLM_ROCM_RDNA_TP2_P2P_BROADCAST"], "1")
        self.assertEqual(r97_2["VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS"], "1")
        self.assertEqual(r97_2["VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE"], "1")
        self.assertEqual(r97_2["VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE"], "ze")
        self.assertEqual(r97_2["VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA"], "0.25")
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["r9700_tp1"]["max_num_batched_tokens"],
            "2048",
        )
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["r9700_tp1"]["gpu_memory_utilization"],
            "0.89",
        )

        strix = self.presets.resolve_preset("strix")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1"], "1")
        prefill_spec = strix["VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC"].split(",")
        self.assertEqual(len(prefill_spec), 16)
        self.assertIn("o:512=iu8_128x64_2x2_tm4_tn2_k64_db", prefill_spec)
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_GFX11_MLP_V4"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ"], "4096")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2"], "1")
        self.assertEqual(
            strix["VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT"],
            "rg2_db_bc32_qpin",
        )
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS"], "8")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1"], "1")
        self.assertEqual(
            strix["VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1_SPEC"],
            "gu:64=off,gu:128=off,gu:160=db80,gu:192=w192,"
            "gu:256=w128,gu:320=db80,gu:384=w192,gu:448=db64,"
            "down:64=off,down:128=sk4_128,down:160=db80,down:192=db64,"
            "down:256=db64,down:320=db64,down:384=db128,down:448=db64,"
            "qkv:64=off,qkv:128=off,qkv:160=db80,qkv:192=db96,"
            "qkv:256=db64,qkv:320=db80,qkv:384=db96,qkv:448=db64,"
            "o:64=off,o:128=off,o:160=db80,o:192=db64,"
            "o:256=db64,o:320=db64,o:384=db128,o:448=db64,"
            "head:64=off,head:128=off,head:160=db80,head:192=db96,"
            "head:256=db128,head:320=db80,head:384=db128,head:448=db112",
        )
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2"], "1")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_MIDM_V1"], "0")
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD"], "0")
        stx_spec = strix["VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC"]
        self.assertEqual(len(stx_spec.split(",")), 40)
        self.assertIn("gu:64=iu8_sw_64x64_1x8_tm4_tn1_k128_h2", stx_spec)
        self.assertIn("down:96=iu8_48x128_1x4_tm3_tn2_k128_sk4", stx_spec)
        self.assertIn("head:128=iu8_128x128_2x4_tm4_tn2_k128", stx_spec)
        self.assertIn("head:32=off", stx_spec)
        self.assertEqual(strix["VLLM_ROCM_GLIMMER_PROMPT_LOOKUP"], "1")
        self.assertNotIn("VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2", strix)
        self.assertNotIn("VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE", strix)

        xtx1 = self.presets.resolve_preset("xtx_tp1")
        xtx2 = self.presets.resolve_preset("xtx_tp2")
        for cfg in (xtx1, xtx2):
            self.assertEqual(cfg["VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2"], "1")
            self.assertNotIn("VLLM_ROCM_GLIMMER_GFX11_MLP_V4", cfg)
            self.assertNotIn("VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2", cfg)
        # xtx_tp1 stays untouched (ZE, SKIP_SINGLE_TOKEN_DRAFT_KV, narrow selector OFF).
        self.assertNotIn("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV", xtx1)
        self.assertNotIn("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP", xtx1)
        self.assertNotIn("VLLM_ROCM_RDNA_TP2_P2P_BROADCAST", xtx1)
        self.assertNotIn("VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE", xtx1)
        self.assertNotIn("VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA", xtx1)
        self.assertNotIn("VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR", xtx1)
        self.assertEqual(xtx1["VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2"], "1")
        # xtx_tp2 seals ZE beta=0.25 + DFLASH_NARROW_SELECTOR=1 (xtx-g1-95)
        # + SKIP_SINGLE_TOKEN_DRAFT_KV_TP=1 (cr97-g0-84); keeps P2P_BROADCAST=0!
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV"], "1")
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP"], "1")
        self.assertEqual(xtx2["VLLM_ROCM_RDNA_TP2_P2P_BROADCAST"], "0")
        self.assertEqual(xtx2["VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE"], "1")
        self.assertEqual(xtx2["VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE"], "ze")
        self.assertEqual(xtx2["VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA"], "0.25")
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR"], "1")
        self.assertEqual(xtx2["HIP_FORCE_DEV_KERNARG"], "0")
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2"], "0")
        self.assertEqual(
            self.presets.RECOMMENDED_SERVE_ARGS["xtx_tp2"]["max_num_batched_tokens"],
            "2048",
        )
        self.assertNotIn("VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2", xtx1)
        self.assertNotIn("VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS", xtx1)
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS"], "1")
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2"], "1")
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"], "1")
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR"], "1")
        self.assertEqual(xtx2["VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2"], "1")

        # Staged default-OFF candidates must stay OFF across all presets.
        for name in self.presets.PRESET_NAMES:
            cfg = self.presets.resolve_preset(name)
            for opt_in in (
                "VLLM_ROCM_GLIMMER_DFLASH_FUSED_KV_ONLY",
                "VLLM_ROCM_GLIMMER_MI355X_FP4_DECODE_NORM",
            ):
                if name == "mi355x_fp4":
                    self.assertEqual(cfg[opt_in], "1")
                else:
                    self.assertNotIn(opt_in, cfg)
            if name != "mi355x_fp4":
                self.assertNotIn("VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1", cfg)
                self.assertNotIn("VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM", cfg)
            if name not in ("r9700_tp1", "r9700_tp2"):
                self.assertEqual(
                    cfg.get("VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2", "0"), "0"
                )
            if name != "r9700_tp1":
                self.assertNotIn("VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU", cfg)
                self.assertNotIn("VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1", cfg)
            self.assertEqual(
                cfg.get("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B", "0"),
                "1" if name in ("r9700_tp1", "r9700_tp2") else "0",
            )
            for opt_in in (
                "VLLM_ROCM_GLIMMER_DFLASH_TRITON_3D_ATTN",
                "VLLM_ROCM_GLIMMER_ROW_ATTN_FUSED_GATE",
            ):
                self.assertEqual(
                    cfg.get(opt_in, "0"), "1" if name == "mi355x_fp4" else "0"
                )
            self.assertEqual(
                cfg.get("VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_QKNORM_ROPE_KV", "0"),
                "0" if name.startswith("mi355x_") else "1",
            )
            self.assertEqual(cfg["VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS"], "1")
            for opt_in in (
                "VLLM_ROCM_GLIMMER_CDNA_DRAFTER_FUSED_QKNORM_ROPE_KV",
                "VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE",
            ):
                if name.startswith("mi355x_"):
                    self.assertEqual(cfg[opt_in], "1")
                else:
                    self.assertNotIn(opt_in, cfg)
            target = "VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV"
            self.assertEqual(
                cfg.get(target, "0"), "0" if name.startswith("mi355x_") else "1"
            )
            self.assertEqual(
                cfg.get(target + "_MAX_M", "0"), "128" if name == "strix" else "0"
            )
            self.assertEqual(
                cfg.get("VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2", "0"),
                "1" if name == "xtx_tp1" else "0",
            )
            if name not in ("r9700_tp1", "r9700_tp2"):
                self.assertNotIn("VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS", cfg)
            if name != "strix":
                self.assertNotIn("VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1", cfg)
                self.assertNotIn("VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2", cfg)
                self.assertNotIn("VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1", cfg)
            for suffix, value in (("", "2"), ("_BLOCKS", "12"), ("_MIN_M", "1024")):
                key = "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP" + suffix
                if name == "xtx_tp2":
                    self.assertEqual(cfg[key], value)
                else:
                    self.assertNotIn(key, cfg)
            for opt_in in (
                "VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_SWA_ONLY",
                "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_128K",
                "VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ",
                "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4",
                "VLLM_ROCM_GLIMMER_XTX_PREFILL_SWA_V2",
                "VLLM_ROCM_GLIMMER_TP2_LOCAL_LM_HEAD",
                "VLLM_ROCM_GLIMMER_STRIX_MIDM_V1",
                "VLLM_ROCM_GLIMMER_XTX_M16_V4",
                "VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD",
            ):
                self.assertEqual(
                    cfg.get(opt_in, "0"),
                    "0",
                    f"Default-OFF candidate {opt_in} unexpectedly enabled in {name}",
                )

        # Train 8: VLLM_GLIMMER_SAMPLED_TREE=1 on all verified chips except strix.
        for enabled_name in (
            "mi355x_fp4",
            "mi355x_int4",
            "mi355x_bf16",
            "r9700_tp1",
            "r9700_tp2",
            "xtx_tp1",
            "xtx_tp2",
        ):
            cfg = self.presets.resolve_preset(enabled_name)
            self.assertEqual(
                cfg.get("VLLM_GLIMMER_SAMPLED_TREE"),
                "1",
                f"Expected VLLM_GLIMMER_SAMPLED_TREE=1 in {enabled_name}",
            )
            env_override = {
                "VLLM_ROCM_GLIMMER_PRESET": enabled_name,
                "VLLM_GLIMMER_SAMPLED_TREE": "0",
            }
            applied = self.presets.apply_glimmer_preset(environ=env_override)
            self.assertNotIn("VLLM_GLIMMER_SAMPLED_TREE", applied)
            self.assertEqual(env_override["VLLM_GLIMMER_SAMPLED_TREE"], "0")
        self.assertNotIn(
            "VLLM_GLIMMER_SAMPLED_TREE",
            self.presets.resolve_preset("strix"),
        )

        # r9700 alias resolves identically to r9700_tp1.
        self.assertEqual(
            self.presets.resolve_preset("r9700"),
            self.presets.resolve_preset("r9700_tp1"),
        )
        self.assertEqual(
            self.presets.resolve_preset(" R9700 "),
            self.presets.resolve_preset("r9700_tp1"),
        )

    def test_r9700_drafter_v4_sealed_presets(self) -> None:
        flag = "VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4"
        ops = ("fc", "qkv", "o", "gu", "down")
        routes = {"r9700_tp1": ((32, "reg"), (96, "lds")), "r9700_tp2": ((96, "lds"),)}
        for name in self.presets.PRESET_NAMES:
            config = self.presets.resolve_preset(name)
            with self.subTest(preset=name):
                if name in routes:
                    self.assertEqual(config[flag], "1")
                    tp = name.rsplit("_", 1)[1]
                    overrides = [f"{op}=off" for op in ops] + [
                        f"{tp}_{op}:m{rows}={mode}"
                        for rows, mode in routes[name]
                        for op in ops
                    ]
                    self.assertEqual(config[flag + "_SPEC"], ",".join(overrides))
                else:
                    self.assertNotIn(flag, config)
                    self.assertNotIn(flag + "_SPEC", config)

    def test_envs_auto_apply_subprocess_no_circular_import(self) -> None:
        base_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("VLLM_ROCM_GLIMMER_")
            and not k.startswith("VLLM_GLIMMER_")
            and k not in ("AITER_CONFIG_GEMM_A4W4", "VLLM_ROCM_USE_AITER_RMSNORM")
        }
        code = (
            "import importlib.util, os; "
            "spec = importlib.util.spec_from_file_location("
            f"'envs_t', {str(ENVS_PATH)!r}); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "print(m.VLLM_ROCM_GLIMMER_PRESET, "
            "m.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4, "
            "m.VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M, "
            "m.VLLM_GLIMMER_SAMPLED_TREE, "
            "m.VLLM_ROCM_USE_AITER_RMSNORM, "
            "m.VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_32K, "
            "os.getenv('AITER_CONFIG_GEMM_A4W4', ''))"
        )
        # 1. Default unset -> everything stays default-OFF (RMSNORM stays vLLM True).
        res_off = subprocess.run(
            [sys.executable, "-c", code],
            env=base_env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_off.stdout.strip(), "False 0 False True 0")

        # 2. Preset mi355x_fp4: explicit override wins AND AITER_RMSNORM resolves False!
        env_on = {
            **base_env,
            "VLLM_ROCM_GLIMMER_PRESET": "mi355x_fp4",
            "VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M": "128",
        }
        res_on = subprocess.run(
            [sys.executable, "-c", code],
            env=env_on,
            capture_output=True,
            text=True,
            check=True,
        )
        parts = res_on.stdout.strip().split()
        self.assertEqual(parts[0], "mi355x_fp4")
        self.assertEqual(parts[1], "True")
        self.assertEqual(parts[2], "128")
        self.assertEqual(parts[3], "True")
        self.assertEqual(parts[4], "False")
        self.assertEqual(parts[5], "256")
        self.assertTrue(parts[6].endswith("a4w4_glimmer_tuned_v4.csv"))

        # 3. Explicit VLLM_GLIMMER_SAMPLED_TREE=0 overrides preset cleanly.
        env_st_off = {
            **base_env,
            "VLLM_ROCM_GLIMMER_PRESET": "xtx_tp2",
            "VLLM_GLIMMER_SAMPLED_TREE": "0",
        }
        res_st_off = subprocess.run(
            [sys.executable, "-c", code],
            env=env_st_off,
            capture_output=True,
            text=True,
            check=True,
        )
        parts_off = res_st_off.stdout.strip().split()
        self.assertEqual(parts_off[0], "xtx_tp2")
        self.assertEqual(parts_off[3], "False")

        # 4. Verify explicit resolved envs for mi355x_fp4, r9700_tp2, xtx_tp2, strix.
        check_code = (
            "import importlib.util, json; "
            "spec = importlib.util.spec_from_file_location("
            f"'envs_t2', {str(ENVS_PATH)!r}); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "print(json.dumps({"
            "'rmsnorm': m.VLLM_ROCM_USE_AITER_RMSNORM, "
            "'topk': m.VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS, "
            "'swa': m.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2, "
            "'swa_var': m.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT, "
            "'swa_sp': m.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS"
            "}))"
        )
        import json

        for pname, expected in (
            ("mi355x_fp4", {"rmsnorm": False, "topk": False, "swa": False}),
            ("mi355x_int4", {"rmsnorm": True, "topk": False, "swa": False}),
            ("r9700_tp2", {"topk": True, "swa": False}),
            ("xtx_tp2", {"topk": True, "swa": False}),
            (
                "strix",
                {
                    "topk": False,
                    "swa": True,
                    "swa_var": "rg2_db_bc32_qpin",
                    "swa_sp": 8,
                },
            ),
        ):
            out = subprocess.run(
                [sys.executable, "-c", check_code],
                env={**base_env, "VLLM_ROCM_GLIMMER_PRESET": pname},
                capture_output=True,
                text=True,
                check=True,
            )
            got = json.loads(out.stdout.strip())
            for ek, ev in expected.items():
                self.assertEqual(
                    got[ek], ev, f"Preset {pname} resolved {ek}={got[ek]!r} != {ev!r}"
                )

    def test_mi355x_fp4_recommended_dynamic_sd_schedule(self) -> None:
        import json

        from vllm.config.speculative import (
            build_dynamic_sd_schedule_lookup,
            validate_and_normalize_dynamic_sd_schedule,
        )

        raw = self.presets.RECOMMENDED_SERVE_ARGS["mi355x_fp4"][
            "num_speculative_tokens_per_batch_size"
        ]
        schedule = json.loads(raw)
        normalized = validate_and_normalize_dynamic_sd_schedule(schedule)
        self.assertEqual(
            normalized,
            [
                (1, 1, 15),
                (2, 4, 7),
                (5, 32, 7),
                (33, 64, 5),
                (65, 96, 3),
                (97, 128, 4),
            ],
        )
        lookup = build_dynamic_sd_schedule_lookup(schedule, 128, 15)
        self.assertEqual(lookup[1], 15)
        self.assertEqual(lookup[2], 7)
        self.assertEqual(lookup[4], 7)
        self.assertEqual(lookup[5], 7)
        self.assertEqual(lookup[32], 7)
        self.assertEqual(lookup[33], 5)
        self.assertEqual(lookup[64], 5)
        self.assertEqual(lookup[65], 3)
        self.assertEqual(lookup[96], 3)
        self.assertEqual(lookup[97], 4)
        self.assertEqual(lookup[128], 4)

    def test_mi355x_bf16_recommended_dynamic_sd_schedule(self) -> None:
        import json

        from vllm.config.speculative import (
            build_dynamic_sd_schedule_lookup,
            validate_and_normalize_dynamic_sd_schedule,
        )

        raw = self.presets.RECOMMENDED_SERVE_ARGS["mi355x_bf16"][
            "num_speculative_tokens_per_batch_size"
        ]
        schedule = json.loads(raw)
        normalized = validate_and_normalize_dynamic_sd_schedule(schedule)
        self.assertEqual(
            normalized,
            [
                (1, 1, 15),
                (2, 4, 12),
                (5, 16, 8),
                (17, 32, 6),
                (33, 64, 5),
                (65, 128, 3),
                (129, 256, 2),
            ],
        )
        lookup = build_dynamic_sd_schedule_lookup(schedule, 256, 15)
        self.assertEqual(lookup[1], 15)
        self.assertEqual(lookup[4], 12)
        self.assertEqual(lookup[16], 8)
        self.assertEqual(lookup[32], 6)
        self.assertEqual(lookup[64], 5)
        self.assertEqual(lookup[128], 3)
        self.assertEqual(lookup[256], 2)

    def test_r9700_tp1_recommended_schedule_and_gfx1201_shapes(self) -> None:
        import json

        from vllm.config.speculative import (
            build_dynamic_sd_schedule_lookup,
            validate_and_normalize_dynamic_sd_schedule,
        )

        raw = self.presets.RECOMMENDED_SERVE_ARGS["r9700_tp1"][
            "num_speculative_tokens_per_batch_size"
        ]
        schedule = json.loads(raw)
        normalized = validate_and_normalize_dynamic_sd_schedule(schedule)
        self.assertEqual(normalized, [(1, 1, 15), (2, 4, 7), (5, 8, 7), (9, 16, 3)])
        lookup = build_dynamic_sd_schedule_lookup(schedule, 16, 15)
        self.assertEqual(lookup[1], 15)
        for c in (2, 4):
            self.assertEqual(lookup[c], 7)
        for c in (5, 6, 8):
            self.assertEqual(lookup[c], 7)
        for c in (9, 12, 16):
            self.assertEqual(lookup[c], 3)

        # Verify r9700_tp2 dynamic schedule (cr97-g0-78 + r97-g0-35).
        tp2_raw = self.presets.RECOMMENDED_SERVE_ARGS["r9700_tp2"][
            "num_speculative_tokens_per_batch_size"
        ]
        tp2_sched = json.loads(tp2_raw)
        self.assertEqual(
            validate_and_normalize_dynamic_sd_schedule(tp2_sched),
            [(1, 1, 15), (2, 4, 7), (5, 8, 7), (9, 16, 5)],
        )
        tp2_lookup = build_dynamic_sd_schedule_lookup(tp2_sched, 16, 15)
        self.assertEqual(tp2_lookup[1], 15)
        self.assertEqual(tp2_lookup[4], 7)
        self.assertEqual(tp2_lookup[8], 7)
        self.assertEqual(tp2_lookup[16], 5)

        for pname in (
            "mi355x_fp4",
            "mi355x_int4",
            "mi355x_bf16",
            "r9700_tp1",
            "r9700_tp2",
            "strix",
        ):
            self.assertEqual(
                self.presets.RECOMMENDED_SERVE_ARGS[pname]["narrow_dflash_draft_block"],
                "true",
                f"{pname} missing narrow_dflash_draft_block=true",
            )

        # Verify all 30 BF16 shapes for K=3,5,7,11,15 exist in both
        # kGfx1201DecodeConfigs and kGfx1201DecodeBatchConfigs with 0 duplicates.
        required = {
            shape
            for k in (3, 5, 7, 11, 15)
            for shape in (
                {(8, w, k + 1, 16) for w in (0, 2048)}
                | {(2, w, q, 64) for w in (0, 2048) for q in (k + 1, k + 2)}
            )
        }
        self.assertEqual(len(required), 30)
        key_re = re.compile(
            r"\{([^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+),"
        )
        bf16_re = re.compile(
            r"\{HeadDim::k128,\s*32,\s*(2|8),\s*(\d+),\s*(\d+),\s*"
            r"Dtype::kBf16,\s*(16|64),\s*"
        )
        for fname, table in (
            ("rdna_decode_configs.h", "kGfx1201DecodeConfigs"),
            ("rdna_decode_batch_configs.h", "kGfx1201DecodeBatchConfigs"),
        ):
            src = (REPO_ROOT / "csrc" / "rocm" / fname).read_text()
            start = src.index("\n", src.index(f" {table}[] = {{"))
            end = src.index("\n};", start)
            body = src[start:end].splitlines()
            # Ensure non-k128 entries (e.g., k64) were preserved intact.
            self.assertTrue(any("HeadDim::k64," in line for line in body))
            seen_keys: set[tuple[str, ...]] = set()
            found: set[tuple[int, int, int, int]] = set()
            for line in body:
                km = key_re.search(line)
                if km:
                    key = tuple(part.strip() for part in km.group(1).split(","))
                    self.assertNotIn(
                        key, seen_keys, f"Duplicate config key {key} in {fname}"
                    )
                    seen_keys.add(key)
                bm = bf16_re.search(line)
                if bm:
                    found.add(tuple(map(int, bm.groups())))
            self.assertEqual(required - found, set(), f"Missing shapes in {fname}")


class TestEnvsHygiene(unittest.TestCase):
    def test_glimmer_rdna_keys_strictly_alphabetical_and_matched(self) -> None:
        tc_entries, ev_entries = _parse_envs_ast()
        tc_gl = [k for k, _ in tc_entries if "GLIMMER" in k or "RDNA" in k]
        ev_gl = [k for k, _ in ev_entries if "GLIMMER" in k or "RDNA" in k]
        self.assertEqual(tc_gl, sorted(tc_gl))
        self.assertEqual(ev_gl, sorted(ev_gl))
        self.assertEqual(tc_gl, ev_gl)
        self.assertIn("VLLM_ROCM_GLIMMER_PRESET", tc_gl)

    def test_defaults_off_and_forbidden_keys_absent(self) -> None:
        tc_entries, _ = _parse_envs_ast()
        tc_map = dict(tc_entries)
        self.assertEqual(tc_map["VLLM_ROCM_GLIMMER_PRESET"], "''")
        allowed_non_falsy = {
            "VLLM_ROCM_GLIMMER_FUSE_MLP_BACKEND": "'flydsl'",
            "VLLM_ROCM_GLIMMER_INT4_BF16_HEAD": "True",
            "VLLM_ROCM_GLIMMER_INT4_BF16_MIN_M": "384",
            "VLLM_ROCM_GLIMMER_INT4_GATE_QUANT": "'off'",
            "VLLM_ROCM_GLIMMER_INT4_SILU_TILES": "'off'",
            "VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_MODE": "'cold'",
            "VLLM_ROCM_GLIMMER_NVFP4_MIDM_MIN_M": "64",
            "VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6_MODE": "'auto'",
            "VLLM_ROCM_GLIMMER_R9700_LARGEM_LIN_V6_MODE": "'auto'",
            "VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE": "'auto'",
            "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ": "4096",
            "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_MIN_SEQ": "16384",
            "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_VARIANT": "'auto'",
            "VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT": "'auto'",
            "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT": "'auto'",
            "VLLM_ROCM_GLIMMER_W4A16_MODE": "'auto'",
            "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_MIN_SEQ": "16384",
            "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_VARIANT": "'auto'",
            "VLLM_ROCM_GLIMMER_XTX_M16_V4_SPEC": "'auto'",
            "VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2_VARIANT": "'auto'",
            "VLLM_ROCM_RDNA_ALLREDUCE": "'off'",
            "VLLM_ROCM_RDNA_AR_MID_MIN_BYTES": "65536",
            "VLLM_ROCM_RDNA_ATTN_SCRATCH_MB": "64",
            "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS": "8",
            "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M": "1024",
        }
        for k, default_src in tc_entries:
            if "GLIMMER" not in k and "RDNA" not in k:
                continue
            if k in allowed_non_falsy:
                self.assertEqual(default_src, allowed_non_falsy[k])
            else:
                self.assertIn(
                    default_src,
                    {"False", "0", "''", "None"},
                    f"{k} is not default-OFF (got {default_src})",
                )
        forbidden = (
            "VLLM_ROCM_GLIMMER_MI355X_NVFP4_MXFP8_GEMM",
            "VLLM_ROCM_GLIMMER_MI355X_FUSED_FP8_E8M0_SHUFFLED",
            "VLLM_ROCM_GLIMMER_MI355X_NVFP4_LMHEAD_V5",
            "VLLM_ROCM_GLIMMER_MI355X_FUSED_FP8_QUANT",
            "VLLM_ROCM_GLIMMER_RDNA_FUSED_QK_ROPE_CACHE",
            "VLLM_ROCM_GLIMMER_RDNA_FAST_DRAFTER_GEMM",
            "VLLM_ROCM_GLIMMER_MI355X_FUSED_QK_ROPE_CACHE",
            "VLLM_ROCM_GLIMMER_MI355X_HIGHM_MXFP4_V2",
            "VLLM_ROCM_GLIMMER_FLYDSL_APPLY_GATE",
            "VLLM_ROCM_GLIMMER_FLYDSL_QK_ROPE_CACHE",
            "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_SANDWICH_NORM",
            "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_BF16_GEMM",
        )
        for bad in forbidden:
            self.assertNotIn(bad, tc_map, f"Forbidden env key found in envs.py: {bad}")


class TestWarmupDispatch(unittest.TestCase):
    def _run_dispatch(self, *, hip: str | None, active_arch: str | None) -> list[str]:
        from vllm import envs

        calls: list[str] = []
        fake_torch = types.ModuleType("torch")
        fake_torch.version = types.SimpleNamespace(hip=hip)

        fake_rocm = types.ModuleType("vllm.platforms.rocm")
        fake_rocm.on_gfx950 = lambda: active_arch == "gfx950"
        fake_rocm.on_gfx1201 = lambda: active_arch == "gfx1201"
        fake_rocm.on_gfx1100 = lambda: active_arch == "gfx1100"
        fake_rocm.on_gfx1151 = lambda: active_arch == "gfx1151"
        fake_rocm._ON_GFX950 = active_arch == "gfx950"

        stubs: dict[str, types.ModuleType] = {
            "torch": fake_torch,
            "vllm": types.ModuleType("vllm"),
            "vllm.envs": envs,
            "vllm.platforms": types.ModuleType("vllm.platforms"),
            "vllm.platforms.rocm": fake_rocm,
            "vllm.models": types.ModuleType("vllm.models"),
            "vllm.models.muse_glimmer": types.ModuleType("vllm.models.muse_glimmer"),
            "vllm.models.muse_glimmer.amd": types.ModuleType(
                "vllm.models.muse_glimmer.amd"
            ),
        }
        for mod_suffix in (
            "warmup_mi355x",
            "warmup_rdna4",
            "warmup_rdna3",
            "warmup_strix",
        ):
            m = types.ModuleType(f"vllm.models.muse_glimmer.amd.{mod_suffix}")
            m.warmup = lambda runner, name=mod_suffix: calls.append(f"{name}:{runner}")
            if mod_suffix == "warmup_mi355x":
                m.warmup_glimmer_aiter_unified_verify = lambda runner: calls.append(
                    f"aiter_verify:{runner}"
                )
            stubs[m.__name__] = m

        with mock.patch.dict(sys.modules, stubs):
            wd = _load_module_by_path("_test_warmup_dispatch", WARMUP_DISPATCH_PATH)
            wd.warmup_glimmer_kernels("runner0")
        return calls

    def test_cuda_non_rocm_is_noop(self) -> None:
        self.assertEqual(self._run_dispatch(hip=None, active_arch="gfx950"), [])

    def test_arch_routing_hits_exact_chip_module(self) -> None:
        self.assertEqual(
            self._run_dispatch(hip="7.0", active_arch="gfx950"),
            ["warmup_mi355x:runner0"],
        )
        self.assertEqual(
            self._run_dispatch(hip="7.0", active_arch="gfx1201"),
            ["warmup_rdna4:runner0"],
        )
        self.assertEqual(
            self._run_dispatch(hip="7.0", active_arch="gfx1100"),
            ["warmup_rdna3:runner0"],
        )
        self.assertEqual(
            self._run_dispatch(hip="7.0", active_arch="gfx1151"),
            ["warmup_strix:runner0"],
        )
        self.assertEqual(self._run_dispatch(hip="7.0", active_arch="gfx942"), [])

    def test_should_keep_rdna_grammar_warmup(self) -> None:
        for hip, is_950, flag, expected in (
            (None, False, True, False),
            ("7.0", False, False, False),
            ("7.0", True, True, False),
            ("7.0", False, True, True),
        ):
            fake_torch = types.ModuleType("torch")
            fake_torch.version = types.SimpleNamespace(hip=hip)
            fake_envs = types.SimpleNamespace(
                VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX=flag
            )
            fake_vllm = types.ModuleType("vllm")
            fake_vllm.envs = fake_envs
            fake_rocm = types.ModuleType("vllm.platforms.rocm")
            fake_rocm._ON_GFX950 = is_950
            stubs = {
                "torch": fake_torch,
                "vllm": fake_vllm,
                "vllm.envs": fake_envs,
                "vllm.platforms": types.ModuleType("vllm.platforms"),
                "vllm.platforms.rocm": fake_rocm,
            }
            with mock.patch.dict(sys.modules, stubs):
                wd = _load_module_by_path(
                    "_test_warmup_dispatch_gram", WARMUP_DISPATCH_PATH
                )
                self.assertEqual(wd.should_keep_rdna_grammar_warmup(), expected)

    def test_gpu_warmup_uses_single_dispatcher_hook(self) -> None:
        src = GPU_WARMUP_PATH.read_text()
        self.assertIn("warmup_glimmer_kernels", src)
        self.assertIn("should_keep_rdna_grammar_warmup", src)
        self.assertIn("warmup_glimmer_aiter_unified_verify", src)
        # Ensure chip-specific warmup implementations stay factored out.
        self.assertNotIn("_warmup_glimmer_mi355x", src)
        self.assertNotIn("_warmup_r9700", src)
        self.assertNotIn("_warmup_glimmer_gfx11", src)


@pytest.fixture
def rdna_bcast_startup(monkeypatch):
    """Use the real communicator lifecycle with the HIP IPC calls simulated."""
    import torch

    from vllm.distributed.device_communicators import (
        rdna_ar,
        rdna_tp2_p2p_bcast_flydsl,
    )
    from vllm.models.muse_glimmer.amd import fuse_mlp_serving

    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_P2P_BROADCAST", "1")
    monkeypatch.setenv("VLLM_ROCM_RDNA_AR_MID_MIN_BYTES", "0")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2", "0")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3", "0")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR", "0")
    monkeypatch.setattr(torch.version, "hip", "test")
    group = types.SimpleNamespace(device_communicator=types.SimpleNamespace())
    monkeypatch.setattr(fuse_mlp_serving, "get_tp_group", lambda: group)
    monkeypatch.setattr(rdna_ar.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(rdna_ar, "_library", lambda *args: mock.Mock(space=lambda: 2))
    monkeypatch.setattr(
        rdna_ar.RdnaAllReduce,
        "_init_small_p2p",
        lambda comm, group, size: setattr(comm, "bufs", [0, 0]),
    )
    cpu_zeros = torch.zeros
    monkeypatch.setattr(
        torch, "zeros", lambda *args, device=None, **kw: cpu_zeros(*args, **kw)
    )
    events = []

    def init_bcast(comm, ipc_group):
        assert ipc_group is group
        events.append("init")
        comm.bcast_p2p_enabled = True

    def warmup(device, *, arch):
        assert device == torch.device("cpu")
        assert arch == "gfx1201"
        events.append("warmup")

    monkeypatch.setattr(rdna_ar.RdnaAllReduce, "_init_bcast_p2p", init_bcast)
    monkeypatch.setattr(rdna_tp2_p2p_bcast_flydsl, "warm_up_rdna_tp2_p2p_bcast", warmup)
    comm = rdna_ar.RdnaAllReduce(group, "p2p", arch="gfx1201", large=False)
    group.device_communicator.rdna_comm = comm
    yield comm, group, events
    comm.close()


@pytest.mark.parametrize(
    ("max_num_seqs", "tree_draft", "batched_tree", "expected"),
    [
        (16, "1", "0", []),
        (1, "0", "0", []),
        (1, "1", "0", ["init", "warmup"]),
        (16, "1", "1", ["init", "warmup"]),
    ],
)
def test_rdna_p2p_ring_warms_only_for_tree(
    monkeypatch, rdna_bcast_startup, max_num_seqs, tree_draft, batched_tree, expected
):
    import torch

    from tests.config_utils import create_test_vllm_config
    from vllm.config import ParallelConfig, SchedulerConfig
    from vllm.models.muse_glimmer.amd.warmup_rdna_common import (
        _warmup_rdna_tp2_p2p_bcast,
    )

    monkeypatch.setenv("VLLM_GLIMMER_TREE_DRAFT", tree_draft)
    monkeypatch.setenv("VLLM_GLIMMER_BATCHED_TREE", batched_tree)
    comm, _, events = rdna_bcast_startup
    assert not comm.bcast_p2p_enabled and events == []
    config = create_test_vllm_config(
        scheduler_config=SchedulerConfig.default_factory(max_num_seqs=max_num_seqs),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2, distributed_executor_backend="mp"
        ),
    )
    runner = types.SimpleNamespace(vllm_config=config, device=torch.device("cpu"))
    with mock.patch.object(
        comm, "ensure_bcast_p2p", wraps=comm.ensure_bcast_p2p
    ) as ensure:
        _warmup_rdna_tp2_p2p_bcast(runner)
    assert ensure.call_count == int(bool(expected))
    assert events == expected
    assert comm.bcast_p2p_enabled is bool(expected)


def test_rdna_tree_sync_initializes_ring_without_warmup(rdna_bcast_startup):
    import torch

    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import TreeTensorParallel

    comm, group, events = rdna_bcast_startup
    assert not comm.bcast_p2p_enabled and events == []
    TreeTensorParallel(group, torch.device("cpu"))
    assert comm.bcast_p2p_enabled and events == ["init"]
    assert comm.ensure_bcast_p2p()
    assert comm.ensure_bcast_p2p()
    assert events == ["init"]


def test_rdna_p2p_unsupported_init_is_attempted_once(monkeypatch, rdna_bcast_startup):
    comm, group, events = rdna_bcast_startup
    init = mock.Mock()
    monkeypatch.setattr(comm, "_init_bcast_p2p", init)
    assert not comm.ensure_bcast_p2p()
    assert not comm.ensure_bcast_p2p()
    init.assert_called_once_with(group)
    assert events == []


class TestFlydslRunCompiledGuards(unittest.TestCase):
    def test_all_glimmer_flydsl_modules_cache_compiled_launchers(self) -> None:
        candidates = sorted(AMD_DIR.glob("*flydsl*.py")) + [
            AMD_DIR / "int4_rdna3_kernels.py",
            AMD_DIR / "int4_rdna4.py",
            REPO_ROOT
            / "vllm"
            / "v1"
            / "attention"
            / "ops"
            / "shared_kv_rdna_v2_flydsl.py",
            REPO_ROOT
            / "vllm"
            / "v1"
            / "worker"
            / "gpu"
            / "spec_decode"
            / "dflash2"
            / "tree_rdna_flydsl.py",
        ]
        checked = 0
        for path in candidates:
            if not path.is_file():
                continue
            src = path.read_text()
            if "@flyc.jit" not in src and "flyc.compile(" not in src:
                continue
            checked += 1
            has_run_compiled = "_run_compiled" in src
            if path.name == "int4_r9700_splitwave_gu_flydsl.py":
                caller = (AMD_DIR / "int4_r9700_bw_midm_flydsl.py").read_text()
                has_run_compiled = bool(
                    re.search(
                        r"launch, _ = get_splitwave_gu_launcher\(.*?"
                        r"_run_compiled\(\s*ckey,\s*launch,",
                        caller,
                        re.S,
                    )
                )
            has_cached_compile = bool(
                re.search(r"compiled\s*=\s*_compiled[a-z0-9_]*\.get\(", src)
            ) and bool(re.search(r"compiled\(\*", src))
            has_keyed_compile = all(
                token in src
                for token in (
                    "if key not in _compiled:",
                    "_compiled[key] = flyc.compile(",
                    "_compiled[key](*",
                )
            )
            has_rdna3_run_helper = (
                "from .int4_rdna3_kernels import" in src and "_run(" in src
            )
            self.assertTrue(
                has_run_compiled
                or has_cached_compile
                or has_keyed_compile
                or has_rdna3_run_helper,
                f"FlyDSL module lacks compiled-launcher cache guard: {path}",
            )
        self.assertGreaterEqual(checked, 20)


class TestSandwichMxfp4V2RowUnlock(unittest.TestCase):
    def test_sandwich_mxfp4_v2_enabled_covers_1_to_4096(self) -> None:
        import torch

        from vllm.models.muse_glimmer.amd import sandwich_mxfp4_v2_flydsl as sw

        class _FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:  # type: ignore[override]
                return True

        fake_kernel = object()
        layer = types.SimpleNamespace(requires_unquantized_input=False)
        post = types.SimpleNamespace(weight=torch.zeros((6656,), dtype=torch.bfloat16))
        pre = types.SimpleNamespace(weight=torch.zeros((6656,), dtype=torch.bfloat16))

        with (
            mock.patch.dict(
                os.environ,
                {"VLLM_ROCM_GLIMMER_MI355X_FUSED_SANDWICH_MXFP4_V2": "1"},
            ),
            mock.patch.object(sw, "_on_gfx950", return_value=True),
            mock.patch.object(sw, "_aiter_mxfp4_kernel", return_value=fake_kernel),
            mock.patch.object(
                sw, "mxfp4_v2_shuffle_mode", return_value=sw.SHUFFLE_ALWAYS
            ),
        ):
            for m in (1, 16, 128, 192, 224, 256, 320, 384, 512, 640, 1024, 2048, 4096):
                x = torch.zeros((m, 6656), dtype=torch.bfloat16).as_subclass(
                    _FakeCudaTensor
                )
                r = torch.zeros((m, 6656), dtype=torch.bfloat16).as_subclass(
                    _FakeCudaTensor
                )
                self.assertTrue(
                    sw.sandwich_mxfp4_v2_enabled(layer, x, r, post, pre),
                    f"Expected sandwich_mxfp4_v2_enabled=True for M={m}",
                )
            for bad_m in (0, 4097):
                x = torch.zeros((bad_m, 6656), dtype=torch.bfloat16).as_subclass(
                    _FakeCudaTensor
                )
                r = torch.zeros((bad_m, 6656), dtype=torch.bfloat16).as_subclass(
                    _FakeCudaTensor
                )
                self.assertFalse(
                    sw.sandwich_mxfp4_v2_enabled(layer, x, r, post, pre),
                    f"Expected sandwich_mxfp4_v2_enabled=False for M={bad_m}",
                )


class TestBf16AiterSwigluDispatch(unittest.TestCase):
    def test_silu_and_mul_bf16_aiter_swiglu_default_off_and_gated(self) -> None:
        import torch

        from vllm.model_executor.layers import activation as act_mod
        from vllm.model_executor.layers.activation import SiluAndMul

        calls: list[tuple[str, tuple[int, ...]]] = []
        info_logs: list[str] = []

        def fake_op(out: torch.Tensor, x: torch.Tensor) -> None:
            calls.append(("default", tuple(x.shape)))

        def fake_aiter_silu(out: torch.Tensor, x: torch.Tensor) -> None:
            calls.append(("aiter", tuple(x.shape)))

        fake_aiter = types.ModuleType("aiter")
        fake_ops = types.ModuleType("aiter.ops")
        fake_act = types.ModuleType("aiter.ops.activation")
        fake_act.silu_and_mul = fake_aiter_silu
        fake_ops.activation = fake_act
        fake_aiter.ops = fake_ops

        layer = object.__new__(SiluAndMul)
        layer.op = fake_op

        x_big = torch.zeros((8192, 16), dtype=torch.bfloat16)
        x_small = torch.zeros((4096, 16), dtype=torch.bfloat16)
        x_fp16 = torch.zeros((8192, 16), dtype=torch.float16)

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "aiter": fake_aiter,
                    "aiter.ops": fake_ops,
                    "aiter.ops.activation": fake_act,
                },
            ),
            mock.patch.object(torch.version, "hip", "6.4.0"),
            mock.patch.object(
                act_mod.logger,
                "info_once",
                side_effect=lambda msg: info_logs.append(msg),
            ),
        ):
            # Default OFF: always uses default op even for M >= 8192 BF16.
            with mock.patch.dict(
                os.environ, {"VLLM_ROCM_GLIMMER_BF16_AITER_SWIGLU": "0"}
            ):
                layer.forward_cuda(x_big)
                self.assertEqual(calls[-1], ("default", (8192, 16)))
                self.assertEqual(info_logs, [])

            # Enabled on ROCm: M >= 8192 contiguous BF16 2D uses AITER;
            # M < 8192 or non-BF16 stays on default op.
            with mock.patch.dict(
                os.environ, {"VLLM_ROCM_GLIMMER_BF16_AITER_SWIGLU": "1"}
            ):
                layer.forward_cuda(x_big)
                self.assertEqual(calls[-1], ("aiter", (8192, 16)))
                self.assertIn("Glimmer BF16 AITER SwiGLU active (M>=8192).", info_logs)
                layer.forward_cuda(x_small)
                self.assertEqual(calls[-1], ("default", (4096, 16)))
                layer.forward_cuda(x_fp16)
                self.assertEqual(calls[-1], ("default", (8192, 16)))

        # Non-ROCm (NVIDIA): stays on default op even if env is set.
        with (
            mock.patch.object(torch.version, "hip", None),
            mock.patch.dict(os.environ, {"VLLM_ROCM_GLIMMER_BF16_AITER_SWIGLU": "1"}),
        ):
            layer.forward_cuda(x_big)
            self.assertEqual(calls[-1], ("default", (8192, 16)))

    def test_strix_and_r9700_midm_and_swa_warmup_full_coverage(self) -> None:
        stx_midm = (
            REPO_ROOT
            / "vllm"
            / "models"
            / "muse_glimmer"
            / "amd"
            / "int4_strix_midm_flydsl.py"
        ).read_text()
        self.assertEqual(stx_midm.count("for m in range(32, 257):"), 2)

        r97_midm = (
            REPO_ROOT
            / "vllm"
            / "models"
            / "muse_glimmer"
            / "amd"
            / "int4_r9700_midm_flydsl.py"
        ).read_text()
        self.assertEqual(r97_midm.count("for m in range(17, 256):"), 2)

        stx_attn = (
            REPO_ROOT
            / "vllm"
            / "v1"
            / "attention"
            / "ops"
            / "strix_long_decode_attn_v2_flydsl.py"
        ).read_text()
        self.assertIn("if include_swa:", stx_attn)
        self.assertIn("if 0 in tree_modes:", stx_attn)
        self.assertIn("q[:1]", stx_attn)

    def test_mi355x_int4_v2_and_midm_v3_never_fallback_to_ancient_s1(self) -> None:
        from vllm.models.muse_glimmer.amd import (
            int4_highm_i8_v2_d11_gfx950_flydsl as d11,
        )
        from vllm.models.muse_glimmer.amd import (
            int4_highm_i8_v2_d12_gfx950_flydsl as d12,
        )
        from vllm.models.muse_glimmer.amd import (
            int4_highm_i8_v2_gfx950_flydsl as v2,
        )
        from vllm.models.muse_glimmer.amd import (
            int4_mi355x_midm_i8_v3_flydsl as v3,
        )

        # Confirm self-contained d11 & d12a modules import cleanly (d12b pruned).
        self.assertTrue(callable(d11.int4_highm_i8_d11_w4a8))
        self.assertTrue(callable(d11.int4_highm_i8_d11_fused_swiglu_quant))
        self.assertTrue(callable(d12.int4_highm_i8_d12_w4a8))
        self.assertTrue(callable(d12.int4_highm_i8_d12_fused_swiglu_quant))
        self.assertFalse(hasattr(d12, "build_d12b_gemm_4w_giant"))
        self.assertFalse(hasattr(d12, "build_d12b_swiglu_4w_giant"))

        presets = _load_module_by_path("glimmer_presets_v2_s1", PRESETS_PATH)
        int4 = presets.resolve_preset("mi355x_int4")
        ancient_s1 = {"128x128_1x4w_sk1", "64x128h_1x4w", "128x64_2x2w_sk1"}
        with mock.patch.dict(
            os.environ,
            {
                "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3": int4[
                    "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3"
                ],
                "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC": int4[
                    "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC"
                ],
                "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC": int4[
                    "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC"
                ],
            },
        ):
            for m in (224, 384, 512, 640, 1024, 2048, 8192, 16384):
                picks = {
                    "qkv": v2.select_v2_gemm_tile(m, 8704, 6656),
                    "o": v2.select_v2_gemm_tile(m, 6656, 4096),
                    "dn": v2.select_v2_gemm_tile(m, 6656, 19968),
                    "head": v2.select_v2_gemm_tile(m, 202048, 6656),
                    "gu": v2.select_v2_fused_swiglu_tile(m, 19968, 6656),
                }
                for op, tile in picks.items():
                    self.assertIsNotNone(tile, f"V2 returned None for {op} M={m}")
                    self.assertNotIn(
                        tile,
                        ancient_s1,
                        f"V2 fell back to ancient s1 ({tile}) for {op} M={m}",
                    )
            # 1. Verify M=256/384/512/640 mi-g5-53 winners (V3 + V2).
            self.assertEqual(
                v3.select_v3_fused_swiglu_tile(224, 19968, 6656), "96x128h_1x4w_u4"
            )
            self.assertEqual(
                v3.select_v3_fused_swiglu_tile(256, 19968, 6656), "96x128h_1x4w_u4"
            )
            self.assertEqual(
                v3.select_v3_fused_swiglu_tile(384, 19968, 6656), "64x128h_1x4w_u4"
            )
            self.assertEqual(
                v3.select_v3_fused_swiglu_tile(512, 19968, 6656), "64x128h_1x4w_u4"
            )
            self.assertEqual(
                v3.select_v3_gemm_tile(224, 6656, 19968), "64x128_1x4w_u4_sk3"
            )
            self.assertIsNone(v3.select_v3_gemm_tile(256, 6656, 19968))
            self.assertIsNone(v3.select_v3_gemm_tile(384, 6656, 19968))
            self.assertEqual(
                v3.select_v3_gemm_tile(512, 6656, 19968), "128x128_1x4w_u4_sk2"
            )
            self.assertEqual(
                v3.select_v3_gemm_tile(640, 6656, 19968), "64x128_1x4w_u4_sk3"
            )
            self.assertEqual(
                v3.select_v3_gemm_tile(512, 8704, 6656), "64x128_1x4w_u4_sk1"
            )
            self.assertEqual(
                v3.select_v3_gemm_tile(512, 202048, 6656), "64x128_1x4w_u4_sk1"
            )
            self.assertEqual(
                v3.select_v3_gemm_tile(320, 202048, 6656), "64x128_1x4w_u4_sk1"
            )
            # V2 fallthrough for M=256/384/512/640 stays pinned to mi-g5-53.
            self.assertEqual(v2.select_v2_gemm_tile(256, 8704, 6656), "96x128_1x4w_sk2")
            self.assertEqual(
                v2.select_v2_gemm_tile(256, 6656, 19968), "64x128_1x4w_s2_sk3"
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(384, 6656, 19968), "128x128_1x4w_s2_sk3"
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(384, 6656, 4096), "64x128_1x4w_s2_sk1"
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(512, 6656, 4096), "64x128_1x4w_s2_sk1"
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(640, 8704, 6656), "64x128_1x4w_s2_sk1"
            )
            # Check the mi-g4-87 Design 12A-V2 serving pins.
            for m, gu, qkv in (
                (1024, "256x64h_4x2w_d12ai8_lds", "160x256_2x4w_d12a_b40i8_lds_sk1"),
                (
                    2048,
                    "256x64h_4x2w_d12ai8_lds",
                    "160x256_2x4w_d12a_b40i8_lds_gm16_sk1",
                ),
                (8192, "128x128h_2x4w_d12ai8_lds", "160x256_2x4w_d12a_b40i8_lds_sk1"),
                (16384, "128x128h_2x4w_d12ai8_lds", "160x256_2x4w_d12a_b40i8_lds_sk1"),
            ):
                self.assertEqual(v2.select_v2_fused_swiglu_tile(m, 19968, 6656), gu)
                self.assertEqual(v2.select_v2_gemm_tile(m, 8704, 6656), qkv)
            for m in (1024, 2048):
                self.assertEqual(
                    v2.select_v2_gemm_tile(m, 6656, 4096),
                    "256x128_4x2w_d12ai8_lds_sk1",
                )
            self.assertEqual(
                v2.select_v2_gemm_tile(1024, 6656, 19968),
                "128x256_2x4w_d12ai8_lds_gm16_sk1",
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(2048, 6656, 19968),
                "256x128_4x2w_d12ai8_lds_sk1",
            )
            for m in (8192, 16384, 32768):
                self.assertEqual(
                    v2.select_v2_gemm_tile(m, 6656, 4096),
                    "160x256_2x4w_d12a_b40i8_lds_gm16_sk1",
                )
                self.assertEqual(
                    v2.select_v2_gemm_tile(m, 6656, 19968),
                    "256x128_4x2w_d12ai8_lds_sk1",
                )

        # 3. Verify S3=d12 fallback resolves _DEFAULT_D12A_I8_HYBRID_SPEC when
        # V2_SPEC is explicitly cleared (and d11 remains available on request).
        with mock.patch.dict(
            os.environ,
            {
                "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3": "d12",
                "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC": "",
            },
        ):
            self.assertEqual(
                v2.select_v2_fused_swiglu_tile(8192, 19968, 6656),
                "160x128h_2x4w_d12a_b40i8_lds",
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(8192, 6656, 19968),
                "128x256_2x4w_d12ai8_lds_sk1",
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(8192, 8704, 6656),
                "160x256_2x4w_d12a_b40i8_lds_sk1",
            )
            self.assertEqual(
                v2.select_v2_gemm_tile(2048, 6656, 4096),
                "256x128_4x2w_d12ai8_lds_sk1",
            )

    def test_rdna_dual_graph_capture_and_min_seq_routing(self) -> None:
        from vllm.v1.attention.backends.rocm_rdna_attn import (
            allow_long_decode_v2_capture,
        )
        from vllm.v1.worker.gpu.cudagraph_utils import (
            rdna_native_verify_min_seq,
            should_capture_rdna_native_verify,
        )

        presets = _load_module_by_path("glimmer_presets_dual_cg", PRESETS_PATH)

        # Clean baseline env keys that affect dual-graph decisions.
        clean_keys = {
            "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2": "0",
            "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ": "0",
            "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN": "0",
            "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_MIN_SEQ": "0",
            "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2": "0",
            "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_MIN_SEQ": "16384",
            "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2": "0",
            "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_MIN_SEQ": "16384",
            "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2": "0",
            "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_FULL_MIN_SEQ": "-1",
        }

        def _check(preset_name: str, tp: int, arch: str, expected_thr: int):
            env = {**clean_keys, **presets.resolve_preset(preset_name)}
            flags = {
                "is_gfx1100": arch == "gfx1100",
                "is_gfx1151": arch == "gfx1151",
                "is_gfx1201": arch == "gfx1201",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                # max_num_reqs=1 -> dual capture ON + expected min_seq threshold
                self.assertTrue(
                    should_capture_rdna_native_verify(
                        max_num_reqs=1,
                        dp_size=1,
                        tp_size=tp,
                        is_first_pp_rank=True,
                        is_last_pp_rank=True,
                        has_full_graph=True,
                        **flags,
                    ),
                    f"{preset_name} (tp={tp}, {arch}) must capture native_verify",
                )
                self.assertEqual(
                    rdna_native_verify_min_seq(**flags),
                    expected_thr,
                    f"{preset_name} threshold mismatch",
                )
                # max_num_reqs > 1 -> dual capture OFF (guards nseq=1 graph!)
                self.assertFalse(
                    should_capture_rdna_native_verify(
                        max_num_reqs=32,
                        dp_size=1,
                        tp_size=tp,
                        is_first_pp_rank=True,
                        is_last_pp_rank=True,
                        has_full_graph=True,
                        **flags,
                    )
                )

        _check("xtx_tp1", 1, "gfx1100", 16384)
        _check("xtx_tp2", 2, "gfx1100", 16384)
        _check("strix", 1, "gfx1151", 4096)
        _check("r9700_tp1", 1, "gfx1201", 32768)
        _check("r9700_tp2", 2, "gfx1201", 32768)

        # Strix with STRIX_LONG_DECODE_ATTN_V2=1 and SHARED_KV_V2=0 still dual-captures
        # with threshold=16384.
        with mock.patch.dict(
            os.environ,
            {**clean_keys, "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2": "1"},
            clear=False,
        ):
            self.assertTrue(
                should_capture_rdna_native_verify(
                    max_num_reqs=1,
                    dp_size=1,
                    tp_size=1,
                    is_first_pp_rank=True,
                    is_last_pp_rank=True,
                    has_full_graph=True,
                    is_gfx1100=False,
                    is_gfx1151=True,
                    is_gfx1201=False,
                )
            )
            self.assertEqual(
                rdna_native_verify_min_seq(
                    is_gfx1100=False, is_gfx1151=True, is_gfx1201=False
                ),
                16384,
            )

        # Explicit MIN_SEQ=0 disables dual-graph (forces long-decode v2 everywhere).
        with mock.patch.dict(
            os.environ,
            {
                **clean_keys,
                "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2": "1",
                "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_MIN_SEQ": "0",
            },
            clear=False,
        ):
            self.assertFalse(
                should_capture_rdna_native_verify(
                    max_num_reqs=1,
                    dp_size=1,
                    tp_size=2,
                    is_first_pp_rank=True,
                    is_last_pp_rank=True,
                    has_full_graph=True,
                    is_gfx1100=True,
                    is_gfx1151=False,
                    is_gfx1201=False,
                )
            )

        # Non-RDNA never triggers RDNA dual capture.
        with mock.patch.dict(
            os.environ,
            {**clean_keys, **presets.resolve_preset("xtx_tp2")},
            clear=False,
        ):
            self.assertFalse(
                should_capture_rdna_native_verify(
                    max_num_reqs=1,
                    dp_size=1,
                    tp_size=2,
                    is_first_pp_rank=True,
                    is_last_pp_rank=True,
                    has_full_graph=True,
                    is_gfx1100=False,
                    is_gfx1151=False,
                    is_gfx1201=False,
                )
            )

        # Verify capture-guard ContextVar defaults True and blocks XTX/Strix full
        # long-decode capture when False (e.g. max_num_reqs > 1), while leaving
        # explicit MIN_SEQ=0 and Strix SWA window=2048 unaffected.
        import torch

        self.assertTrue(allow_long_decode_v2_capture.get())
        from vllm.v1.attention.backends.rocm_rdna_attn import RocmRdnaAttentionImpl
        from vllm.v1.kv_cache_interface import KVQuantMode

        # Load native FlyDSL bindings before patch.dict restores sys.modules.
        for arch in ("xtx", "strix"):
            importlib.import_module(
                f"vllm.v1.attention.ops.{arch}_long_decode_attn_v2_flydsl"
            )

        impl = RocmRdnaAttentionImpl.__new__(RocmRdnaAttentionImpl)
        impl.head_size = 128
        impl.num_kv_heads = 1
        impl.num_heads = 16
        kv = torch.zeros((2, 1, 16, 256), dtype=torch.bfloat16)
        q = torch.zeros((16, 16, 128), dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        args = {
            "causal": True,
            "alibi_slopes": None,
            "sinks": None,
            "softcap": 0.0,
            "kv_quant_mode": KVQuantMode.NONE,
            "window_size": (-1, -1),
            "q": q,
            "out": out,
            "seqused_k": torch.tensor([128], dtype=torch.int32),
            "block_table": torch.zeros((1, 8), dtype=torch.int32),
            "softmax_scale": 1.0,
            "max_seqlen_q": 16,
        }
        xtx_calls: list[int] = []
        strix_calls: list[int] = []
        fake_rocm = types.ModuleType("vllm.platforms.rocm")
        fake_rocm.on_gfx1100 = lambda: True  # type: ignore[attr-defined]
        fake_rocm.on_gfx1151 = lambda: True  # type: ignore[attr-defined]
        tok = allow_long_decode_v2_capture.set(False)
        try:
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        **clean_keys,
                        "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2": "1",
                        "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2": "1",
                        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2": "1",
                    },
                    clear=False,
                ),
                mock.patch.dict(sys.modules, {"vllm.platforms.rocm": fake_rocm}),
                mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
                mock.patch(
                    "vllm.v1.attention.ops.xtx_long_decode_attn_v2_flydsl."
                    "is_xtx_long_decode_attn_v2_supported",
                    return_value=True,
                ),
                mock.patch(
                    "vllm.v1.attention.ops.xtx_long_decode_attn_v2_flydsl."
                    "xtx_long_decode_attn_v2",
                    side_effect=lambda *a, **kw: xtx_calls.append(1),
                ),
                mock.patch(
                    "vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl."
                    "is_strix_long_decode_attn_v2_supported",
                    return_value=True,
                ),
                mock.patch(
                    "vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl."
                    "strix_long_decode_attn_v2",
                    side_effect=lambda *a, **kw: strix_calls.append(
                        kw.get("window", 0)
                    ),
                ),
            ):
                # Blocked under allow_long_decode_v2_capture=False when MIN_SEQ>0.
                self.assertFalse(
                    impl._serve_xtx_long_decode_v2(kv, args, max_seq_len=128)
                )
                self.assertFalse(
                    impl._serve_strix_long_decode_v2(kv, args, max_seq_len=128)
                )
                # Strix SWA (window=2048) has no min_seq and remains allowed.
                swa_args = {**args, "window_size": (2047, 0)}
                self.assertTrue(
                    impl._serve_strix_long_decode_v2(kv, swa_args, max_seq_len=128)
                )
                self.assertEqual(strix_calls, [2048])
                # Explicit MIN_SEQ=0 remains allowed even without dual capture.
                with mock.patch.dict(
                    os.environ,
                    {"VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_MIN_SEQ": "0"},
                ):
                    self.assertTrue(
                        impl._serve_xtx_long_decode_v2(kv, args, max_seq_len=128)
                    )
                    self.assertEqual(len(xtx_calls), 1)
        finally:
            allow_long_decode_v2_capture.reset(tok)

    def test_mi355x_int4_v2_pq_and_s3_envs_registered(self) -> None:
        from vllm import envs

        self.assertIn(
            "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ", envs.environment_variables
        )
        self.assertIn(
            "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3", envs.environment_variables
        )
        with mock.patch.dict(
            os.environ,
            {
                "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ": "1",
                "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3": "d4",
            },
        ):
            self.assertTrue(envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ)
            self.assertEqual(envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3, "d4")

    def test_mi355x_fp4_nvfp4_midm_spec_bounds_and_warmup_rows(self) -> None:
        from vllm.models.muse_glimmer.amd import nvfp4_midm_flydsl as midm

        presets = _load_module_by_path("glimmer_presets_fp4_midm", PRESETS_PATH)
        fp4 = presets.resolve_preset("mi355x_fp4")
        spec = fp4["VLLM_ROCM_GLIMMER_NVFP4_MIDM_SPEC"]
        self.assertTrue({64, 128, 192, 224, 256}.issubset(set(midm.MIDM_WARMUP_ROWS)))
        with (
            mock.patch.dict(
                os.environ,
                {
                    "VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM": "1",
                    "VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1": "1",
                    "VLLM_ROCM_GLIMMER_NVFP4_MIDM_SPEC": spec,
                },
            ),
            mock.patch.object(midm, "_on_gfx950", return_value=True),
        ):
            # Pinned c32/mid-M range (64..256) active; <64 and >256 stay OFF
            # so M=384/512/640 route to cold-selected hipBLASLt.
            self.assertFalse(midm.supports_nvfp4_midm(32, 8704, 6656))
            self.assertTrue(midm.supports_nvfp4_midm(224, 8704, 6656))
            self.assertTrue(midm.supports_nvfp4_midm(256, 8704, 6656))
            self.assertEqual(
                midm.pick_nvfp4_midm_config(256, 6656, 4096),
                midm.make_config_from_name("64x64_1x4w_s2"),
            )
            self.assertFalse(midm.supports_nvfp4_midm(384, 8704, 6656))
            self.assertFalse(midm.supports_nvfp4_midm(512, 8704, 6656))
            self.assertFalse(midm.supports_nvfp4_midm(640, 8704, 6656))

    def test_strix_preset_iu8_v2_spec_routes_all_40_entries(self) -> None:
        presets = _load_module_by_path("glimmer_presets_stx_iu8", PRESETS_PATH)
        strix = presets.resolve_preset("strix")
        spec = strix["VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC"]

        fly_stubs: dict[str, types.ModuleType] = {}
        if importlib.util.find_spec("flydsl") is None:
            fake_fly = types.ModuleType("flydsl")
            fake_compiler = types.ModuleType("flydsl.compiler")
            fake_expr = types.ModuleType("flydsl.expr")
            fake_expr.const_expr = lambda x: x  # type: ignore[attr-defined]
            fake_expr.range_constexpr = range  # type: ignore[attr-defined]
            fake_mlir = types.ModuleType("flydsl._mlir")
            fake_mlir.ir = types.ModuleType("flydsl._mlir.ir")  # type: ignore[attr-defined]
            fake_dialects = types.ModuleType("flydsl._mlir.dialects")
            for d in ("arith", "gpu", "llvm"):
                setattr(
                    fake_dialects,
                    d,
                    types.ModuleType(f"flydsl._mlir.dialects.{d}"),
                )
            fake_fly.compiler = fake_compiler  # type: ignore[attr-defined]
            fake_fly.expr = fake_expr  # type: ignore[attr-defined]
            fly_stubs = {
                "flydsl": fake_fly,
                "flydsl.compiler": fake_compiler,
                "flydsl.expr": fake_expr,
                "flydsl._mlir": fake_mlir,
                "flydsl._mlir.ir": fake_mlir.ir,
                "flydsl._mlir.dialects": fake_dialects,
            }

        with (
            mock.patch.dict(sys.modules, fly_stubs) if fly_stubs else nullcontext(),
            mock.patch.dict(
                os.environ, {"VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC": spec}
            ),
        ):
            iu8_spec = importlib.util.spec_from_file_location(
                "_test_strix_midm_iu8_v2",
                AMD_DIR / "int4_strix_midm_iu8_v2_flydsl.py",
            )
            assert iu8_spec is not None and iu8_spec.loader is not None
            iu8 = importlib.util.module_from_spec(iu8_spec)
            sys.modules["_test_strix_midm_iu8_v2"] = iu8
            iu8_spec.loader.exec_module(iu8)
            iu8.reset_cache()
            # M=32: gu and head off; down/qkv/o active.
            self.assertIsNone(iu8.pick_strix_midm_iu8_v2_swiglu(32, 39936, 6656))
            self.assertIsNone(iu8.pick_strix_midm_iu8_v2_w4a8(32, 202048, 6656))
            for n, k in ((6656, 19968), (8704, 6656), (6656, 4096)):
                self.assertIsNotNone(iu8.pick_strix_midm_iu8_v2_w4a8(32, n, k))
            # M=48/64/96/128: all 5 projections active and valid.
            for m in (48, 64, 96, 128):
                self.assertIsNotNone(iu8.pick_strix_midm_iu8_v2_swiglu(m, 39936, 6656))
                for n, k in ((6656, 19968), (8704, 6656), (6656, 4096), (202048, 6656)):
                    self.assertIsNotNone(iu8.pick_strix_midm_iu8_v2_w4a8(m, n, k))
            # M=160/192/256: all off.
            for m in (160, 192, 256):
                self.assertIsNone(iu8.pick_strix_midm_iu8_v2_swiglu(m, 39936, 6656))
                for n, k in ((6656, 19968), (8704, 6656), (6656, 4096), (202048, 6656)):
                    self.assertIsNone(iu8.pick_strix_midm_iu8_v2_w4a8(m, n, k))

    def test_mi355x_int4_midm_v5_strict_routing_and_d11_coexistence(self) -> None:
        from vllm.models.muse_glimmer.amd import (
            int4_mi355x_midm_v5_flydsl as v5,
        )

        presets = _load_module_by_path("glimmer_presets_midm_v5", PRESETS_PATH)
        int4 = presets.resolve_preset("mi355x_int4")
        with mock.patch.dict(
            os.environ,
            {
                "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5": int4[
                    "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5"
                ],
                "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5_SPEC": int4[
                    "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5_SPEC"
                ],
            },
        ):
            # M=256: only o_proj routes to V5; gu/dn/qkv/head fall through.
            self.assertEqual(
                v5.select_v5_gemm_tile(256, 6656, 4096), "64x128_2x2w_v5i8_sk1"
            )
            self.assertIsNone(v5.select_v5_fused_swiglu_tile(256, 19968, 6656))
            self.assertIsNone(v5.select_v5_gemm_tile(256, 6656, 19968))
            self.assertIsNone(v5.select_v5_gemm_tile(256, 8704, 6656))
            self.assertIsNone(v5.select_v5_gemm_tile(256, 202048, 6656))
            # M=384: gu/dn/qkv/o route to sealed V5 tiles; head off.
            self.assertEqual(
                v5.select_v5_fused_swiglu_tile(384, 19968, 6656),
                "128x128h_2x4w_v5i8",
            )
            self.assertEqual(
                v5.select_v5_gemm_tile(384, 6656, 19968),
                "128x256_2x4w_v5i8_sk3",
            )
            self.assertEqual(
                v5.select_v5_gemm_tile(384, 8704, 6656),
                "128x256_2x4w_v5i8_sk2",
            )
            self.assertEqual(
                v5.select_v5_gemm_tile(384, 6656, 4096),
                "64x128_2x2w_v5i8_sk1",
            )
            self.assertIsNone(v5.select_v5_gemm_tile(384, 202048, 6656))
            # M=512: gu/dn route to sealed V5 tiles; qkv/o/head fall through.
            self.assertEqual(
                v5.select_v5_fused_swiglu_tile(512, 19968, 6656),
                "128x64h_2x2w_v5i8",
            )
            self.assertEqual(
                v5.select_v5_gemm_tile(512, 6656, 19968),
                "256x128_4x2w_v5i8_sk2",
            )
            self.assertIsNone(v5.select_v5_gemm_tile(512, 8704, 6656))
            self.assertIsNone(v5.select_v5_gemm_tile(512, 6656, 4096))
            # M=640: gu/dn route to sealed V5 tiles; qkv/o/head fall through.
            self.assertEqual(
                v5.select_v5_fused_swiglu_tile(640, 19968, 6656),
                "160x128h_2x4w_v5i8",
            )
            self.assertEqual(
                v5.select_v5_gemm_tile(640, 6656, 19968),
                "160x256_2x4w_v5i8_sk2",
            )
            self.assertIsNone(v5.select_v5_gemm_tile(640, 8704, 6656))
            self.assertIsNone(v5.select_v5_gemm_tile(640, 6656, 4096))
            # M>=1024: V5 strictly returns None so d11b prefill owns 100%.
            for m_pf in (1024, 2048, 8192, 16384):
                self.assertIsNone(v5.select_v5_fused_swiglu_tile(m_pf, 19968, 6656))
                for n, k in ((6656, 19968), (8704, 6656), (6656, 4096), (202048, 6656)):
                    self.assertIsNone(v5.select_v5_gemm_tile(m_pf, n, k))


if __name__ == "__main__":
    unittest.main()
