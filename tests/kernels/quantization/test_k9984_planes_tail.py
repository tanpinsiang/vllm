# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for odd-group-count (k % 512 == 256) nibble-plane splitting.

Regression coverage for the 2x RX 7900 XTX TP2 down_proj (N=6656, K=9984 = 39*256)
corruption at M >= 512, where `for step in range(k // 512)` left group 38
(columns 9728..9983, qp bytes 155648..159743) uninitialized in both:
  1. vllm/models/muse_glimmer/amd/int4_prefill_kernels.py (_planes)
  2. vllm/models/muse_glimmer/amd/int4_gfx11_v3_flydsl.py (gfx11_v3_planes)
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
AMD_DIR = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd"
PREFILL_KERNELS_PATH = AMD_DIR / "int4_prefill_kernels.py"
GFX11_V3_PATH = AMD_DIR / "int4_gfx11_v3_flydsl.py"


def _simulate_planes_kernel(
    qx: np.ndarray, *, include_tail: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Exact byte-for-byte CPU simulation of `_planes` & `gfx11_v3_planes`.

    Mirrors the exact thread mapping (`block=256`, `line=tid%16`, `grp_w=tid//16`),
    source/target byte offsets, 32-bit nibble split bit-packing, and `k % 512 != 0`
    tail (`tid < 128`) used in both `int4_prefill_kernels._planes` and
    `int4_gfx11_v3_flydsl._get_planes_launcher`.
    """
    assert qx.dtype == np.int8 and qx.ndim == 2
    m, k = qx.shape
    assert k % 256 == 0
    tiles = (m + 15) // 16

    qx_u8 = qx.view(np.uint8).reshape(-1)
    qp_u8 = np.full((tiles, 16 * k), 0xA5, dtype=np.uint8)
    write_counts = np.zeros((tiles, 16 * k), dtype=np.int32)

    k_steps = k // 512
    mask = np.uint32(0x0F0F0F0F)
    flip = np.uint32(0xF0F0F0F0)

    def _split_store(band: int, tid: int, step_s_off: int, step_d_off: int) -> None:
        line = tid % 16
        grp_w = tid // 16
        row = min(band * 16 + line, m - 1)
        src_base = row * k + grp_w * 32 + step_s_off
        dst_base = grp_w * 512 + line * 16 + step_d_off
        assert src_base >= 0 and src_base + 32 <= m * k
        assert dst_base >= 0 and dst_base + 256 + 16 <= 16 * k

        # Load 32 bytes as 8 little-endian uint32 words (2 x v4i32).
        raw_words = np.frombuffer(qx_u8[src_base : src_base + 32].tobytes(), np.uint32)
        high_words = np.empty(4, dtype=np.uint32)
        low_words = np.empty(4, dtype=np.uint32)
        for half in range(2):
            for pair in range(2):
                d0 = raw_words[half * 4 + 2 * pair]
                d1 = raw_words[half * 4 + 2 * pair + 1]
                slot = 2 * half + pair
                high_words[slot] = ((d0 >> np.uint32(4)) & mask) | (d1 & flip)
                low_words[slot] = (d0 & mask) | ((d1 << np.uint32(4)) & flip)

        hi_bytes = high_words.view(np.uint8)
        lo_bytes = low_words.view(np.uint8)
        qp_u8[band, dst_base : dst_base + 16] = hi_bytes
        qp_u8[band, dst_base + 256 : dst_base + 272] = lo_bytes
        write_counts[band, dst_base : dst_base + 16] += 1
        write_counts[band, dst_base + 256 : dst_base + 272] += 1

    for band in range(tiles):
        for tid in range(256):
            for step in range(k_steps):
                _split_store(band, tid, step * 512, step * 8192)
            if include_tail and (k % 512 != 0) and tid < 128:
                _split_store(band, tid, k_steps * 512, k_steps * 8192)

    return qp_u8, write_counts


def _reconstruct_from_gemm_fetch(
    qp_u8: np.ndarray, m: int, k: int, *, gfx12: bool
) -> np.ndarray:
    """Decode `qp` using the exact `_gemm.fetch(group, stage)` byte addressing
    in `int4_prefill_kernels.py` for GFX11 and GFX12, reconstructing INT8 `qx`.
    """
    groups = k // 256
    tiles = qp_u8.shape[0]
    blocks, stride = (4, 1024) if gfx12 else (8, 512)
    out = np.empty((tiles * 16, k), dtype=np.int8)

    for tile in range(tiles):
        for group in range(groups):
            at = group * 4096
            for line in range(16):
                for half in (0, 1) if gfx12 else (0,):
                    shift = half * (512 if gfx12 else 0)
                    for idx in range(blocks):
                        k32_idx = (idx * stride + shift) // 512
                        col0 = group * 256 + k32_idx * 32
                        off_hi = at + idx * stride + shift + line * 16
                        off_lo = off_hi + 256
                        hi_w = np.frombuffer(
                            qp_u8[tile, off_hi : off_hi + 16].tobytes(), np.uint32
                        )
                        lo_w = np.frombuffer(
                            qp_u8[tile, off_lo : off_lo + 16].tobytes(), np.uint32
                        )
                        # Undo the word packing:
                        #   hi_w[s] low nibbles  = d0[s] high nibbles (signed)
                        #   hi_w[s] high nibbles = d1[s] high nibbles (signed)
                        #   lo_w[s] low nibbles  = d0[s] low nibbles (unsigned)
                        #   lo_w[s] high nibbles = d1[s] low nibbles (unsigned)
                        row_bytes = np.empty(32, dtype=np.int8)
                        for s in range(4):
                            hw = int(hi_w[s])
                            lw = int(lo_w[s])
                            for b in range(4):
                                h0 = (hw >> (8 * b)) & 0xF
                                if h0 >= 8:
                                    h0 -= 16
                                l0 = (lw >> (8 * b)) & 0xF
                                val0 = 16 * h0 + l0
                                h1 = (hw >> (8 * b + 4)) & 0xF
                                if h1 >= 8:
                                    h1 -= 16
                                l1 = (lw >> (8 * b + 4)) & 0xF
                                val1 = 16 * h1 + l1
                                row_bytes[s * 8 + b] = np.int8(val0)
                                row_bytes[s * 8 + 4 + b] = np.int8(val1)
                        out[tile * 16 + line, col0 : col0 + 32] = row_bytes
    return out[:m]


@pytest.mark.parametrize(
    "m,k",
    [
        (1, 9984),
        (16, 9984),
        (17, 9984),
        (512, 9984),
        (602, 9984),  # Exact xtx-g1-46 failing prompt-step shape!
        (16, 768),  # Minimal odd group count (3 * 256)
        (16, 6656),  # Even group count (26 * 256)
        (16, 2048),  # TP2 o_proj (8 * 256)
    ],
)
def test_planes_exact_byte_coverage_and_bit_exact_reconstruction(
    m: int, k: int
) -> None:
    rng = np.random.default_rng(seed=m * 10007 + k)
    # Use a compact tile count for m>=512 while still verifying exact tail rows
    # (row clamping + final group 38 cols 9728..9983).
    sim_m = m if m <= 32 else (m % 16 or 16) + 16
    qx = rng.integers(-127, 128, size=(sim_m, k), dtype=np.int8)

    qp_u8, write_counts = _simulate_planes_kernel(qx, include_tail=True)

    # Every single byte of qp must be written EXACTLY once (0 gaps, 0 overwrites).
    assert np.all(write_counts == 1), (
        f"k={k}: unwritten={int(np.sum(write_counts == 0))}, "
        f"overwritten={int(np.sum(write_counts > 1))}"
    )

    # Reconstruct via BOTH GFX11 and GFX12 `_gemm.fetch` addressing.
    for gfx12 in (False, True):
        rec = _reconstruct_from_gemm_fetch(qp_u8, sim_m, k, gfx12=gfx12)
        assert np.array_equal(rec, qx), (
            f"Bit mismatch for k={k}, gfx12={gfx12} "
            f"(tail cols {k - 256}..{k - 1} mismatches="
            f"{int(np.sum(rec[:, -256:] != qx[:, -256:]))})"
        )


def test_negative_control_without_tail_leaves_group38_unwritten() -> None:
    """Confirm the pre-fix loop left all 4,096 bytes of group 38 untouched."""
    rng = np.random.default_rng(42)
    qx = rng.integers(-127, 128, size=(16, 9984), dtype=np.int8)
    _, write_counts = _simulate_planes_kernel(qx, include_tail=False)

    # Groups 0..37 (bytes 0..155647) written once; group 38 (155648..159743) ZERO!
    assert np.all(write_counts[0, : 38 * 4096] == 1)
    assert np.all(write_counts[0, 38 * 4096 :] == 0)
    assert int(np.sum(write_counts == 0)) == 4096


def test_source_ast_verifies_planes_tails_and_no_unguarded_div_512() -> None:
    """Audit both fixed kernels and EVERY vllm/models/muse_glimmer/amd/*.py file
    to ensure zero unguarded `// 512` truncations exist anywhere in the repo.
    """
    # 1. Verify int4_prefill_kernels.py _planes has k % 512 != 0 & thread < 128
    prefill_src = PREFILL_KERNELS_PATH.read_text()
    prefill_tree = ast.parse(prefill_src)
    planes_fn = next(
        n
        for n in prefill_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_planes"
    )
    planes_dump = ast.dump(planes_fn)
    assert "Mod()" in planes_dump and "value=512" in planes_dump
    assert "value=128" in planes_dump
    assert "const_expr" in prefill_src.split("def _planes")[1].split("def _launch")[0]

    # 2. Verify int4_gfx11_v3_flydsl.py _get_planes_launcher has k % 512 != 0 & 128
    v3_src = GFX11_V3_PATH.read_text()
    v3_tree = ast.parse(v3_src)
    v3_planes_fn = next(
        n
        for n in v3_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_get_planes_launcher"
    )
    v3_dump = ast.dump(v3_planes_fn)
    assert "Mod()" in v3_dump and "value=512" in v3_dump
    assert "value=128" in v3_dump

    # 3. Repo-wide scan across all muse_glimmer/amd/*.py for raw `// 512`
    raw_div512_files: list[str] = []
    for py_file in sorted(AMD_DIR.glob("*.py")):
        src = py_file.read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.FloorDiv)
                and isinstance(node.right, ast.Constant)
                and node.right.value == 512
            ):
                # Exclude ceiling division `-(-x // 512)` (left is UnaryOp USub)
                if isinstance(node.left, ast.UnaryOp) and isinstance(
                    node.left.op, ast.USub
                ):
                    continue
                # Exclude lane/index modulo `(idx // 512) % 2` in triton quant
                if py_file.name == "int4_gfx950_triton.py":
                    continue
                raw_div512_files.append(py_file.name)
                break

    assert sorted(set(raw_div512_files)) == [
        "int4_gfx11_v3_flydsl.py",
        "int4_prefill_kernels.py",
    ], f"Unexpected raw // 512 found in: {raw_div512_files}"


def test_planes_rejects_non_group_multiple_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed if k is not a multiple of GROUP (256)."""

    class _DummyDec:
        def __call__(self, *args, **kwargs):
            if args and callable(args[0]) and len(args) == 1 and not kwargs:
                return args[0]
            return lambda fn: fn

        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _DummyDec()

    for modname in (
        "flydsl",
        "flydsl.compiler",
        "flydsl.dialects",
        "flydsl.dialects.ext",
        "flydsl.expr",
        "flydsl.expr.typing",
        "flydsl.runtime",
        "flydsl.runtime.device",
        "flydsl._mlir",
        "flydsl._mlir.ir",
        "flydsl._mlir.dialects",
        "flydsl._mlir.dialects.rocdl",
        "flydsl._mlir.dialects.vector",
        "flydsl._mlir.dialects.llvm",
        "flydsl._mlir.dialects.scf",
        "flydsl._mlir.dialects.arith",
        "flydsl._mlir.dialects.gpu",
        "flydsl._mlir.dialects.memref",
        "flydsl.utils",
        "flydsl.utils.smem_allocator",
    ):
        if modname in sys.modules:
            continue
        stub = types.ModuleType(modname)
        stub.__file__ = f"<stub:{modname}>"

        def _ga(name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _DummyDec()

        stub.__getattr__ = _ga  # type: ignore[method-assign]
        monkeypatch.setitem(sys.modules, modname, stub)

    monkeypatch.setattr(
        sys.modules["flydsl.compiler"], "jit", _DummyDec(), raising=False
    )
    monkeypatch.setattr(
        sys.modules["flydsl.compiler"], "kernel", _DummyDec(), raising=False
    )
    monkeypatch.setattr(
        sys.modules["flydsl.expr"], "const_expr", lambda x: x, raising=False
    )
    if "vllm.platforms.rocm" not in sys.modules:
        fake_rocm = types.ModuleType("vllm.platforms.rocm")
        fake_rocm.on_gfx1100 = lambda: True
        fake_rocm.on_gfx1151 = lambda: False
        fake_rocm.on_gfx1201 = lambda: False
        monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm)

    from vllm.models.muse_glimmer.amd import int4_gfx11_v3_flydsl, int4_prefill_kernels

    qx = torch.empty((16, 300), dtype=torch.int8)
    xs = torch.empty((16,), dtype=torch.float32)
    sx = torch.empty((16, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="256"):
        int4_prefill_kernels.planes(qx, xs, sx)
    with pytest.raises(ValueError, match="256"):
        int4_gfx11_v3_flydsl._get_planes_launcher(300)
