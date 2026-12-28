# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` + `rj_waitcheck` verification for Strix Halo (`gfx1151`) Prefill Attention v2."""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import re
import sys
import types
from pathlib import Path

import torch

_p = Path(__file__).resolve()
_default_root = (
    _p.parents[3]
    if len(_p.parents) > 3 and (_p.parents[3] / "vllm").is_dir()
    else Path(__file__).resolve().parents[3]
)
REPO_ROOT = Path(os.environ.get("VLLM_REPO_ROOT", str(_default_root)))
OPS_DIR = REPO_ROOT / "vllm" / "v1" / "attention" / "ops"


def _setup_imports():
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

    if "vllm.envs" not in sys.modules:
        envs = types.ModuleType("vllm.envs")
        envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT = "auto"
        sys.modules["vllm.envs"] = envs
        sys.modules["vllm"].envs = envs

    sys.modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_rocm=lambda: True
    )
    sys.modules.setdefault(
        "vllm.platforms.rocm",
        types.SimpleNamespace(
            on_gfx1151=lambda: True,
            on_gfx1100=lambda: False,
            on_gfx1201=lambda: False,
        ),
    )

    spec = importlib.util.spec_from_file_location(
        "vllm.v1.attention.ops.strix_prefill_attn_v2_flydsl",
        str(OPS_DIR / "strix_prefill_attn_v2_flydsl.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ref_prefill_fp32_cpu(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    scale: float,
    window: int = 0,
) -> torch.Tensor:
    """Exact FP32 CPU causal/window attention reference on HND paged KV cache."""
    m, hq, d = q.shape
    hkv = kv_cache.shape[1]
    bs = kv_cache.shape[2]
    gqa = hq // hkv
    context = seq_len - m

    # Reconstruct logical K, V [seq_len, hkv, d] in FP32 from HND paged KV cache
    k_log = torch.empty((seq_len, hkv, d), dtype=torch.float32)
    v_log = torch.empty((seq_len, hkv, d), dtype=torch.float32)
    bt = block_table.reshape(-1).tolist()
    for pos in range(seq_len):
        pg = bt[pos // bs]
        off = pos % bs
        kv_row = kv_cache[pg, :, off, :].to(torch.float32)  # [hkv, 2*d]
        k_log[pos] = kv_row[:, :d]
        v_log[pos] = kv_row[:, d:]

    q_f = q.to(torch.float32)
    out = torch.empty((m, hq, d), dtype=torch.float32)
    q_pos = torch.arange(context, seq_len, dtype=torch.int64).unsqueeze(1)
    k_pos = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0)
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & (k_pos >= (q_pos - (window - 1)))

    for h in range(hkv):
        kh = k_log[:, h, :]  # [S, D]
        vh = v_log[:, h, :]  # [S, D]
        for g in range(gqa):
            qh_idx = h * gqa + g
            scores = (q_f[:, qh_idx, :] @ kh.t()) * scale  # [M, S]
            scores = scores.masked_fill(~mask, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[:, qh_idx, :] = probs @ vh
    return out


def _make_inputs(
    m: int,
    prefix: int,
    hkv: int,
    block_size: int,
    seed: int,
    *,
    spiky: bool = True,
):
    """Build realistic heavy-tailed Q/K/V and scrambled HND page table on CPU."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = 128
    hq = hkv * 16
    seq_len = prefix + m
    n_pages = (seq_len + block_size - 1) // block_size
    extra_pages = 3
    total_pages = n_pages + extra_pages

    q = (torch.randn((m, hq, d), generator=g, dtype=torch.float32) * 0.6).to(torch.bfloat16)
    kv = (
        torch.randn((total_pages, hkv, block_size, 2 * d), generator=g, dtype=torch.float32)
        * 0.6
    )
    if spiky:
        # Inject strong attention sink / outlier keys to stress `_MAX_SLACK=8.0` rescale
        # AND 1-hot softmax spikes!
        kv[:, :, 0, :d] *= 3.0
        if block_size >= 16:
            kv[:, :, 7, :d] += 2.2
        q_f = q.to(torch.float32)
        q_f[::5, ::3, :] *= 2.5
        q = q_f.to(torch.bfloat16)
    kv_bf = kv.to(torch.bfloat16).contiguous()

    # Scrambled page table (non-monotonic physical page IDs!)
    perm = torch.randperm(total_pages, generator=g, dtype=torch.int32)
    bt = perm[:n_pages].unsqueeze(0).contiguous()
    seqlens = torch.tensor([seq_len], dtype=torch.int32)
    return q.contiguous(), kv_bf, bt, seqlens


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    g_f = got.cpu().to(torch.float32)
    r_f = ref.cpu().to(torch.float32)
    diff = g_f - r_f
    rel = float(torch.linalg.norm(diff) / torch.linalg.norm(r_f).clamp(min=1e-12))
    mx = float(diff.abs().max().item())
    return rel, mx


def _dump_hsacos(mod) -> int:
    dump_dir = os.environ.get("RG_DUMP", "")
    if not dump_dir:
        return 0
    os.makedirs(dump_dir, exist_ok=True)
    n_dumped = 0
    seen: set[int] = set()
    for k, comp in mod._compiled.items():
        b = comp.binaries() if callable(getattr(comp, "binaries", None)) else getattr(comp, "binaries", None)
        if isinstance(b, dict):
            items = list(b.items())
        elif isinstance(b, (bytes, bytearray)):
            items = [(str(k), b)]
        else:
            continue
        for name, data in items:
            if not isinstance(data, (bytes, bytearray)) or data[:4] != b"\x7fELF":
                continue
            h = hash(bytes(data))
            if h in seen:
                continue
            seen.add(h)
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))[:120]
            with open(os.path.join(dump_dir, f"{n_dumped:03d}_{safe}.hsaco"), "wb") as f:
                f.write(data)
            n_dumped += 1
    return n_dumped


def run_verify() -> int:
    mod = _setup_imports()
    scale = 1.0 / math.sqrt(128.0)
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        if not ok:
            fails += 1
        print(f"VALUE {tag} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    # Test matrix covering ALL 5 variants, bs=64 & bs=16, hkv=2 & hkv=1,
    # prefix=256 (even/odd double-buf interior + causal edge), prefix=0,
    # odd M (37 -> non-multiple-of-16!), and sliding window (win=64)!
    cases = [
        # (tag, variant, m, prefix, hkv, bs, win, seed)
        ("br256_db_p256_m37_bs64", "br256_db", 37, 256, 2, 64, 0, 101),
        ("br256_db_p0_m80_bs64", "br256_db", 80, 0, 2, 64, 0, 102),
        ("br256_db_p192_m32_bs16", "br256_db", 32, 192, 1, 16, 0, 103),
        ("br256_db_win64_p128_m37", "br256_db", 37, 128, 2, 64, 64, 104),
        ("br256_db_qs_p256_m37_bs64", "br256_db_qs", 37, 256, 2, 64, 0, 201),
        ("br256_db_qs_p0_m80_bs64", "br256_db_qs", 80, 0, 2, 64, 0, 202),
        ("br256_db_qs_p192_m32_bs16", "br256_db_qs", 32, 192, 2, 16, 0, 203),
        ("br256_db_qs_win64_p128_m37", "br256_db_qs", 37, 128, 2, 64, 64, 204),
        ("br128_db_p256_m37_bs64", "br128_db", 37, 256, 2, 64, 0, 301),
        ("br128_db_p0_m80_bs64", "br128_db", 80, 0, 2, 64, 0, 302),
        ("br128_db_p192_m24_bs16", "br128_db", 24, 192, 1, 16, 0, 303),
        ("br128_db_win64_p128_m29", "br128_db", 29, 128, 2, 64, 64, 304),
        ("br256_db_bc32_p192_m37_bs64", "br256_db_bc32", 37, 192, 2, 64, 0, 401),
        ("br256_db_bc32_p0_m48_bs16", "br256_db_bc32", 48, 0, 2, 16, 0, 402),
        ("br128_v2_p256_m37_bs64", "br128_v2", 37, 256, 2, 64, 0, 501),
        ("br128_v2_p192_m24_bs16", "br128_v2", 24, 192, 2, 16, 0, 502),
    ]

    for tag, variant, m, prefix, hkv, bs, win, seed in cases:
        q_c, kv_c, bt_c, sl_c = _make_inputs(m, prefix, hkv, bs, seed, spiky=True)
        ref = _ref_prefill_fp32_cpu(q_c, kv_c, bt_c, prefix + m, scale, window=win)
        out_g = torch.empty_like(q_c).cuda()
        mod.strix_prefill_attn_v2(
            q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
            scale, window=win, variant=variant,
        )
        torch.cuda.synchronize()
        rel, mx = _rel_l2(out_g, ref)
        fin = bool(torch.isfinite(out_g.cpu().float()).all().item())
        ok = fin and rel < 3.0e-3
        report(tag, ok, f"rel_l2={rel:.5f} max_abs={mx:.5f} finite={fin}")

    # Zero-retrace check across dynamic M, non-contiguous bt slice, and int64 bt/sl
    c0 = mod.get_compile_count()
    q_d, kv_d, bt_d, sl_d = _make_inputs(21, 128, 2, 64, 601, spiky=False)
    ref_d = _ref_prefill_fp32_cpu(q_d, kv_d, bt_d, 128 + 21, scale, window=0)
    out_d = torch.empty_like(q_d).cuda()
    bt_nc = torch.zeros((2, bt_d.shape[1] * 2), dtype=torch.int64)
    bt_nc[1, ::2] = bt_d[0].to(torch.int64)
    bt_slice = bt_nc.cuda()[1:2, ::2]
    assert not bt_slice.is_contiguous()
    sl_i64 = sl_d.to(torch.int64).cuda()
    mod.strix_prefill_attn_v2(
        q_d.cuda(), kv_d.cuda(), bt_slice, out_d, sl_i64,
        scale, window=0, variant="br256_db_qs",
    )
    torch.cuda.synchronize()
    c1 = mod.get_compile_count()
    rel_d, mx_d = _rel_l2(out_d, ref_d)
    report(
        "zero_retrace_dynamic_m_nc_i64",
        c1 == c0 and rel_d < 3.0e-3,
        f"new_compiles={c1 - c0} rel_l2={rel_d:.5f} max_abs={mx_d:.5f}",
    )

    # End-to-end rocJITsu execution regression check for stx-50:
    # Real cached dispatch with `kv_cache.numel() > 2^31 - 1` (4.58 GiB view backed
    # by 1 allocated physical page at page_id=0) verifies BOTH zero `struct.error`
    # in `jit_executor.py:269` AND exact GPU kernel output!
    ck = ("strix_prefill_v2", q_d.cuda().device, "br256_db_qs", 2, 64, 0, False, "")
    comp_qs = mod._compiled[ck]
    abi_spec = (
        comp_qs._call_state._spec
        if getattr(comp_qs, "_call_state", None) is not None
        else comp_qs._call_spec
    )
    has_dyn_struct = any("c_byte_Array" in str(ct) for _, ct, _ in abi_spec)
    q_big, kv_big1, bt_big, sl_big = _make_inputs(32, 0, 2, 64, 602, spiky=True)
    bt_zero = torch.zeros_like(bt_big)
    ref_big = _ref_prefill_fp32_cpu(q_big, kv_big1[:1], bt_zero, 32, scale, window=0)
    big_kv_gpu = kv_big1[:1].cuda().expand(75_000, 2, 64, 256)
    assert big_kv_gpu.numel() > 2**31 - 1
    out_big = torch.empty_like(q_big).cuda()
    c_before = mod.get_compile_count()
    mod.strix_prefill_attn_v2(
        q_big.cuda(),
        big_kv_gpu,
        bt_zero.cuda(),
        out_big,
        sl_big.cuda(),
        scale,
        window=0,
        variant="br256_db_qs",
    )
    torch.cuda.synchronize()
    c_after = mod.get_compile_count()
    rel_big, mx_big = _rel_l2(out_big, ref_big)
    report(
        "stx50_over_int32_kv_e2e",
        (not has_dyn_struct) and (c_after == c_before) and rel_big < 3.0e-3,
        f"slots={len(abi_spec)} kv_numel={big_kv_gpu.numel()} new_compiles={c_after - c_before} rel_l2={rel_big:.5f} max_abs={mx_big:.5f}",
    )

    # Positive causal-mask mutant control (`skip_causal` MUST fail accuracy!)
    q_m, kv_m, bt_m, sl_m = _make_inputs(32, 0, 2, 64, 701, spiky=True)
    ref_m = _ref_prefill_fp32_cpu(q_m, kv_m, bt_m, 32, scale, window=0)
    out_m = torch.empty_like(q_m).cuda()
    mod.strix_prefill_attn_v2(
        q_m.cuda(), kv_m.cuda(), bt_m.cuda(), out_m, sl_m.cuda(),
        scale, window=0, variant="br256_db_qs", _mutant="skip_causal",
    )
    torch.cuda.synchronize()
    rel_m, _ = _rel_l2(out_m, ref_m)
    report("mutant_skip_causal_caught", rel_m > 0.05, f"rel_l2={rel_m:.5f}")

    dumped = _dump_hsacos(mod)
    print(f"DUMPED_HSACOS={dumped}", flush=True)
    return 1 if fails else 0


def run_race_control(variant: str) -> int:
    mod = _setup_imports()
    scale = 1.0 / math.sqrt(128.0)
    q_c, kv_c, bt_c, sl_c = _make_inputs(32, 128, 2, 64, 801, spiky=False)
    out_g = torch.empty_like(q_c).cuda()
    mod.strix_prefill_attn_v2(
        q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
        scale, window=0, variant=variant, _strip_barrier=True,
    )
    torch.cuda.synchronize()
    _dump_hsacos(mod)
    print(f"VALUE race_{variant}_ran PASS done", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=(
            "verify",
            "race_br256_db",
            "race_br256_db_qs",
            "race_br128_db",
            "race_br256_db_bc32",
            "race_br128_v2",
        ),
        default="verify",
    )
    args = ap.parse_args()
    if args.mode == "verify":
        return run_verify()
    return run_race_control(args.mode.removeprefix("race_"))


if __name__ == "__main__":
    raise SystemExit(main())
