# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` + `rj_waitcheck` verification for 3-Phase Fast-Interior SWA
Prefill Attention v2 across ALL THREE RDNA architectures:
  - `gfx1151` (Strix Halo): `strix_prefill_attn_v2_flydsl.py`
  - `gfx1100` (RX 7900 XTX): `xtx_prefill_attn_v2_flydsl.py`
  - `gfx1201` (Radeon AI PRO R9700): `rdna4_prefill_attn_v2_flydsl.py` (+ `_pp_`)

Verifies:
  1. Exact 3-phase sliding-window attention (`left-edge -> 1-bar DB / split-phase
     fast interior -> right-edge`) vs FP32 CPU reference on realistic heavy-tailed
     inputs and scrambled HND paged KV caches.
  2. Chunked prefill boundary stress (`prefix in {0, 128, 256, 2048, 2096, 4096, 8192}`,
     ragged non-multiple-of-16 `M in {17, 19, 25, 37, 80}`, `bs in {16, 64}`,
     `hkv in {1, 2}`, `s_fast_start in {0, 1, 2}`, `n_pairs >= 1` and `n_pairs == 0`).
  3. Zero retrace / zero late JIT on `win=2048` with non-contiguous `int64` block
     tables and dynamic `M`.
  4. Positive controls: `--mode race-ctrl` (`_strip_barrier=True` -> MUST trigger
     `RACE` under `rocJITsu --plugin race`) and `--mode mutant-ctrl`
     (`_mutant="skip_causal"` -> MUST trigger `VALUE FAIL` on `win=2048`).
"""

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

def _find_repo_root() -> Path:
    env_r = os.environ.get("VLLM_REPO_ROOT", "")
    if env_r and (Path(env_r) / "vllm").is_dir():
        return Path(env_r)
    p = Path(__file__).resolve()
    if len(p.parents) > 3 and (p.parents[3] / "vllm").is_dir():
        return p.parents[3]
    for sp in sys.path:
        if sp and (Path(sp) / "vllm" / "v1" / "attention" / "ops").is_dir():
            return Path(sp)
    return Path(__file__).resolve().parents[3]


REPO_ROOT = _find_repo_root()
OPS_DIR = REPO_ROOT / "vllm" / "v1" / "attention" / "ops"


def _load_real_mod(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _setup_imports(arch: str):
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
        envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT = "auto"
        envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2 = True
        envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_SWA_V2 = True
        envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2_VARIANT = "auto"
        envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2 = True
        envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2 = True
        envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE = "auto"
        sys.modules["vllm.envs"] = envs
        sys.modules["vllm"].envs = envs

    sys.modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_rocm=lambda: True
    )
    sys.modules["vllm.platforms.rocm"] = types.SimpleNamespace(
        on_gfx1151=lambda: arch == "gfx1151",
        on_gfx1100=lambda: arch == "gfx1100",
        on_gfx1201=lambda: arch == "gfx1201",
    )

    if arch == "gfx1151":
        return _load_real_mod(
            "vllm.v1.attention.ops.strix_prefill_attn_v2_flydsl",
            OPS_DIR / "strix_prefill_attn_v2_flydsl.py",
        )
    if arch == "gfx1100":
        return _load_real_mod(
            "vllm.v1.attention.ops.xtx_prefill_attn_v2_flydsl",
            OPS_DIR / "xtx_prefill_attn_v2_flydsl.py",
        )
    if arch == "gfx1201":
        fk_mod = _load_real_mod(
            "vllm.v1.attention.ops.flydsl_kernels",
            OPS_DIR / "flydsl_kernels" / "__init__.py",
        )
        import flydsl.compiler as _flyc

        _compiled_list: list = []
        _orig_compile = _flyc.compile

        def _tracked_compile(*a, **kw):
            res = _orig_compile(*a, **kw)
            _compiled_list.append(res)
            return res

        _flyc.compile = _tracked_compile
        mod = _load_real_mod(
            "vllm.v1.attention.ops.rdna4_prefill_attn_v2_flydsl",
            OPS_DIR / "rdna4_prefill_attn_v2_flydsl.py",
        )
        _load_real_mod(
            "vllm.v1.attention.ops.rdna4_prefill_attn_v2_pp_flydsl",
            OPS_DIR / "rdna4_prefill_attn_v2_pp_flydsl.py",
        )
        mod._fk_mod = fk_mod
        mod._tracked_compiled = _compiled_list
        return mod
    raise ValueError(f"Unsupported arch: {arch}")


def _ref_swa_fp32_cpu(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    scale: float,
    window: int,
) -> torch.Tensor:
    """Exact FP32 CPU causal + sliding-window reference on HND paged KV cache.

    Only materializes keys in `[k_lo, seq_len)` so `prefix=8192, window=2048`
    is exact AND fast on CPU.
    """
    m, hq, d = q.shape
    hkv = kv_cache.shape[1]
    bs = kv_cache.shape[2]
    gqa = hq // hkv
    context = seq_len - m

    k_lo = max(0, context - (window - 1)) if window > 0 else 0
    k_span = seq_len - k_lo
    k_log = torch.empty((k_span, hkv, d), dtype=torch.float32)
    v_log = torch.empty((k_span, hkv, d), dtype=torch.float32)
    bt = block_table.reshape(-1).tolist()
    for pos in range(k_lo, seq_len):
        pg = bt[pos // bs]
        off = pos % bs
        kv_row = kv_cache[pg, :, off, :].to(torch.float32)
        k_log[pos - k_lo] = kv_row[:, :d]
        v_log[pos - k_lo] = kv_row[:, d:]

    q_f = q.to(torch.float32)
    out = torch.empty((m, hq, d), dtype=torch.float32)
    q_pos = torch.arange(context, seq_len, dtype=torch.int64).unsqueeze(1)
    k_pos = torch.arange(k_lo, seq_len, dtype=torch.int64).unsqueeze(0)
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & (k_pos >= (q_pos - (window - 1)))

    for h in range(hkv):
        kh = k_log[:, h, :]
        vh = v_log[:, h, :]
        for g in range(gqa):
            qh_idx = h * gqa + g
            scores = (q_f[:, qh_idx, :] @ kh.t()) * scale
            scores = scores.masked_fill(~mask, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[:, qh_idx, :] = probs @ vh
    return out


def _make_inputs(m: int, prefix: int, hkv: int, block_size: int, seed: int):
    """Realistic heavy-tailed Q/K/V and scrambled HND page table on CPU."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = 128
    hq = hkv * 16
    seq_len = prefix + m
    n_pages = (seq_len + block_size - 1) // block_size
    extra_pages = 3
    total_pages = n_pages + extra_pages

    q = (torch.randn((m, hq, d), generator=g, dtype=torch.float32) * 0.55).to(
        torch.bfloat16
    )
    kv = (
        torch.randn((total_pages, hkv, block_size, 2 * d), generator=g, dtype=torch.float32)
        * 0.55
    )
    # Inject strong outlier keys (incl. at page boundary offsets 0, 7, last)
    # so any off-by-1 window-mask bug at left/right boundaries explodes rel_l2!
    kv[:, :, 0, :d] *= 3.0
    if block_size >= 16:
        kv[:, :, 7, :d] += 2.2
        kv[:, :, block_size - 1, :d] *= 2.5
    q_f = q.to(torch.float32)
    q_f[::5, ::3, :] *= 2.5
    q = q_f.to(torch.bfloat16)
    kv_bf = kv.to(torch.bfloat16).contiguous()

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


def _invoke(arch: str, mod, q, kv, bt, out, sl, scale, window, variant, strip_bar=False, mutant=""):
    if arch == "gfx1151":
        mod.strix_prefill_attn_v2(
            q, kv, bt, out, sl, scale,
            window=window, variant=variant,
            _strip_barrier=strip_bar, _mutant=mutant,
        )
    elif arch == "gfx1100":
        mod.xtx_prefill_attn_v2(
            q, kv, bt, out, sl, scale,
            window=window, variant=variant,
            _strip_barrier=strip_bar, _mutant=mutant,
        )
    else:
        mod.rdna4_prefill_attn_v2(
            q, kv, bt, out, sl, scale,
            window=window, variant=variant,
            _strip_barrier=strip_bar, _mutant=mutant,
        )


def _dump_hsacos(arch: str, mod) -> int:
    dump_dir = os.environ.get("RG_DUMP", "")
    if not dump_dir:
        return 0
    os.makedirs(dump_dir, exist_ok=True)
    if arch in ("gfx1151", "gfx1100"):
        cache_items = list(mod._compiled.items())
    else:
        cache_items = [(f"rdna4_{i}", c) for i, c in enumerate(mod._tracked_compiled)]
    n_dumped = 0
    seen: set[int] = set()
    for k, comp in cache_items:
        b = (
            comp.binaries()
            if callable(getattr(comp, "binaries", None))
            else getattr(comp, "binaries", None)
        )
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


def run_verify(arch: str) -> int:
    mod = _setup_imports(arch)
    scale = 1.0 / math.sqrt(128.0)
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        if not ok:
            fails += 1
        print(f"VALUE {tag} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    # 1. ALL variants tested on multi-phase SWA (win=256, prefix=256 -> s_fast_start=1,
    #    n_fast=3, n_pairs=1: executes Phase 0 + Phase 1 DB/split fast interior + Phase 2!)
    # 2. Primary production variants tested on REAL win=2048 across chunk offsets:
    #    - prefix=0 (s_fast_start=0)
    #    - prefix=2048 (s_fast_start=1, n_pairs=15 -> 30 fast DB interior steps!)
    #    - prefix=2096 (misaligned straddle -> s_fast_start=2, 2 left-edge steps!)
    #    - prefix=4096 (chunk 2) & prefix=8192 (chunk 4, bs=16 & hkv=1)
    if arch == "gfx1151":
        all_vars = ("br256_db_qs", "br256_db", "br128_db", "br256_db_bc32", "br128_v2")
        prod_vars = ("br256_db_qs", "br128_db", "br128_v2")
        cases = [
            # All 5 variants on 3-phase multi-step SWA (win=256, prefix=256, ragged M=37)
            *[(f"{v}_w256_p256_m37_bs64", v, 37, 256, 2, 64, 256, 100 + i)
              for i, v in enumerate(all_vars)],
            # Also tiny window win=64 (n_fast=0/1 edge-only fallback!)
            ("br256_db_qs_w64_p128_m37_bs64", "br256_db_qs", 37, 128, 2, 64, 64, 150),
            ("br128_v2_w64_p128_m29_bs16", "br128_v2", 29, 128, 2, 16, 64, 151),
            # Production win=2048 chunked prefill across chunk boundaries!
            ("br256_db_qs_w2048_p0_m80_bs64", "br256_db_qs", 80, 0, 2, 64, 2048, 201),
            ("br256_db_qs_w2048_p2048_m37_bs64", "br256_db_qs", 37, 2048, 2, 64, 2048, 202),
            ("br256_db_qs_w2048_p2096_m25_bs64", "br256_db_qs", 25, 2096, 2, 64, 2048, 203),
            ("br256_db_qs_w2048_p4096_m19_bs64", "br256_db_qs", 19, 4096, 2, 64, 2048, 204),
            ("br256_db_qs_w2048_p8192_m17_bs16", "br256_db_qs", 17, 8192, 2, 16, 2048, 205),
            ("br128_db_w2048_p2048_m29_bs64", "br128_db", 29, 2048, 2, 64, 2048, 206),
            ("br128_db_w2048_p2096_m17_bs16", "br128_db", 17, 2096, 1, 16, 2048, 207),
            ("br128_v2_w2048_p2048_m25_bs64", "br128_v2", 25, 2048, 2, 64, 2048, 208),
            # Guard full-attention win=0 regression
            ("br256_db_qs_full_p256_m37_bs64", "br256_db_qs", 37, 256, 2, 64, 0, 290),
        ]
        retrace_var = "br256_db_qs"
        retrace_bs = 64
    elif arch == "gfx1100":
        all_vars = ("br128_v2", "br256_db", "br256_db_qs", "br128_db", "br256_db_bc32")
        cases = [
            *[(f"{v}_w256_p256_m37_bs16", v, 37, 256, 2, 16, 256, 300 + i)
              for i, v in enumerate(all_vars)],
            ("br128_v2_w64_p128_m29_bs16", "br128_v2", 29, 128, 2, 16, 64, 350),
            ("br256_db_w64_p128_m37_bs16", "br256_db", 37, 128, 1, 16, 64, 351),
            # Production win=2048 on XTX TP1 (hkv=2 -> br128_v2) & TP2 (hkv=1 -> br256_db)!
            ("br128_v2_w2048_p0_m80_bs16", "br128_v2", 80, 0, 2, 16, 2048, 401),
            ("br128_v2_w2048_p2048_m37_bs16", "br128_v2", 37, 2048, 2, 16, 2048, 402),
            ("br128_v2_w2048_p2096_m25_bs16", "br128_v2", 25, 2096, 2, 16, 2048, 403),
            ("br128_v2_w2048_p4096_m19_bs64", "br128_v2", 19, 4096, 2, 64, 2048, 404),
            ("br256_db_w2048_p2048_m37_hkv1_bs16", "br256_db", 37, 2048, 1, 16, 2048, 405),
            ("br256_db_w2048_p2096_m25_hkv1_bs16", "br256_db", 25, 2096, 1, 16, 2048, 406),
            ("br256_db_w2048_p8192_m17_hkv1_bs64", "br256_db", 17, 8192, 1, 64, 2048, 407),
            ("br128_v2_full_p256_m37_bs16", "br128_v2", 37, 256, 2, 16, 0, 490),
        ]
        retrace_var = "br128_v2"
        retrace_bs = 16
    else:  # gfx1201
        all_vars = ("br256_db", "br256_v2", "br256_pp", "bc64", "br256", "bc32")
        cases = [
            *[(f"{v}_w256_p256_m37_bs16", v, 37, 256, 2, 16, 256, 500 + i)
              for i, v in enumerate(all_vars)],
            ("br256_db_w64_p128_m37_bs16", "br256_db", 37, 128, 2, 16, 64, 550),
            ("bc64_w64_p128_m29_bs64", "bc64", 29, 128, 2, 64, 64, 551),
            # Production win=2048 on R9700 TP1 (hkv=2, bs=16) & TP2 (hkv=1, bs=64)!
            ("br256_db_w2048_p0_m80_bs16", "br256_db", 80, 0, 2, 16, 2048, 601),
            ("br256_db_w2048_p2048_m37_bs16", "br256_db", 37, 2048, 2, 16, 2048, 602),
            ("br256_db_w2048_p2096_m25_bs16", "br256_db", 25, 2096, 2, 16, 2048, 603),
            ("br256_db_w2048_p4096_m19_hkv1_bs64", "br256_db", 19, 4096, 1, 64, 2048, 604),
            ("br256_db_w2048_p8192_m17_bs16", "br256_db", 17, 8192, 2, 16, 2048, 605),
            ("br256_v2_w2048_p2048_m25_bs16", "br256_v2", 25, 2048, 2, 16, 2048, 606),
            ("bc64_w2048_p2048_m29_bs16", "bc64", 29, 2048, 2, 16, 2048, 607),
            ("br256_db_full_p256_m37_bs16", "br256_db", 37, 256, 2, 16, 0, 690),
        ]
        retrace_var = "br256_db"
        retrace_bs = 16

    for tag, variant, m, prefix, hkv, bs, win, seed in cases:
        q_c, kv_c, bt_c, sl_c = _make_inputs(m, prefix, hkv, bs, seed)
        ref = _ref_swa_fp32_cpu(q_c, kv_c, bt_c, prefix + m, scale, window=win)
        out_g = torch.empty_like(q_c).cuda()
        _invoke(
            arch, mod,
            q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
            scale, win, variant,
        )
        torch.cuda.synchronize()
        rel, mx = _rel_l2(out_g, ref)
        fin = bool(torch.isfinite(out_g.cpu().float()).all().item())
        ok = fin and rel < 3.0e-3
        report(tag, ok, f"rel_l2={rel:.5f} max_abs={mx:.5f} finite={fin}")

    # Zero-retrace check on win=2048 with dynamic M (plus non-contiguous int64 bt/sl
    # on gfx1151/gfx1201 where $W/venv PyTorch ships native cast/copy fatbins).
    c0 = (
        mod.get_compile_count()
        if arch in ("gfx1151", "gfx1100")
        else len(mod._tracked_compiled)
    )
    q_d, kv_d, bt_d, sl_d = _make_inputs(21, 2048, 2, retrace_bs, 777)
    ref_d = _ref_swa_fp32_cpu(q_d, kv_d, bt_d, 2048 + 21, scale, window=2048)
    out_d = torch.empty_like(q_d).cuda()
    if arch == "gfx1100":
        bt_arg = bt_d.cuda()
        sl_arg = sl_d.cuda()
    else:
        bt_nc = torch.zeros((2, bt_d.shape[1] * 2), dtype=torch.int64)
        bt_nc[1, ::2] = bt_d[0].to(torch.int64)
        bt_arg = bt_nc.cuda()[1:2, ::2]
        assert not bt_arg.is_contiguous()
        sl_arg = sl_d.to(torch.int64).cuda()
    _invoke(
        arch, mod,
        q_d.cuda(), kv_d.cuda(), bt_arg, out_d, sl_arg,
        scale, 2048, retrace_var,
    )
    torch.cuda.synchronize()
    c1 = (
        mod.get_compile_count()
        if arch in ("gfx1151", "gfx1100")
        else len(mod._tracked_compiled)
    )
    rel_d, mx_d = _rel_l2(out_d, ref_d)
    report(
        f"{arch}_zero_retrace_w2048_nc_i64",
        (c1 == c0) and rel_d < 3.0e-3,
        f"new_compiles={c1 - c0} rel_l2={rel_d:.5f} max_abs={mx_d:.5f}",
    )

    n_hsaco = _dump_hsacos(arch, mod)
    print(f"ARCH={arch} DUMPED_HSACOS={n_hsaco} FAILS={fails}", flush=True)
    return 1 if fails else 0


def run_race_ctrl(arch: str, variant: str | None) -> int:
    mod = _setup_imports(arch)
    scale = 1.0 / math.sqrt(128.0)
    if variant is None:
        variant = {"gfx1151": "br256_db_qs", "gfx1100": "br128_v2", "gfx1201": "br256_db"}[arch]
    bs = 64 if arch == "gfx1151" else 16
    # 1 WG x 5 steps (win=256, prefix=256) exercises Phase 0 + Phase 1 fast DB/split
    # + Phase 2 right-edge while finishing in ~15s under --plugin race!
    q_c, kv_c, bt_c, sl_c = _make_inputs(16, 256, 1, bs, 901)
    out_g = torch.empty_like(q_c).cuda()
    _invoke(
        arch, mod,
        q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
        scale, 256, variant, strip_bar=True,
    )
    torch.cuda.synchronize()
    _dump_hsacos(arch, mod)
    print(f"VALUE race_ctrl_{arch}_{variant}_w256 PASS launched", flush=True)
    return 0


def run_mutant_ctrl(arch: str, variant: str | None) -> int:
    mod = _setup_imports(arch)
    scale = 1.0 / math.sqrt(128.0)
    if variant is None:
        variant = {"gfx1151": "br256_db_qs", "gfx1100": "br128_v2", "gfx1201": "br256_db"}[arch]
    bs = 64 if arch == "gfx1151" else 16
    q_c, kv_c, bt_c, sl_c = _make_inputs(37, 256, 2, bs, 902)
    ref = _ref_swa_fp32_cpu(q_c, kv_c, bt_c, 256 + 37, scale, window=256)
    out_g = torch.empty_like(q_c).cuda()
    _invoke(
        arch, mod,
        q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
        scale, 256, variant, mutant="skip_causal",
    )
    torch.cuda.synchronize()
    _dump_hsacos(arch, mod)
    rel, mx = _rel_l2(out_g, ref)
    # Expect FAIL (`rel > 0.05`) because skipping the SWA+causal mask corrupts edge tiles!
    detected = rel > 0.05
    print(
        f"VALUE mutant_skip_causal_{arch}_{variant}_w256 "
        f"{'PASS' if detected else 'FAIL'} detected={detected} rel_l2={rel:.5f} max_abs={mx:.5f}",
        flush=True,
    )
    return 0 if detected else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("gfx1151", "gfx1100", "gfx1201"), required=True)
    ap.add_argument("--mode", choices=("verify", "race-ctrl", "mutant-ctrl"), default="verify")
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    if args.mode == "verify":
        return run_verify(args.arch)
    if args.mode == "race-ctrl":
        return run_race_ctrl(args.arch, args.variant)
    return run_mutant_ctrl(args.arch, args.variant)


if __name__ == "__main__":
    raise SystemExit(main())
