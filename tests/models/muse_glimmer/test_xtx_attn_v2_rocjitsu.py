# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` (`gfx1100`, `--mode race`) + `rj_waitcheck` verification for
RX 7900 XTX Attention v2:
  - Part A: `xtx_long_decode_attn_v2_flydsl.py` (`db_qs`, `hix2_split_qs`,
    `hix2_reused`, `db_qpin` + Stage 2 `combine_s2`)
  - Part B: `xtx_prefill_attn_v2_flydsl.py` (`br256_db_qs`, `br256_db`,
    `br128_db`, `br256_db_bc32`, `br128_v2`)

Verifies against exact FP64 CPU references on realistic heavy-tailed Q/K/V,
scrambled HND page tables, branching 16-row trees (`paths [16,17]`,
`tree_rows [16,2]`, `mask_u16`), causal mask, TP1 (`32Q/2KV`) & TP2 (`16Q/1KV`),
`bs in {16, 64}`, `M in {1, 8, 16}` + odd prefill `M=37`, empty-split boundaries,
zero-retrace dynamic shapes, positive accuracy mutants (`skip_mask`, `drop_split`,
`skip_causal`), AND `--mode race --expect-race` positive barrier controls!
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
        envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2 = True
        envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_MIN_SEQ = 0
        envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_SPLITS = 0
        envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2_VARIANT = "auto"
        envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2 = True
        envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2_VARIANT = "auto"
        sys.modules["vllm.envs"] = envs
        sys.modules["vllm"].envs = envs

    sys.modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_rocm=lambda: True
    )
    sys.modules.setdefault(
        "vllm.platforms.rocm",
        types.SimpleNamespace(
            on_gfx1100=lambda: True,
            on_gfx1151=lambda: False,
            on_gfx1201=lambda: False,
        ),
    )

    def _load(mod_name: str, filename: str):
        spec = importlib.util.spec_from_file_location(mod_name, str(OPS_DIR / filename))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    dec = _load(
        "vllm.v1.attention.ops.xtx_long_decode_attn_v2_flydsl",
        "xtx_long_decode_attn_v2_flydsl.py",
    )
    pf = _load(
        "vllm.v1.attention.ops.xtx_prefill_attn_v2_flydsl",
        "xtx_prefill_attn_v2_flydsl.py",
    )
    return dec, pf


def _make_branching_tree() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Non-trivial 16-row branching DFlash2 tree (`paths`, `tree_rows`, `mask_u16`)."""
    parents = [-1, 0, 1, 2, 3, 4, 1, 6, 7, 2, 9, 10, 0, 12, 13, 3]
    paths = torch.zeros((16, 17), dtype=torch.int32)
    tree_rows = torch.zeros((16, 2), dtype=torch.int32)
    mask_u16 = torch.zeros((16,), dtype=torch.int32)
    masks: list[int] = []
    for row in range(16):
        chain: list[int] = []
        cur = row
        while cur != -1:
            chain.append(cur)
            cur = parents[cur]
        chain.reverse()
        paths[row, 0] = len(chain) - 1
        m_bits = 0
        for idx, node in enumerate(chain):
            paths[row, 1 + idx] = node
            m_bits |= 1 << node
        tree_rows[row, 0] = m_bits
        tree_rows[row, 1] = len(chain) - 1
        mask_u16[row] = m_bits
        masks.append(m_bits)
    return paths, tree_rows, mask_u16, masks


def _make_inputs(
    m: int,
    prefix: int,
    hkv: int,
    block_size: int,
    seed: int,
    *,
    spiky: bool = True,
):
    """Realistic heavy-tailed Q/K/V and scrambled HND page table on CPU."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = 128
    hq = hkv * 16
    seq_len = prefix + m
    n_pages = (seq_len + block_size - 1) // block_size
    total_pages = n_pages + 3

    q = (torch.randn((m, hq, d), generator=g, dtype=torch.float32) * 0.55).to(torch.bfloat16)
    kv = (
        torch.randn((total_pages, hkv, block_size, 2 * d), generator=g, dtype=torch.float32)
        * 0.55
    )
    if spiky:
        # Strong sink + outlier keys + per-row variance to stress lazy `_MAX_SLACK=8.0` rescale
        kv[:, :, 0, :d] *= 3.2
        if block_size >= 16:
            kv[:, :, 7, :d] += 2.3
        q_f = q.to(torch.float32)
        q_f[::3, ::4, :] *= 2.4
        q = q_f.to(torch.bfloat16)
    kv_bf = kv.to(torch.bfloat16).contiguous()

    perm = torch.randperm(total_pages, generator=g, dtype=torch.int32)
    bt = perm[:n_pages].unsqueeze(0).contiguous()
    seqlens = torch.tensor([seq_len], dtype=torch.int32)
    return q.contiguous(), kv_bf, bt, seqlens


def _reconstruct_kv_fp64(kv_cache: torch.Tensor, bt: torch.Tensor, seq_len: int):
    hkv, bs = kv_cache.shape[1], kv_cache.shape[2]
    d = 128
    k_log = torch.empty((seq_len, hkv, d), dtype=torch.float64)
    v_log = torch.empty((seq_len, hkv, d), dtype=torch.float64)
    bt_list = bt.reshape(-1).tolist()
    for pos in range(seq_len):
        pg = bt_list[pos // bs]
        off = pos % bs
        row = kv_cache[pg, :, off, :].to(torch.float64)
        k_log[pos] = row[:, :d]
        v_log[pos] = row[:, d:]
    return k_log, v_log


def _ref_decode_fp64_cpu(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    seq_len: int,
    scale: float,
    anc_masks: list[int] | None = None,
) -> torch.Tensor:
    """Exact FP64 CPU reference for causal or tree-masked M<=16 decode."""
    m, hq, d = q.shape
    hkv = kv_cache.shape[1]
    gqa = hq // hkv
    prefix = seq_len - m
    k_log, v_log = _reconstruct_kv_fp64(kv_cache, bt, seq_len)
    qf = q.to(torch.float64)
    out = torch.empty((m, hq, d), dtype=torch.float64)

    mask = torch.zeros((m, seq_len), dtype=torch.bool)
    if prefix > 0:
        mask[:, :prefix] = True
    for row in range(m):
        am = anc_masks[row] if anc_masks is not None else ((1 << (row + 1)) - 1)
        for off in range(m):
            if (am >> off) & 1:
                mask[row, prefix + off] = True

    for h in range(hkv):
        kh, vh = k_log[:, h, :], v_log[:, h, :]
        for g in range(gqa):
            qh = h * gqa + g
            sc = (qf[:, qh, :] @ kh.t()) * scale
            sc = sc.masked_fill(~mask, float("-inf"))
            pr = torch.softmax(sc, dim=-1)
            out[:, qh, :] = pr @ vh
    return out


def _ref_prefill_fp64_cpu(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    seq_len: int,
    scale: float,
    window: int = 0,
) -> torch.Tensor:
    """Exact FP64 CPU reference for causal/window chunked prefill."""
    m, hq, d = q.shape
    hkv = kv_cache.shape[1]
    gqa = hq // hkv
    context = seq_len - m
    k_log, v_log = _reconstruct_kv_fp64(kv_cache, bt, seq_len)
    qf = q.to(torch.float64)
    out = torch.empty((m, hq, d), dtype=torch.float64)
    q_pos = torch.arange(context, seq_len, dtype=torch.int64).unsqueeze(1)
    k_pos = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0)
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & (k_pos >= (q_pos - (window - 1)))

    for h in range(hkv):
        kh, vh = k_log[:, h, :], v_log[:, h, :]
        for g in range(gqa):
            qh = h * gqa + g
            sc = (qf[:, qh, :] @ kh.t()) * scale
            sc = sc.masked_fill(~mask, float("-inf"))
            pr = torch.softmax(sc, dim=-1)
            out[:, qh, :] = pr @ vh
    return out


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    gf = got.cpu().to(torch.float64)
    rf = ref.cpu().to(torch.float64)
    diff = gf - rf
    rel = float(torch.linalg.norm(diff) / torch.linalg.norm(rf).clamp(min=1e-12))
    mx = float(diff.abs().max().item())
    return rel, mx


def _dump_hsacos(*mods) -> int:
    dump_dir = os.environ.get("RG_DUMP", "")
    if not dump_dir:
        return 0
    os.makedirs(dump_dir, exist_ok=True)
    n_dumped = 0
    seen: set[int] = set()
    for mod in mods:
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


def run_verify(part: str) -> int:
    dec, pf = _setup_imports()
    scale = 1.0 / math.sqrt(128.0)
    paths_c, trows_c, m16_c, anc_masks = _make_branching_tree()
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        if not ok:
            fails += 1
        print(f"VALUE {tag} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    # =========================================================================
    # PART A: Long-Context Global Decode & Tree-Verify v2 (ALL 4 variants)
    # =========================================================================
    if part in ("all", "decode"):
        # (tag, variant, m, prefix, hkv, bs, splits, tmode, seed)
        # Note: prefix=280 -> 4 full tiles + 40 tail tokens; splits=2 gives 2 full tiles
        # per split (hitting even/odd double-buf `for1` + tree tail `for2`!).
        # splits=6 with prefix=200 (3 full tiles) explicitly exercises EMPTY splits!
        dec_cases = [
            ("dec_db_qs_tp1_bs16_paths", "db_qs", 16, 280, 2, 16, 2, "paths", 101),
            ("dec_hix2_split_qs_tp1_bs16_paths", "hix2_split_qs", 16, 280, 2, 16, 2, "paths", 102),
            ("dec_hix2_reused_tp1_bs16_paths", "hix2_reused", 16, 280, 2, 16, 2, "paths", 103),
            ("dec_db_qpin_tp1_bs16_paths", "db_qpin", 16, 280, 2, 16, 2, "paths", 104),
            ("dec_db_qs_tp2_bs16_trows_emptysp", "db_qs", 16, 200, 1, 16, 6, "tree_rows", 105),
            ("dec_hix2_split_qs_tp2_bs16_mask16", "hix2_split_qs", 16, 200, 1, 16, 4, "mask_u16", 106),
            ("dec_db_qs_tp1_bs64_causal", "db_qs", 16, 260, 2, 64, 2, "causal", 107),
            ("dec_hix2_reused_tp1_bs64_causal", "hix2_reused", 16, 260, 2, 64, 2, "causal", 108),
            ("dec_db_qs_m1_singleton", "db_qs", 1, 192, 2, 16, 3, "causal", 109),
            ("dec_hix2_split_qs_m8_partial", "hix2_split_qs", 8, 192, 1, 16, 3, "causal", 110),
            ("dec_db_qs_short_seq16_puretail", "db_qs", 16, 0, 2, 16, 4, "paths", 111),
        ]
        for tag, var, m, prefix, hkv, bs, sp, tmode, seed in dec_cases:
            q_c, kv_c, bt_c, sl_c = _make_inputs(m, prefix, hkv, bs, seed, spiky=True)
            use_anc = anc_masks[:m] if tmode != "causal" else None
            ref = _ref_decode_fp64_cpu(q_c, kv_c, bt_c, prefix + m, scale, use_anc)
            out_g = torch.empty_like(q_c).cuda()
            kw = {}
            if tmode == "paths":
                kw["paths"] = paths_c.cuda()
            elif tmode == "tree_rows":
                kw["tree_rows"] = trows_c.cuda()
            elif tmode == "mask_u16":
                kw["mask_u16"] = m16_c.cuda()
            dec.xtx_long_decode_attn_v2(
                q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
                scale, variant=var, num_splits=sp, **kw,
            )
            torch.cuda.synchronize()
            rel, mx = _rel_l2(out_g, ref)
            fin = bool(torch.isfinite(out_g.cpu().float()).all().item())
            report(tag, fin and rel < 3.0e-3, f"rel_l2={rel:.5f} max_abs={mx:.5f} finite={fin}")

        # Zero-retrace dynamic seq_len & splits check
        c0 = dec.get_compile_count()
        q_d, kv_d, bt_d, sl_d = _make_inputs(16, 150, 2, 16, 150, spiky=False)
        out_d = torch.empty_like(q_d).cuda()
        dec.xtx_long_decode_attn_v2(
            q_d.cuda(), kv_d.cuda(), bt_d.cuda(), out_d, sl_d.cuda(),
            scale, paths=paths_c.cuda(), variant="db_qs", num_splits=3,
        )
        torch.cuda.synchronize()
        c1 = dec.get_compile_count()
        report("dec_zero_retrace", c1 == c0, f"new_compiles={c1 - c0}")

        # Positive mutant 1: Stage 1 `skip_mask` on branching tree MUST fail accuracy!
        q_m, kv_m, bt_m, sl_m = _make_inputs(16, 0, 2, 16, 160, spiky=True)
        ref_m = _ref_decode_fp64_cpu(q_m, kv_m, bt_m, 16, scale, anc_masks)
        out_m = torch.empty_like(q_m).cuda()
        dec.xtx_long_decode_attn_v2(
            q_m.cuda(), kv_m.cuda(), bt_m.cuda(), out_m, sl_m.cuda(),
            scale, paths=paths_c.cuda(), variant="db_qs", num_splits=2, _mutant_s1="skip_mask",
        )
        torch.cuda.synchronize()
        rel_m1, _ = _rel_l2(out_m, ref_m)
        report("dec_mutant_skip_mask_caught", rel_m1 > 0.05, f"rel_l2={rel_m1:.5f}")

        # Positive mutant 2: Stage 2 `drop_split` MUST fail accuracy!
        q_m2, kv_m2, bt_m2, sl_m2 = _make_inputs(16, 256, 2, 16, 161, spiky=True)
        ref_m2 = _ref_decode_fp64_cpu(q_m2, kv_m2, bt_m2, 272, scale, anc_masks)
        out_m2 = torch.empty_like(q_m2).cuda()
        dec.xtx_long_decode_attn_v2(
            q_m2.cuda(), kv_m2.cuda(), bt_m2.cuda(), out_m2, sl_m2.cuda(),
            scale, paths=paths_c.cuda(), variant="db_qs", num_splits=2, _mutant_s2="drop_split",
        )
        torch.cuda.synchronize()
        rel_m2, _ = _rel_l2(out_m2, ref_m2)
        report("dec_mutant_drop_split_caught", rel_m2 > 0.05, f"rel_l2={rel_m2:.5f}")

    # =========================================================================
    # PART B: Chunked Prefill Attention v2 (ALL 5 variants, TP1 & TP2, bs=16/64)
    # =========================================================================
    if part in ("all", "prefill"):
        pf_cases = [
            ("pf_br256_db_qs_tp1_bs16", "br256_db_qs", 37, 192, 2, 16, 0, 201),
            ("pf_br256_db_qs_tp2_bs64", "br256_db_qs", 37, 192, 1, 64, 0, 202),
            ("pf_br128_db_tp2_bs16", "br128_db", 37, 192, 1, 16, 0, 203),
            ("pf_br128_db_tp1_bs64", "br128_db", 37, 192, 2, 64, 0, 204),
            ("pf_br256_db_tp1_bs16", "br256_db", 32, 192, 2, 16, 0, 205),
            ("pf_br256_db_bc32_tp1_bs64", "br256_db_bc32", 37, 192, 2, 64, 0, 206),
            ("pf_br128_v2_tp2_bs16", "br128_v2", 29, 192, 1, 16, 0, 207),
        ]
        for tag, var, m, prefix, hkv, bs, win, seed in pf_cases:
            q_c, kv_c, bt_c, sl_c = _make_inputs(m, prefix, hkv, bs, seed, spiky=True)
            ref = _ref_prefill_fp64_cpu(q_c, kv_c, bt_c, prefix + m, scale, window=win)
            out_g = torch.empty_like(q_c).cuda()
            pf.xtx_prefill_attn_v2(
                q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
                scale, window=win, variant=var,
            )
            torch.cuda.synchronize()
            rel, mx = _rel_l2(out_g, ref)
            fin = bool(torch.isfinite(out_g.cpu().float()).all().item())
            report(tag, fin and rel < 3.0e-3, f"rel_l2={rel:.5f} max_abs={mx:.5f} finite={fin}")

        # Zero-retrace dynamic M/seq check
        c0 = pf.get_compile_count()
        q_d, kv_d, bt_d, sl_d = _make_inputs(21, 128, 2, 16, 250, spiky=False)
        out_d = torch.empty_like(q_d).cuda()
        pf.xtx_prefill_attn_v2(
            q_d.cuda(), kv_d.cuda(), bt_d.cuda(), out_d, sl_d.cuda(),
            scale, window=0, variant="br256_db_qs",
        )
        torch.cuda.synchronize()
        c1 = pf.get_compile_count()
        report("pf_zero_retrace", c1 == c0, f"new_compiles={c1 - c0}")

        # Positive causal mutant control (`skip_causal` MUST fail!)
        q_m, kv_m, bt_m, sl_m = _make_inputs(32, 0, 2, 16, 260, spiky=True)
        ref_m = _ref_prefill_fp64_cpu(q_m, kv_m, bt_m, 32, scale, window=0)
        out_m = torch.empty_like(q_m).cuda()
        pf.xtx_prefill_attn_v2(
            q_m.cuda(), kv_m.cuda(), bt_m.cuda(), out_m, sl_m.cuda(),
            scale, window=0, variant="br256_db_qs", _mutant="skip_causal",
        )
        torch.cuda.synchronize()
        rel_m, _ = _rel_l2(out_m, ref_m)
        report("pf_mutant_skip_causal_caught", rel_m > 0.05, f"rel_l2={rel_m:.5f}")

    dumped = _dump_hsacos(dec, pf)
    print(f"DUMPED_HSACOS={dumped}", flush=True)
    return 1 if fails else 0


def run_race_control(ctrl: str) -> int:
    dec, pf = _setup_imports()
    scale = 1.0 / math.sqrt(128.0)
    kind, var = ctrl.split(":", 1)
    if kind == "dec":
        paths_c, _, _, _ = _make_branching_tree()
        q_c, kv_c, bt_c, sl_c = _make_inputs(16, 192, 2, 16, 901, spiky=False)
        out_g = torch.empty_like(q_c).cuda()
        dec.xtx_long_decode_attn_v2(
            q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
            scale, paths=paths_c.cuda(), variant=var, num_splits=1, _strip_barrier=True,
        )
    else:
        q_c, kv_c, bt_c, sl_c = _make_inputs(32, 128, 2, 16, 902, spiky=False)
        out_g = torch.empty_like(q_c).cuda()
        pf.xtx_prefill_attn_v2(
            q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
            scale, window=0, variant=var, _strip_barrier=True,
        )
    torch.cuda.synchronize()
    _dump_hsacos(dec, pf)
    print(f"VALUE race_{ctrl}_ran PASS done", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "decode", "prefill"), default="all")
    ap.add_argument("--race-ctrl", default="")
    args = ap.parse_args()
    if args.race_ctrl:
        return run_race_control(args.race_ctrl)
    return run_verify(args.part)


if __name__ == "__main__":
    raise SystemExit(main())
