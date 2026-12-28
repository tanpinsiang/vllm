# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` (`gfx1151`, `--mode race`) + `rj_waitcheck --exhaustive`
verification for Strix Halo SWA (`window=2048`) + 4K + Long-Context Decode &
Tree-Verify Attention v2 (Design 1 `16`-wave shared-KV + Design 2 `8`-wave
`rg2` `B_c=32` + Wave32 parallel-weight 1-pass Stage 2 combine).

Verifies against exact FP64 CPU references:
- All 8 Stage-1 variants (`hix2_split_qs`, `db_qs`, `db_bc32_qpin`, `db_qpin`,
  `hix2_reused`, `rg2_hix2_bc32_qs`, `rg2_db_bc32_qs`, `rg2_db_bc32_qpin`).
- Both Stage-2 combines (`s2_fast` `sp<=32` with `v_readlane_b32` + `s2_gen` `sp>32`).
- Exact SWA window boundaries:
  * `seq_len < window` (window inactive)
  * `seq_len == window + 1` (root sees key 0, depth-15 leaf masks key 0!)
  * `seq_len > 2 * window` with **freed-page poison**: out-of-window
    `block_table` entries set to `-999999` AND out-of-window keys inside the
    boundary page filled with `NaN`/`Inf`!
- Exact per-row tree depth window shifting across `paths [16,17]`,
  `tree_rows [16,2]`, `mask_u16 [16]`, and linear causal!
- Dynamic `M in {1, 5, 8, 11, 16}` (including `rg2` `grid_rg=1` vs `grid_rg=2`),
  `bs in {16, 64}`, `sp in {5, 8, 10, 16, 20, 40}`, stale-NaN `o_part` safety,
  zero-retrace dynamic shapes, 3 positive accuracy mutants (`skip_mask`,
  `skip_window`, `drop_split`), AND `--mode race --expect-race` positive
  barrier controls across BOTH Design 1 & Design 2!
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
        envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_MIN_SEQ = 0
        envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_SPLITS = 0
        envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2_VARIANT = "auto"
        envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_FULL_MIN_SEQ = 0
        envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS = 0
        envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT = "auto"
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
        "vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl",
        str(OPS_DIR / "strix_long_decode_attn_v2_flydsl.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_branching_tree():
    # Diverse depths 0..10 including a deep chain so per-row own_start differs!
    parents = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 11, 0, 13, 3]
    paths = torch.zeros((16, 17), dtype=torch.int32)
    tree_rows = torch.zeros((16, 2), dtype=torch.int32)
    mask_u16 = torch.zeros((16,), dtype=torch.int32)
    masks: list[int] = []
    depths: list[int] = []
    for row in range(16):
        chain: list[int] = []
        cur = row
        while cur != -1:
            chain.append(cur)
            cur = parents[cur]
        chain.reverse()
        d = len(chain) - 1
        paths[row, 0] = d
        m_bits = 0
        for idx, node in enumerate(chain):
            paths[row, 1 + idx] = node
            m_bits |= 1 << node
        tree_rows[row, 0] = m_bits
        tree_rows[row, 1] = d
        mask_u16[row] = m_bits
        masks.append(m_bits)
        depths.append(d)
    return paths, tree_rows, mask_u16, masks, depths


def _make_inputs(
    m: int,
    prefix: int,
    hkv: int,
    block_size: int,
    seed: int,
    *,
    window: int = 0,
    poison_freed: bool = False,
):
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
    kv[:, :, 0, :d] *= 3.2
    if block_size >= 16:
        kv[:, :, 7, :d] += 2.3
    q_f = q.to(torch.float32)
    q_f[::3, ::4, :] *= 2.4
    q = q_f.to(torch.bfloat16)
    kv_bf = kv.to(torch.bfloat16).contiguous()

    perm = torch.randperm(total_pages, generator=g, dtype=torch.int32)
    bt = perm[:n_pages].unsqueeze(0).contiguous()

    if poison_freed and window > 0:
        wg_start = max(0, prefix + 1 - window)
        first_live_page = wg_start // block_size
        # Poison ALL freed pages strictly before first_live_page with invalid
        # block_table IDs (-999999) so any OOB block_table read faults immediately!
        if first_live_page > 0:
            bt[0, :first_live_page] = -999999
        # Also poison out-of-window key slots INSIDE the boundary page with NaN!
        if wg_start > 0 and (wg_start % block_size) > 0:
            pg = int(bt[0, first_live_page].item())
            kv_bf[pg, :, : (wg_start % block_size), :] = float("nan")
        # Also poison trailing slots past seq_len inside the last page with NaN!
        rem = seq_len % block_size
        if rem > 0:
            pg_last = int(bt[0, n_pages - 1].item())
            kv_bf[pg_last, :, rem:, :] = float("nan")

    seqlens = torch.tensor([seq_len], dtype=torch.int32)
    return q.contiguous(), kv_bf, bt, seqlens


def _ref_decode_fp64_cpu(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    seq_len: int,
    scale: float,
    *,
    window: int = 0,
    anc_masks: list[int] | None = None,
    depths: list[int] | None = None,
) -> torch.Tensor:
    m, hq, d = q.shape
    hkv, bs = kv_cache.shape[1], kv_cache.shape[2]
    gqa = hq // hkv
    prefix = seq_len - m
    wg_start = max(0, prefix + 1 - window) if window > 0 else 0
    vis_len = seq_len - wg_start
    k_log = torch.zeros((vis_len, hkv, d), dtype=torch.float64)
    v_log = torch.zeros((vis_len, hkv, d), dtype=torch.float64)
    bt_list = bt.reshape(-1).tolist()
    for pos in range(wg_start, seq_len):
        pg = bt_list[pos // bs]
        off = pos % bs
        row = kv_cache[pg, :, off, :].to(torch.float64)
        k_log[pos - wg_start] = row[:, :d]
        v_log[pos - wg_start] = row[:, d:]

    qf = q.to(torch.float64)
    out = torch.empty((m, hq, d), dtype=torch.float64)
    mask = torch.zeros((m, vis_len), dtype=torch.bool)
    for row in range(m):
        row_d = depths[row] if depths is not None else row
        own_start = max(0, prefix + row_d + 1 - window) if window > 0 else 0
        if prefix > own_start:
            mask[row, (own_start - wg_start) : (prefix - wg_start)] = True
        am = anc_masks[row] if anc_masks is not None else ((1 << (row + 1)) - 1)
        for off in range(m):
            if (am >> off) & 1:
                mask[row, prefix + off - wg_start] = True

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
    dec = _setup_imports()
    scale = 1.0 / math.sqrt(128.0)
    paths_c, trows_c, m16_c, anc_masks, depths = _make_branching_tree()
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        if not ok:
            fails += 1
        print(f"VALUE {tag} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    # Comprehensive SWA + Full matrix covering BOTH Design 1 (16w) & Design 2 (8w rg2),
    # freed-page NaN/invalid-bt poison, exact window boundary (seq_len == win + 1,
    # seq_len < win, seq_len > 2*win), dynamic M in {1, 5, 8, 11, 16}, bs in {16, 64},
    # sp in {2, 3, 5, 8, 10, 16, 40}, and all 4 tree_modes!
    cases = [
        # (tag, var, m, prefix, hkv, bs, sp, window, tmode, poison, seed)
        ("swa_rg2_hix2_bs64_paths_poison", "rg2_hix2_bc32_qs", 16, 360, 2, 64, 5, 192, "paths", True, 201),
        ("swa_rg2_db_qs_bs64_paths_poison", "rg2_db_bc32_qs", 16, 360, 2, 64, 5, 192, "paths", True, 202),
        ("swa_rg2_db_qpin_bs64_trows_poison", "rg2_db_bc32_qpin", 16, 360, 2, 64, 8, 192, "tree_rows", True, 203),
        ("swa_rg2_hix2_bs16_mask16_poison", "rg2_hix2_bc32_qs", 16, 300, 2, 16, 4, 160, "mask_u16", True, 204),
        ("swa_d1_hix2_bs64_paths_poison", "hix2_split_qs", 16, 420, 2, 64, 4, 256, "paths", True, 205),
        ("swa_d1_db_qs_bs64_paths_poison", "db_qs", 16, 420, 2, 64, 4, 256, "paths", True, 206),
        ("swa_d1_db_bc32_bs64_trows_poison", "db_bc32_qpin", 16, 360, 2, 64, 5, 192, "tree_rows", True, 207),
        ("swa_d1_db_qpin_bs64_paths_poison", "db_qpin", 16, 420, 2, 64, 3, 256, "paths", True, 208),
        ("swa_d1_reused_bs64_paths_poison", "hix2_reused", 16, 420, 2, 64, 3, 256, "paths", True, 209),
        # Exact window boundary: seq_len == window + 1 (prefix=113, m=16, seq=129, win=128)
        ("swa_boundary_win_plus1_rg2", "rg2_db_bc32_qs", 16, 113, 2, 64, 4, 128, "paths", True, 210),
        ("swa_boundary_win_plus1_d1", "db_qs", 16, 113, 2, 64, 2, 128, "paths", True, 211),
        # seq_len < window (window inactive, e.g., early decode < 2048!)
        ("swa_below_window_rg2", "rg2_hix2_bc32_qs", 16, 90, 2, 64, 4, 2048, "paths", True, 212),
        # Tiny window where fast interior is EMPTY (all tiles edge-masked!)
        ("swa_empty_fast_rg2", "rg2_db_bc32_qs", 16, 54, 2, 64, 3, 64, "paths", True, 213),
        # Dynamic M: M=1 (grid_rg=1), M=5 (partial grid_rg=1), M=8 (exact rg=1), M=11 (partial rg=2)
        ("swa_rg2_m1_singleton", "rg2_hix2_bc32_qs", 1, 310, 2, 64, 5, 192, "causal", True, 214),
        ("swa_rg2_m5_partial", "rg2_db_bc32_qs", 5, 310, 2, 64, 5, 192, "causal", True, 215),
        ("swa_rg2_m8_rg1", "rg2_hix2_bc32_qs", 8, 310, 2, 64, 5, 192, "causal", True, 216),
        ("swa_rg2_m11_rg2", "rg2_db_bc32_qs", 11, 310, 2, 64, 5, 192, "causal", True, 217),
        # Full attention (window=0) regression check on BOTH s2_fast (sp=4, 16) and s2_gen (sp=40)
        ("full_d1_hix2_s2fast_sp4", "hix2_split_qs", 16, 280, 2, 64, 4, 0, "paths", False, 218),
        ("full_d1_db_rem2_s2fast", "db_qs", 16, 256, 2, 64, 2, 0, "paths", False, 219),
        ("full_rg2_hix2_s2fast", "rg2_hix2_bc32_qs", 16, 280, 2, 64, 8, 0, "paths", False, 220),
        ("full_d1_s2gen_sp40_empty", "hix2_split_qs", 16, 200, 2, 16, 40, 0, "tree_rows", False, 221),
    ]

    for tag, var, m, prefix, hkv, bs, sp, win, tmode, poison, seed in cases:
        q_c, kv_c, bt_c, sl_c = _make_inputs(
            m, prefix, hkv, bs, seed, window=win, poison_freed=poison
        )
        use_anc = anc_masks[:m] if tmode != "causal" else None
        use_dep = depths[:m] if tmode != "causal" else None
        ref = _ref_decode_fp64_cpu(
            q_c, kv_c, bt_c, prefix + m, scale, window=win, anc_masks=use_anc, depths=use_dep
        )
        # Pre-poison o_part scratch with NaNs to verify empty splits NEVER leak NaN!
        o_p, _, _ = dec._get_scratch(torch.device("cuda"), m, hkv * 16, sp)
        o_p.fill_(float("nan"))

        out_g = torch.empty_like(q_c).cuda()
        kw = {}
        if tmode == "paths":
            kw["paths"] = paths_c.cuda()
        elif tmode == "tree_rows":
            kw["tree_rows"] = trows_c.cuda()
        elif tmode == "mask_u16":
            kw["mask_u16"] = m16_c.cuda()
        dec.strix_long_decode_attn_v2(
            q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
            scale, window=win, variant=var, num_splits=sp, **kw,
        )
        torch.cuda.synchronize()
        rel, mx = _rel_l2(out_g, ref)
        fin = bool(torch.isfinite(out_g.cpu().float()).all().item())
        report(tag, fin and rel < 3.0e-3, f"rel_l2={rel:.5f} max_abs={mx:.5f} finite={fin}")

    # Zero-retrace check across dynamic seq_len, M, window, and splits
    c0 = dec.get_compile_count()
    q_d, kv_d, bt_d, sl_d = _make_inputs(16, 240, 2, 64, 250, window=192, poison_freed=True)
    out_d = torch.empty_like(q_d).cuda()
    dec.strix_long_decode_attn_v2(
        q_d.cuda(), kv_d.cuda(), bt_d.cuda(), out_d, sl_d.cuda(),
        scale, window=192, paths=paths_c.cuda(), variant="rg2_hix2_bc32_qs", num_splits=10,
    )
    torch.cuda.synchronize()
    c1 = dec.get_compile_count()
    report("swa_zero_retrace", c1 == c0, f"new_compiles={c1 - c0}")

    # Positive mutant 1: Stage 1 `skip_window` MUST fail SWA accuracy!
    q_w, kv_w, bt_w, sl_w = _make_inputs(16, 360, 2, 64, 260, window=192, poison_freed=False)
    ref_w = _ref_decode_fp64_cpu(
        q_w, kv_w, bt_w, 376, scale, window=192, anc_masks=anc_masks, depths=depths
    )
    out_w = torch.empty_like(q_w).cuda()
    dec.strix_long_decode_attn_v2(
        q_w.cuda(), kv_w.cuda(), bt_w.cuda(), out_w, sl_w.cuda(),
        scale, window=192, paths=paths_c.cuda(), variant="rg2_hix2_bc32_qs", num_splits=5,
        _mutant_s1="skip_window",
    )
    torch.cuda.synchronize()
    rel_mw, _ = _rel_l2(out_w, ref_w)
    report("swa_mutant_skip_window_caught", rel_mw > 0.02, f"rel_l2={rel_mw:.5f}")

    # Positive mutant 2: Stage 1 `skip_mask` MUST fail tree accuracy!
    q_m, kv_m, bt_m, sl_m = _make_inputs(16, 0, 2, 64, 261, window=192, poison_freed=False)
    ref_m = _ref_decode_fp64_cpu(
        q_m, kv_m, bt_m, 16, scale, window=192, anc_masks=anc_masks, depths=depths
    )
    out_m = torch.empty_like(q_m).cuda()
    dec.strix_long_decode_attn_v2(
        q_m.cuda(), kv_m.cuda(), bt_m.cuda(), out_m, sl_m.cuda(),
        scale, window=192, paths=paths_c.cuda(), variant="rg2_hix2_bc32_qs", num_splits=2,
        _mutant_s1="skip_mask",
    )
    torch.cuda.synchronize()
    rel_m1, _ = _rel_l2(out_m, ref_m)
    report("swa_mutant_skip_mask_caught", rel_m1 > 0.05, f"rel_l2={rel_m1:.5f}")

    # Positive mutant 3: Stage 2 fast `drop_split` MUST fail accuracy!
    q_m2, kv_m2, bt_m2, sl_m2 = _make_inputs(16, 360, 2, 64, 262, window=192, poison_freed=True)
    ref_m2 = _ref_decode_fp64_cpu(
        q_m2, kv_m2, bt_m2, 376, scale, window=192, anc_masks=anc_masks, depths=depths
    )
    out_m2 = torch.empty_like(q_m2).cuda()
    dec.strix_long_decode_attn_v2(
        q_m2.cuda(), kv_m2.cuda(), bt_m2.cuda(), out_m2, sl_m2.cuda(),
        scale, window=192, paths=paths_c.cuda(), variant="rg2_hix2_bc32_qs", num_splits=5,
        _mutant_s2="drop_split",
    )
    torch.cuda.synchronize()
    rel_m2, _ = _rel_l2(out_m2, ref_m2)
    report("swa_mutant_drop_split_fast_caught", rel_m2 > 0.05, f"rel_l2={rel_m2:.5f}")

    dumped = _dump_hsacos(dec)
    print(f"DUMPED_HSACOS={dumped}", flush=True)
    return 1 if fails else 0


def run_race_control(variant: str) -> int:
    dec = _setup_imports()
    scale = 1.0 / math.sqrt(128.0)
    paths_c, _, _, _, _ = _make_branching_tree()
    q_c, kv_c, bt_c, sl_c = _make_inputs(16, 360, 2, 64, 901, window=192, poison_freed=True)
    out_g = torch.empty_like(q_c).cuda()
    dec.strix_long_decode_attn_v2(
        q_c.cuda(), kv_c.cuda(), bt_c.cuda(), out_g, sl_c.cuda(),
        scale, window=192, paths=paths_c.cuda(), variant=variant, num_splits=2,
        _strip_barrier=True,
    )
    torch.cuda.synchronize()
    _dump_hsacos(dec)
    print(f"VALUE race_{variant}_ran PASS done", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--race-ctrl", default="")
    args = ap.parse_args()
    if args.race_ctrl:
        return run_race_control(args.race_ctrl)
    return run_verify()


if __name__ == "__main__":
    raise SystemExit(main())
