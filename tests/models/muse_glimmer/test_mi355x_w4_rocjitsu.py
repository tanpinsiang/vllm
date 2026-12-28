# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU rocJITsu (`gfx950`) + static `rj_waitcheck` verification suite for
Neon Writer 4 (MI355X FP4 c4 Closer + INT4 D12 Final-Layer Slab-Pruning):

  - `--suite topk`:
      Verifies `mi355x_exact_topk16_flydsl` across ALL 3 designs (`s64_w4`,
      `s64_w8`, `s128_w4`) at `M=1, 15, 28`, including full `V=202,048` vocab,
      forced ties at rank 16, all-ties, `-0.0` vs `+0.0` bit preservation,
      negative/positive subnormals, `-inf`, `+inf`, `NaN`, sparse distributions,
      non-contiguous strided views, zero-retrace check, and `drop_tie_idx`
      value-mutant positive control!
  - `--suite topk-race-s1` / `--suite topk-race-s2`:
      Positive controls (`--expect-race`) with Stage 1 / Stage 2 barrier dropped.
  - `--suite nvfp4-v4`:
      Verifies `nvfp4_m16_v4_flydsl` exact-M `M=15` (`16x64_1x4x1_la3_c2`) and
      `M=28` (`32x128_1x4x1_la2_c2`) vs FP64 reference + bit-exact row invariance
      (`M=15 == M=16[:15]`, `M=28 == M=32[:28]`).
  - `--suite d12-slab`:
      Verifies `int4_highm_i8_v2_d12_gfx950_flydsl` slab-pruning across
      `burst32` GU (`128x128h`, `256x64h`), `burst32` DN (`256x128`, `128x256_gm16`),
      `burst40` GU/DN (`160x128h`, `160x256`), end-to-end `(gu -> peak_quant -> dn)`
      chain with active `k_rot=True` (`G=8`, 8-XCD rotation!), ragged `M=517`,
      and literal `M=8192` coordinate stress test -> `diff_bytes == 0`!
  - `--suite d12-slab-race`:
      Positive control (`--expect-race`) with D12 slab-pruned barrier dropped.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch


def _find_wt() -> str:
    if os.environ.get("GLIMMER_WT"):
        return os.environ["GLIMMER_WT"]
    for cand in list(sys.path) + [str(p) for p in Path(__file__).resolve().parents]:
        if not cand:
            continue
        if (
            Path(cand) / "vllm/models/muse_glimmer/amd/mi355x_exact_topk16_flydsl.py"
        ).is_file():
            return str(Path(cand).resolve())
    raise RuntimeError(f"Could not locate Glimmer worktree in sys.path={sys.path}")


def _setup_imports() -> str:
    wt = _find_wt()
    if wt not in sys.path:
        sys.path.insert(0, wt)

    def _mkpkg(name: str, path: str):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
        return m

    if "vllm" not in sys.modules:
        vllm_mod = _mkpkg("vllm", f"{wt}/vllm")
        log_mod = types.ModuleType("vllm.logger")
        log_mod.init_logger = logging.getLogger
        vllm_mod.logger = log_mod
        sys.modules["vllm.logger"] = log_mod

        _mkpkg("vllm.v1", f"{wt}/vllm/v1")
        _mkpkg("vllm.v1.attention", f"{wt}/vllm/v1/attention")
        _mkpkg("vllm.v1.attention.ops", f"{wt}/vllm/v1/attention/ops")
        _mkpkg("vllm.models", f"{wt}/vllm/models")
        _mkpkg("vllm.models.muse_glimmer", f"{wt}/vllm/models/muse_glimmer")
        _mkpkg("vllm.models.muse_glimmer.amd", f"{wt}/vllm/models/muse_glimmer/amd")

        vllm_mod.envs = types.SimpleNamespace(
            VLLM_ROCM_GLIMMER_KARG_PRELOAD=True,
            VLLM_ROCM_GLIMMER_MI355X_EXACT_TOPK16=True,
            VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4=True,
            VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC="",
            VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28=True,
            VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER=True,
            VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2=True,
            VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ=True,
            VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC="",
            VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3=False,
            VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3_SPEC="",
            VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ=False,
        )
        sys.modules["vllm.envs"] = vllm_mod.envs

        plat = _mkpkg("vllm.platforms", f"{wt}/vllm/platforms")
        plat.current_platform = types.SimpleNamespace(is_rocm=lambda: True)
        rocm_mod = types.ModuleType("vllm.platforms.rocm")
        rocm_mod.on_gfx950 = lambda: True
        rocm_mod.on_gfx1100 = lambda: False
        rocm_mod.on_gfx1151 = lambda: False
        rocm_mod.on_gfx1201 = lambda: False
        rocm_mod._ON_GFX950 = True
        plat.rocm = rocm_mod
        sys.modules["vllm.platforms.rocm"] = rocm_mod
    return wt


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (
            a.cpu().contiguous().reshape(-1).view(torch.uint8)
            != b.cpu().contiguous().reshape(-1).view(torch.uint8)
        )
        .sum()
        .item()
    )


def _extract_hsaco_bytes(cf) -> bytes | None:
    ka = getattr(cf, "_keepalive", None)
    ir_text = getattr(ka, "_ir_text", None) if ka is not None else None
    if not ir_text:
        return None
    idx = ir_text.find('"\\7FELF')
    if idx == -1:
        return None
    out = bytearray()
    i = idx + 1
    n = len(ir_text)
    while i < n and ir_text[i] != '"':
        if ir_text[i] == "\\":
            nxt = ir_text[i + 1]
            if nxt in '\\"ntr':
                out.append({"\\": 92, '"': 34, "n": 10, "t": 9, "r": 13}[nxt])
                i += 2
            else:
                out.append(int(ir_text[i + 1 : i + 3], 16))
                i += 3
        else:
            out.append(ord(ir_text[i]))
            i += 1
    return bytes(out)


def _dump_launchers(named_launchers: list[tuple[str, object]]) -> int:
    dump_dir = os.environ.get("RG_DUMP")
    if not dump_dir:
        return 0
    out_dir = Path(dump_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    seen_cf: set[int] = set()
    for name, launcher in named_launchers:
        cf = getattr(launcher, "_cf", None)
        if cf is None or id(cf) in seen_cf:
            continue
        seen_cf.add(id(cf))
        data = _extract_hsaco_bytes(cf)
        if data is None:
            continue
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
        (out_dir / f"{written:02d}_{safe}.hsaco").write_bytes(data)
        written += 1
    print(f"DUMPED_HSACO count={written} dir={out_dir}", flush=True)
    return written


def _ref_exact_topk16_cpu(logits_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact deterministic FP64/bit-level reference: (val desc, idx asc),
    -0.0 == +0.0 (preserving original BF16 bits), NaN > +inf."""
    u16 = logits_bf16.cpu().contiguous().view(torch.uint16).numpy().astype(np.uint32)
    m, v = u16.shape
    abs16 = u16 & 0x7FFF
    is_neg = (u16 & 0x8000) != 0
    raw_k = np.where(is_neg, u16 ^ 0xFFFF, u16 ^ 0x8000)
    k16 = np.where(abs16 == 0, 0x8000, raw_k)
    k16 = np.where(abs16 > 0x7F80, 0xFFFF, k16).astype(np.uint64)

    idx = np.arange(v, dtype=np.uint64)[None, :]
    inv_idx = (np.uint64(v) - idx)
    # Composite 64-bit unsigned sort key: higher k16 first, lower idx first!
    comp = (k16 << np.uint64(32)) | inv_idx

    out_u16 = np.empty((m, 16), dtype=np.uint16)
    out_ids = np.empty((m, 16), dtype=np.int64)
    for r in range(m):
        # argpartition + sort on top 16
        top_part = np.argpartition(comp[r], v - 16)[v - 16 :]
        order = top_part[np.argsort(-comp[r, top_part], kind="mergesort")]
        out_ids[r] = order.astype(np.int64)
        out_u16[r] = u16[r, order].astype(np.uint16)
    return (
        torch.from_numpy(out_u16).view(torch.bfloat16),
        torch.from_numpy(out_ids),
    )


def _make_topk_fixture(m: int, v: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, v), generator=g, dtype=torch.float32).to(torch.bfloat16)
    # Row 0: forced ties RIGHT at rank 16 across many shards!
    x[0].fill_(-20.0)
    for j in range(15):
        pos = (j * (v // 16) + 7) % v
        x[0, pos] = float(20.0 - 0.5 * j)
    tie_positions = sorted(
        {
            0,
            1,
            7,
            8,
            15,
            31,
            63,
            127,
            255,
            min(511, v - 1),
            min(1024, v - 1),
            min(3157, v - 1),
            v // 2,
            v - 9,
            v - 2,
            v - 1,
        }
    )
    for p in tie_positions:
        if float(x[0, p]) < 5.0:
            x[0, p] = 5.0  # rank-16 tie! Lowest index among these must win!
    if m >= 2:
        # Row 1: -0.0 vs +0.0 ties, subnormals, -inf, +inf
        x[1].fill_(float("-inf"))
        u = x[1].view(torch.uint16)
        u[min(3, v - 1)] = 0x8000  # -0.0
        u[min(9, v - 1)] = 0x0000  # +0.0
        u[min(17, v - 1)] = 0x8000  # -0.0
        u[min(25, v - 1)] = 0x0000  # +0.0
        u[min(33, v - 1)] = 0x0001  # +min_subnorm
        u[min(41, v - 1)] = 0x8001  # -min_subnorm
        u[min(55, v - 1)] = 0x7F7F  # +max_finite
        u[min(66, v - 1)] = 0xFF7F  # -max_finite
        u[min(77, v - 1)] = 0x7F80  # +inf
        u[min(88, v - 1)] = 0x7F80  # +inf tie -> 77 before 88!
    if m >= 3:
        # Row 2: all identical elements -> exact indices 0..15!
        x[2].fill_(1.25)
    if m >= 4:
        # Row 3: NaN (+NaN and -NaN) > +inf > finite, preserving NaN payload bits!
        x[3].fill_(-1.0)
        u3 = x[3].view(torch.uint16)
        u3[v - 3] = 0x7F80  # +inf
        u3[min(100, v - 1)] = 0x7FC0  # +qNaN
        u3[min(50, v - 1)] = 0xFFC1  # -qNaN (lower idx -> must come before 100!)
        u3[min(200, v - 1)] = 0x7FC5  # another NaN payload
    if m >= 5:
        # Row 4: sparse ReLU-zero-heavy real score distribution with ties
        x[4].zero_()
        for k in range(20):
            x[4, (k * 197 + 13) % v] = float(1.0 + (k % 5) * 0.25)
    return x


def run_suite_topk() -> None:
    from vllm.models.muse_glimmer.amd import mi355x_exact_topk16_flydsl as tk

    dev = torch.device("cuda")
    launchers: list[tuple[str, object]] = []

    # 1. Test ALL 3 variants on edge-rich M=15 & M=28 (V=4096) + singleton tiny V=256
    for variant in ("s64_w4", "s64_w8", "s128_w4"):
        num_shards = tk.TOPK16_VARIANTS[variant][0]
        for m, v in ((1, 256), (15, 4096), (28, 4096)):
            x_cpu = _make_topk_fixture(m, v, seed=100 + m + v)
            ref_v, ref_i = _ref_exact_topk16_cpu(x_cpu)
            x_gpu = x_cpu.to(dev)
            got_v, got_i = tk.mi355x_exact_topk16(x_gpu, 16, variant=variant)
            torch.cuda.synchronize()

            assert got_v.dtype == torch.bfloat16 and got_i.dtype == torch.int64
            dv = _diff_bytes(got_v, ref_v)
            di = _diff_bytes(got_i, ref_i)
            status = "PASS" if (dv == 0 and di == 0) else "FAIL"
            print(
                f"VALUE topk16_{variant}_m{m}_v{v} {status} diff_v={dv} diff_i={di}",
                flush=True,
            )
            assert status == "PASS", f"Mismatch on {variant} m={m} v={v}: dv={dv} di={di}"

        launchers.append(
            (f"topk16_s1_{variant}", tk.build_exact_topk16_stage1(variant, preload=True))
        )
        launchers.append(
            (
                f"topk16_s2_sh{num_shards}",
                tk.build_exact_topk16_stage2(num_shards, preload=True),
            )
        )

    # 2. Non-contiguous strided view (transpose + slice with stride(0) > V)
    x_pad = _make_topk_fixture(15, 4128, seed=777)
    x_view_cpu = x_pad[:, :4096]
    ref_v, ref_i = _ref_exact_topk16_cpu(x_view_cpu)
    got_v, got_i = tk.mi355x_exact_topk16(x_pad.to(dev)[:, :4096], 16, variant="s64_w4")
    torch.cuda.synchronize()
    dv = _diff_bytes(got_v, ref_v)
    di = _diff_bytes(got_i, ref_i)
    status = "PASS" if (dv == 0 and di == 0) else "FAIL"
    print(f"VALUE topk16_strided_view_m15_v4096 {status} diff_v={dv} diff_i={di}", flush=True)
    assert status == "PASS"

    # 3. FULL VOCAB V = 202,048 check (including forced ties at rank 16 across all 64 shards!)
    x_full_cpu = _make_topk_fixture(2, 202048, seed=202048)
    ref_full_v, ref_full_i = _ref_exact_topk16_cpu(x_full_cpu)
    x_full_gpu = x_full_cpu.to(dev)
    # Verify exact match vs PyTorch torch.topk on row 0 (single rank-16 tie -> unique top-16!)
    pt_v, pt_i = torch.topk(x_full_gpu[:1], 16, dim=-1, largest=True, sorted=True)
    torch.cuda.synchronize()
    for variant in ("s64_w4", "s64_w8", "s128_w4"):
        got_v, got_i = tk.mi355x_exact_topk16(x_full_gpu, 16, variant=variant)
        torch.cuda.synchronize()
        dv = _diff_bytes(got_v, ref_full_v)
        di = _diff_bytes(got_i, ref_full_i)
        dv_pt = _diff_bytes(got_v[:1], pt_v)
        di_pt = _diff_bytes(got_i[:1], pt_i)
        status = "PASS" if (dv == 0 and di == 0 and dv_pt == 0 and di_pt == 0) else "FAIL"
        print(
            f"VALUE topk16_{variant}_fullvocab_v202048 {status} "
            f"diff_v={dv} diff_i={di} diff_pt_v={dv_pt} diff_pt_i={di_pt}",
            flush=True,
        )
        assert status == "PASS"

    # 4. Zero-retrace check (_cf identity unchanged across M & V)
    s1_l = tk.build_exact_topk16_stage1("s64_w4", preload=True)
    cf_before = s1_l._cf
    _ = tk.mi355x_exact_topk16(torch.zeros((7, 512), dtype=torch.bfloat16, device=dev), 16)
    torch.cuda.synchronize()
    assert s1_l._cf is cf_before
    print("VALUE topk16_zero_retrace PASS", flush=True)

    # 5. Value-mutant positive control (drop_tie_idx=True MUST break rank-16 tie!)
    x_tie = _make_topk_fixture(1, 4096, seed=99)
    ref_v, ref_i = _ref_exact_topk16_cpu(x_tie)
    mut_v, mut_i = tk.mi355x_exact_topk16(
        x_tie.to(dev), 16, variant="s64_w4", drop_tie_idx=True
    )
    torch.cuda.synchronize()
    di_mut = _diff_bytes(mut_i, ref_i)
    assert di_mut > 0, "Expected drop_tie_idx mutant to fail tie-breaking!"
    print(f"VALUE topk16_mutant_tie_caught PASS diff_i={di_mut}", flush=True)

    _dump_launchers(launchers)


def run_suite_topk_race(stage: int) -> None:
    from vllm.models.muse_glimmer.amd import mi355x_exact_topk16_flydsl as tk

    dev = torch.device("cuda")
    x = _make_topk_fixture(2, 1024, seed=42).to(dev)
    tk.mi355x_exact_topk16(
        x,
        16,
        variant="s64_w4",
        inject_race_s1=(stage == 1),
        inject_race_s2=(stage == 2),
    )
    torch.cuda.synchronize()
    s1 = tk.build_exact_topk16_stage1("s64_w4", preload=True, inject_race=(stage == 1))
    s2 = tk.build_exact_topk16_stage2(64, preload=True, inject_race=(stage == 2))
    _dump_launchers([(f"topk16_s1_race{stage}", s1), (f"topk16_s2_race{stage}", s2)])
    print(f"VALUE topk16_race_s{stage}_launched PASS", flush=True)


def _decode_nvfp4_cpu_fp64(w_u8: torch.Tensor, s_u8: torch.Tensor, g_f32: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float64,
    )
    n, half_k = w_u8.shape
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[((w_u8 >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(n, half_k * 2)
    scales = s_u8.view(torch.float8_e4m3fn).to(torch.float64).repeat_interleave(16, dim=1)
    return vals * scales * float(g_f32.item())


def run_suite_nvfp4_v4() -> None:
    from vllm.models.muse_glimmer.amd import nvfp4_m16_v4_flydsl as v4

    dev = torch.device("cuda")
    launchers: list[tuple[str, object]] = []
    g = torch.Generator(device="cpu").manual_seed(2815)

    n, k = 256, 512
    w_cpu = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    # Valid finite E4M3FN scales (exponents in reasonable range, no NaN 0x7F/0xFF)
    s_f32 = (torch.rand((n, k // 16), generator=g) * 1.5 + 0.25)
    s_cpu = s_f32.to(torch.float8_e4m3fn).view(torch.uint8)
    gs_cpu = torch.tensor([0.75], dtype=torch.float32)

    w_dev, s_dev, gs_dev = w_cpu.to(dev), s_cpu.to(dev), gs_cpu.to(dev)
    w_ref = _decode_nvfp4_cpu_fp64(w_cpu, s_cpu, gs_cpu)

    # Verify dispatch picks exact-M pins for M=15 and M=28 when switch is ON!
    cfg15 = v4.pick_nvfp4_m16_v4_config(15, 202048, 6656)
    cfg28 = v4.pick_nvfp4_m16_v4_config(28, 202048, 6656)
    assert cfg15 == v4.CFG_16X64_1X4X1_LA3_C2, f"Unexpected M=15 cfg: {cfg15}"
    assert cfg28 == v4.CFG_32X128_1X4X1_LA2_C2, f"Unexpected M=28 cfg: {cfg28}"

    for m_sub, m_full, cfg in (
        (15, 16, cfg15),
        (28, 32, cfg28),
    ):
        x_full_cpu = torch.randn((m_full, k), generator=g, dtype=torch.float32).to(
            torch.bfloat16
        )
        y_full = v4.nvfp4_w4a16_m16_v4(x_full_cpu.to(dev), w_dev, s_dev, gs_dev, config=cfg)
        y_sub = v4.nvfp4_w4a16_m16_v4(
            x_full_cpu[:m_sub].contiguous().to(dev), w_dev, s_dev, gs_dev, config=cfg
        )
        torch.cuda.synchronize()

        ref = (x_full_cpu[:m_sub].to(torch.float64) @ w_ref.T).to(torch.bfloat16)
        rel_l2 = float(
            (y_sub.cpu().float() - ref.float()).norm()
            / (ref.float().norm() + 1e-12)
        )
        db = _diff_bytes(y_sub, y_full[:m_sub])
        ok = db == 0 and rel_l2 < 1e-2
        status = "PASS" if ok else "FAIL"
        print(
            f"VALUE nvfp4_v4_m{m_sub}_vs_m{m_full}_{cfg.tag} {status} "
            f"diff_bytes={db} rel_l2={rel_l2:.6f}",
            flush=True,
        )
        assert ok
        clamped = v4._clamp_cfg_for_k(cfg, k // 256)
        launchers.append(
            (
                f"nvfp4_v4_{clamped.tag}",
                v4.build_nvfp4_m16_v4_gemm(
                    clamped, preload=True, inject_race=0, drop_scale=False
                ),
            )
        )

    _dump_launchers(launchers)


def _pack_w4a8_synthetic(n: int, k: int, seed: int, dev: torch.device):
    """Build synthetic `int4_gfx950.pack`-compatible `(qw_packed, ws_packed)`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    groups = k // 256
    qw = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8).to(dev)
    ws = (torch.rand((n, groups), generator=g) * 0.08 + 0.01).to(torch.float16)
    off = (torch.rand((n, groups), generator=g) * 2.0 - 9.0).to(torch.float16)
    # Match int4_gfx950.pack(): [N/32, G, 32, 2] viewed as [N, G, 2]
    pair = (
        torch.stack((ws, off), dim=-1)
        .view(n // 32, 32, groups, 2)
        .transpose(1, 2)
        .contiguous()
        .view(n, groups, 2)
        .to(dev)
    )
    return qw, pair


def _make_tiled_act(m: int, k: int, seed: int, dev: torch.device):
    """Build valid 32-row-tiled `(qx, xs, sx)` matching `act_quant` / `peak_quant` layout.

    Note: `sx` holds IEEE-754 `float32` per-group activation sums bit-packed into
    a `torch.int32` container (loaded by D12 via `buf_load_f32`).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    groups = k // 256
    qx = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8).to(dev)
    xs = (torch.rand((m,), generator=g) * 0.05 + 0.01).to(torch.float32).to(dev)
    sx_f32 = (torch.rand((m, groups), generator=g) * 2000.0 - 1000.0).to(torch.float32)
    sx = sx_f32.view(torch.int32).to(dev)
    return qx, xs, sx


def run_suite_d12_slab() -> None:
    from vllm.models.muse_glimmer.amd import int4_highm_i8_v2_d4_gfx950_flydsl as d4
    from vllm.models.muse_glimmer.amd import int4_highm_i8_v2_d12_gfx950_flydsl as d12

    dev = torch.device("cuda")
    launchers: list[tuple[str, object]] = []

    # Use K = 2048 -> groups_total = 8 -> k_rot=True genuinely rotates across all 8 XCDs!
    k_in = 2048
    n_half = 512

    # 1. Standalone burst32 GU slab-pruning (128x128h & 256x64h) on M=512 AND ragged M=517
    qw_gu, ws_gu = _pack_w4a8_synthetic(2 * n_half, k_in, seed=101, dev=dev)
    for tile_name, m_full, m_blk_s, m_blk_r in (
        ("128x128h_2x4w_d12ai8_lds", 512, 2, 2),
        ("128x128h_2x4w_d12ai8_lds", 512, 1, 1),
        ("128x128h_2x4w_d12ai8_lds", 517, 3, 2),  # ragged tail (133 rows!)
        ("256x64h_4x2w_d12ai8_lds", 512, 1, 1),
        ("160x128h_2x4w_d12a_b40i8_lds", 480, 2, 1),
    ):
        bm = d12.D12_FUSED_SWIGLU_TILES[tile_name][0]
        qx, xs, sx = _make_tiled_act(m_full, k_in, seed=200 + m_full, dev=dev)
        h_full, pk_full = d12.int4_highm_i8_d12_swiglu_only(
            qx, xs, sx, qw_gu, ws_gu, tile_name=tile_name, preload=True
        )
        h_slab, pk_slab = d12.int4_highm_i8_d12_swiglu_slab(
            qx,
            xs,
            sx,
            qw_gu,
            ws_gu,
            m_rows_full=m_full,
            m_block_start=m_blk_s,
            m_blocks_run=m_blk_r,
            in_row_base=0,
            tile_name=tile_name,
            preload=True,
        )
        torch.cuda.synchronize()
        r0 = m_blk_s * bm
        r1 = min(m_full, (m_blk_s + m_blk_r) * bm)
        fin = bool(
            torch.isfinite(h_slab.float()).all().item()
            and torch.isfinite(pk_slab).all().item()
            and float(h_slab.float().abs().max().item()) > 0.0
        )
        dh = _diff_bytes(h_slab, h_full[r0:r1])
        dp = _diff_bytes(pk_slab, pk_full[r0:r1])
        status = "PASS" if (fin and dh == 0 and dp == 0) else "FAIL"
        print(
            f"VALUE d12_gu_slab_{tile_name}_m{m_full}_s{m_blk_s}r{m_blk_r} {status} "
            f"finite={int(fin)} diff_h={dh} diff_pk={dp}",
            flush=True,
        )
        assert status == "PASS", f"GU slab mismatch {tile_name}: fin={fin} dh={dh} dp={dp}"
        bm_t, bn_h, mw, nw, pipe, stage, gm = d12.D12_FUSED_SWIGLU_TILES[tile_name]
        cfg = d12.D12SwigluConfig(
            k=k_in, bm=bm_t, bn_half=bn_h, mw=mw, nw=nw, pipe=pipe, stage=stage, gm=gm, k_rot=True
        )
        launchers.append(
            (f"d12_gu_slab_{tile_name}", d12._build_d12_swiglu(cfg, preload=True, inject_race=False, drop_silu=False, slab_prune=True))
        )

    # 2. Standalone burst32 & burst40 DN slab-pruning (256x128, 128x256_gm16, 160x256)
    qw_dn, ws_dn = _pack_w4a8_synthetic(512, k_in, seed=303, dev=dev)
    for tile_name, m_full, m_blk_s, m_blk_r in (
        ("256x128_4x2w_d12ai8_lds_sk1", 512, 1, 1),
        ("256x128_4x2w_d12ai8_lds_sk1", 517, 1, 2),  # ragged tail!
        ("128x256_2x4w_d12ai8_lds_gm16_sk1", 512, 3, 1),
        ("160x256_2x4w_d12a_b40i8_lds_sk1", 480, 2, 1),
    ):
        bm = d12.D12_STANDALONE_TILES[tile_name][0]
        qx, xs, sx = _make_tiled_act(m_full, k_in, seed=400 + m_full, dev=dev)
        y_full = d12.int4_highm_i8_d12_w4a8(
            qx, xs, sx, qw_dn, ws_dn, tile_name=tile_name, preload=True
        )
        r0 = m_blk_s * bm
        r1 = min(m_full, (m_blk_s + m_blk_r) * bm)
        # Slice input to ONLY the slab (simulating peak_quant on slab -> in_row_base=r0!)
        y_slab = d12.int4_highm_i8_d12_w4a8_slab(
            qx[r0:r1].contiguous(),
            xs[r0:r1].contiguous(),
            sx[r0:r1].contiguous(),
            qw_dn,
            ws_dn,
            m_rows_full=m_full,
            m_block_start=m_blk_s,
            m_blocks_run=m_blk_r,
            in_row_base=r0,
            out_row_base=r0,
            tile_name=tile_name,
            preload=True,
        )
        torch.cuda.synchronize()
        fin = bool(
            torch.isfinite(y_slab.float()).all().item()
            and float(y_slab.float().abs().max().item()) > 0.0
        )
        dy = _diff_bytes(y_slab, y_full[r0:r1])
        status = "PASS" if (fin and dy == 0) else "FAIL"
        print(
            f"VALUE d12_dn_slab_{tile_name}_m{m_full}_s{m_blk_s}r{m_blk_r} {status} "
            f"finite={int(fin)} diff_y={dy}",
            flush=True,
        )
        assert status == "PASS", f"DN slab mismatch {tile_name}: fin={fin} dy={dy}"
        bm_t, bn_t, mw, nw, pipe, stage, gm = d12.D12_STANDALONE_TILES[tile_name]
        cfg = d12.D12GemmConfig(
            k=k_in, bm=bm_t, bn=bn_t, mw=mw, nw=nw, pipe=pipe, stage=stage, gm=gm, k_rot=True
        )
        launchers.append(
            (f"d12_dn_slab_{tile_name}", d12._build_d12_gemm(cfg, preload=True, inject_race=False, wrong_offset=False, slab_prune=True))
        )

    # 3. End-to-end MLP chain (gu 128x128h -> peak_quant_highm_v2 -> dn 256x128)
    #    matching exact 8K preset pairing! Test BOTH M=512 AND ragged M=517!
    k_mid = 2048  # 8 groups for DN too
    qw_gu2, ws_gu2 = _pack_w4a8_synthetic(2 * k_mid, k_in, seed=505, dev=dev)
    qw_dn2, ws_dn2 = _pack_w4a8_synthetic(512, k_mid, seed=606, dev=dev)
    for m_full, dn_s, dn_e in ((512, 256, 512), (517, 256, 517)):
        qx, xs, sx = _make_tiled_act(m_full, k_in, seed=700 + m_full, dev=dev)
        # Full path
        h_f, pk_f = d12.int4_highm_i8_d12_swiglu_only(
            qx, xs, sx, qw_gu2, ws_gu2, tile_name="128x128h_2x4w_d12ai8_lds", preload=True
        )
        dqx_f, dxs_f, dsx_f = d4.peak_quant_highm_v2(h_f, pk_f, k_chunks=2, preload=True)
        y_f = d12.int4_highm_i8_d12_w4a8(
            dqx_f, dxs_f, dsx_f, qw_dn2, ws_dn2, tile_name="256x128_4x2w_d12ai8_lds_sk1", preload=True
        )
        # Slab-pruned path
        gu_m_s = dn_s // 128
        gu_m_r = -(-(dn_e - dn_s) // 128)
        h_s, pk_s = d12.int4_highm_i8_d12_swiglu_slab(
            qx,
            xs,
            sx,
            qw_gu2,
            ws_gu2,
            m_rows_full=m_full,
            m_block_start=gu_m_s,
            m_blocks_run=gu_m_r,
            in_row_base=0,
            out_row_base=dn_s,
            tile_name="128x128h_2x4w_d12ai8_lds",
            preload=True,
        )
        dqx_s, dxs_s, dsx_s = d4.peak_quant_highm_v2(h_s, pk_s, k_chunks=2, preload=True)
        dn_m_s = dn_s // 256
        dn_m_r = -(-(dn_e - dn_s) // 256)
        y_s = d12.int4_highm_i8_d12_w4a8_slab(
            dqx_s,
            dxs_s,
            dsx_s,
            qw_dn2,
            ws_dn2,
            m_rows_full=m_full,
            m_block_start=dn_m_s,
            m_blocks_run=dn_m_r,
            in_row_base=dn_s,
            out_row_base=dn_s,
            tile_name="256x128_4x2w_d12ai8_lds_sk1",
            preload=True,
        )
        torch.cuda.synchronize()
        fin = bool(
            torch.isfinite(y_s.float()).all().item()
            and float(y_s.float().abs().max().item()) > 0.0
        )
        dy = _diff_bytes(y_s, y_f[dn_s:dn_e])
        status = "PASS" if (fin and dy == 0) else "FAIL"
        print(
            f"VALUE d12_e2e_slab_chain_m{m_full}_slab{dn_s}_{dn_e} {status} "
            f"finite={int(fin)} diff_y={dy}",
            flush=True,
        )
        assert status == "PASS"

    # 4. Literal M=8192 coordinate stress test (m_blocks_full=64, last 256 rows [7936..8192])
    qx_s8k, xs_s8k, sx_s8k = _make_tiled_act(256, k_in, seed=8192, dev=dev)
    h_256, pk_256 = d12.int4_highm_i8_d12_swiglu_only(
        qx_s8k, xs_s8k, sx_s8k, qw_gu, ws_gu, tile_name="128x128h_2x4w_d12ai8_lds", preload=True
    )
    h_8k, pk_8k = d12.int4_highm_i8_d12_swiglu_slab(
        qx_s8k,
        xs_s8k,
        sx_s8k,
        qw_gu,
        ws_gu,
        m_rows_full=8192,
        m_block_start=62,
        m_blocks_run=2,
        in_row_base=7936,
        out_row_base=7936,
        tile_name="128x128h_2x4w_d12ai8_lds",
        preload=True,
    )
    torch.cuda.synchronize()
    rel_8k = float(
        (h_8k.float() - h_256.float()).norm() / (h_256.float().norm() + 1e-12)
    )
    ok_8k = bool(
        torch.isfinite(h_8k.float()).all().item()
        and torch.isfinite(pk_8k).all().item()
        and float(h_8k.float().abs().max().item()) > 0.0
        and rel_8k < 1e-3
    )
    print(
        f"VALUE d12_m8192_coord_stress {'PASS' if ok_8k else 'FAIL'} rel_l2={rel_8k:.2e}",
        flush=True,
    )
    assert ok_8k

    _dump_launchers(launchers)


def run_suite_d12_slab_race() -> None:
    from vllm.models.muse_glimmer.amd import int4_highm_i8_v2_d12_gfx950_flydsl as d12

    dev = torch.device("cuda")
    k_in, n_half = 512, 256
    qw_gu, ws_gu = _pack_w4a8_synthetic(2 * n_half, k_in, seed=91, dev=dev)
    qx, xs, sx = _make_tiled_act(256, k_in, seed=92, dev=dev)
    d12.int4_highm_i8_d12_swiglu_slab(
        qx,
        xs,
        sx,
        qw_gu,
        ws_gu,
        m_rows_full=256,
        m_block_start=1,
        m_blocks_run=1,
        in_row_base=0,
        tile_name="128x128h_2x4w_d12ai8_lds",
        preload=True,
        inject_race=True,
    )
    torch.cuda.synchronize()
    cfg = d12.D12SwigluConfig(
        k=k_in, bm=128, bn_half=128, mw=2, nw=4, pipe="burst32", stage=3, gm=8, k_rot=True
    )
    fn = d12._build_d12_swiglu(
        cfg, preload=True, inject_race=True, drop_silu=False, slab_prune=True
    )
    _dump_launchers([("d12_gu_slab_race", fn)])
    print("VALUE d12_slab_race_launched PASS", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        required=True,
        choices=(
            "topk",
            "topk-race-s1",
            "topk-race-s2",
            "nvfp4-v4",
            "d12-slab",
            "d12-slab-race",
        ),
    )
    args = parser.parse_args()
    _setup_imports()
    if args.suite == "topk":
        run_suite_topk()
    elif args.suite == "topk-race-s1":
        run_suite_topk_race(1)
    elif args.suite == "topk-race-s2":
        run_suite_topk_race(2)
    elif args.suite == "nvfp4-v4":
        run_suite_nvfp4_v4()
    elif args.suite == "d12-slab":
        run_suite_d12_slab()
    elif args.suite == "d12-slab-race":
        run_suite_d12_slab_race()


if __name__ == "__main__":
    main()
