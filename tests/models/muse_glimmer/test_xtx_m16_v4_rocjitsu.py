# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU rocJITsu (`gfx1100`) strict-bitwise + race + positive-control verification
for `int4_xtx_m16_v4_flydsl` (RX 7900 XTX `M<=16` O, QKVG, gate_up+SwiGLU, down).

Run under `rocjitsu-gate` (`rj_run.sh --target gfx1100 --mode race-strict`):
  - `--mode verify`: verifies ALL 5 kernel families (`o_burst`, `roll_reg`,
    `ldsx_roll`, `split_gu_ldsx`, `split_gu_reg`) across `M in {1, 8, 15, 16}`,
    even & uneven K-group counts (`G in {8, 10, 16}` -> exact `[3,3,2,2]` &
    `[6,4]` unequal split coverage matching `K=6656`'s `G=26` `[7,7,6,6]` &
    `[14,12]`!), `seg_parts in {1, 4}`, `parallel in {False, True}`,
    `single_round in {False, True}`, realistic heavy-tailed activations,
    cross-M row invariance (`M=1 == M=16`), literal `diff_bytes == 0` vs
    shipped `rc1-train6` incumbents (`int4_xtx_v2_flydsl` / `int4_rdna3_kernels`
    / `int4_gfx11_v3_flydsl`), FP64 reference sanity, zero-retrace check, AND
    value-mutant (`drop_k_tail`) positive controls.
  - `--mode mutant-race --family <fam>`: runs `_mutant="no_lds_bar"` on the
    specified family under `rj_run.sh --expect-race` to prove the race plugin
    catches missing LDS barriers on every family.
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

import torch


def _find_wt() -> str:
    if os.environ.get("GLIMMER_WT"):
        return os.environ["GLIMMER_WT"]
    for cand in list(sys.path) + [str(p) for p in Path(__file__).resolve().parents]:
        if not cand:
            continue
        if (Path(cand) / "vllm/models/muse_glimmer/amd/int4_xtx_m16_v4_flydsl.py").is_file():
            return str(Path(cand).resolve())
    raise RuntimeError(f"Could not locate Glimmer worktree in sys.path={sys.path}")


def _setup_imports():
    wt = _find_wt()
    if wt not in sys.path:
        sys.path.insert(0, wt)

    def _mkpkg(name: str, path: str):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
        return m

    if "packaging" not in sys.modules:
        try:
            import packaging.version  # noqa: F401
        except ImportError:
            pkg_m = types.ModuleType("packaging")
            ver_m = types.ModuleType("packaging.version")

            class _Version:
                def __init__(self, s: str):
                    self.parts = tuple(int(x) for x in s.split(".") if x.isdigit())

                def __ge__(self, o): return self.parts >= o.parts
                def __gt__(self, o): return self.parts > o.parts
                def __le__(self, o): return self.parts <= o.parts
                def __lt__(self, o): return self.parts < o.parts
                def __eq__(self, o): return self.parts == o.parts

            ver_m.Version = _Version
            pkg_m.version = ver_m
            sys.modules["packaging"] = pkg_m
            sys.modules["packaging.version"] = ver_m

    if "vllm" not in sys.modules:
        vllm_mod = _mkpkg("vllm", f"{wt}/vllm")
        import logging

        log_mod = types.ModuleType("vllm.logger")
        log_mod.init_logger = logging.getLogger
        vllm_mod.logger = log_mod
        sys.modules["vllm.logger"] = log_mod
        _mkpkg("vllm.v1", f"{wt}/vllm/v1")
        _mkpkg("vllm.v1.attention", f"{wt}/vllm/v1/attention")
        _mkpkg("vllm.v1.attention.ops", f"{wt}/vllm/v1/attention/ops")
        vllm_mod.envs = types.SimpleNamespace(
            VLLM_ROCM_GLIMMER_XTX_M16_V4=False,
            VLLM_ROCM_GLIMMER_XTX_M16_V4_SPEC="auto",
            VLLM_ROCM_GLIMMER_GFX11_MLP_V4=False,
            VLLM_ROCM_GLIMMER_GFX11_MLP_V4_SPEC="",
            VLLM_ROCM_GLIMMER_GFX11_W4A8_V3=False,
            VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3=False,
            VLLM_ROCM_GLIMMER_XTX_W4A8_V2=False,
            VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2=False,
            VLLM_ROCM_GLIMMER_XTX_PIPELINED_W4A8=False,
            VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU=False,
            VLLM_ROCM_GLIMMER_XTX_PREFILL_W4A8=False,
            VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2=False,
            VLLM_ROCM_GLIMMER_STRIX_PREFETCH_M16=False,
            VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2=False,
            VLLM_ROCM_GLIMMER_STRIX_TILES=False,
            VLLM_ROCM_GLIMMER_INT4_PREFILL=False,
            VLLM_ROCM_GLIMMER_INT4_TUNED_TILES=False,
            VLLM_ROCM_GLIMMER_GFX1100_LDS_W4A8=None,
            VLLM_ROCM_GLIMMER_GFX1100_LDS_GATE_UP=False,
            VLLM_ROCM_GLIMMER_GFX1100_TUNED_WMMA=False,
        )
        sys.modules["vllm.envs"] = vllm_mod.envs
        plat = _mkpkg("vllm.platforms", f"{wt}/vllm/platforms")
        rocm_mod = types.ModuleType("vllm.platforms.rocm")
        rocm_mod.on_gfx1100 = lambda: True
        rocm_mod.on_gfx1151 = lambda: False
        rocm_mod.on_gfx1201 = lambda: False
        rocm_mod._ON_GFX950 = False
        plat.rocm = rocm_mod
        sys.modules["vllm.platforms.rocm"] = rocm_mod
        _mkpkg("vllm.models", f"{wt}/vllm/models")
        _mkpkg("vllm.models.muse_glimmer", f"{wt}/vllm/models/muse_glimmer")
        _mkpkg("vllm.models.muse_glimmer.amd", f"{wt}/vllm/models/muse_glimmer/amd")
        int4_stub = types.ModuleType("vllm.models.muse_glimmer.amd.int4")

        class _Int4Kernels:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        int4_stub.Int4Kernels = _Int4Kernels
        sys.modules["vllm.models.muse_glimmer.amd.int4"] = int4_stub

    from vllm.models.muse_glimmer.amd import (
        int4_gfx11_v3_flydsl as gfx11_v3,
        int4_rdna3 as k3,
        int4_xtx_m16_v4_flydsl as m16v4,
        int4_xtx_v2_flydsl as xtx_v2,
    )

    return k3, xtx_v2, gfx11_v3, m16v4


def make_heavy_tailed_acts(m: int, k: int, seed: int) -> torch.Tensor:
    """Realistic LLM decoder hidden states: Gaussian + 5% 10x outliers + row scales."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.6
    mask = torch.rand((m, k), generator=g) < 0.05
    outliers = torch.randn((m, k), generator=g, dtype=torch.float32) * 6.5
    x = torch.where(mask, outliers, x)
    row_scales = torch.linspace(0.35, 2.4, m, dtype=torch.float32).unsqueeze(1)
    x = x * row_scales
    if m >= 3:
        # Include a tiny-magnitude row to exercise near-zero / tie rounding
        x[m - 1] *= 0.02
    return x.to(torch.bfloat16)


def make_weights(n: int, k: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    groups = k // 256
    qw = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    ws = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.04 + 0.01).to(
        torch.float16
    )
    # Signed integer-like zero-point offsets in [-12, 12] (realistic fractional_q4)
    off = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 3.5 - 7.5).to(
        torch.float16
    )
    return qw, ws, off


def fp64_w4a8_ref(qx: torch.Tensor, xs: torch.Tensor, sx: torch.Tensor, qw_raw, ws_raw, off_raw):
    """Exact FP64 reference matching fractional_q4 W4A8."""
    qx_f = qx.cpu().to(torch.float64)
    xs_f = xs.cpu().to(torch.float64)
    sx_f = sx.cpu().to(torch.float64)
    lo = (qw_raw.cpu() & 0x0F).to(torch.float64)
    hi = ((qw_raw.cpu() >> 4) & 0x0F).to(torch.float64)
    w_u4 = torch.stack([lo, hi], dim=-1).reshape(qw_raw.shape[0], -1)
    ws_f = ws_raw.cpu().to(torch.float64)
    off_f = off_raw.cpu().to(torch.float64)
    m, k = qx_f.shape
    n = w_u4.shape[0]
    groups = k // 256
    acc = torch.zeros((m, n), dtype=torch.float64)
    for gi in range(groups):
        c0, c1 = gi * 256, (gi + 1) * 256
        dots = qx_f[:, c0:c1] @ w_u4[:, c0:c1].t()
        acc += (dots + sx_f[:, gi : gi + 1] * off_f[:, gi : gi + 1].t()) * ws_f[
            :, gi : gi + 1
        ].t()
    return (acc * xs_f.unsqueeze(1)).to(torch.bfloat16)


def diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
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


def _dump_hsacos(m16v4) -> int:
    dump_dir = os.environ.get("RG_DUMP")
    if not dump_dir:
        return 0
    out_dir = Path(dump_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for idx, (ckey, cf) in enumerate(m16v4._compiled.items()):
        data = _extract_hsaco_bytes(cf)
        if data is None:
            continue
        safe = "_".join(str(x).replace("/", "_").replace(":", "_") for x in ckey)
        (out_dir / f"{idx:02d}_{safe}.hsaco").write_bytes(data)
        written += 1
    print(f"DUMPED_HSACO count={written} dir={out_dir}", flush=True)
    return written


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.cpu().to(torch.float64)
    bf = b.cpu().to(torch.float64)
    denom = float(torch.linalg.norm(bf).item())
    if denom == 0.0:
        return float(torch.linalg.norm(af - bf).item())
    return float(torch.linalg.norm(af - bf).item()) / denom


def run_verify():
    k3, xtx_v2, gfx11_v3, m16v4 = _setup_imports()
    assert torch.cuda.is_available(), "rocJITsu emulated gfx1100 GPU not visible!"
    failures = 0

    def check(tag: str, ok: bool, detail: str):
        nonlocal failures
        status = "PASS" if ok else "FAIL"
        print(f"VALUE {tag} {status} {detail}", flush=True)
        if not ok:
            failures += 1

    # 1. Verify GEMM families: o_burst (G=8, G=16), roll_reg (r1/r2, sp4/sp2),
    #    ldsx_roll (sp1/sp2, r1/r2) across G=8 (TP2 O), G=10 (unequal [3,3,2,2]
    #    & [6,4] matching K=6656!), G=16 (TP1 O), and M in {1, 8, 15, 16}!
    gemm_cases = [
        # (tag, cfg_name, m, n, k, seg_parts)
        ("oburst_tp2o_m16_bn32", "o_burst_sp4_bn32_h2", 16, 128, 2048, 4),
        ("oburst_tp2o_m1_bn32", "o_burst_sp4_bn32_h2", 1, 128, 2048, 4),
        ("oburst_tp2o_m15_bn16", "o_burst_sp4_bn16_h2", 15, 128, 2048, 4),
        ("oburst_tp1o_m16_bn32", "o_burst_sp4_bn32_h2", 16, 128, 4096, 4),
        ("roll4k_tp2o_m16_bn32", "roll4k_sp4_bn32_h2", 16, 128, 2048, 4),
        ("roll4k_qkv_g10_m16_bn32", "roll4k_sp4_bn32_h0", 16, 128, 2560, 4),
        ("roll4k_qkv_g10_m1_bn32", "roll4k_sp4_bn32_h0", 1, 128, 2560, 4),
        ("roll4k_qkv_g10_m15_bn16", "roll4k_sp4_bn16_h2", 15, 128, 2560, 4),
        ("roll2k_qkv_g10_m16_bn32", "roll2k_sp4_bn32_h0", 16, 128, 2560, 4),
        ("roll2k_qkv_g10_m8_bn16", "roll2k_sp4_bn16_h2", 8, 128, 2560, 4),
        ("roll4k_qkv_g10_sp2_bn32", "roll4k_sp2_bn32_h0", 16, 128, 2560, 4),
        ("ldsx_qkv_g10_bn32_sp1_r1", "ldsx_bn32_sp1_r1_h0", 16, 128, 2560, 4),
        ("ldsx_qkv_g10_bn64_sp1_r1", "ldsx_bn64_sp1_r1_h0", 16, 128, 2560, 4),
        ("ldsx_qkv_g4_bn64_sp1_r1_s1", "ldsx_bn64_sp1_r1_h0", 16, 128, 1024, 1),
        ("ldsx_qkv_g10_bn64_sp1_r2", "ldsx_bn64_sp1_r2_h0", 16, 128, 2560, 4),
        ("ldsx_qkv_g10_bn32_sp2_r1", "ldsx_bn32_sp2_r1_h0", 16, 128, 2560, 4),
        ("ldsx_qkv_g10_bn16_sp2_r1", "ldsx_bn16_sp2_r1_h0", 15, 128, 2560, 4),
        ("ldsx_qkv_g10_bn32_sp2_r2", "ldsx_bn32_sp2_r2_h0", 16, 128, 2560, 4),
    ]
    # Cache packed weights + incumbents per (n, k) so CPU emulation runs fast
    cache_gemm = {}
    for idx, (tag, cname, m, n, k, sp_seg) in enumerate(gemm_cases):
        if (n, k) not in cache_gemm:
            qw_r, ws_r, off_r = make_weights(n, k, seed=1000 + n + k)
            qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
            cache_gemm[(n, k)] = (
                qw_r,
                ws_r,
                off_r,
                qw_p.cuda(),
                ws_p.cuda(),
                off_p.cuda(),
            )
        qw_r, ws_r, off_r, qw_p, ws_p, off_p = cache_gemm[(n, k)]
        x = make_heavy_tailed_acts(m, k, seed=2000 + idx * 17 + m).cuda()
        qx, xs, sx = k3.act_quant(x)

        # Incumbent reference: v2_reg_split split=sp_seg (exact seg_parts baseline on gfx1100!)
        cfg_v2 = xtx_v2.XtxW4a8V2Config(
            family="reg_split", rows_cap=16, tiles_m=1, waves_n=2, split=sp_seg
        )
        y_inc = xtx_v2.xtx_w4a8_v2(qx, xs, sx, qw_p, ws_p, off_p, config=cfg_v2)
        y_cand = m16v4.xtx_m16_v4_w4a8(
            qx,
            xs,
            sx,
            qw_p,
            ws_p,
            off_p,
            config=m16v4.GEMM_CONFIGS[cname],
            seg_parts=sp_seg,
        )
        torch.cuda.synchronize()
        db = diff_bytes(y_cand, y_inc)
        y_fp64 = fp64_w4a8_ref(qx, xs, sx, qw_r, ws_r, off_r)
        rl2 = rel_l2(y_cand, y_fp64)
        no_nan = bool(torch.isfinite(y_cand.cpu().float()).all().item())
        check(
            tag,
            db == 0 and rl2 < 5e-3 and no_nan,
            f"diff_bytes={db} rel_fp64={rl2:.3e} finite={no_nan}",
        )

    # 2. Cross-M row invariance (`M=1 == M=16` row 0 bit-exact for draft == AR!)
    qw_r, ws_r, off_r, qw_p, ws_p, off_p = cache_gemm[(128, 2560)]
    x16 = make_heavy_tailed_acts(16, 2560, seed=7777).cuda()
    qx16, xs16, sx16 = k3.act_quant(x16)
    qx1, xs1, sx1 = k3.act_quant(x16[:1].contiguous())
    for cname in ("roll4k_sp4_bn32_h0", "ldsx_bn32_sp2_r1_h0"):
        cfg = m16v4.GEMM_CONFIGS[cname]
        y16 = m16v4.xtx_m16_v4_w4a8(qx16, xs16, sx16, qw_p, ws_p, off_p, config=cfg)
        y1 = m16v4.xtx_m16_v4_w4a8(qx1, xs1, sx1, qw_p, ws_p, off_p, config=cfg)
        torch.cuda.synchronize()
        db = diff_bytes(y1[0], y16[0])
        check(f"cross_m_inv_{cname}", db == 0, f"diff_bytes={db}")

    # 3. Verify Fused SwiGLU + peaks + INT8 quant (`split_gu_ldsx` & `split_gu_reg`)
    #    against incumbent `gfx11_v3_w4a8_swiglu_quant` (npanel) for BOTH
    #    `parallel=False` (TP1) & `parallel=True` (TP2 with peak_gather!),
    #    BOTH `single_round=False` & `single_round=True`, AND `seg_parts=1` (prod!)
    #    and `seg_parts=4`!
    sw_n, sw_k = 1024, 1536  # half_n=512 (multiple of 256 & 64), G=6
    qw_r, ws_r, off_r = make_weights(sw_n, sw_k, seed=5555)
    qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
    qw_p, ws_p, off_p = qw_p.cuda(), ws_p.cuda(), off_p.cuda()

    def _fake_tp2_gather(local_peaks: torch.Tensor) -> torch.Tensor:
        # Compute on CPU so rocJITsu does not launch an ATen elementwise kernel
        lp_cpu = local_peaks.cpu()
        peer = lp_cpu * 1.15
        peer[0::2] *= 0.7
        return torch.cat([lp_cpu, peer], dim=-1).to(local_peaks.device)

    swiglu_cases = [
        # (tag, cfg_name, m, parallel, single_round, seg_parts)
        ("gu_reg_bn32_r2_m16_tp1", "gu_reg_bn32_r2_h2", 16, False, False, 1),
        ("gu_reg_bn32_r2_m15_tp2", "gu_reg_bn32_r2_h0", 15, True, False, 1),
        ("gu_reg_bn32_r1_m1_sr1", "gu_reg_bn32_r1_h2", 1, False, True, 1),
        ("gu_reg_bn64_r2_m16_tp1", "gu_reg_bn64_r2_h2", 16, False, False, 1),
        ("gu_reg_bn64_r1_m8_tp2", "gu_reg_bn64_r1_h0", 8, True, True, 1),
        ("gu_ldsx_bn32_r1_m16_tp1", "gu_ldsx_bn32_r1_h2", 16, False, False, 1),
        ("gu_ldsx_bn32_r2_m15_tp2", "gu_ldsx_bn32_r2_h0", 15, True, False, 1),
        ("gu_ldsx_bn64_r2_m16_tp1", "gu_ldsx_bn64_r2_h2", 16, False, False, 1),
        ("gu_ldsx_bn64_r1_m1_sr1", "gu_ldsx_bn64_r1_h0", 1, False, True, 1),
        ("gu_reg_bn32_r2_seg4", "gu_reg_bn32_r2_h0", 16, False, False, 4),
        ("gu_ldsx_bn64_r2_seg4", "gu_ldsx_bn64_r2_h0", 16, False, False, 4),
    ]
    for idx, (tag, cname, m, par, sr, sp_seg) in enumerate(swiglu_cases):
        x = make_heavy_tailed_acts(m, sw_k, seed=6000 + idx * 19 + m).cuda()
        qx, xs, sx = k3.act_quant(x)

        # Incumbent reference: gfx11_v3 npanel swiglu with matching seg_parts!
        launch_inc, _ = gfx11_v3._get_gfx11_v3_npanel_swiglu_launcher(
            sw_k, 4, sp_seg, 0, single_round=sr
        )
        half_n = sw_n // 2
        n_panels = half_n // 64
        h_inc = torch.empty((m, half_n), dtype=torch.bfloat16, device="cuda")
        pk_inc = torch.empty((m, n_panels), dtype=torch.float32, device="cuda")
        gfx11_v3._run_v3(
            ("ref_v3_sw", sw_k, sp_seg, sr),
            launch_inc,
            (
                qx.reshape(-1).view(torch.int32),
                xs.reshape(-1),
                sx.reshape(-1),
                qw_p.reshape(-1).view(torch.int32),
                ws_p.reshape(-1).view(torch.int32),
                off_p.reshape(-1).view(torch.int32),
                h_inc.reshape(-1),
                pk_inc.reshape(-1),
            ),
            (m, sw_n, n_panels, n_panels, 0, gfx11_v3._stream(qx)),
        )
        if par:
            lp_inc = gfx11_v3.gfx11_v3_reduce_row_peaks(pk_inc)
            gp_inc = _fake_tp2_gather(lp_inc).contiguous()
            rq_inc, rs_inc, rx_inc = gfx11_v3.gfx11_v3_peak_act_quant(h_inc, gp_inc)
        else:
            rq_inc, rs_inc, rx_inc = gfx11_v3.gfx11_v3_peak_act_quant(h_inc, pk_inc)

        rq_c, rs_c, rx_c = m16v4.xtx_m16_v4_swiglu_quant(
            qx,
            xs,
            sx,
            qw_p,
            ws_p,
            off_p,
            single_round=sr,
            parallel=par,
            peak_gather=_fake_tp2_gather if par else None,
            config=m16v4.SWIGLU_CONFIGS[cname],
            seg_parts=sp_seg,
        )
        torch.cuda.synchronize()
        dq = diff_bytes(rq_c, rq_inc)
        ds = diff_bytes(rs_c, rs_inc)
        dx = diff_bytes(rx_c, rx_inc)
        check(
            tag,
            dq == 0 and ds == 0 and dx == 0,
            f"diff_bytes={dq + ds + dx} (dq={dq} ds={ds} dx={dx})",
        )

    # 4. Cross-M row invariance for SwiGLU (`M=1 == M=16` row 0)
    x16s = make_heavy_tailed_acts(16, sw_k, seed=8888).cuda()
    qx16s, xs16s, sx16s = k3.act_quant(x16s)
    qx1s, xs1s, sx1s = k3.act_quant(x16s[:1].contiguous())
    for cname in ("gu_reg_bn32_r2_h2", "gu_ldsx_bn64_r2_h2"):
        cfg = m16v4.SWIGLU_CONFIGS[cname]
        q16, s16, x16_o = m16v4.xtx_m16_v4_swiglu_quant(
            qx16s, xs16s, sx16s, qw_p, ws_p, off_p, config=cfg, seg_parts=1
        )
        q1, s1, x1_o = m16v4.xtx_m16_v4_swiglu_quant(
            qx1s, xs1s, sx1s, qw_p, ws_p, off_p, config=cfg, seg_parts=1
        )
        torch.cuda.synchronize()
        dt = diff_bytes(q1[0], q16[0]) + diff_bytes(s1[0], s16[0]) + diff_bytes(x1_o[0], x16_o[0])
        check(f"swiglu_cross_m_inv_{cname}", dt == 0, f"diff_bytes={dt}")

    # 5. Zero-retrace check across repeated launches (dynamic M=1..16 -> 0 compiles!)
    c_before = m16v4.get_compile_count()
    for m_chk in (1, 7, 16):
        xr = make_heavy_tailed_acts(m_chk, sw_k, seed=9000 + m_chk).cuda()
        qxr, xsr, sxr = k3.act_quant(xr)
        m16v4.xtx_m16_v4_swiglu_quant(
            qxr, xsr, sxr, qw_p, ws_p, off_p,
            config=m16v4.SWIGLU_CONFIGS["gu_reg_bn32_r2_h2"], seg_parts=1
        )
    torch.cuda.synchronize()
    c_delta = m16v4.get_compile_count() - c_before
    check("zero_retrace_dynamic_m", c_delta == 0, f"new_compiles={c_delta}")

    # 6. Positive Value-Mutant Controls (`_mutant="drop_k_tail"` MUST trigger mismatch!)
    qw_r, ws_r, off_r, qw_p_g, ws_p_g, off_p_g = cache_gemm[(128, 2560)]
    xg = make_heavy_tailed_acts(16, 2560, seed=9100).cuda()
    qxg, xsg, sxg = k3.act_quant(xg)
    for fam_tag, cname in (
        ("mut_val_roll_reg", "roll4k_sp4_bn32_h0"),
        ("mut_val_ldsx_roll", "ldsx_bn32_sp2_r1_h0"),
    ):
        y_ok = m16v4.xtx_m16_v4_w4a8(qxg, xsg, sxg, qw_p_g, ws_p_g, off_p_g, config=m16v4.GEMM_CONFIGS[cname])
        y_bad = m16v4.xtx_m16_v4_w4a8(
            qxg, xsg, sxg, qw_p_g, ws_p_g, off_p_g,
            config=m16v4.GEMM_CONFIGS[cname], _mutant="drop_k_tail"
        )
        torch.cuda.synchronize()
        db = diff_bytes(y_ok, y_bad)
        check(fam_tag, db > 0, f"caught_mutant_diff_bytes={db}")

    for fam_tag, cname in (
        ("mut_val_gu_reg", "gu_reg_bn32_r2_h2"),
        ("mut_val_gu_ldsx", "gu_ldsx_bn64_r2_h2"),
    ):
        q_ok, _, _ = m16v4.xtx_m16_v4_swiglu_quant(
            qx16s, xs16s, sx16s, qw_p, ws_p, off_p,
            config=m16v4.SWIGLU_CONFIGS[cname], seg_parts=1
        )
        q_bad, _, _ = m16v4.xtx_m16_v4_swiglu_quant(
            qx16s, xs16s, sx16s, qw_p, ws_p, off_p,
            config=m16v4.SWIGLU_CONFIGS[cname], seg_parts=1, _mutant="drop_k_tail"
        )
        torch.cuda.synchronize()
        db = diff_bytes(q_ok, q_bad)
        check(fam_tag, db > 0, f"caught_mutant_diff_bytes={db}")

    _dump_hsacos(m16v4)
    assert failures == 0, f"{failures} verification checks failed!"


def run_mutant_race(family: str):
    k3, _, _, m16v4 = _setup_imports()
    assert torch.cuda.is_available()
    if family == "o_burst":
        n, k = 128, 2048
        qw_r, ws_r, off_r = make_weights(n, k, seed=11)
        qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
        qx, xs, sx = k3.act_quant(make_heavy_tailed_acts(16, k, seed=12).cuda())
        m16v4.xtx_m16_v4_w4a8(
            qx, xs, sx, qw_p.cuda(), ws_p.cuda(), off_p.cuda(),
            config=m16v4.GEMM_CONFIGS["o_burst_sp4_bn32_h2"], _mutant="no_lds_bar"
        )
    elif family == "roll_reg":
        n, k = 128, 2560
        qw_r, ws_r, off_r = make_weights(n, k, seed=13)
        qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
        qx, xs, sx = k3.act_quant(make_heavy_tailed_acts(16, k, seed=14).cuda())
        m16v4.xtx_m16_v4_w4a8(
            qx, xs, sx, qw_p.cuda(), ws_p.cuda(), off_p.cuda(),
            config=m16v4.GEMM_CONFIGS["roll4k_sp4_bn32_h0"], _mutant="no_lds_bar"
        )
    elif family == "ldsx_roll":
        n, k = 128, 2560
        qw_r, ws_r, off_r = make_weights(n, k, seed=15)
        qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
        qx, xs, sx = k3.act_quant(make_heavy_tailed_acts(16, k, seed=16).cuda())
        m16v4.xtx_m16_v4_w4a8(
            qx, xs, sx, qw_p.cuda(), ws_p.cuda(), off_p.cuda(),
            config=m16v4.GEMM_CONFIGS["ldsx_bn32_sp2_r1_h0"], _mutant="no_lds_bar"
        )
    elif family == "split_gu_ldsx":
        n, k = 512, 1024
        qw_r, ws_r, off_r = make_weights(n, k, seed=17)
        qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
        qx, xs, sx = k3.act_quant(make_heavy_tailed_acts(16, k, seed=18).cuda())
        m16v4.xtx_m16_v4_swiglu_peaks(
            qx, xs, sx, qw_p.cuda(), ws_p.cuda(), off_p.cuda(),
            config=m16v4.SWIGLU_CONFIGS["gu_ldsx_bn64_r2_h2"], seg_parts=1, _mutant="no_lds_bar"
        )
    elif family == "split_gu_reg":
        n, k = 512, 1024
        qw_r, ws_r, off_r = make_weights(n, k, seed=19)
        qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
        qx, xs, sx = k3.act_quant(make_heavy_tailed_acts(16, k, seed=20).cuda())
        m16v4.xtx_m16_v4_swiglu_peaks(
            qx, xs, sx, qw_p.cuda(), ws_p.cuda(), off_p.cuda(),
            config=m16v4.SWIGLU_CONFIGS["gu_reg_bn32_r2_h2"], seg_parts=1, _mutant="no_lds_bar"
        )
    else:
        raise ValueError(f"Unknown family: {family}")
    torch.cuda.synchronize()
    _dump_hsacos(m16v4)
    print(f"MUTANT_RACE_EXECUTED {family}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("verify", "mutant-race"), default="verify")
    p.add_argument(
        "--family",
        choices=("o_burst", "roll_reg", "ldsx_roll", "split_gu_ldsx", "split_gu_reg"),
        default="roll_reg",
    )
    args = p.parse_args()
    if args.mode == "verify":
        run_verify()
    else:
        run_mutant_race(args.family)


if __name__ == "__main__":
    main()
