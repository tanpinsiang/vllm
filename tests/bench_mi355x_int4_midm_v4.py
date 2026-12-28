#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU Verification (ISA Audit + rj_waitcheck + rocJITsu race/strict + Mutants)
and 60-second MI355X Silicon Benchmark for `MIDM_V4` (`u4d9` & `i8d9` + Lock-Free
256-CU Persistent Stream-K) vs `rc1-train8` `MIDM_V3` production baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx950")
WT = Path(__file__).resolve().parents[1]


def _ensure_vllm_stubs() -> None:
    """Allow importing FlyDSL kernel modules in minimal CPU rocJITsu venv."""
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    try:
        import vllm.envs  # noqa: F401
        return
    except Exception:
        pass
    for modname, subpath in [
        ("vllm", "vllm"),
        ("vllm.models", "vllm/models"),
        ("vllm.models.muse_glimmer", "vllm/models/muse_glimmer"),
        ("vllm.models.muse_glimmer.amd", "vllm/models/muse_glimmer/amd"),
        ("vllm.v1", "vllm/v1"),
        ("vllm.v1.attention", "vllm/v1/attention"),
        ("vllm.v1.attention.ops", "vllm/v1/attention/ops"),
    ]:
        if modname not in sys.modules:
            m = types.ModuleType(modname)
            m.__path__ = [str(WT / subpath)]
            sys.modules[modname] = m
    if "vllm.envs" not in sys.modules:
        em = types.ModuleType("vllm.envs")
        em.VLLM_ROCM_GLIMMER_KERNARG_PRELOAD = False
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3 = False
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC = ""
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4 = False
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4_SPEC = ""
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2 = False
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC = ""
        sys.modules["vllm.envs"] = em
    if "vllm.v1.attention.ops.flydsl_kernels" not in sys.modules:
        fk = types.ModuleType("vllm.v1.attention.ops.flydsl_kernels")
        import flydsl.compiler as flyc
        import flydsl.expr as fx

        _cache: dict[int, object] = {}

        def _run_compiled(launcher, *args):
            *kargs, stream_obj = args
            stream = stream_obj.cuda_stream if hasattr(stream_obj, "cuda_stream") else int(stream_obj)
            key = id(launcher)
            ce = _cache.get(key)
            if ce is None:
                ce = flyc.compile(launcher, *kargs, fx.Stream(stream))
                _cache[key] = ce
            ce(*kargs, fx.Stream(stream))

        fk._run_compiled = _run_compiled
        fk._cache = _cache
        sys.modules["vllm.v1.attention.ops.flydsl_kernels"] = fk


def _find_tool(name: str, env_key: str) -> str:
    if os.environ.get(env_key):
        return os.environ[env_key]
    w = os.environ.get("ROCJITSU_WORK", "")
    cands = {
        "llvm-objdump": [
            f"{w}/venv/lib/python3.14/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-objdump",
            "/opt/rocm/llvm/bin/llvm-objdump",
        ],
        "llvm-readelf": [
            f"{w}/venv/lib/python3.14/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-readelf",
            "/opt/rocm/llvm/bin/llvm-readelf",
        ],
        "rj_waitcheck": [
            f"{w}/build/tools/rj_waitcheck",
        ],
    }
    for p in cands.get(name, []):
        if os.path.exists(p):
            return p
    return name


def _pack_w4a8_cpu(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor):
    """Exact CPU replica of `int4_gfx950.pack()`."""
    n, half = qw.shape
    k = half * 2
    g = k // 256
    out = torch.empty_like(qw)
    for i in range(0, n, 4096):
        q = qw[i : i + 4096]
        b = q.reshape(-1, 4)
        lo, hi = b & 15, b >> 4
        first = torch.stack((lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]), 1)
        second = torch.stack((lo[:, 2], hi[:, 2], lo[:, 3], hi[:, 3]), 1)
        b = (first | (second << 4)).view(-1, 32, k // 64, 2, 2, 8)
        out[i : i + 4096] = b.permute(0, 2, 4, 1, 3, 5).reshape(q.shape)
    pair = torch.stack((ws, off), -1).view(n // 32, 32, g, 2)
    pair = pair.transpose(1, 2).contiguous().view(n, g, 2)
    return out, pair


def _act_quant_tiled_ref(x: torch.Tensor):
    """Exact tiled INT8 activation quantization matching `int4_gfx950.act_quant`."""
    m, k = x.shape
    g = k // 256
    xf = x.float()
    xs = xf.abs().amax(dim=-1) / 127.0
    xs = torch.where(xs == 0, torch.ones_like(xs), xs)
    q_rm = torch.clamp(torch.round(xf / xs[:, None]), -127, 127).to(torch.int8)
    s_rm = q_rm.view(m, g, 256).to(torch.int32).sum(dim=-1)

    qx_tiles, sx_tiles = [], []
    for t in q_rm.split(32):
        r = t.shape[0]
        qx_tiles.append(t.view(r, k // 16, 16).transpose(0, 1).contiguous().view(r, k))
    for t in s_rm.split(32):
        r = t.shape[0]
        sx_tiles.append(t.t().contiguous().to(torch.float32).view(torch.int32).view(r, g))
    return torch.cat(qx_tiles, dim=0), xs, torch.cat(sx_tiles, dim=0), q_rm, s_rm


def _w4a8_ref_fp64(q_rm: torch.Tensor, xs: torch.Tensor, s_rm: torch.Tensor, qw_u8: torch.Tensor, ws: torch.Tensor, off: torch.Tensor):
    """FP64 exact Official INT4 W4A8 reference."""
    m, k = q_rm.shape
    n = ws.shape[0]
    g = k // 256
    lo = (qw_u8 & 0x0F).to(torch.int32)
    hi = (qw_u8 >> 4).to(torch.int32)
    w_u4 = torch.stack((lo, hi), dim=-1).view(n, k).double()
    a_d = q_rm.double()
    s_d = s_rm.double()
    ws_d = ws.double()
    off_d = off.double()
    acc = torch.zeros((m, n), dtype=torch.float64, device=q_rm.device)
    for gi in range(g):
        dot = a_d[:, gi * 256 : (gi + 1) * 256] @ w_u4[:, gi * 256 : (gi + 1) * 256].t()
        acc += (dot + s_d[:, gi : gi + 1] * off_d[:, gi : gi + 1].t()) * ws_d[:, gi : gi + 1].t()
    return (acc * xs[:, None].double()).to(torch.bfloat16)


def _swiglu_ref_from_gu(gu_bf16: torch.Tensor):
    """Exact BF16 SwiGLU reference matching `silu_bf16_table(gate_bf16) * up_bf16`."""
    nh = gu_bf16.shape[1] // 2
    g = gu_bf16[:, :nh].float()
    u = gu_bf16[:, nh:].float()
    s = F.silu(g).to(torch.bfloat16).float()
    return (s * u).to(torch.bfloat16)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    ad, bd = a.double(), b.double()
    return float((ad - bd).norm().item() / (bd.norm().item() + 1e-12))


def _analyze_hsaco(hsaco_bytes: bytes, name: str, objdump: str, readelf: str, waitcheck: str, tmpdir: str):
    path = os.path.join(tmpdir, f"{name}.hsaco")
    with open(path, "wb") as fp:
        fp.write(hsaco_bytes)
    dis = subprocess.check_output([objdump, "-d", "--mcpu=gfx950", path], text=True)
    notes = subprocess.check_output([readelf, "--notes", path], text=True)

    vgpr = sgpr = agpr = priv = lds = v_sp = s_sp = preload_hdr = 0
    for line in notes.splitlines():
        s = line.strip()
        if s.startswith(".vgpr_count:"):
            vgpr = int(s.split(":")[-1].strip())
        elif s.startswith(".sgpr_count:"):
            sgpr = int(s.split(":")[-1].strip())
        elif s.startswith(".agpr_count:"):
            agpr = int(s.split(":")[-1].strip())
        elif s.startswith(".private_segment_fixed_size:"):
            priv = int(s.split(":")[-1].strip())
        elif s.startswith(".group_segment_fixed_size:"):
            lds = int(s.split(":")[-1].strip())
        elif s.startswith(".vgpr_spill_count:"):
            v_sp = int(s.split(":")[-1].strip())
        elif s.startswith(".sgpr_spill_count:"):
            s_sp = int(s.split(":")[-1].strip())
        elif s.startswith(".kernarg_preload_length:"):
            preload_hdr = int(s.split(":")[-1].strip())
    if preload_hdr == 0 and re.search(r"\bs_branch\s+\d+\b[^\n]*\+0x100>", dis):
        preload_hdr = 16

    spills = v_sp + s_sp + len(re.findall(r"\b(?:scratch_load|scratch_store)\b", dis))
    pk_bad = len(re.findall(r"v_pk_(?:add|mul|fma)_f32[^\n]*op_sel:\[(?:0,1|1,0)\]", dis))
    pk_opsel = len(re.findall(r"v_pk_(?:add|mul|fma)_f32[^\n]*op_sel:", dis))
    pk_total = len(re.findall(r"v_pk_(?:add|mul|fma)_f32", dis))
    mfma_i8 = len(re.findall(r"v_mfma_i32_16x16x64_i8", dis))
    mfma_bf16 = len(re.findall(r"v_mfma_f32_16x16x32_bf16", dis))
    acc_rd = len(re.findall(r"v_accvgpr_read_b32", dis))

    wc = subprocess.run(
        [waitcheck, "--target", "gfx950", "--exhaustive", path],
        capture_output=True,
        text=True,
    )
    wc_ok = wc.returncode == 0 and "diagnostics=0" in (wc.stdout + wc.stderr)
    return {
        "name": name,
        "vgpr": vgpr,
        "sgpr": sgpr,
        "agpr": agpr,
        "lds": lds,
        "priv": priv,
        "spills": spills,
        "v_sp": v_sp,
        "s_sp": s_sp,
        "acc_rd": acc_rd,
        "pk_bad": pk_bad,
        "pk_opsel": pk_opsel,
        "pk_total": pk_total,
        "mfma_i8": mfma_i8,
        "mfma_bf16": mfma_bf16,
        "preload": preload_hdr,
        "wc_ok": wc_ok,
        "wc_out": (wc.stdout + wc.stderr).strip(),
        "path": path,
    }


def run_isa_audit():
    import flydsl.compiler as flyc
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
        V4_FUSED_SWIGLU_TILES,
        V4_STANDALONE_TILES,
        V4GemmConfig,
        V4SwigluConfig,
        build_v4_gemm_8w_16t,
        build_v4_swiglu_8w_16t,
    )

    objdump = _find_tool("llvm-objdump", "LLVM_OBJDUMP")
    readelf = _find_tool("llvm-readelf", "LLVM_READELF")
    waitcheck = _find_tool("rj_waitcheck", "RJ_WAITCHECK")
    fails = 0
    total = 0
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        # 1. All 8 fused SwiGLU tiles at K=6656
        for tname, (b_mode, bm, bn_half, mw, nw, streamk, gm) in V4_FUSED_SWIGLU_TILES.items():
            cfg = V4SwigluConfig(
                k=6656, bm=bm, bn_half=bn_half, mw=mw, nw=nw, b_mode=b_mode, streamk=streamk, gm=gm
            )
            fn = build_v4_swiglu_8w_16t(cfg, preload=True)
            c = flyc.compile(fn, *(0,) * 18, None)
            data = next(iter(c.binaries().values()))
            st = _analyze_hsaco(data, f"gu_{tname}", objdump, readelf, waitcheck, td)
            total += 1
            ok = (
                st["spills"] == 0
                and st["priv"] == 0
                and st["agpr"] == 0
                and st["acc_rd"] == 0
                and 0 < st["vgpr"] <= 256
                and st["lds"] <= 163840
                and st["pk_bad"] == 0
                and st["pk_opsel"] == 0
                and st["wc_ok"]
                and st["mfma_i8"] > 0
                and st["mfma_bf16"] > 0
            )
            if not ok:
                fails += 1
            print(
                f"ISA {'PASS' if ok else 'FAIL'} gu/{tname:26s} "
                f"v={st['vgpr']:3d} s={st['sgpr']:3d} a={st['agpr']} lds={st['lds']//1024:3d}K "
                f"sp={st['v_sp']}/{st['s_sp']} priv={st['priv']} accrd={st['acc_rd']} "
                f"pk={st['pk_total']} bad={st['pk_bad']}/{st['pk_opsel']} pl={st['preload']} wc={int(st['wc_ok'])}"
            )
            if not st["wc_ok"]:
                print("  WC:", st["wc_out"])

        # 2. All 16 standalone tiles at K=19968 (dn) + key Stream-K at K=6656 (qkv) & K=4096 (o)
        gemm_cases = []
        for tname, spec in V4_STANDALONE_TILES.items():
            gemm_cases.append((19968, "dn", tname, spec))
        for tname in ("128x256_2x4w_u4d9_sk256", "256x128_4x2w_u4d9_sk256", "128x256_2x4w_i8d9_sk256"):
            gemm_cases.append((6656, "qkv", tname, V4_STANDALONE_TILES[tname]))
            gemm_cases.append((4096, "o", tname, V4_STANDALONE_TILES[tname]))

        first_hsaco_path = None
        for k, proj, tname, (b_mode, bm, bn, mw, nw, sk, streamk, gm) in gemm_cases:
            cfg = V4GemmConfig(
                k=k, bm=bm, bn=bn, mw=mw, nw=nw, b_mode=b_mode, sk=sk, streamk=streamk, gm=gm
            )
            fn = build_v4_gemm_8w_16t(cfg, preload=True)
            c = flyc.compile(fn, *(0,) * 18, None)
            data = next(iter(c.binaries().values()))
            st = _analyze_hsaco(data, f"{proj}_{tname}", objdump, readelf, waitcheck, td)
            if first_hsaco_path is None:
                first_hsaco_path = st["path"]
            total += 1
            ok = (
                st["spills"] == 0
                and st["priv"] == 0
                and st["agpr"] == 0
                and st["acc_rd"] == 0
                and 0 < st["vgpr"] <= 256
                and st["lds"] <= 163840
                and st["pk_bad"] == 0
                and st["pk_opsel"] == 0
                and st["wc_ok"]
                and st["mfma_i8"] > 0
                and st["mfma_bf16"] > 0
            )
            if not ok:
                fails += 1
            print(
                f"ISA {'PASS' if ok else 'FAIL'} {proj}/{tname:25s} "
                f"v={st['vgpr']:3d} s={st['sgpr']:3d} a={st['agpr']} lds={st['lds']//1024:3d}K "
                f"sp={st['v_sp']}/{st['s_sp']} priv={st['priv']} accrd={st['acc_rd']} "
                f"pk={st['pk_total']} bad={st['pk_bad']}/{st['pk_opsel']} pl={st['preload']} wc={int(st['wc_ok'])}"
            )
            if not st["wc_ok"]:
                print("  WC:", st["wc_out"])

        # 3. Positive control for rj_waitcheck: patch an `s_waitcnt lgkmcnt(0)` -> `s_nop 0`
        raw = bytearray(Path(first_hsaco_path).read_bytes())
        # s_waitcnt lgkmcnt(0) = 0xBF8CC07F little-endian: 7F C0 8C BF; s_nop 0 = 00 00 80 BF
        pat = bytes([0x7F, 0xC0, 0x8C, 0xBF])
        idx = raw.find(pat)
        assert idx >= 0, "Could not find s_waitcnt lgkmcnt(0) for waitcheck positive control!"
        mut_path = os.path.join(td, "mut_waitcheck.hsaco")
        raw[idx : idx + 4] = bytes([0x00, 0x00, 0x80, 0xBF])
        Path(mut_path).write_bytes(bytes(raw))
        wc_m = subprocess.run(
            [waitcheck, "--target", "gfx950", "--exhaustive", mut_path],
            capture_output=True,
            text=True,
        )
        mut_caught = wc_m.returncode != 0 or ("diagnostics=0" not in (wc_m.stdout + wc_m.stderr))
        print(f"WAITCHECK_MUTANT {'PASS' if mut_caught else 'FAIL'} rc={wc_m.returncode}")
        if not mut_caught:
            fails += 1

    print(f"\nISA_AUDIT_SUMMARY total={total} fails={fails}")
    sys.exit(0 if fails == 0 else 1)


def run_cpu_verify():
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
        get_streamk_workspace,
        int4_midm_v4_fused_swiglu_quant,
        int4_midm_v4_w4a8,
    )

    device = torch.device("cuda")
    torch.manual_seed(1234)
    fails = 0
    checks = 0

    def check_gemm(tag, tile_name, m, n, k, *, max_ctas=6, skewed=False, wrong_offset=False):
        nonlocal fails, checks
        checks += 1
        g = k // 256
        if skewed:
            g_in = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 2.0 + 0.5
            u_in = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 1.5 + 0.3
            x = (F.silu(g_in.float()) * u_in.float()).to(torch.bfloat16)
        else:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
            x[:, ::31] *= 7.0
        qx, xs, sx, q_rm, s_rm = _act_quant_tiled_ref(x)
        qw_u8 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)
        ws_raw = (torch.rand(n, g, device=device) * 0.04 + 0.005).to(torch.float16)
        off_raw = (-7.5 + torch.randn(n, g, device=device) * 0.4).to(torch.float16)
        qw_pk, ws_pk = _pack_w4a8_cpu(qw_u8.cpu(), ws_raw.cpu(), off_raw.cpu())
        qw_pk, ws_pk = qw_pk.to(device), ws_pk.to(device)
        ref = _w4a8_ref_fp64(q_rm.cpu(), xs.cpu(), s_rm.cpu(), qw_u8.cpu(), ws_raw.cpu(), off_raw.cpu()).to(device)

        y1 = int4_midm_v4_w4a8(
            qx, xs, sx, qw_pk, ws_pk, tile_name=tile_name, preload=True,
            wrong_offset=wrong_offset, max_ctas=max_ctas,
        )
        torch.cuda.synchronize()
        rl2 = _rel_l2(y1, ref)
        nan_inf = int(torch.isnan(y1).sum().item() + torch.isinf(y1).sum().item())

        # Second back-to-back launch verifies Stream-K flags self-reset + bit-exact determinism!
        rep_diff = 0
        flag_nz = 0
        if not wrong_offset:
            y2 = int4_midm_v4_w4a8(
                qx, xs, sx, qw_pk, ws_pk, tile_name=tile_name, preload=True, max_ctas=max_ctas
            )
            torch.cuda.synchronize()
            rep_diff = int((y1.view(torch.uint8) != y2.view(torch.uint8)).sum().item())
            if "sk256" in tile_name:
                _, flags = get_streamk_workspace(device)
                flag_nz = int(flags.abs().sum().item())

        if wrong_offset:
            ok = rl2 > 1e-2
            print(f"VALUE_MUTANT {tag} {'PASS' if ok else 'FAIL'} rl2={rl2:.3e} (expected >1e-2)")
        else:
            ok = (nan_inf == 0) and (rl2 <= 5e-4) and (rep_diff == 0) and (flag_nz == 0)
            print(
                f"VALUE {tag} {'PASS' if ok else 'FAIL'} tile={tile_name} "
                f"shape=({m},{n},{k}) C={max_ctas} rl2={rl2:.3e} rep_diff={rep_diff} flag_nz={flag_nz}"
            )
        if not ok:
            fails += 1

    def check_swiglu(tag, tile_name, m, n_half, k, *, max_ctas=6, drop_silu=False, force_0x40be=False):
        nonlocal fails, checks
        checks += 1
        n_tot = 2 * n_half
        g = k // 256
        x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
        x[:, ::29] *= 6.0
        qx, xs, sx, q_rm, s_rm = _act_quant_tiled_ref(x)
        qw_u8 = torch.randint(0, 256, (n_tot, k // 2), dtype=torch.uint8, device=device)
        ws_raw = (torch.rand(n_tot, g, device=device) * 0.04 + 0.005).to(torch.float16)
        off_raw = (-7.5 + torch.randn(n_tot, g, device=device) * 0.4).to(torch.float16)
        if force_0x40be:
            # Make gate outputs sweep around 5.9375 (0x40be) to stress NR-refined SiLU!
            ws_raw[:n_half] *= 4.0
        qw_pk, ws_pk = _pack_w4a8_cpu(qw_u8.cpu(), ws_raw.cpu(), off_raw.cpu())
        qw_pk, ws_pk = qw_pk.to(device), ws_pk.to(device)
        gu_ref = _w4a8_ref_fp64(q_rm.cpu(), xs.cpu(), s_rm.cpu(), qw_u8.cpu(), ws_raw.cpu(), off_raw.cpu())
        h_ref = _swiglu_ref_from_gu(gu_ref)
        qx_ref, xs_ref, sx_ref, _, _ = _act_quant_tiled_ref(h_ref)
        # Dequantize both (qx, xs) back to FP32 for robust comparison
        h_ref_q = (qx_ref.float() * xs_ref[:, None]).to(device)

        qx1, xs1, sx1 = int4_midm_v4_fused_swiglu_quant(
            qx, xs, sx, qw_pk, ws_pk, tile_name=tile_name, preload=True,
            drop_silu=drop_silu, max_ctas=max_ctas,
        )
        torch.cuda.synchronize()
        # Un-tile qx1 back to compare against qx_ref (both in identical tiled layout!)
        h_got_q = qx1.float() * xs1[:, None]
        rl2 = _rel_l2(h_got_q, h_ref_q)
        rl2_xs = _rel_l2(xs1, xs_ref.to(device))
        nan_inf = int(torch.isnan(xs1).sum().item() + torch.isinf(xs1).sum().item())

        rep_diff = 0
        flag_nz = 0
        if not drop_silu:
            qx2, xs2, sx2 = int4_midm_v4_fused_swiglu_quant(
                qx, xs, sx, qw_pk, ws_pk, tile_name=tile_name, preload=True, max_ctas=max_ctas
            )
            torch.cuda.synchronize()
            rep_diff = int(
                (qx1.view(torch.uint8) != qx2.view(torch.uint8)).sum().item()
                + (xs1.view(torch.uint8) != xs2.view(torch.uint8)).sum().item()
                + (sx1.view(torch.uint8) != sx2.view(torch.uint8)).sum().item()
            )
            if "sk256" in tile_name:
                _, flags = get_streamk_workspace(device)
                flag_nz = int(flags.abs().sum().item())

        if drop_silu:
            ok = rl2 > 5e-2
            print(f"VALUE_MUTANT {tag} {'PASS' if ok else 'FAIL'} rl2={rl2:.3e} (expected >5e-2)")
        else:
            ok = (nan_inf == 0) and (rl2 <= 5e-3) and (rl2_xs <= 5e-4) and (rep_diff == 0) and (flag_nz == 0)
            print(
                f"VALUE {tag} {'PASS' if ok else 'FAIL'} tile={tile_name} "
                f"shape=({m},{n_half},{k}) C={max_ctas} rl2_q={rl2:.3e} rl2_xs={rl2_xs:.3e} "
                f"rep_diff={rep_diff} flag_nz={flag_nz}"
            )
        if not ok:
            fails += 1

    # --- Standard GEMM (u4d9 & i8d9, both 128x256 & 256x128, sk=1 & sk=2, ragged M & N-tail!) ---
    check_gemm("gemm_u4_128x256_sk1", "128x256_2x4w_u4d9_sk1", 128, 256, 1024, skewed=True)
    check_gemm("gemm_u4_256x128_sk1", "256x128_4x2w_u4d9_sk1", 224, 256, 1024, skewed=True)
    check_gemm("gemm_i8_128x256_sk1", "128x256_2x4w_i8d9_sk1", 128, 256, 1024, skewed=True)
    check_gemm("gemm_i8_256x128_sk1", "256x128_4x2w_i8d9_sk1", 224, 256, 1024, skewed=True)
    check_gemm("gemm_u4_128x256_sk2", "128x256_2x4w_u4d9_sk2", 128, 256, 1024, skewed=True)
    check_gemm("gemm_i8_256x128_sk2", "256x128_4x2w_i8d9_sk2", 128, 128, 1024, skewed=True)
    # N-tail test (N=320 with BN=256 -> 64-col tail like lm_head!)
    check_gemm("gemm_u4_ntail", "128x256_2x4w_u4d9_sk1", 128, 320, 1024)

    # --- Lock-Free Persistent Stream-K GEMM (DP + multi-WG split S_t=2,3 + multi-slice!) ---
    # M=256, N=512 -> 2x2=4 tiles, K=1536 -> Gu=3; C=6 -> dp=0, sk=4, u/wg=2, S_t=2!
    check_gemm("sk_gemm_u4_128x256_s2", "128x256_2x4w_u4d9_sk256", 256, 512, 1536, max_ctas=6, skewed=True)
    check_gemm("sk_gemm_i8_128x256_s2", "128x256_2x4w_i8d9_sk256", 256, 512, 1536, max_ctas=6, skewed=True)
    # Hybrid DP + SK: T=7 tiles (M=128, N=896 w/ BN=128), Gu=3, C=4 -> dp=4, sk=3, u/wg=2..3!
    check_gemm("sk_gemm_u4_256x128_dp_sk", "256x128_4x2w_u4d9_sk256", 224, 896, 1536, max_ctas=4, skewed=True)
    check_gemm("sk_gemm_i8_256x128_dp_sk", "256x128_4x2w_i8d9_sk256", 224, 896, 1536, max_ctas=4, skewed=True)
    # 3-way split + XCD swizzle multiple of 8 (C=8, T=3, Gu=4 -> 12/8=1..2, S_t=3!)
    check_gemm("sk_gemm_u4_c8_s3", "128x256_2x4w_u4d9_sk256", 128, 768, 2048, max_ctas=8, skewed=True)

    # --- Fused SwiGLU (u4d9 & i8d9, 128x128h & 256x64h, Standard + Stream-K!) ---
    check_swiglu("gu_u4_128x128h", "128x128h_2x4w_u4d9", 128, 256, 1024, force_0x40be=True)
    check_swiglu("gu_u4_256x64h", "256x64h_4x2w_u4d9", 224, 256, 1024, force_0x40be=True)
    check_swiglu("gu_i8_128x128h", "128x128h_2x4w_i8d9", 128, 256, 1024, force_0x40be=True)
    check_swiglu("gu_i8_256x64h", "256x64h_4x2w_i8d9", 224, 256, 1024, force_0x40be=True)
    # Stream-K SwiGLU (Hybrid DP + SK!)
    check_swiglu("sk_gu_u4_128x128h_dp_sk", "128x128h_2x4w_u4d9_sk256", 256, 512, 1536, max_ctas=6)
    check_swiglu("sk_gu_i8_128x128h_dp_sk", "128x128h_2x4w_i8d9_sk256", 256, 512, 1536, max_ctas=6)
    check_swiglu("sk_gu_u4_256x64h_dp_sk", "256x64h_4x2w_u4d9_sk256", 224, 512, 1536, max_ctas=5)
    check_swiglu("sk_gu_i8_256x64h_dp_sk", "256x64h_4x2w_i8d9_sk256", 224, 512, 1536, max_ctas=5)

    # --- Exact K=6656, M=224 (exact mi-g3-18 production K & ragged M!) ---
    check_swiglu("gu_k6656_m224_u4", "128x128h_2x4w_u4d9", 224, 256, 6656)
    check_swiglu("gu_k6656_m224_u4_sk", "128x128h_2x4w_u4d9_sk256", 224, 256, 6656, max_ctas=6)
    check_swiglu("gu_k6656_m224_i8", "256x64h_4x2w_i8d9", 224, 256, 6656)
    check_swiglu("gu_k6656_m224_i8_sk", "256x64h_4x2w_i8d9_sk256", 224, 256, 6656, max_ctas=6)
    check_gemm("gemm_k6656_m224_u4_sk", "128x256_2x4w_u4d9_sk256", 224, 512, 6656, max_ctas=6)
    check_gemm("gemm_k6656_m224_i8_sk", "256x128_4x2w_i8d9_sk256", 224, 512, 6656, max_ctas=6)

    # --- Positive Value Mutants ---
    check_gemm("mut_wrong_offset_u4", "128x256_2x4w_u4d9_sk1", 128, 256, 1024, wrong_offset=True)
    check_gemm("mut_wrong_offset_i8", "256x128_4x2w_i8d9_sk256", 128, 256, 1024, max_ctas=4, wrong_offset=True)
    check_swiglu("mut_drop_silu_u4", "128x128h_2x4w_u4d9_sk256", 128, 256, 1024, max_ctas=4, drop_silu=True)
    check_swiglu("mut_drop_silu_i8", "256x64h_4x2w_i8d9_sk256", 128, 256, 1024, max_ctas=4, drop_silu=True)

    print(f"\nCPU_VERIFY_SUMMARY checks={checks} fails={fails}")
    sys.exit(0 if fails == 0 else 1)


def run_race_mutant(which: str):
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
        int4_midm_v4_fused_swiglu_quant,
        int4_midm_v4_w4a8,
    )

    device = torch.device("cuda")
    m, k = 128, 1024
    qx = torch.ones((m, k), dtype=torch.int8, device=device)
    xs = torch.ones((m,), dtype=torch.float32, device=device)
    sx = torch.ones((m, k // 256), dtype=torch.int32, device=device)
    if which.startswith("gu_"):
        n_half = 256
        qw = torch.ones((2 * n_half, k // 2), dtype=torch.uint8, device=device)
        ws = torch.ones((2 * n_half, k // 256, 2), dtype=torch.float16, device=device)
        tmap = {
            "gu_u4": "128x128h_2x4w_u4d9",
            "gu_i8": "128x128h_2x4w_i8d9",
            "gu_u4_sk": "128x128h_2x4w_u4d9_sk256",
            "gu_i8_sk": "256x64h_4x2w_i8d9_sk256",
        }
        int4_midm_v4_fused_swiglu_quant(
            qx, xs, sx, qw, ws, tile_name=tmap[which], preload=True, inject_race=True, max_ctas=4
        )
    else:
        n = 256
        qw = torch.ones((n, k // 2), dtype=torch.uint8, device=device)
        ws = torch.ones((n, k // 256, 2), dtype=torch.float16, device=device)
        tmap = {
            "gemm_u4": "128x256_2x4w_u4d9_sk1",
            "gemm_i8": "128x256_2x4w_i8d9_sk1",
            "gemm_u4_sk": "128x256_2x4w_u4d9_sk256",
            "gemm_i8_sk": "256x128_4x2w_i8d9_sk256",
        }
        int4_midm_v4_w4a8(
            qx, xs, sx, qw, ws, tile_name=tmap[which], preload=True, inject_race=True, max_ctas=4
        )
    torch.cuda.synchronize()
    print(f"RACE_MUTANT_DONE {which}")


def run_silicon_bench(out_json: str | None, ms_list: list[int], reps: int):
    import flydsl.compiler as flyc
    from vllm.models.muse_glimmer.amd.int4_gfx950 import act_quant, pack
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
        get_c_bf16x2,
        get_centered_i8_single,
    )
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_i8_v3_flydsl import (
        int4_midm_i8_v3_fused_swiglu_quant,
        int4_midm_i8_v3_w4a8,
        select_v3_fused_swiglu_tile,
        select_v3_gemm_tile,
    )
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
        V4_FUSED_SWIGLU_TILES,
        V4_STANDALONE_TILES,
        get_c_u4_bf16x2,
        get_streamk_workspace,
        int4_midm_v4_fused_swiglu_quant,
        int4_midm_v4_w4a8,
    )

    device = torch.device("cuda")
    torch.manual_seed(2026)

    # Track FlyDSL compile counts to enforce 0 late JIT during timed replay!
    orig_compile = flyc.compile
    compile_calls = [0]

    def _wrapped_compile(*a, **kw):
        compile_calls[0] += 1
        return orig_compile(*a, **kw)

    flyc.compile = _wrapped_compile

    # Production `rc1-train8` `MIDM_V3` baseline pins (from `mi-g4-63` / `presets.py`)
    v3_prod_pins = {
        ("gu", 224): "96x128h_1x4w_u4",
        ("gu", 256): "96x128h_1x4w_u4",
        ("gu", 384): "64x128h_1x4w_u4",
        ("gu", 512): "64x128h_1x4w_u4",
        ("gu", 640): "96x128h_1x4w_u4",
        ("gu", 1024): "64x128h_1x4w_u4",
        ("dn", 224): "64x128_1x4w_u4_sk3",
        ("dn", 256): "96x128_1x4w_u4_sk3",
        ("dn", 384): "128x128_1x4w_u4_sk3",
        ("dn", 512): "128x128_1x4w_u4_sk2",
        ("dn", 640): "96x128_1x4w_u4_sk2",
        ("dn", 1024): "128x128_1x4w_u4_sk1",
        ("qkv", 224): "64x128_1x4w_u4_sk2",
        ("qkv", 256): "64x128_1x4w_u4_sk2",
        ("qkv", 384): "64x128_1x4w_u4_sk1",
        ("qkv", 512): "64x128_1x4w_u4_sk1",
        ("qkv", 640): "64x128_1x4w_u4_sk1",
        ("qkv", 1024): "64x128_1x4w_u4_sk1",
        ("o", 224): "64x128_1x4w_u4_sk1",
        ("o", 256): "64x128_1x4w_u4_sk1",
        ("o", 384): "64x128_1x4w_u4_sk1",
        ("o", 512): "64x128_1x4w_u4_sk1",
        ("o", 640): "64x128_1x4w_u4_sk1",
        ("o", 1024): "64x128_1x4w_u4_sk1",
    }

    shapes = [
        ("gu", 39936, 6656, 52),
        ("dn", 6656, 19968, 52),
        ("qkv", 8704, 6656, 52),
        ("o", 6656, 4096, 52),
    ]

    def _time_3slot_graph(fns, warmup=3, iters=reps):
        """3-slot cold-L2 HIP-graph replay (identical methodology to mi-g4-63 / mi-g1-19)."""
        # Warmup outside graph
        for _ in range(warmup):
            for fn in fns:
                fn()
        torch.cuda.synchronize()
        c_before = compile_calls[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for fn in fns:
                fn()
        torch.cuda.synchronize()
        # 20-replay determinism check on first slot is run separately; here time `iters` replays
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        # Warmup graph
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s_ev.record()
            g.replay()
            e_ev.record()
            torch.cuda.synchronize()
            times.append(s_ev.elapsed_time(e_ev) * 1000.0 / len(fns))
        times.sort()
        late = compile_calls[0] - c_before
        return times[len(times) // 2], late

    all_rows = []
    parity_failures = 0
    graph_diff_failures = 0
    late_jit_total = 0

    for proj, n, k, layers in shapes:
        print(f"\n================ {proj.upper()} (N={n}, K={k}, {layers}L) ================")
        g_dim = k // 256
        # Build 3 cold-L2 weight slots!
        slots = []
        for si in range(3):
            qw_raw = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)
            ws_raw = (torch.rand(n, g_dim, device=device) * 0.04 + 0.005).to(torch.float16)
            off_raw = (-7.5 + torch.randn(n, g_dim, device=device) * 0.4).to(torch.float16)
            qw_pk, ws_pk, _ = pack("w4a8", qw_raw, ws_raw, off_raw)
            qw_i8 = get_centered_i8_single(qw_pk, b_lds=True)
            c_cent = get_c_bf16x2(ws_pk)
            c_u4 = get_c_u4_bf16x2(ws_pk)
            slots.append((qw_pk, ws_pk, qw_i8, c_cent, c_u4))
        torch.cuda.synchronize()

        cands = list(V4_FUSED_SWIGLU_TILES.keys()) if proj == "gu" else list(V4_STANDALONE_TILES.keys())
        # Filter sk candidates that don't divide k//256
        valid_cands = []
        for tn in cands:
            if proj == "gu":
                valid_cands.append(tn)
            else:
                sk = V4_STANDALONE_TILES[tn][5]
                if (k // 256) % sk == 0 and ((k // 256) // sk) >= 2:
                    valid_cands.append(tn)

        for m in ms_list:
            flops = 2.0 * m * n * k
            x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
            if proj == "dn":
                x = F.silu(x.float()).to(torch.bfloat16)
            qx, xs, sx = act_quant(x)

            # Baseline `v3` prod on slot 0 (also serves as reference!)
            v3_tile = v3_prod_pins.get((proj, m))
            if proj == "gu":
                ref_qx, ref_xs, ref_sx = int4_midm_i8_v3_fused_swiglu_quant(
                    qx, xs, sx, slots[0][0], slots[0][1], tile_name=v3_tile
                )
                ref_val = ref_qx.float() * ref_xs[:, None]
                v3_fns = [
                    (lambda q=sl[0], w=sl[1]: int4_midm_i8_v3_fused_swiglu_quant(qx, xs, sx, q, w, tile_name=v3_tile))
                    for sl in slots
                ]
            else:
                y_v3 = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in slots]
                ref_val = int4_midm_i8_v3_w4a8(
                    qx, xs, sx, slots[0][0], slots[0][1], y_v3[0], tile_name=v3_tile
                ).clone()
                v3_fns = [
                    (lambda q=sl[0], w=sl[1], y=y_v3[idx]: int4_midm_i8_v3_w4a8(qx, xs, sx, q, w, y, tile_name=v3_tile))
                    for idx, sl in enumerate(slots)
                ]
            torch.cuda.synchronize()
            v3_us, lj = _time_3slot_graph(v3_fns)
            late_jit_total += lj

            cand_results = []
            for tn in valid_cands:
                is_u4 = (V4_FUSED_SWIGLU_TILES[tn][0] == "u4") if proj == "gu" else (V4_STANDALONE_TILES[tn][0] == "u4")
                is_cent = (
                    (not is_u4) or (V4_FUSED_SWIGLU_TILES[tn][2] == 64)
                    if proj == "gu"
                    else (not is_u4) or (V4_STANDALONE_TILES[tn][2] == 128)
                )
                c_idx = 3 if is_cent else 4

                # 1. Exactness + real 20-replay HIP-graph determinism check on slot 0!
                if proj == "gu":
                    g_qx, g_xs, g_sx = int4_midm_v4_fused_swiglu_quant(
                        qx, xs, sx, slots[0][0], slots[0][1], tile_name=tn,
                        qw_i8_override=slots[0][2], c_override=slots[0][c_idx],
                    )
                    torch.cuda.synchronize()
                    got_val = g_qx.float() * g_xs[:, None]
                    err = _rel_l2(got_val, ref_val)
                    err_xs = _rel_l2(g_xs, ref_xs)
                    bad_num = int(torch.isnan(g_xs).sum().item() + torch.isinf(g_xs).sum().item())
                    ok_p = (bad_num == 0) and (err <= 5e-3) and (err_xs <= 5e-4)
                    # Real 20-replay HIP-graph determinism
                    eager_b = g_qx.view(torch.uint8).clone()
                    out_holder = [None]
                    gg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gg):
                        out_holder[0] = int4_midm_v4_fused_swiglu_quant(
                            qx, xs, sx, slots[0][0], slots[0][1], tile_name=tn,
                            qw_i8_override=slots[0][2], c_override=slots[0][c_idx],
                        )
                    gg.replay()
                    torch.cuda.synchronize()
                    d1 = int((out_holder[0][0].view(torch.uint8) != eager_b).sum().item())
                    for _ in range(19):
                        gg.replay()
                    torch.cuda.synchronize()
                    d20 = int((out_holder[0][0].view(torch.uint8) != eager_b).sum().item())
                    rep_diff = d1 + d20
                    v4_fns = [
                        (
                            lambda sl=sl, ci=c_idx, t=tn: int4_midm_v4_fused_swiglu_quant(
                                qx, xs, sx, sl[0], sl[1], tile_name=t,
                                qw_i8_override=sl[2], c_override=sl[ci],
                            )
                        )
                        for sl in slots
                    ]
                else:
                    y_bufs = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in slots]
                    g_y = int4_midm_v4_w4a8(
                        qx, xs, sx, slots[0][0], slots[0][1], y=y_bufs[0], tile_name=tn,
                        qw_i8_override=slots[0][2], c_override=slots[0][c_idx],
                    )
                    torch.cuda.synchronize()
                    got_val = g_y.float()
                    err = _rel_l2(g_y, ref_val)
                    err_xs = 0.0
                    bad_num = int(torch.isnan(g_y).sum().item() + torch.isinf(g_y).sum().item())
                    ok_p = (bad_num == 0) and (err <= 5e-4)
                    eager_b = g_y.view(torch.uint8).clone()
                    gg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gg):
                        int4_midm_v4_w4a8(
                            qx, xs, sx, slots[0][0], slots[0][1], y=y_bufs[0], tile_name=tn,
                            qw_i8_override=slots[0][2], c_override=slots[0][c_idx],
                        )
                    gg.replay()
                    torch.cuda.synchronize()
                    d1 = int((y_bufs[0].view(torch.uint8) != eager_b).sum().item())
                    for _ in range(19):
                        gg.replay()
                    torch.cuda.synchronize()
                    d20 = int((y_bufs[0].view(torch.uint8) != eager_b).sum().item())
                    rep_diff = d1 + d20
                    v4_fns = [
                        (
                            lambda sl=sl, y=y_bufs[idx], ci=c_idx, t=tn: int4_midm_v4_w4a8(
                                qx, xs, sx, sl[0], sl[1], y=y, tile_name=t,
                                qw_i8_override=sl[2], c_override=sl[ci],
                            )
                        )
                        for idx, sl in enumerate(slots)
                    ]

                flag_nz = 0
                if "sk256" in tn:
                    _, flags = get_streamk_workspace(device)
                    flag_nz = int(flags.abs().sum().item())
                    if flag_nz != 0:
                        ok_p = False

                if not ok_p:
                    parity_failures += 1
                    ref_f = ref_val.float()
                    diff_a = (got_val - ref_f).abs()
                    frac_bad = float((diff_a > 0.05 * (ref_f.abs() + 1e-3)).float().mean().item())
                    gn = float(got_val.double().norm().item())
                    rn = float(ref_f.double().norm().item())
                    max_i = int(diff_a.argmax().item())
                    mr, mc = divmod(max_i, ref_f.shape[1])
                    print(
                        f"  PARITY FAIL {proj} M={m} {tn} err={err:.3e} err_xs={err_xs:.3e} "
                        f"bad_num={bad_num} flag_nz={flag_nz} rep_diff={rep_diff} "
                        f"frac_bad={frac_bad:.4f} norm={gn:.3e}/{rn:.3e} "
                        f"worst=({mr},{mc}) got={got_val[mr,mc].item():.4g} ref={ref_f[mr,mc].item():.4g}"
                    )
                    continue
                if rep_diff != 0:
                    graph_diff_failures += 1
                    print(f"  GRAPH_DIFF FAIL {proj} M={m} {tn} rep_diff={rep_diff}")
                    continue

                us, lj = _time_3slot_graph(v4_fns)
                late_jit_total += lj
                cand_results.append(
                    {
                        "tile": tn,
                        "fam": "u4d9" if is_u4 else "i8d9",
                        "streamk": "sk256" in tn,
                        "us": us,
                        "pops": flops / (us * 1e9),
                        "err": err,
                    }
                )

            cand_results.sort(key=lambda r: r["us"])
            u4_cands = [r for r in cand_results if r["fam"] == "u4d9"]
            i8_cands = [r for r in cand_results if r["fam"] == "i8d9"]
            best = cand_results[0] if cand_results else None
            best_u4 = u4_cands[0] if u4_cands else None
            best_i8 = i8_cands[0] if i8_cands else None
            save_ms = max(0.0, (v3_us - best["us"]) * layers / 1000.0) if best else 0.0

            def _fmt(r):
                if r is None:
                    return f"{'FAIL':>42s}"
                return f"{r['us']:6.2f}us ({r['pops']:.2f}P {r['tile']:24s})"

            print(
                f"  M={m:4d} | v3={v3_us:6.2f}us ({flops/(v3_us*1e9):.2f}P {v3_tile:20s}) | "
                f"u4={_fmt(best_u4)} | i8={_fmt(best_i8)} | save=+{save_ms:.3f}ms/rd"
            )
            all_rows.append(
                {
                    "proj": proj,
                    "M": m,
                    "N": n,
                    "K": k,
                    "layers": layers,
                    "v3_us": v3_us,
                    "v3_tile": v3_tile,
                    "best_u4": best_u4,
                    "best_i8": best_i8,
                    "best": best,
                    "all": cand_results,
                }
            )

    print("\n================ ROUND TOTALS (52L gu + 52L dn + 52L qkv + 52L o) ================")
    totals = {}
    for m in ms_list:
        rs = [r for r in all_rows if r["M"] == m]
        t_v3 = sum(r["v3_us"] * r["layers"] / 1000.0 for r in rs)
        t_u4 = sum(
            min(r["v3_us"], r["best_u4"]["us"] if r["best_u4"] else r["v3_us"])
            * r["layers"] / 1000.0
            for r in rs
        )
        t_i8 = sum(
            min(r["v3_us"], r["best_i8"]["us"] if r["best_i8"] else r["v3_us"])
            * r["layers"] / 1000.0
            for r in rs
        )
        t_all = sum(
            min(r["v3_us"], r["best"]["us"] if r["best"] else r["v3_us"])
            * r["layers"] / 1000.0
            for r in rs
        )
        totals[str(m)] = {"v3_ms": t_v3, "u4_ms": t_u4, "i8_ms": t_i8, "best_ms": t_all}
        print(
            f"  M={m:4d}: v3={t_v3:6.2f}ms | v4_u4={t_u4:6.2f}ms ({t_u4-t_v3:+.2f}ms, {t_v3/t_u4:.3f}x) | "
            f"v4_i8={t_i8:6.2f}ms ({t_i8-t_v3:+.2f}ms, {t_v3/t_i8:.3f}x) | "
            f"v4_best={t_all:6.2f}ms ({t_all-t_v3:+.2f}ms, {t_v3/t_all:.3f}x)"
        )

    def _build_spec(key: str):
        parts = ["min_m=192", f"max_m={max(ms_list)}", "head=off"]
        for proj in ("gu", "dn", "qkv", "o"):
            for m in ms_list:
                r = next((x for x in all_rows if x["proj"] == proj and x["M"] == m), None)
                if r and r[key] and r[key]["us"] < r["v3_us"]:
                    parts.append(f"{proj}:{m}={r[key]['tile']}")
                else:
                    parts.append(f"{proj}:{m}=off")
        return ";".join(parts)

    spec_u4 = _build_spec("best_u4")
    spec_all = _build_spec("best")
    print(f"\nRECOMMENDED_V4_U4_SPEC={spec_u4}")
    print(f"RECOMMENDED_V4_ALL_SPEC={spec_all}")
    print(f"SILICON_PARITY_FAILURES={parity_failures} GRAPH_DIFF_FAILURES={graph_diff_failures}")
    print(f"SILICON_FLYDSL_COMPILE_CALLS={compile_calls[0]} SILICON_LATE_JIT={late_jit_total}")

    if out_json:
        payload = {
            "rows": all_rows,
            "totals_ms": totals,
            "spec_u4": spec_u4,
            "spec_all": spec_all,
            "parity_failures": parity_failures,
            "graph_diff_failures": graph_diff_failures,
            "late_jit": late_jit_total,
        }
        Path(out_json).write_text(json.dumps(payload, indent=2))
        print(f"Wrote {out_json}")

    sys.exit(0 if (parity_failures == 0 and graph_diff_failures == 0 and late_jit_total == 0) else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=("isa-audit", "cpu-verify", "race-mutant", "silicon-bench"),
        required=True,
    )
    ap.add_argument("--mutant", default="gemm_u4")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ms", default="224,256,384,512,640")
    ap.add_argument("--reps", type=int, default=15)
    args = ap.parse_args()
    _ensure_vllm_stubs()

    if args.mode == "isa-audit":
        run_isa_audit()
    elif args.mode == "cpu-verify":
        run_cpu_verify()
    elif args.mode == "race-mutant":
        run_race_mutant(args.mutant)
    elif args.mode == "silicon-bench":
        ms = [int(x) for x in args.ms.split(",") if x.strip()]
        run_silicon_bench(args.out_json, ms, args.reps)


if __name__ == "__main__":
    main()
