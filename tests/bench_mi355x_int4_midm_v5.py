#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU Verification (ISA Audit + rj_waitcheck + rocJITsu race + 8 Positive Mutants)
and 512 MiB Cold-L2 MI355X Silicon Benchmark for `MIDM_V5` (Architecture 5A 4-wave
2-to-3 WG/CU multi-WG `burst32`/`burst16` + Architecture 5B 8-wave zero-wave-tail
`192x128h`/`160x128h`/`192x256` & `burst32` w/ fixed `sk=1,2,3`) vs `MIDM_V3` + `V4b`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx950")
WT = Path(__file__).resolve().parents[1]


def _ensure_vllm_stubs() -> None:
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
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5 = False
        em.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5_SPEC = ""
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
            f"{w}/venv/lib/python3.14/site-packages/_rocm_sdk_devel/lib/llvm/bin/llvm-objdump",
            f"{w}/venv/lib/python3.14/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-objdump",
            "/opt/rocm/llvm/bin/llvm-objdump",
        ],
        "llvm-readelf": [
            f"{w}/venv/lib/python3.14/site-packages/_rocm_sdk_devel/lib/llvm/bin/llvm-readelf",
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


def _pack_w4a8_local(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor):
    """Exact replica of `int4_gfx950.pack()` (no `vllm.logger` import needed)."""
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


def _make_packed_weights(n: int, k: int, device: torch.device, seed: int):
    g = k // 256
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_u4 = torch.randint(0, 16, (n, k), dtype=torch.int32, generator=gen)
    qw_u8 = (w_u4[:, 0::2] | (w_u4[:, 1::2] << 4)).to(torch.uint8).contiguous()
    ws_f16 = (0.015 + 0.03 * torch.rand((n, g), dtype=torch.float32, generator=gen)).to(
        torch.float16
    )
    off_f16 = (-10.0 + 4.0 * torch.rand((n, g), dtype=torch.float32, generator=gen)).to(
        torch.float16
    )
    qw_pack, ws_pack = _pack_w4a8_local(qw_u8, ws_f16, off_f16)
    return (
        qw_u8.to(device),
        ws_f16.to(device),
        off_f16.to(device),
        qw_pack.to(device),
        ws_pack.to(device),
    )


def _make_packed_activations(m: int, k: int, device: torch.device, seed: int, *, post_silu: bool = False):
    g = k // 256
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), dtype=torch.bfloat16, generator=gen) * 1.4
    if post_silu:
        x = F.silu(x.float()).to(torch.bfloat16)
    else:
        mask = torch.rand((m, k), generator=gen) < 0.01
        x = torch.where(mask, x * 6.0, x)
    xf = x.float()
    peak = xf.abs().amax(dim=1).clamp(min=1e-6)
    xs = (peak / 127.0).contiguous()
    q_rm = torch.clamp(torch.round(xf / xs[:, None]), -127.0, 127.0).to(torch.int8).contiguous()
    s_rm = q_rm.view(m, g, 256).to(torch.int32).sum(dim=2).to(torch.float32)

    qx_tiles, sx_tiles = [], []
    for r0 in range(0, m, 32):
        r = min(32, m - r0)
        q_t = q_rm[r0 : r0 + r].view(r, k // 16, 16).permute(1, 0, 2).contiguous().view(r, k)
        qx_tiles.append(q_t)
        s_t = s_rm[r0 : r0 + r].t().contiguous().view(torch.int32).view(r, g)
        sx_tiles.append(s_t)
    return (
        torch.cat(qx_tiles, dim=0).to(device),
        xs.to(device),
        torch.cat(sx_tiles, dim=0).to(device),
        q_rm.to(device),
        s_rm.to(device),
    )


def _untile_qx(q: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    qc = q.cpu()
    parts = []
    for r0 in range(0, m, 32):
        r = min(32, m - r0)
        parts.append(qc[r0 : r0 + r].view(k // 16, r, 16).permute(1, 0, 2).contiguous().view(r, k))
    return torch.cat(parts, dim=0)


def _w4a8_ref_fp64(q_rm, xs, s_rm, qw_u8, ws, off):
    q_rm, xs, s_rm = q_rm.cpu(), xs.cpu(), s_rm.cpu()
    qw_u8, ws, off = qw_u8.cpu(), ws.cpu(), off.cpu()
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
    acc = torch.zeros((m, n), dtype=torch.float64)
    for gi in range(g):
        dot = a_d[:, gi * 256 : (gi + 1) * 256] @ w_u4[:, gi * 256 : (gi + 1) * 256].t()
        acc += (dot + s_d[:, gi : gi + 1] * off_d[:, gi : gi + 1].t()) * ws_d[:, gi : gi + 1].t()
    return (acc * xs[:, None].double()).to(torch.bfloat16)


def _swiglu_ref_from_gu(gu_bf16: torch.Tensor):
    gu_bf16 = gu_bf16.cpu()
    nh = gu_bf16.shape[1] // 2
    g = gu_bf16[:, :nh].float()
    u = gu_bf16[:, nh:].float()
    s = F.silu(g).to(torch.bfloat16).float()
    return (s * u).to(torch.bfloat16)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    ad, bd = a.cpu().double(), b.cpu().double()
    return float((ad - bd).norm().item() / (bd.norm().item() + 1e-12))


def _analyze_hsaco(hsaco_bytes: bytes, name: str, objdump: str, readelf: str, waitcheck: str, tmpdir: str):
    path = os.path.join(tmpdir, f"{name}.hsaco")
    with open(path, "wb") as fp:
        fp.write(hsaco_bytes)
    dis = subprocess.check_output([objdump, "-d", "--mcpu=gfx950", path], text=True)
    notes = subprocess.check_output([readelf, "--notes", path], text=True)
    ro = subprocess.check_output([readelf, "-x", ".rodata", path], text=True)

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
    has_hdr14 = "08000e00" in ro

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
        "hdr14": has_hdr14,
        "wc_ok": wc_ok,
        "path": path,
    }


def run_isa_audit():
    import flydsl.compiler as flyc
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
        V5_FUSED_SWIGLU_TILES,
        V5_STANDALONE_TILES,
        _build_v5_gemm_fn,
        _build_v5_swiglu_fn,
    )

    objdump = _find_tool("llvm-objdump", "LLVM_OBJDUMP")
    readelf = _find_tool("llvm-readelf", "LLVM_READELF")
    waitcheck = _find_tool("rj_waitcheck", "RJ_WAITCHECK")
    fails = 0
    total = 0

    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        # 1. All 8 fused SwiGLU tiles at K=6656
        for tname in V5_FUSED_SWIGLU_TILES:
            cfg, fn = _build_v5_swiglu_fn(tname, 6656, preload=True)
            c = flyc.compile(fn, *(0,) * 13, None)
            data = next(iter(c.binaries().values()))
            st = _analyze_hsaco(data, f"gu_{tname}", objdump, readelf, waitcheck, td)
            total += 1
            is_3wg = cfg.waves == 4 and cfg.bm == 64
            is_2wg = cfg.waves == 4 and cfg.bm == 128
            max_v = 168 if is_3wg else 256
            max_lds = 54000 if is_3wg else (81920 if is_2wg else 163840)
            ok = (
                st["spills"] == 0
                and st["priv"] == 0
                and st["agpr"] == 0
                and st["acc_rd"] == 0
                and 0 < st["vgpr"] <= max_v
                and st["lds"] <= max_lds
                and st["pk_bad"] == 0
                and st["pk_opsel"] == 0
                and st["hdr14"]
                and st["wc_ok"]
                and st["mfma_i8"] > 0
                and st["mfma_bf16"] > 0
            )
            if not ok:
                fails += 1
            occ_s = "3wg" if is_3wg else ("2wg" if is_2wg else "1wg")
            print(
                f"ISA {'PASS' if ok else 'FAIL'} gu/{tname:24s} [{occ_s}] "
                f"v={st['vgpr']:3d}/{max_v:3d} s={st['sgpr']:3d} a={st['agpr']} "
                f"lds={st['lds']//1024:3d}K sp={st['v_sp']}/{st['s_sp']} priv={st['priv']} "
                f"bad={st['pk_bad']}/{st['pk_opsel']} hdr14={int(st['hdr14'])} wc={int(st['wc_ok'])}"
            )

        # 2. All 23 standalone GEMM tiles at K=19968 (dn) + key tiles at K=6656 (qkv) & K=4096 (o)
        gemm_checks = []
        for tname in V5_STANDALONE_TILES:
            gemm_checks.append(("dn", 19968, tname))
        for tname in (
            "128x128_2x2w_v5i8_sk2",
            "128x64_2x2w_v5i8_sk1",
            "64x128_2x2w_v5u4_sk1",
            "128x256_2x4w_v5i8_sk2",
            "160x256_2x4w_v5i8_sk2",
            "192x256_2x4w_v5i8_sk2",
        ):
            gemm_checks.append(("qkv", 6656, tname))
            gemm_checks.append(("o", 4096, tname))

        for proj, k, tname in gemm_checks:
            cfg, fn = _build_v5_gemm_fn(tname, k, preload=True)
            c = flyc.compile(fn, *(0,) * 13, None)
            data = next(iter(c.binaries().values()))
            st = _analyze_hsaco(data, f"{proj}_{tname}", objdump, readelf, waitcheck, td)
            total += 1
            is_3wg = cfg.waves == 4 and (cfg.bm * cfg.bn == 64 * 128)
            is_2wg = cfg.waves == 4 and (cfg.bm == 128 and cfg.bn == 128)
            max_v = 168 if is_3wg else 256
            max_lds = 54000 if is_3wg else (81920 if is_2wg else 163840)
            ok = (
                st["spills"] == 0
                and st["priv"] == 0
                and st["agpr"] == 0
                and st["acc_rd"] == 0
                and 0 < st["vgpr"] <= max_v
                and st["lds"] <= max_lds
                and st["pk_bad"] == 0
                and st["pk_opsel"] == 0
                and st["hdr14"]
                and st["wc_ok"]
                and st["mfma_i8"] > 0
                and st["mfma_bf16"] > 0
            )
            if not ok:
                fails += 1
            occ_s = "3wg" if is_3wg else ("2wg" if is_2wg else "1wg")
            print(
                f"ISA {'PASS' if ok else 'FAIL'} {proj}/{tname:24s} [{occ_s}] "
                f"v={st['vgpr']:3d}/{max_v:3d} s={st['sgpr']:3d} a={st['agpr']} "
                f"lds={st['lds']//1024:3d}K sp={st['v_sp']}/{st['s_sp']} priv={st['priv']} "
                f"bad={st['pk_bad']}/{st['pk_opsel']} hdr14={int(st['hdr14'])} wc={int(st['wc_ok'])}"
            )

        # 3. Positive rj_waitcheck mutant (patch s_waitcnt lgkmcnt(0) -> s_nop 0)
        sample_p = os.path.join(td, "gu_128x64h_2x2w_v5i8.hsaco")
        raw = bytearray(open(sample_p, "rb").read())
        pat = bytes.fromhex("7fc08cbf")
        idx = raw.find(pat)
        assert idx >= 0, "Could not locate s_waitcnt lgkmcnt(0) for waitcheck mutant"
        raw[idx : idx + 4] = bytes.fromhex("000080bf")
        mut_p = os.path.join(td, "mut_wc.hsaco")
        open(mut_p, "wb").write(raw)
        wc_m = subprocess.run(
            [waitcheck, "--target", "gfx950", "--exhaustive", mut_p],
            capture_output=True,
            text=True,
        )
        wc_mut_ok = wc_m.returncode != 0
        print(f"WAITCHECK_MUTANT {'PASS' if wc_mut_ok else 'FAIL'} rc={wc_m.returncode}")
        if not wc_mut_ok:
            fails += 1

    print(f"\nISA_AUDIT_SUMMARY total={total} fails={fails}")
    sys.exit(0 if fails == 0 else 1)


def run_cpu_verify():
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
        int4_midm_v5_fused_swiglu_quant,
        int4_midm_v5_w4a8,
    )

    device = torch.device("cuda")
    fails = 0
    checks = 0

    def _chk_gemm(tag, m, n, k, tile_name, *, post_silu=False, seed=100):
        nonlocal fails, checks
        checks += 1
        qw_u8, ws_f16, off_f16, qw_p, ws_p = _make_packed_weights(n, k, device, seed)
        qx, xs, sx, q_rm, s_rm = _make_packed_activations(
            m, k, device, seed + 1, post_silu=post_silu
        )
        ref = _w4a8_ref_fp64(q_rm, xs, s_rm, qw_u8, ws_f16, off_f16)
        y1 = int4_midm_v5_w4a8(qx, xs, sx, qw_p, ws_p, tile_name=tile_name, preload=True)
        y2 = int4_midm_v5_w4a8(qx, xs, sx, qw_p, ws_p, tile_name=tile_name, preload=True)
        torch.cuda.synchronize()
        y1_c, y2_c = y1.cpu(), y2.cpu()
        rl2 = _rel_l2(y1_c, ref)
        rep_diff = int((y1_c.view(torch.uint8) != y2_c.view(torch.uint8)).sum().item())
        bad_num = int(torch.isnan(y1_c).sum().item() + torch.isinf(y1_c).sum().item())
        ok = (rl2 <= 5e-4) and (rep_diff == 0) and (bad_num == 0)
        if not ok:
            fails += 1
        print(
            f"VALUE {tag} {'PASS' if ok else 'FAIL'} tile={tile_name} "
            f"shape=({m},{n},{k}) rl2={rl2:.3e} rep_diff={rep_diff}"
        )

    def _chk_gu(tag, m, n_half, k, tile_name, *, seed=200):
        nonlocal fails, checks
        checks += 1
        n_total = n_half * 2
        qw_u8, ws_f16, off_f16, qw_p, ws_p = _make_packed_weights(n_total, k, device, seed)
        qx, xs, sx, q_rm, s_rm = _make_packed_activations(m, k, device, seed + 1)
        gu_ref = _w4a8_ref_fp64(q_rm, xs, s_rm, qw_u8, ws_f16, off_f16)
        h_ref = _swiglu_ref_from_gu(gu_ref)
        xs_ref = h_ref.float().abs().amax(dim=1).clamp(min=1e-6) / 127.0
        q1, xs1, sx1 = int4_midm_v5_fused_swiglu_quant(
            qx, xs, sx, qw_p, ws_p, tile_name=tile_name, preload=True
        )
        q2, xs2, sx2 = int4_midm_v5_fused_swiglu_quant(
            qx, xs, sx, qw_p, ws_p, tile_name=tile_name, preload=True
        )
        torch.cuda.synchronize()
        q1_c, q2_c, xs1_c, sx1_c = q1.cpu(), q2.cpu(), xs1.cpu(), sx1.cpu()
        q1_rm = _untile_qx(q1_c)
        h_got = q1_rm.float() * xs1_c[:, None]
        q_ref = torch.clamp(torch.round(h_ref.float() / xs_ref[:, None]), -127.0, 127.0)
        h_ref_q = q_ref * xs_ref[:, None]
        rl2_q = _rel_l2(h_got, h_ref_q)
        rl2_xs = _rel_l2(xs1_c, xs_ref)
        # Verify sx1 matches exact group-256 sums of q1_rm
        g_nh = n_half // 256
        sx_parts = []
        for r0 in range(0, m, 32):
            r = min(32, m - r0)
            sx_parts.append(sx1_c[r0 : r0 + r].view(g_nh, r).t().contiguous().view(torch.float32))
        sx_got = torch.cat(sx_parts, dim=0)
        sx_exp = q1_rm.view(m, g_nh, 256).to(torch.int32).sum(dim=2).to(torch.float32)
        sx_diff = int((sx_got != sx_exp).sum().item())
        rep_diff = int((q1_c.view(torch.uint8) != q2_c.view(torch.uint8)).sum().item())
        bad_num = int(torch.isnan(xs1_c).sum().item() + torch.isinf(xs1_c).sum().item())
        ok = (rl2_q <= 3e-3) and (rl2_xs <= 5e-4) and (sx_diff == 0) and (rep_diff == 0) and (bad_num == 0)
        if not ok:
            fails += 1
        print(
            f"VALUE {tag} {'PASS' if ok else 'FAIL'} tile={tile_name} "
            f"shape=({m},{n_half},{k}) rl2_q={rl2_q:.3e} rl2_xs={rl2_xs:.3e} sx_diff={sx_diff} rep_diff={rep_diff}"
        )

    # --- Architecture 5A: 4-Wave 2-to-3 WG/CU GEMMs (i8 + u4, sk=1,2,3, ragged M, N-tail) ---
    _chk_gemm("4w_128x128_i8_sk1", 128, 256, 1024, "128x128_2x2w_v5i8_sk1", seed=101)
    _chk_gemm("4w_128x128_i8_sk2", 224, 256, 1024, "128x128_2x2w_v5i8_sk2", seed=102)
    _chk_gemm("4w_128x128_i8_sk3", 128, 256, 1536, "128x128_2x2w_v5i8_sk3", post_silu=True, seed=103)
    _chk_gemm("4w_128x128_u4_sk1", 224, 256, 1024, "128x128_2x2w_v5u4_sk1", post_silu=True, seed=104)
    _chk_gemm("4w_128x128_u4_sk2", 128, 256, 1024, "128x128_2x2w_v5u4_sk2", post_silu=True, seed=105)
    _chk_gemm("4w_128x128_u4_sk3", 224, 256, 1536, "128x128_2x2w_v5u4_sk3", post_silu=True, seed=106)
    _chk_gemm("4w_128x64_i8_sk1", 224, 256, 1024, "128x64_2x2w_v5i8_sk1", seed=107)
    _chk_gemm("4w_128x64_i8_sk2", 128, 256, 1024, "128x64_2x2w_v5i8_sk2", seed=108)
    _chk_gemm("4w_128x64_u4_sk1", 224, 256, 1024, "128x64_2x2w_v5u4_sk1", post_silu=True, seed=109)
    _chk_gemm("4w_128x64_u4_sk2", 128, 192, 1024, "128x64_2x2w_v5u4_sk2", post_silu=True, seed=110)
    _chk_gemm("4w_64x128_i8_sk1", 192, 256, 1024, "64x128_2x2w_v5i8_sk1", seed=111)
    _chk_gemm("4w_64x128_i8_sk2", 128, 256, 1024, "64x128_2x2w_v5i8_sk2", seed=112)
    _chk_gemm("4w_64x128_u4_sk1", 224, 320, 1024, "64x128_2x2w_v5u4_sk1", post_silu=True, seed=113)
    _chk_gemm("4w_64x128_u4_sk2", 128, 256, 1024, "64x128_2x2w_v5u4_sk2", post_silu=True, seed=114)

    # --- Architecture 5A: 4-Wave 2-to-3 WG/CU Fused SwiGLU (i8 + u4) ---
    _chk_gu("4w_gu_128x64h_i8", 224, 256, 1024, "128x64h_2x2w_v5i8", seed=201)
    _chk_gu("4w_gu_128x64h_u4", 224, 256, 1024, "128x64h_2x2w_v5u4", seed=202)
    _chk_gu("4w_gu_64x64h_i8", 224, 256, 1024, "64x64h_2x2w_v5i8", seed=203)
    _chk_gu("4w_gu_64x64h_u4", 224, 256, 1024, "64x64h_2x2w_v5u4", seed=204)

    # --- Architecture 5B: 8-Wave `burst32` & Wide-M `192x256`/`192x128h`/`160x128h` ---
    _chk_gemm("8w_b32_128x256_sk1", 224, 256, 1024, "128x256_2x4w_v5i8_sk1", seed=301)
    _chk_gemm("8w_b32_128x256_sk2", 128, 256, 1024, "128x256_2x4w_v5i8_sk2", seed=302)
    _chk_gemm("8w_b32_256x128_sk3", 224, 256, 1536, "256x128_4x2w_v5i8_sk3", seed=303)
    _chk_gemm("8w_k64_192x256_sk1", 224, 256, 1024, "192x256_2x4w_v5i8_sk1", seed=304)
    _chk_gemm("8w_k64_192x256_sk2", 224, 256, 1024, "192x256_2x4w_v5i8_sk2", seed=305)
    _chk_gemm("8w_k64_160x256_sk1", 224, 256, 1024, "160x256_2x4w_v5i8_sk1", seed=311)
    _chk_gemm("8w_k64_160x256_sk2", 224, 256, 1024, "160x256_2x4w_v5i8_sk2", seed=312)
    _chk_gu("8w_b32_gu_128x128h", 224, 256, 1024, "128x128h_2x4w_v5i8", seed=306)
    _chk_gu("8w_b32_gu_256x64h", 224, 256, 1024, "256x64h_4x2w_v5i8", seed=307)
    _chk_gu("8w_k64_gu_192x128h_m224", 224, 256, 6656, "192x128h_2x4w_v5i8", seed=308)
    _chk_gu("8w_k64_gu_160x128h_m224", 224, 256, 1024, "160x128h_2x4w_v5i8", seed=309)
    _chk_gu("4w_gu_128x64h_u4_k6656", 224, 256, 6656, "128x64h_2x2w_v5u4", seed=310)

    # --- 4 Positive Value Mutants (wrong offset & dropped SiLU) ---
    for tag, tname, mode in [
        ("mut_wrong_offset_4w_u4", "128x128_2x2w_v5u4_sk1", "off"),
        ("mut_wrong_offset_8w_k64", "192x256_2x4w_v5i8_sk1", "off"),
        ("mut_drop_silu_4w_u4", "128x64h_2x2w_v5u4", "silu"),
        ("mut_drop_silu_8w_k64", "192x128h_2x4w_v5i8", "silu"),
    ]:
        checks += 1
        if mode == "off":
            qw_u8, ws_f16, off_f16, qw_p, ws_p = _make_packed_weights(256, 512, device, 401)
            qx, xs, sx, q_rm, s_rm = _make_packed_activations(128, 512, device, 402, post_silu=True)
            ref = _w4a8_ref_fp64(q_rm, xs, s_rm, qw_u8, ws_f16, off_f16)
            ym = int4_midm_v5_w4a8(qx, xs, sx, qw_p, ws_p, tile_name=tname, preload=True, wrong_offset=True)
            torch.cuda.synchronize()
            rl2 = _rel_l2(ym, ref)
            ok = rl2 > 1e-2
        else:
            qw_u8, ws_f16, off_f16, qw_p, ws_p = _make_packed_weights(512, 512, device, 403)
            qx, xs, sx, q_rm, s_rm = _make_packed_activations(128, 512, device, 404)
            h_ref = _swiglu_ref_from_gu(_w4a8_ref_fp64(q_rm, xs, s_rm, qw_u8, ws_f16, off_f16))
            qm, xsm, _ = int4_midm_v5_fused_swiglu_quant(
                qx, xs, sx, qw_p, ws_p, tile_name=tname, preload=True, drop_silu=True
            )
            torch.cuda.synchronize()
            qm_c, xsm_c = qm.cpu(), xsm.cpu()
            q_rm_m = torch.cat(
                [qm_c[r0 : r0 + 32].view(16, 32, 16).permute(1, 0, 2).contiguous().view(32, 256) for r0 in range(0, 128, 32)],
                dim=0,
            )
            rl2 = _rel_l2(q_rm_m.float() * xsm_c[:, None], h_ref)
            ok = rl2 > 5e-2
        if not ok:
            fails += 1
        print(f"VALUE_MUTANT {tag} {'PASS' if ok else 'FAIL'} rl2={rl2:.3e}")

    print(f"\nCPU_VERIFY_SUMMARY checks={checks} fails={fails}")
    sys.exit(0 if fails == 0 else 1)


def run_race_mutant(mutant: str):
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
        int4_midm_v5_fused_swiglu_quant,
        int4_midm_v5_w4a8,
    )

    device = torch.device("cuda")
    mapping = {
        "4w_gemm_i8": ("gemm", "128x128_2x2w_v5i8_sk1"),
        "4w_gemm_u4": ("gemm", "128x128_2x2w_v5u4_sk1"),
        "4w_3wg_gemm_u4": ("gemm", "128x64_2x2w_v5u4_sk1"),
        "4w_gu_i8": ("gu", "128x64h_2x2w_v5i8"),
        "4w_gu_u4": ("gu", "64x64h_2x2w_v5u4"),
        "8w_b32_gemm": ("gemm", "128x256_2x4w_v5i8_sk1"),
        "8w_b32_gu": ("gu", "128x128h_2x4w_v5i8"),
        "8w_k64_gu": ("gu", "192x128h_2x4w_v5i8"),
        "8w_k64_gemm": ("gemm", "192x256_2x4w_v5i8_sk1"),
    }
    kind, tname = mapping[mutant]
    if kind == "gemm":
        _, _, _, qw_p, ws_p = _make_packed_weights(256, 512, device, 501)
        qx, xs, sx, _, _ = _make_packed_activations(128, 512, device, 502)
        int4_midm_v5_w4a8(qx, xs, sx, qw_p, ws_p, tile_name=tname, preload=True, inject_race=True)
    else:
        _, _, _, qw_p, ws_p = _make_packed_weights(512, 512, device, 503)
        qx, xs, sx, _, _ = _make_packed_activations(128, 512, device, 504)
        int4_midm_v5_fused_swiglu_quant(
            qx, xs, sx, qw_p, ws_p, tile_name=tname, preload=True, inject_race=True
        )
    torch.cuda.synchronize()
    print(f"RACE_MUTANT_DONE mutant={mutant}")


def run_silicon_bench(out_json: str | None, ms_list: list[int], reps: int, evict_mb: int):
    import flydsl.compiler as flyc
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
        get_c_u4_bf16x2,
    )
    from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
        V5_FUSED_SWIGLU_TILES,
        V5_STANDALONE_TILES,
        int4_midm_v5_fused_swiglu_quant,
        int4_midm_v5_w4a8,
    )

    device = torch.device("cuda")
    compile_calls = [0]
    orig_compile = flyc.compile

    def _counting_compile(*a, **kw):
        compile_calls[0] += 1
        return orig_compile(*a, **kw)

    flyc.compile = _counting_compile

    # Explicit 512 MiB cold-L2/MALL eviction buffer (256 MiB read + 256 MiB write)
    evict_n = max(1, (evict_mb * 1024 * 1024) // 8)
    evict_a = torch.ones((evict_n,), dtype=torch.int32, device=device)
    evict_b = torch.empty_like(evict_a)

    def _time_cold_l2(fn) -> tuple[float, int]:
        # Warmup outside timing to compile & stabilize clocks
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        c_before = compile_calls[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        # Median over `reps` cold-L2 launches (explicit 512 MiB eviction BEFORE each!)
        times = []
        for _ in range(reps):
            evict_b.copy_(evict_a)
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            g.replay()
            e_ev.record()
            torch.cuda.synchronize()
            times.append(s_ev.elapsed_time(e_ev) * 1000.0)
        times.sort()
        late_jit = compile_calls[0] - c_before
        return times[len(times) // 2], late_jit

    projs = [
        ("gu", 39936, 6656, 52, False),
        ("dn", 6656, 19968, 52, True),
        ("qkv", 8704, 6656, 52, False),
        ("o", 6656, 4096, 52, False),
    ]

    all_rows = []
    parity_failures = 0
    graph_diff_failures = 0
    late_jit_total = 0

    for proj, n, k, layers, post_silu in projs:
        print(f"\n================ {proj.upper()} (N={n}, K={k}, {layers}L, cold={evict_mb}MiB) ================")
        _, ws_f16, _, qw_p, ws_p = _make_packed_weights(n, k, device, 700 + k)
        qw_i8 = get_centered_i8_single(qw_p, b_lds=True)
        c_cent = get_c_bf16x2(ws_p)
        c_u4 = get_c_u4_bf16x2(ws_p)
        torch.cuda.synchronize()

        for m in ms_list:
            qx, xs, sx, _, _ = _make_packed_activations(m, k, device, 900 + m + k, post_silu=post_silu)
            flops = 2.0 * m * n * k

            # Baseline: EXACT rc1-train8 production V3 preset pins (matches presets.py / mi-g6-43!)
            v3_prod_pins = {
                ("gu", 224): "96x128h_1x4w_u4",
                ("gu", 256): "96x128h_1x4w_u4",
                ("gu", 384): "64x128h_1x4w_u4",
                ("gu", 512): "64x128h_1x4w_u4",
                ("gu", 640): "96x128h_1x4w_u4",
                ("dn", 224): "64x128_1x4w_u4_sk3",
                ("dn", 256): "96x128_1x4w_u4_sk3",
                ("dn", 384): "128x128_1x4w_u4_sk3",
                ("dn", 512): "128x128_1x4w_u4_sk2",
                ("dn", 640): "96x128_1x4w_u4_sk2",
                ("qkv", 224): "64x128_1x4w_u4_sk2",
                ("qkv", 256): "64x128_1x4w_u4_sk2",
                ("qkv", 384): "64x128_1x4w_u4_sk1",
                ("qkv", 512): "64x128_1x4w_u4_sk1",
                ("qkv", 640): "64x128_1x4w_u4_sk1",
                ("o", 224): "64x128_1x4w_u4_sk1",
                ("o", 256): "64x128_1x4w_u4_sk1",
                ("o", 384): "64x128_1x4w_u4_sk1",
                ("o", 512): "64x128_1x4w_u4_sk1",
                ("o", 640): "64x128_1x4w_u4_sk1",
            }
            if proj == "gu":
                v3_tile = v3_prod_pins.get((proj, m)) or select_v3_fused_swiglu_tile(m, n // 2, k) or "64x128h_1x4w_u4"
                ref_q, ref_xs, _ = int4_midm_i8_v3_fused_swiglu_quant(
                    qx, xs, sx, qw_p, ws_p, tile_name=v3_tile
                )
                torch.cuda.synchronize()
                ref_val = _untile_qx(ref_q).float() * ref_xs.cpu()[:, None]
                v3_us, lj0 = _time_cold_l2(
                    lambda t=v3_tile: int4_midm_i8_v3_fused_swiglu_quant(
                        qx, xs, sx, qw_p, ws_p, tile_name=t
                    )
                )
            else:
                v3_tile = v3_prod_pins.get((proj, m)) or select_v3_gemm_tile(m, n, k) or "64x128_1x4w_u4_sk1"
                y_v3 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                int4_midm_i8_v3_w4a8(qx, xs, sx, qw_p, ws_p, y=y_v3, tile_name=v3_tile)
                torch.cuda.synchronize()
                ref_val = y_v3.clone()
                ref_xs = None
                v3_us, lj0 = _time_cold_l2(
                    lambda t=v3_tile: int4_midm_i8_v3_w4a8(
                        qx, xs, sx, qw_p, ws_p, y=y_v3, tile_name=t
                    )
                )
            late_jit_total += lj0

            # Candidate V5 tiles compatible with (proj, k)
            if proj == "gu":
                cands = list(V5_FUSED_SWIGLU_TILES.keys())
            else:
                groups = k // 256
                cands = [
                    tn
                    for tn, (_, _, _, _, _, _, sk, _) in V5_STANDALONE_TILES.items()
                    if groups % sk == 0 and (groups // sk) >= 2
                ]

            cand_results = []
            for tn in cands:
                if proj == "gu":
                    kind, b_mode, _, _, _, _, _ = V5_FUSED_SWIGLU_TILES[tn]
                    is_u4 = b_mode == "u4"
                    c_arg = c_cent if not is_u4 else c_u4
                    g_qx, g_xs, _ = int4_midm_v5_fused_swiglu_quant(
                        qx, xs, sx, qw_p, ws_p, tile_name=tn,
                        qw_i8_override=qw_i8, c_override=c_arg,
                    )
                    torch.cuda.synchronize()
                    got_val = _untile_qx(g_qx).float() * g_xs.cpu()[:, None]
                    err = _rel_l2(got_val, ref_val)
                    err_xs = _rel_l2(g_xs, ref_xs)
                    bad_num = int(torch.isnan(g_xs).sum().item() + torch.isinf(g_xs).sum().item())
                    ok_p = (bad_num == 0) and (err <= 5e-3) and (err_xs <= 5e-4)
                    # Real 20-replay HIP-graph determinism
                    eager_b = g_qx.view(torch.uint8).clone()
                    holder = [None]
                    gg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gg):
                        holder[0] = int4_midm_v5_fused_swiglu_quant(
                            qx, xs, sx, qw_p, ws_p, tile_name=tn,
                            qw_i8_override=qw_i8, c_override=c_arg,
                        )
                    gg.replay()
                    torch.cuda.synchronize()
                    d1 = int((holder[0][0].view(torch.uint8) != eager_b).sum().item())
                    for _ in range(19):
                        gg.replay()
                    torch.cuda.synchronize()
                    d20 = int((holder[0][0].view(torch.uint8) != eager_b).sum().item())
                    rep_diff = d1 + d20
                    run_fn = lambda t=tn, ca=c_arg: int4_midm_v5_fused_swiglu_quant(
                        qx, xs, sx, qw_p, ws_p, tile_name=t,
                        qw_i8_override=qw_i8, c_override=ca,
                    )
                else:
                    kind, b_mode, _, bn, _, _, sk, _ = V5_STANDALONE_TILES[tn]
                    is_u4 = b_mode == "u4"
                    c_arg = c_cent if (not is_u4 or bn == 64) else c_u4
                    y_buf = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                    int4_midm_v5_w4a8(
                        qx, xs, sx, qw_p, ws_p, y=y_buf, tile_name=tn,
                        qw_i8_override=qw_i8, c_override=c_arg,
                    )
                    torch.cuda.synchronize()
                    got_val = y_buf.float()
                    err = _rel_l2(y_buf, ref_val)
                    err_xs = 0.0
                    bad_num = int(torch.isnan(y_buf).sum().item() + torch.isinf(y_buf).sum().item())
                    ok_p = (bad_num == 0) and (err <= 5e-4)
                    eager_b = y_buf.view(torch.uint8).clone()
                    gg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gg):
                        int4_midm_v5_w4a8(
                            qx, xs, sx, qw_p, ws_p, y=y_buf, tile_name=tn,
                            qw_i8_override=qw_i8, c_override=c_arg,
                        )
                    gg.replay()
                    torch.cuda.synchronize()
                    d1 = int((y_buf.view(torch.uint8) != eager_b).sum().item())
                    for _ in range(19):
                        gg.replay()
                    torch.cuda.synchronize()
                    d20 = int((y_buf.view(torch.uint8) != eager_b).sum().item())
                    rep_diff = d1 + d20
                    run_fn = lambda t=tn, ca=c_arg, yb=y_buf: int4_midm_v5_w4a8(
                        qx, xs, sx, qw_p, ws_p, y=yb, tile_name=t,
                        qw_i8_override=qw_i8, c_override=ca,
                    )

                if not ok_p:
                    parity_failures += 1
                    print(
                        f"  PARITY FAIL {proj} M={m} {tn} err={err:.3e} err_xs={err_xs:.3e} "
                        f"bad_num={bad_num} rep_diff={rep_diff}"
                    )
                    continue
                if rep_diff != 0:
                    graph_diff_failures += 1
                    print(f"  GRAPH_DIFF FAIL {proj} M={m} {tn} rep_diff={rep_diff}")
                    continue

                us, lj = _time_cold_l2(run_fn)
                late_jit_total += lj
                cand_results.append(
                    {
                        "tile": tn,
                        "kind": kind,
                        "fam": "v5u4" if is_u4 else "v5i8",
                        "us": us,
                        "pops": flops / (us * 1e9),
                        "err": err,
                    }
                )

            cand_results.sort(key=lambda r: r["us"])
            a5_cands = [r for r in cand_results if r["kind"] == "4w_b32"]
            b5_cands = [r for r in cand_results if r["kind"] != "4w_b32"]
            u4_cands = [r for r in cand_results if r["fam"] == "v5u4"]
            best = cand_results[0] if cand_results else None
            best_5a = a5_cands[0] if a5_cands else None
            best_5b = b5_cands[0] if b5_cands else None
            best_u4 = u4_cands[0] if u4_cands else None
            save_ms = max(0.0, (v3_us - best["us"]) * layers / 1000.0) if best else 0.0

            def _fmt(r):
                if r is None:
                    return f"{'NONE':>38s}"
                return f"{r['us']:6.2f}us ({r['pops']:.2f}P {r['tile']:21s})"

            print(
                f"  M={m:4d} | v3={v3_us:6.2f}us ({flops/(v3_us*1e9):.2f}P {v3_tile:20s}) | "
                f"5A={_fmt(best_5a)} | 5B={_fmt(best_5b)} | save=+{save_ms:.3f}ms"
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
                    "best_5a": best_5a,
                    "best_5b": best_5b,
                    "best_u4": best_u4,
                    "best": best,
                    "all": cand_results,
                }
            )

    print(f"\n================ ROUND TOTALS (52L gu+dn+qkv+o, cold={evict_mb}MiB) ================")
    totals = {}
    for m in ms_list:
        rs = [r for r in all_rows if r["M"] == m]
        t_v3 = sum(r["v3_us"] * r["layers"] / 1000.0 for r in rs)
        t_5a = sum(
            min(r["v3_us"], r["best_5a"]["us"] if r["best_5a"] else r["v3_us"]) * r["layers"] / 1000.0
            for r in rs
        )
        t_5b = sum(
            min(r["v3_us"], r["best_5b"]["us"] if r["best_5b"] else r["v3_us"]) * r["layers"] / 1000.0
            for r in rs
        )
        t_u4 = sum(
            min(r["v3_us"], r["best_u4"]["us"] if r["best_u4"] else r["v3_us"]) * r["layers"] / 1000.0
            for r in rs
        )
        t_all = sum(
            min(r["v3_us"], r["best"]["us"] if r["best"] else r["v3_us"]) * r["layers"] / 1000.0
            for r in rs
        )
        totals[str(m)] = {"v3_ms": t_v3, "5a_ms": t_5a, "5b_ms": t_5b, "u4_ms": t_u4, "best_ms": t_all}
        print(
            f"  M={m:4d}: v3={t_v3:6.2f}ms | 5A={t_5a:6.2f}ms ({t_5a-t_v3:+.2f}ms) | "
            f"5B={t_5b:6.2f}ms ({t_5b-t_v3:+.2f}ms) | u4={t_u4:6.2f}ms ({t_u4-t_v3:+.2f}ms) | "
            f"V5_best={t_all:6.2f}ms ({t_all-t_v3:+.2f}ms, {t_v3/t_all:.3f}x)"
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
    print(f"\nRECOMMENDED_V5_U4_SPEC={spec_u4}")
    print(f"RECOMMENDED_V5_ALL_SPEC={spec_all}")
    print(f"SILICON_PARITY_FAILURES={parity_failures} GRAPH_DIFF_FAILURES={graph_diff_failures}")
    print(f"SILICON_FLYDSL_COMPILE_CALLS={compile_calls[0]} SILICON_LATE_JIT={late_jit_total}")

    if out_json:
        payload = {
            "evict_mb": evict_mb,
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
    ap.add_argument("--mutant", default="4w_gemm_i8")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ms", default="256,384,512,640")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--evict-mb", type=int, default=512)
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
        run_silicon_bench(args.out_json, ms, args.reps, args.evict_mb)


if __name__ == "__main__":
    main()
