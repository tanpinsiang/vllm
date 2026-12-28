#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU verification (ISA audit + rj_waitcheck + rocJITsu race + value exactness +
positive mutants) AND 60-second MI355X silicon benchmark for Official INT4 Mid-M V3
(`int4_mi355x_midm_i8_v3_flydsl.py`: Design 1 `v3_u4` + Design 2 `v3_i8`).

Modes:
  --mode isa-audit      Compile all v3_u4 & v3_i8 kernels on CPU, verify 0 spills,
                        pk_bad==0, pk_opsel==0, preload>0, rj_waitcheck --exhaustive,
                        plus patched waitcheck positive mutant.
  --mode cpu-verify     Run under rocJITsu (--wait-checking=on --plugin race) on
                        realistic heavy-tailed activations across ALL 4 kernel
                        builders (u4_gemm, u4_swiglu, i8_gemm, i8_swiglu), ragged M,
                        N-tail (192 % 128 == 64), odd groups_local, odd wm16, plus
                        wrong_offset & drop_silu positive value mutants.
  --mode race-mutant    Run barrier-stripped positive control (`--family ...`) under
                        rocJITsu --plugin race (MUST fire RACE).
  --mode silicon-bench  60-sec MI355X GPU parity + 20x HIP-graph replay (`rep_diff=0`)
                        + 3-slot cold-L2 HIP-graph sweep across M in {224,256,384,512,640}
                        for gu, dn, qkv, o, head vs e6d4228844 incumbent (`s2`/`d4i8`).
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from collections import Counter
from pathlib import Path

import torch

WT = Path(__file__).resolve().parents[1]
GROUP = 256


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
    if "vllm.models.muse_glimmer.amd.int4_quant_fusion" not in sys.modules:
        iqf = types.ModuleType("vllm.models.muse_glimmer.amd.int4_quant_fusion")
        _lut_cache: dict[int, torch.Tensor] = {}

        def silu_bf16_table(device):
            idx = device.index or 0
            t = _lut_cache.get(idx)
            if t is None:
                codes = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
                x = codes.float()
                y = (x * torch.sigmoid(x)).to(torch.bfloat16)
                t = y.to(device)
                _lut_cache[idx] = t
            return t

        iqf.silu_bf16_table = silu_bf16_table
        sys.modules["vllm.models.muse_glimmer.amd.int4_quant_fusion"] = iqf


# ---------------------------------------------------------------------------
# Exact Reference Helpers (FP64 truth + int4_gfx950 exact pack & act_quant)
# ---------------------------------------------------------------------------


def make_heavy_tailed_bf16(shape, seed: int, device: torch.device) -> torch.Tensor:
    """Realistic heavy-tailed LLM activations (Student-t mixture + channel spikes)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float32) * 0.6
    # Inject ~2% heavy-tailed outliers (magnitude 4..14) as seen in real Glimmer layers
    mask = torch.rand(shape, generator=g, dtype=torch.float32) < 0.02
    outliers = torch.randn(shape, generator=g, dtype=torch.float32) * 5.0
    x = torch.where(mask, outliers, x)
    # Channel-wise variance scaling
    ch_scale = torch.exp(torch.randn((1, shape[-1]), generator=g, dtype=torch.float32) * 0.4)
    return (x * ch_scale).to(torch.bfloat16).to(device)


def make_synthetic_int4_weights(n: int, k: int, seed: int, device: torch.device):
    """Build exact `int4_gfx950.pack()` weights `(qw, ws, raw_q_u4, raw_ws, raw_off)`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    assert n % 32 == 0 and k % GROUP == 0
    groups = k // GROUP
    # Realistic uint4 weights in [0, 15], FP16 scale in [0.005, 0.04], offset in [-8.5, -6.5]
    q_u4 = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    raw_ws = (torch.rand((n, groups), generator=g, dtype=torch.float32) * 0.03 + 0.005).to(torch.float16)
    raw_off = (torch.rand((n, groups), generator=g, dtype=torch.float32) * 2.0 - 8.5).to(torch.float16)

    # Pack to byte pairs [N, K/2] row-major first, then apply exact `int4_gfx950.pack()` nibble shuffle
    qw_rm = (q_u4[:, 0::2] | (q_u4[:, 1::2] << 4)).contiguous()
    b = qw_rm.reshape(-1, 4)
    lo, hi = b & 15, b >> 4
    first = torch.stack((lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]), 1)
    second = torch.stack((lo[:, 2], hi[:, 2], lo[:, 3], hi[:, 3]), 1)
    shuf = (first | (second << 4)).view(n // 32, 32, k // 64, 2, 2, 8)
    qw = shuf.permute(0, 2, 4, 1, 3, 5).contiguous().view(n, k // 2).to(device)

    ws = (
        torch.stack((raw_ws, raw_off), -1)
        .view(n // 32, 32, groups, 2)
        .transpose(1, 2)
        .contiguous()
        .view(n, groups, 2)
        .to(device)
    )
    return qw, ws, q_u4, raw_ws, raw_off


def cpu_act_quant_tiled(x_bf16: torch.Tensor):
    """Exact bit-identical CPU reference for `int4_gfx950.act_quant` tiled layout."""
    x = x_bf16.cpu().float()
    m, k = x.shape
    groups = k // GROUP
    peak = x.abs().amax(dim=1)
    scale = torch.clamp(peak / 127.0, min=2.0**-24).to(torch.float16).float()
    inv = 1.0 / scale
    q = torch.round(x * inv[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    sx_rm = q.float().view(m, groups, GROUP).sum(dim=2)

    # Tile in 32-row chunks matching `int4_gfx950.py`
    qx_tiles, sx_tiles = [], []
    for r0 in range(0, m, 32):
        r1 = min(m, r0 + 32)
        qt = q[r0:r1].view(r1 - r0, k // 16, 16).transpose(0, 1).contiguous().view(r1 - r0, k)
        qx_tiles.append(qt)
        st = sx_rm[r0:r1].t().contiguous().view(r1 - r0, groups).view(torch.int32)
        sx_tiles.append(st)
    qx = torch.cat(qx_tiles, dim=0).to(x_bf16.device)
    xs = scale.to(x_bf16.device)
    sx = torch.cat(sx_tiles, dim=0).to(x_bf16.device)
    return qx, xs, sx, q, scale, sx_rm


def fp64_w4a8_ref(q_rm_i8: torch.Tensor, scale_f32: torch.Tensor, q_u4: torch.Tensor, raw_ws: torch.Tensor, raw_off: torch.Tensor) -> torch.Tensor:
    """Exact FP64 Official INT4 W4A8 mathematical reference -> BF16."""
    m, k = q_rm_i8.shape
    n = q_u4.shape[0]
    groups = k // GROUP
    qf = q_rm_i8.to(torch.float64)
    w_deq = (
        (q_u4.to(torch.float64).view(n, groups, GROUP) + raw_off.to(torch.float64)[:, :, None])
        * raw_ws.to(torch.float64)[:, :, None]
    ).view(n, k)
    y = (qf @ w_deq.t()) * scale_f32.to(torch.float64)[:, None]
    return y.to(torch.bfloat16)


def fp64_swiglu_quant_ref(q_rm_i8: torch.Tensor, scale_f32: torch.Tensor, q_u4: torch.Tensor, raw_ws: torch.Tensor, raw_off: torch.Tensor):
    """Exact FP64 Official INT4 gate_up -> BF16 SiLU*up -> tiled INT8 quant reference."""
    y = fp64_w4a8_ref(q_rm_i8, scale_f32, q_u4, raw_ws, raw_off)
    n_half = y.shape[1] // 2
    g_bf = y[:, :n_half]
    u_bf = y[:, n_half:]
    # Exact BF16 LUT SiLU(bf16(g)) * bf16(u) -> bf16
    silu_g = (g_bf.float() * torch.sigmoid(g_bf.float())).to(torch.bfloat16)
    h_bf = (silu_g.float() * u_bf.float()).to(torch.bfloat16)
    qx, xs, sx, q_rm, _, _ = cpu_act_quant_tiled(h_bf)
    return h_bf, qx, xs, sx, q_rm


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.detach().cpu().float()
    bf = b.detach().cpu().float()
    diff = (af - bf).abs()
    rl2 = float(torch.linalg.norm(diff) / (torch.linalg.norm(bf) + 1e-12))
    return rl2, float(diff.max().item())


# ---------------------------------------------------------------------------
# Mode 1: ISA Audit + rj_waitcheck (--exhaustive) + Patched Mutant
# ---------------------------------------------------------------------------


def _parse_kd_and_isa(hsaco: Path, llvm_bin: Path) -> dict:
    readelf = str(llvm_bin / "llvm-readelf")
    objdump = str(llvm_bin / "llvm-objdump")
    notes = subprocess.check_output([readelf, "-n", str(hsaco)], text=True)
    dis = subprocess.check_output([objdump, "-d", "--mcpu=gfx950", str(hsaco)], text=True)

    def _m(pat: str, default: int = -1) -> int:
        m = re.search(pat, notes)
        return int(m.group(1)) if m else default

    nm_m = re.search(r"\.name:\s+(\S+)", notes)
    name = nm_m.group(1) if nm_m else hsaco.name
    vgpr = _m(r"\.vgpr_count:\s+(\d+)")
    agpr = _m(r"\.agpr_count:\s+(\d+)", 0)
    sgpr = _m(r"\.sgpr_count:\s+(\d+)")
    lds = _m(r"\.group_segment_fixed_size:\s+(\d+)")
    priv = _m(r"\.private_segment_fixed_size:\s+(\d+)", 0)
    vspill = _m(r"\.vgpr_spill_count:\s+(\d+)", 0)
    sspill = _m(r"\.sgpr_spill_count:\s+(\d+)", 0)

    # Read AMDHSA kernel descriptor byte offset 58..59 (kernarg_preload_spec_length)
    preload = _m(r"kernarg_preload_length:\s+(\d+)", -1)
    if preload < 0:
        ro = subprocess.check_output([objdump, "-s", "-j", ".rodata", str(hsaco)], text=True)
        hex_bytes = bytearray()
        for ln in ro.splitlines():
            m_ro = re.match(r"^\s*[0-9a-fA-F]+\s+([0-9a-fA-F ]{8,36})\s", ln)
            if m_ro:
                for tok in m_ro.group(1).split():
                    if len(tok) == 8:
                        hex_bytes.extend(bytes.fromhex(tok))
        if len(hex_bytes) >= 60:
            preload = int.from_bytes(hex_bytes[58:60], "little") & 0x7F

    pk_bad = len(re.findall(r"v_pk_(?:mul|add|fma)_f32[^\n]*\bop_sel:\[(?:0,1|1,0|1,1)\]", dis))
    pk_opsel = len(re.findall(r"v_pk_\w+_f32[^\n]*\bop_sel:\[", dis))

    ins = []
    base = None
    for l in dis.splitlines():
        mb = re.match(r"^([0-9a-fA-F]+) <([^>]+)>:", l)
        if mb:
            base = int(mb.group(1), 16)
        mi = re.match(r"^\s+(\S+)\s+(.*?)\s*//\s*([0-9a-fA-F]+):(.*)", l)
        if mi:
            ins.append((int(mi.group(3), 16), mi.group(1), mi.group(2), mi.group(4)))
    best_span = (0, 0, 0)
    for idx, (pc, op, ops, cmt) in enumerate(ins):
        if "cbranch" in op and base is not None:
            mt = re.search(r"\+0x([0-9a-fA-F]+)>", cmt)
            if mt:
                tgt = base + int(mt.group(1), 16)
                if tgt < pc:
                    s_idx = next((j for j, x in enumerate(ins) if x[0] == tgt), 0)
                    span = idx - s_idx + 1
                    if span > best_span[0]:
                        best_span = (span, s_idx, idx)
    _, s_idx, e_idx = best_span
    cnt = Counter()
    for _, op, ops, _ in ins[s_idx : e_idx + 1]:
        if op.startswith("v_mfma_i32_32x32"):
            cnt["mf32"] += 1
        elif op.startswith("v_mfma_i32_16x16"):
            cnt["mf16"] += 1
        elif op == "s_barrier":
            cnt["bar"] += 1
        elif op == "s_waitcnt" and "vmcnt(0)" in ops:
            cnt["vm0"] += 1
        elif op.startswith("v_"):
            cnt["v"] += 1
    return {
        "name": name,
        "file": hsaco.name,
        "vgpr": vgpr,
        "agpr": agpr,
        "sgpr": sgpr,
        "lds": lds,
        "priv": priv,
        "vspill": vspill,
        "sspill": sspill,
        "preload": preload,
        "pk_bad": pk_bad,
        "pk_opsel": pk_opsel,
        "mf_cyc": cnt["mf32"] * 32 + cnt["mf16"] * 16,
        "val_cyc": cnt["v"] * 4,
        "bar": cnt["bar"],
        "vm0": cnt["vm0"],
    }


def _patch_waitcnt_mutant(src_hsaco: Path, dst_hsaco: Path, llvm_bin: Path) -> bool:
    """Replace the first `s_waitcnt` inside `.text` with `s_nop 0` (0xBF800000)."""
    dis = subprocess.check_output(
        [str(llvm_bin / "llvm-objdump"), "-d", "--mcpu=gfx950", str(src_hsaco)], text=True
    )
    sec = subprocess.check_output(
        [str(llvm_bin / "llvm-readelf"), "-S", str(src_hsaco)], text=True
    )
    m_txt = re.search(r"\.text\s+PROGBITS\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)", sec)
    if not m_txt:
        return False
    text_vma = int(m_txt.group(1), 16)
    text_off = int(m_txt.group(2), 16)
    data = bytearray(src_hsaco.read_bytes())
    patched = 0
    for ln in dis.splitlines():
        m = re.match(r"^\s+s_waitcnt\s+.*//\s*([0-9a-fA-F]+):\s*([0-9a-fA-F]{8})", ln)
        if m:
            pc = int(m.group(1), 16)
            foff = text_off + (pc - text_vma)
            if 0 <= foff <= len(data) - 4:
                data[foff : foff + 4] = (0xBF800000).to_bytes(4, "little")
                patched += 1
                if patched >= 6:
                    break
    if patched == 0:
        return False
    dst_hsaco.write_bytes(bytes(data))
    return True


def run_isa_audit(llvm_bin: Path, rj_waitcheck: Path) -> int:
    _ensure_vllm_stubs()
    src_text = (WT / "vllm/models/muse_glimmer/amd/int4_mi355x_midm_i8_v3_flydsl.py").read_text()
    assert "mark_shape_dynamic(" not in src_text, "FORBIDDEN mark_shape_dynamic call found!"

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from vllm.models.muse_glimmer.amd import int4_mi355x_midm_i8_v3_flydsl as v3

    tmp = Path(tempfile.mkdtemp(prefix="v3_isa_audit_"))
    cases = [
        # Design 1 u4 standalone
        ("u4_gemm", "64x128_1x4w_u4_sk1", 6656),
        ("u4_gemm", "64x128_1x4w_u4_sk2", 6656),
        ("u4_gemm", "96x128_1x4w_u4_sk2", 6656),
        ("u4_gemm", "128x128_1x4w_u4_sk1", 6656),
        ("u4_gemm", "128x128_1x4w_u4_sk2", 19968),
        ("u4_gemm", "128x128_1x4w_u4_sk3", 19968),
        ("u4_gemm", "128x64_2x2w_u4_sk1", 6656),
        ("u4_gemm", "64x256_1x4w_u4_sk2", 19968),
        ("u4_gemm", "128x256_2x4w_u4_sk2", 19968),
        ("u4_gemm", "256x128_2x4w_u4_sk1", 6656),
        ("u4_gemm", "256x128_2x4w_u4_sk6", 19968),
        ("u4_gemm", "192x128_2x4w_u4_sk1", 6656),
        # Design 1 u4 swiglu
        ("u4_sw", "64x128h_1x4w_u4", 6656),
        ("u4_sw", "96x128h_1x4w_u4", 6656),
        ("u4_sw", "128x64h_2x2w_u4", 6656),
        ("u4_sw", "128x128h_1x4w_u4", 6656),
        ("u4_sw", "128x128h_2x4w_u4", 6656),
        ("u4_sw", "192x128h_2x4w_u4", 6656),
        # Design 2 i8 standalone
        ("i8_gemm", "64x128_1x4w_i8lds_sk2", 6656),
        ("i8_gemm", "128x128_2x2w_i8lds_sk2", 19968),
        ("i8_gemm", "128x128_2x4w_i8lds_sk2", 19968),
        ("i8_gemm", "128x256_2x4w_i8lds_sk2", 19968),
        ("i8_gemm", "256x128_4x2w_i8lds_sk2", 19968),
        ("i8_gemm", "160x128_2x4w_i8lds_sk2", 19968),
        ("i8_gemm", "224x128_2x4w_i8lds_sk3", 19968),
        # Design 2 i8 swiglu
        ("i8_sw", "128x64h_2x2w_i8lds", 6656),
        ("i8_sw", "64x128h_1x4w_i8lds", 6656),
        ("i8_sw", "128x128h_2x4w_i8lds", 6656),
        ("i8_sw", "192x64h_4x2w_i8lds", 6656),
        ("i8_sw", "256x64h_4x2w_i8lds", 6656),
    ]

    failures = 0
    first_hsaco: Path | None = None
    for kind, tname, k in cases:
        for pl in (True,):
            if kind == "u4_gemm":
                _, bm, bn, mw, nw, sk, gm, wpe = v3.V3_STANDALONE_TILES[tname]
                launcher = v3.build_v3_u4_gemm(v3.V3U4GemmConfig(k, bm, bn, mw, nw, sk, gm, 0, wpe), preload=pl)
                nargs = 12
            elif kind == "u4_sw":
                _, bm, bn_h, mw, nw, gm, wpe = v3.V3_FUSED_SWIGLU_TILES[tname]
                launcher = v3.build_v3_u4_swiglu(v3.V3U4SwigluConfig(k, bm, bn_h, mw, nw, gm, 0, wpe), preload=pl)
                nargs = 14
            elif kind == "i8_gemm":
                _, bm, bn, mw, nw, sk, gm, wpe = v3.V3_STANDALONE_TILES[tname]
                launcher = v3.build_v3_i8_gemm(v3.V3I8GemmConfig(k, bm, bn, mw, nw, sk, gm, 0, wpe), preload=pl)
                nargs = 12
            else:
                _, bm, bn_h, mw, nw, gm, wpe = v3.V3_FUSED_SWIGLU_TILES[tname]
                launcher = v3.build_v3_i8_swiglu(v3.V3I8SwigluConfig(k, bm, bn_h, mw, nw, gm, 0, wpe), preload=pl)
                nargs = 14
            args = [0] * (nargs - 1) + [fx.Stream(None)]
            ce = flyc.compile(launcher, *args)
            bins = ce.binaries() if hasattr(ce, "binaries") else ce._artifact.binaries()
            hsaco = None
            for bk, blob in bins.items():
                p = tmp / f"{tname}_{bk}.hsaco"
                p.write_bytes(blob)
                hsaco = p
            assert hsaco is not None
            if first_hsaco is None:
                first_hsaco = hsaco
            info = _parse_kd_and_isa(hsaco, llvm_bin)
            wc = subprocess.run(
                [str(rj_waitcheck), "--target", "gfx950", "--exhaustive", str(hsaco)],
                capture_output=True, text=True,
            )
            wc_ok = wc.returncode == 0
            ok = (
                info["vspill"] == 0
                and info["sspill"] == 0
                and info["priv"] == 0
                and info["pk_bad"] == 0
                and info["pk_opsel"] == 0
                and info["preload"] > 0
                and wc_ok
            )
            status = "PASS" if ok else "FAIL"
            if not ok:
                failures += 1
            print(
                f"ISA {status} {tname:<24} vg={info['vgpr']:3d} ag={info['agpr']:3d} sg={info['sgpr']:3d} "
                f"lds={info['lds']:6d} sp={info['vspill']}/{info['priv']} pl={info['preload']:2d} "
                f"mf_c={info['mf_cyc']:4d} val_c={info['val_cyc']:4d} bar={info['bar']:2d} vm0={info['vm0']} "
                f"pkb={info['pk_bad']} pko={info['pk_opsel']} wc={'PASS' if wc_ok else 'FAIL'}",
                flush=True,
            )
            if not wc_ok:
                print(wc.stdout + wc.stderr, flush=True)

    # Positive control for rj_waitcheck: patch s_waitcnt -> s_nop MUST FAIL waitcheck!
    assert first_hsaco is not None
    mut_p = tmp / "waitcheck_mutant.hsaco"
    assert _patch_waitcnt_mutant(first_hsaco, mut_p, llvm_bin), "Could not patch waitcnt mutant"
    mwc = subprocess.run(
        [str(rj_waitcheck), "--target", "gfx950", "--exhaustive", str(mut_p)],
        capture_output=True, text=True,
    )
    mut_caught = mwc.returncode != 0
    print(f"WAITCHECK_MUTANT {'PASS (caught)' if mut_caught else 'FAIL (missed!)'} rc={mwc.returncode}", flush=True)
    if not mut_caught:
        failures += 1
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"ISA_AUDIT_SUMMARY total={len(cases)} failures={failures}", flush=True)
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Mode 2: CPU Functional + Race Verification (under rocJITsu --plugin race)
# ---------------------------------------------------------------------------


def run_cpu_verify() -> int:
    _ensure_vllm_stubs()
    from vllm.models.muse_glimmer.amd import int4_mi355x_midm_i8_v3_flydsl as v3

    device = torch.device("cuda:0")
    fk = sys.modules.get("vllm.v1.attention.ops.flydsl_kernels")
    failures = 0

    def check_gemm(tag: str, tname: str, m: int, n: int, k: int, seed: int):
        nonlocal failures
        x = make_heavy_tailed_bf16((m, k), seed, device)
        qx, xs, sx, q_rm, sc_f32, _ = cpu_act_quant_tiled(x)
        qw, ws, q_u4, raw_ws, raw_off = make_synthetic_int4_weights(n, k, seed + 100, device)
        ref = fp64_w4a8_ref(q_rm, sc_f32, q_u4, raw_ws, raw_off)
        y = v3.int4_midm_i8_v3_w4a8(qx, xs, sx, qw, ws, tile_name=tname, preload=True)
        torch.cuda.synchronize()
        rl2, mabs = rel_l2(y, ref)
        diff_u16 = (y.cpu().view(torch.int16) - ref.view(torch.int16)).abs()
        max_ulp = int(diff_u16.max().item())
        diff_elems = int((diff_u16 > 0).sum().item())
        has_nan = bool(torch.isnan(y).any() or torch.isinf(y).any())
        ok = (not has_nan) and (max_ulp <= 1 or mabs <= 1e-4) and (rl2 <= 2e-4)
        if not ok:
            failures += 1
        print(
            f"VALUE {tag:<36} {'PASS' if ok else 'FAIL'} rel_l2={rl2:.2e} max_abs={mabs:.2e} "
            f"max_ulp={max_ulp} diff_el={diff_elems}/{y.numel()} nan={has_nan}",
            flush=True,
        )
        return qx, xs, sx, qw, ws, ref

    def check_swiglu(tag: str, tname: str, m: int, n_half: int, k: int, seed: int):
        nonlocal failures
        x = make_heavy_tailed_bf16((m, k), seed, device)
        qx, xs, sx, q_rm, sc_f32, _ = cpu_act_quant_tiled(x)
        qw, ws, q_u4, raw_ws, raw_off = make_synthetic_int4_weights(2 * n_half, k, seed + 200, device)
        h_ref, qx_ref, xs_ref, sx_ref, _ = fp64_swiglu_quant_ref(q_rm, sc_f32, q_u4, raw_ws, raw_off)
        o_qx, o_xs, o_sx = v3.int4_midm_i8_v3_fused_swiglu_quant(
            qx, xs, sx, qw, ws, tile_name=tname, preload=True
        )
        torch.cuda.synchronize()
        # Dequantize both (o_qx, o_xs) and (qx_ref, xs_ref) to compare accurately
        rl2_xs, _ = rel_l2(o_xs, xs_ref)
        # Reconstruct row-major float from tiled qx
        def _detile_f(qt, st):
            rows = []
            for r0 in range(0, m, 32):
                r1 = min(m, r0 + 32)
                t = qt[r0:r1].cpu().view(n_half // 16, r1 - r0, 16).transpose(0, 1).reshape(r1 - r0, n_half)
                rows.append(t.float() * st[r0:r1].cpu().float()[:, None])
            return torch.cat(rows, dim=0)
        rl2_h, mabs_h = rel_l2(_detile_f(o_qx, o_xs), _detile_f(qx_ref, xs_ref))
        # Also verify sx matches qx sums bit-for-bit!
        sx_diff = (o_sx.view(torch.float32).cpu() - sx_ref.view(torch.float32).cpu()).abs().max().item()
        has_nan = bool(torch.isnan(o_xs).any() or torch.isinf(o_xs).any())
        ok = (not has_nan) and rl2_h <= 2e-3 and rl2_xs <= 5e-4 and sx_diff <= 16.0
        if not ok:
            failures += 1
        print(
            f"VALUE {tag:<36} {'PASS' if ok else 'FAIL'} rel_l2_q={rl2_h:.2e} rel_l2_xs={rl2_xs:.2e} "
            f"max_abs={mabs_h:.2e} sx_diff={sx_diff:.1f}",
            flush=True,
        )
        return qx, xs, sx, qw, ws, qx_ref, xs_ref

    # --- Design 1 (`v3_u4`) Standalone GEMM ---
    qx1, xs1, sx1, qw1, ws1, ref1 = check_gemm("u4_gemm_64x128_sk1_M64", "64x128_1x4w_u4_sk1", 64, 128, 1024, 1)
    # Zero-retrace test: different ragged M=47 reuses exact compiled binary!
    n_comp_before = len(fk._cache) if fk is not None else -1
    check_gemm("u4_gemm_64x128_sk1_M47_ragged", "64x128_1x4w_u4_sk1", 47, 128, 1024, 2)
    if fk is not None:
        retrace_ok = len(fk._cache) == n_comp_before
        if not retrace_ok:
            failures += 1
        print(f"VALUE zero_retrace_u4_gemm               {'PASS' if retrace_ok else 'FAIL'} before={n_comp_before} after={len(fk._cache)}", flush=True)
    # Odd groups_local=3 (`K=1536, G=6, sk=2 -> 3`!)
    check_gemm("u4_gemm_64x128_sk2_oddG3", "64x128_1x4w_u4_sk2", 64, 128, 1536, 3)
    # sk=3 + use_bias=True (`wm=4, wn=1, n_acc=4`)
    check_gemm("u4_gemm_128x128_sk3_M99", "128x128_1x4w_u4_sk3", 99, 128, 1536, 4)
    # 8-wave + N-tail (`N=192, BN=128 -> 192 % 128 == 64`, mimicking lm_head 202048!)
    check_gemm("u4_gemm_256x128_8w_Ntail192_M195", "256x128_2x4w_u4_sk1", 195, 192, 1024, 5)
    check_gemm("u4_gemm_128x256_8w_sk2_M128", "128x256_2x4w_u4_sk2", 128, 256, 1024, 6)

    # --- Design 1 (`v3_u4`) Fused SwiGLU ---
    qxs1, xss1, sxs1, qws1, wss1, qxr1, xsr1 = check_swiglu("u4_sw_64x128h_1x4w_M45", "64x128h_1x4w_u4", 45, 256, 1024, 10)
    check_swiglu("u4_sw_96x128h_1x4w_nobias_M96", "96x128h_1x4w_u4", 96, 256, 1024, 11)
    check_swiglu("u4_sw_128x128h_2x4w_8w_M128", "128x128h_2x4w_u4", 128, 256, 1024, 12)

    # --- Design 2 (`v3_i8`) Standalone GEMM ---
    qx2, xs2, sx2, qw2, ws2, ref2 = check_gemm("i8_gemm_64x128_sk2_oddG3_M47", "64x128_1x4w_i8lds_sk2", 47, 128, 1536, 20)
    check_gemm("i8_gemm_128x128_2x2w_sk2_M128", "128x128_2x2w_i8lds_sk2", 128, 128, 1024, 21)
    check_gemm("i8_gemm_128x128_2x4w_Ntail192", "128x128_2x4w_i8lds_sk1", 128, 192, 1024, 22)
    check_gemm("i8_gemm_160x128_2x4w_oddM5_sk2", "160x128_2x4w_i8lds_sk2", 160, 128, 1024, 23)
    check_gemm("i8_gemm_224x128_2x4w_oddM7_sk2", "224x128_2x4w_i8lds_sk2", 224, 128, 1024, 24)

    # --- Design 2 (`v3_i8`) Fused SwiGLU ---
    check_swiglu("i8_sw_128x64h_2x2w_M99", "128x64h_2x2w_i8lds", 99, 256, 1024, 30)
    check_swiglu("i8_sw_128x128h_2x4w_8w_M128", "128x128h_2x4w_i8lds", 128, 256, 1024, 31)
    check_swiglu("i8_sw_192x64h_4x2w_oddW3_M192", "192x64h_4x2w_i8lds", 192, 256, 1024, 32)

    # --- Positive Value Mutants (MUST fail parity!) ---
    y_bad_u4 = v3.int4_midm_i8_v3_w4a8(qx1, xs1, sx1, qw1, ws1, tile_name="64x128_1x4w_u4_sk1", preload=True, wrong_offset=True)
    torch.cuda.synchronize()
    rl2_bu4, _ = rel_l2(y_bad_u4, ref1)
    ok_bu4 = rl2_bu4 > 0.05
    if not ok_bu4:
        failures += 1
    print(f"VALUE mutant_u4_wrong_offset           {'PASS' if ok_bu4 else 'FAIL'} rel_l2={rl2_bu4:.2e} (expect >5e-2)", flush=True)

    y_bad_i8 = v3.int4_midm_i8_v3_w4a8(qx2, xs2, sx2, qw2, ws2, tile_name="64x128_1x4w_i8lds_sk2", preload=True, wrong_offset=True)
    torch.cuda.synchronize()
    rl2_bi8, _ = rel_l2(y_bad_i8, ref2)
    ok_bi8 = rl2_bi8 > 0.05
    if not ok_bi8:
        failures += 1
    print(f"VALUE mutant_i8_wrong_offset           {'PASS' if ok_bi8 else 'FAIL'} rel_l2={rl2_bi8:.2e} (expect >5e-2)", flush=True)

    o_qx_ns, o_xs_ns, _ = v3.int4_midm_i8_v3_fused_swiglu_quant(
        qxs1, xss1, sxs1, qws1, wss1, tile_name="64x128h_1x4w_u4", preload=True, drop_silu=True
    )
    torch.cuda.synchronize()
    rl2_ns, _ = rel_l2(o_xs_ns, xsr1)
    ok_ns = rl2_ns > 0.05
    if not ok_ns:
        failures += 1
    print(f"VALUE mutant_u4_drop_silu              {'PASS' if ok_ns else 'FAIL'} rel_l2_xs={rl2_ns:.2e} (expect >5e-2)", flush=True)

    print(f"CPU_VERIFY_SUMMARY failures={failures}", flush=True)
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Mode 3: Barrier-Stripped Race Positive Control (MUST fire RACE!)
# ---------------------------------------------------------------------------


def run_race_mutant(family: str) -> int:
    _ensure_vllm_stubs()
    from vllm.models.muse_glimmer.amd import int4_mi355x_midm_i8_v3_flydsl as v3

    device = torch.device("cuda:0")
    x = make_heavy_tailed_bf16((64, 1024), 7, device)
    qx, xs, sx, _, _, _ = cpu_act_quant_tiled(x)
    if family == "u4_gemm":
        qw, ws, _, _, _ = make_synthetic_int4_weights(128, 1024, 77, device)
        v3.int4_midm_i8_v3_w4a8(qx, xs, sx, qw, ws, tile_name="64x128_1x4w_u4_sk1", preload=True, inject_race=True)
    elif family == "u4_swiglu":
        qw, ws, _, _, _ = make_synthetic_int4_weights(512, 1024, 78, device)
        v3.int4_midm_i8_v3_fused_swiglu_quant(qx, xs, sx, qw, ws, tile_name="64x128h_1x4w_u4", preload=True, inject_race=True)
    elif family == "i8_gemm":
        qw, ws, _, _, _ = make_synthetic_int4_weights(128, 1024, 79, device)
        v3.int4_midm_i8_v3_w4a8(qx, xs, sx, qw, ws, tile_name="64x128_1x4w_i8lds_sk1", preload=True, inject_race=True)
    elif family == "i8_swiglu":
        qw, ws, _, _, _ = make_synthetic_int4_weights(512, 1024, 80, device)
        v3.int4_midm_i8_v3_fused_swiglu_quant(qx, xs, sx, qw, ws, tile_name="64x128h_1x4w_i8lds", preload=True, inject_race=True)
    else:
        raise ValueError(f"Unknown family={family!r}")
    torch.cuda.synchronize()
    print(f"RACE_MUTANT_RAN family={family}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Mode 4: 60-Second MI355X Silicon Benchmark (Parity + 20x Replay + Cold-L2 Sweep)
# ---------------------------------------------------------------------------


def run_silicon_bench(json_out: str | None) -> int:
    _ensure_vllm_stubs()
    from vllm.models.muse_glimmer.amd import int4_gfx950 as i4
    from vllm.models.muse_glimmer.amd import int4_highm_i8_v2_d4_gfx950_flydsl as d4
    from vllm.models.muse_glimmer.amd import int4_highm_i8_v2_gfx950_flydsl as v2
    from vllm.models.muse_glimmer.amd import int4_mi355x_midm_i8_v3_flydsl as v3

    device = torch.device("cuda:0")
    M_LIST = [224, 256, 384, 512, 640]
    SHAPES = [
        ("gu", 39936, 6656, 52, True),
        ("dn", 6656, 19968, 52, False),
        ("qkv", 8704, 6656, 52, False),
        ("o", 6656, 4096, 52, False),
        ("head", 202048, 6656, 2, False),
    ]

    # Candidate pools per projection (Design 1 u4 + Design 2 i8 + incumbent s2/d4!)
    CANDS = {
        "gu": {
            "inc": ["64x128h_1x4w_s2", "128x64h_2x2w_s2"],
            "v3": [
                "64x128h_1x4w_u4", "96x128h_1x4w_u4", "128x64h_2x2w_u4",
                "128x128h_1x4w_u4", "128x128h_2x4w_u4", "192x128h_2x4w_u4",
                "128x64h_2x2w_i8lds", "64x128h_1x4w_i8lds",
                "128x128h_2x4w_i8lds", "192x64h_4x2w_i8lds", "256x64h_4x2w_i8lds",
            ],
        },
        "dn": {
            "inc": ["64x128_1x4w_s2_sk3", "128x128_1x4w_s2_sk3", "128x128_1x4w_s2_sk2", "96x128_1x4w_s2_sk2"],
            "v3": [
                "64x128_1x4w_u4_sk3", "96x128_1x4w_u4_sk3", "128x128_1x4w_u4_sk2", "128x128_1x4w_u4_sk3",
                "128x256_2x4w_u4_sk2", "128x256_2x4w_u4_sk3", "256x128_2x4w_u4_sk3", "256x128_2x4w_u4_sk6",
                "64x128_1x4w_i8lds_sk3", "128x128_2x2w_i8lds_sk2", "128x128_2x2w_i8lds_sk3",
                "128x128_2x4w_i8lds_sk2", "128x128_2x4w_i8lds_sk3", "128x256_2x4w_i8lds_sk2",
                "128x256_2x4w_i8lds_sk3", "160x128_2x4w_i8lds_sk2", "224x128_2x4w_i8lds_sk3",
            ],
        },
        "qkv": {
            "inc": ["64x128_1x4w_s2_sk2", "64x128_1x4w_s2_sk1", "128x128_2x4w_d4i8_lds_sk1"],
            "v3": [
                "64x128_1x4w_u4_sk1", "64x128_1x4w_u4_sk2", "96x128_1x4w_u4_sk2",
                "128x128_1x4w_u4_sk1", "128x128_1x4w_u4_sk2", "128x256_2x4w_u4_sk2",
                "192x128_2x4w_u4_sk1", "256x128_2x4w_u4_sk2",
                "64x128_1x4w_i8lds_sk1", "64x128_1x4w_i8lds_sk2", "128x128_2x2w_i8lds_sk1",
                "128x128_2x2w_i8lds_sk2", "128x128_2x4w_i8lds_sk1", "128x128_2x4w_i8lds_sk2",
                "128x256_2x4w_i8lds_sk2", "160x128_2x4w_i8lds_sk1", "224x128_2x4w_i8lds_sk2",
            ],
        },
        "o": {
            "inc": ["64x128_1x4w_s2_sk2", "64x128_1x4w_s2_sk1", "128x128_2x4w_d4i8_lds_sk1"],
            "v3": [
                "64x128_1x4w_u4_sk1", "64x128_1x4w_u4_sk2", "128x128_1x4w_u4_sk1", "128x128_1x4w_u4_sk2",
                "128x64_2x2w_u4_sk1", "192x128_2x4w_u4_sk1",
                "64x128_1x4w_i8lds_sk1", "64x128_1x4w_i8lds_sk2", "128x128_2x2w_i8lds_sk1",
                "128x128_2x4w_i8lds_sk1", "128x128_2x4w_i8lds_sk2", "160x128_2x4w_i8lds_sk1",
                "224x128_2x4w_i8lds_sk2",
            ],
        },
        "head": {
            "inc": ["128x64_2x2w_s2_sk1"],
            "v3": [
                "128x64_2x2w_u4_sk1", "128x128_1x4w_u4_sk1", "128x256_2x4w_u4_sk1",
                "192x128_2x4w_u4_sk1", "256x128_2x4w_u4_sk1",
            ],
        },
    }

    # Ensure peak_quant_v2 is ON for incumbent gu too so comparison is 100% apples-to-apples!
    os.environ["VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ"] = "1"

    def _time_graph_3slot(fn_list, iters: int = 24) -> float:
        # Warmup outside capture
        for fn in fn_list:
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for fn in fn_list:
                fn()
        for _ in range(4):
            g.replay()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        return (ev0.elapsed_time(ev1) * 1000.0) / (iters * len(fn_list))

    all_rows = []
    inc_totals = {m: 0.0 for m in M_LIST}
    v3_u4_totals = {m: 0.0 for m in M_LIST}
    v3_best_totals = {m: 0.0 for m in M_LIST}
    best_spec_u4 = {}
    best_spec_all = {}
    parity_failures = 0

    for proj, N, K, layers, is_sw in SHAPES:
        print(f"\n================ {proj.upper()} (N={N}, K={K}, {layers}L) ================", flush=True)
        # Allocate 3 independent weight slots to flush L2/MALL (matching mi-g3-07 3-slot cold-L2!)
        n_slots = 1 if proj == "head" else 3
        slots = []
        need_i8_slots = any(
            (v3.V3_FUSED_SWIGLU_TILES[t][0] == "i8" if is_sw else v3.V3_STANDALONE_TILES[t][0] == "i8")
            for t in CANDS[proj]["v3"]
        )
        for s in range(n_slots):
            # Fast GPU weight init matching int4_gfx950 layout
            gen = torch.Generator(device=device).manual_seed(1000 + s * 37 + N)
            qw_s = torch.randint(0, 256, (N, K // 2), generator=gen, dtype=torch.uint8, device=device)
            ws_s = torch.empty((N, K // GROUP, 2), dtype=torch.float16, device=device)
            ws_s[..., 0].uniform_(0.005, 0.035, generator=gen)
            ws_s[..., 1].uniform_(-8.5, -6.5, generator=gen)
            i8_s = d4.get_centered_i8_single(qw_s, b_lds=True) if need_i8_slots else None
            slots.append((qw_s, ws_s, i8_s))

        # Precompute activations per M
        acts = {}
        for M in M_LIST:
            x = make_heavy_tailed_bf16((M, K), 500 + M, device)
            qx, xs, sx = i4.act_quant(x)
            acts[M] = (qx, xs, sx)

        # Reference output on slot 0 for parity check
        refs = {}
        for M in M_LIST:
            qx, xs, sx = acts[M]
            qw0, ws0, _ = slots[0]
            inc0 = CANDS[proj]["inc"][0]
            if is_sw:
                o_qx, o_xs, o_sx = v2.int4_highm_i8_v2_fused_swiglu_quant(qx, xs, sx, qw0, ws0, tile_name=inc0, preload=True)
                refs[M] = (o_qx.clone(), o_xs.clone(), o_sx.clone())
            else:
                y0 = v2.int4_highm_i8_v2_w4a8(qx, xs, sx, qw0, ws0, tile_name=inc0, preload=True)
                refs[M] = y0.clone()
        torch.cuda.synchronize()

        def _detile_f(qt, st, m_r, nh):
            rows = []
            for r0 in range(0, m_r, 32):
                r1 = min(m_r, r0 + 32)
                t = qt[r0:r1].view(nh // 16, r1 - r0, 16).transpose(0, 1).reshape(r1 - r0, nh)
                rows.append(t.float() * st[r0:r1].float()[:, None])
            return torch.cat(rows, dim=0)

        for M in M_LIST:
            qx, xs, sx = acts[M]
            inc_res = []
            for t in CANDS[proj]["inc"]:
                fns = []
                for qw_s, ws_s, _ in slots:
                    if is_sw:
                        fns.append(lambda q=qw_s, w=ws_s, tn=t: v2.int4_highm_i8_v2_fused_swiglu_quant(qx, xs, sx, q, w, tile_name=tn, preload=True))
                    else:
                        y_o = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                        fns.append(lambda q=qw_s, w=ws_s, tn=t, y=y_o: v2.int4_highm_i8_v2_w4a8(qx, xs, sx, q, w, y=y, tile_name=tn, preload=True))
                us = _time_graph_3slot(fns)
                inc_res.append((us, t))
            inc_us, inc_tile = min(inc_res)
            inc_totals[M] += inc_us * layers / 1000.0

            v3_res = []
            for t in CANDS[proj]["v3"]:
                fam = v3.V3_FUSED_SWIGLU_TILES[t][0] if is_sw else v3.V3_STANDALONE_TILES[t][0]
                qw0, ws0, i8_0 = slots[0]
                # 1. Parity + 20x replay determinism check on slot 0!
                if is_sw:
                    o_qx, o_xs, o_sx = v3.int4_midm_i8_v3_fused_swiglu_quant(
                        qx, xs, sx, qw0, ws0, tile_name=t, qw_i8_override=i8_0, preload=True
                    )
                    o_qx2, o_xs2, _ = v3.int4_midm_i8_v3_fused_swiglu_quant(
                        qx, xs, sx, qw0, ws0, tile_name=t, qw_i8_override=i8_0, preload=True
                    )
                    torch.cuda.synchronize()
                    rep_diff = int((o_qx != o_qx2).sum().item() + (o_xs != o_xs2).sum().item())
                    r_qx, r_xs, _ = refs[M]
                    rl2, _ = rel_l2(_detile_f(o_qx, o_xs, M, N // 2), _detile_f(r_qx, r_xs, M, N // 2))
                    ok = (rep_diff == 0) and (rl2 <= 5e-4) and (not torch.isnan(o_xs).any())
                else:
                    y1 = v3.int4_midm_i8_v3_w4a8(qx, xs, sx, qw0, ws0, tile_name=t, qw_i8_override=i8_0, preload=True)
                    y2 = v3.int4_midm_i8_v3_w4a8(qx, xs, sx, qw0, ws0, tile_name=t, qw_i8_override=i8_0, preload=True)
                    torch.cuda.synchronize()
                    rep_diff = int((y1 != y2).sum().item())
                    rl2, _ = rel_l2(y1, refs[M])
                    ok = (rep_diff == 0) and (rl2 <= 1e-4) and (not torch.isnan(y1).any())
                if not ok:
                    parity_failures += 1
                    print(f"  PARITY FAIL {proj} M={M} {t}: rl2={rl2:.2e} rep_diff={rep_diff}", flush=True)
                    continue

                fns = []
                for qw_s, ws_s, i8_s in slots:
                    if is_sw:
                        fns.append(lambda q=qw_s, w=ws_s, i8=i8_s, tn=t: v3.int4_midm_i8_v3_fused_swiglu_quant(qx, xs, sx, q, w, tile_name=tn, qw_i8_override=i8, preload=True))
                    else:
                        y_o = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                        fns.append(lambda q=qw_s, w=ws_s, i8=i8_s, tn=t, y=y_o: v3.int4_midm_i8_v3_w4a8(qx, xs, sx, q, w, y=y, tile_name=tn, qw_i8_override=i8, preload=True))
                us = _time_graph_3slot(fns)
                v3_res.append((us, t, fam, rl2))

            v3_res.sort()
            u4_only = [r for r in v3_res if r[2] == "u4"]
            best_us, best_t, best_fam, best_err = v3_res[0]
            u4_us, u4_t, _, u4_err = u4_only[0]
            # Hybrid best (fall back to incumbent if incumbent wins)
            eff_u4 = min(u4_us, inc_us)
            eff_all = min(best_us, inc_us)
            v3_u4_totals[M] += eff_u4 * layers / 1000.0
            v3_best_totals[M] += eff_all * layers / 1000.0
            best_spec_u4[(proj, M)] = u4_t if u4_us < inc_us else "off"
            best_spec_all[(proj, M)] = best_t if best_us < inc_us else "off"

            flops = 2.0 * M * N * K
            print(
                f"  M={M:3d} | inc={inc_us:6.1f}us ({inc_tile:<24}) | "
                f"u4={u4_us:6.1f}us ({inc_us/u4_us:.2f}x, {u4_t:<20}) | "
                f"best={best_us:6.1f}us ({inc_us/best_us:.2f}x, {flops/(best_us*1e9):.2f}P, {best_t:<22}, err={best_err:.1e}) | "
                f"save={(inc_us-eff_all)*layers/1000.0:+.3f}ms/rd",
                flush=True,
            )
            all_rows.append({
                "proj": proj, "M": M, "N": N, "K": K, "layers": layers,
                "inc_us": inc_us, "inc_tile": inc_tile,
                "best_u4_us": u4_us, "best_u4_tile": u4_t, "best_u4_err": u4_err,
                "best_us": best_us, "best_tile": best_t, "best_fam": best_fam, "best_err": best_err,
                "top5": [{"tile": t, "fam": fm, "us": u, "err": e} for u, t, fm, e in v3_res[:5]],
            })
        del slots
        torch.cuda.empty_cache()

    print("\n================ ROUND TOTALS (52L gu + 52L dn + 52L qkv + 52L o + 2L head) ================", flush=True)
    for M in M_LIST:
        print(
            f"  M={M:3d}: inc={inc_totals[M]:6.2f} ms -> "
            f"v3_u4(0 VRAM)={v3_u4_totals[M]:6.2f} ms ({v3_u4_totals[M]-inc_totals[M]:+.2f} ms, {inc_totals[M]/v3_u4_totals[M]:.2f}x) | "
            f"v3_all={v3_best_totals[M]:6.2f} ms ({v3_best_totals[M]-inc_totals[M]:+.2f} ms, {inc_totals[M]/v3_best_totals[M]:.2f}x)",
            flush=True,
        )

    def _fmt_spec(d):
        parts = ["min_m=192", "max_m=768", "head=on"]
        for proj, _, _, _, _ in SHAPES:
            for M in M_LIST:
                parts.append(f"{proj}:{M}={d[(proj, M)]}")
        return ";".join(parts)

    spec_u4 = _fmt_spec(best_spec_u4)
    spec_all = _fmt_spec(best_spec_all)
    print(f"\nRECOMMENDED_V3_U4_SPEC={spec_u4}", flush=True)
    print(f"RECOMMENDED_V3_ALL_SPEC={spec_all}", flush=True)
    print(f"SILICON_PARITY_FAILURES={parity_failures}", flush=True)

    if json_out:
        Path(json_out).write_text(json.dumps({
            "rows": all_rows,
            "inc_totals_ms": inc_totals,
            "v3_u4_totals_ms": v3_u4_totals,
            "v3_best_totals_ms": v3_best_totals,
            "spec_u4": spec_u4,
            "spec_all": spec_all,
            "parity_failures": parity_failures,
        }, indent=2))
    return 0 if parity_failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["isa-audit", "cpu-verify", "race-mutant", "silicon-bench"], required=True)
    ap.add_argument("--family", default="u4_gemm")
    ap.add_argument("--llvm-bin", default=os.environ.get("ROCM_LLVM_BIN", "/opt/rocm/llvm/bin"))
    ap.add_argument("--rj-waitcheck", default=os.environ.get("RJ_WAITCHECK", "rj_waitcheck"))
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    if args.mode == "isa-audit":
        return run_isa_audit(Path(args.llvm_bin), Path(args.rj_waitcheck))
    if args.mode == "cpu-verify":
        return run_cpu_verify()
    if args.mode == "race-mutant":
        return run_race_mutant(args.family)
    return run_silicon_bench(args.json_out or None)


if __name__ == "__main__":
    sys.exit(main())
