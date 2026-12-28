# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` (`gfx1151`, `--mode race`) + `rj_waitcheck --exhaustive`
verification for Strix Halo Large-M Prefill W4A8 & Split-Wave Union-LDS
Fused SwiGLU+Quant v1 (`iu8_alds`, `iu4_alds`, `iu8_sw_split`, `iu4_sw_split`).

Verifies **literal `diff_bytes == 0`** against an exact CPU reference matching
`int4_rdna3.w4a8` + `fused_silu_and_mul_int8_quant` on realistic heavy-tailed
activations, odd non-tile-multiple `M`, both `seg_parts in {1, 4}`, both
`single_round in {False, True}`, zero-retrace dynamic `M`, positive accuracy
mutants (`drop_k_tail`), AND `--mode race --expect-race` barrier controls
across BOTH Design 1 (`iu8`) & Design 2 (`iu4`)!
"""

from __future__ import annotations

import argparse
import importlib.util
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
AMD_DIR = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd"


def _setup_imports():
    pkg_ver = types.ModuleType("packaging.version")
    pkg_ver.Version = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s)))
    pkg = types.ModuleType("packaging")
    pkg.version = pkg_ver
    sys.modules.setdefault("packaging", pkg)
    sys.modules.setdefault("packaging.version", pkg_ver)

    for mn, path in [
        ("vllm", [str(REPO_ROOT / "vllm")]),
        ("vllm.models", [str(REPO_ROOT / "vllm" / "models")]),
        (
            "vllm.models.muse_glimmer",
            [str(REPO_ROOT / "vllm" / "models" / "muse_glimmer")],
        ),
        ("vllm.models.muse_glimmer.amd", [str(AMD_DIR)]),
        ("vllm.platforms", [str(REPO_ROOT / "vllm" / "platforms")]),
    ]:
        if mn not in sys.modules:
            m = types.ModuleType(mn)
            m.__path__ = path
            sys.modules[mn] = m

    envs = types.ModuleType("vllm.envs")
    envs.VLLM_ROCM_GLIMMER_INT4_PREFILL = True
    envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1 = True
    envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC = "auto"
    sys.modules["vllm.envs"] = envs
    sys.modules["vllm"].envs = envs

    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: types.SimpleNamespace(
        info=lambda *a, **k: None,
        info_once=lambda *a, **k: None,
        warning=lambda *a, **k: None,
    )
    sys.modules["vllm.logger"] = logger_mod

    k_stub = types.ModuleType("vllm.models.muse_glimmer.amd.int4_rdna3_kernels")
    k_stub.GROUP = 256
    sys.modules[k_stub.__name__] = k_stub

    spec = importlib.util.spec_from_file_location(
        "vllm.models.muse_glimmer.amd.int4_strix_prefill_w4a8_v1_flydsl",
        str(AMD_DIR / "int4_strix_prefill_w4a8_v1_flydsl.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pack_w4a8(qw_raw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor):
    """Exact mirror of `int4_rdna3.pack('w4a8', qw, ws, off)` on CPU."""
    n, half = qw_raw.shape
    b0, b1, b2, b3 = qw_raw.reshape(n, -1, 4).unbind(-1)
    words = torch.stack(
        (
            (b0 & 15) | (b2 << 4),
            (b0 >> 4) | (b2 & 240),
            (b1 & 15) | (b3 << 4),
            (b1 >> 4) | (b3 & 240),
        ),
        dim=-1,
    )
    codes = words.view(n // 32, 32, half // 16, 16).transpose(1, 2)

    def tile(t):
        return t.reshape(n // 32, 32, -1).transpose(1, 2).reshape(n, -1).contiguous()

    return codes.reshape(n, half).contiguous(), tile(ws), tile(off)


def _make_data(m: int, n: int, k: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    groups = k // 256
    # Heavy-tailed INT8 activations + realistic per-group scales/offsets
    x = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.45
    spikes = (torch.rand((m, k), generator=g) < 0.02).to(torch.float32)
    x = x + spikes * (torch.randn((m, k), generator=g, dtype=torch.float32) * 3.0)
    peak = x.abs().amax(dim=1)
    scale = (peak / 127.0).clamp(min=2.0**-24).to(torch.float16).to(torch.float32)
    qx = (
        torch.round(x / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    )
    sx = (
        qx.to(torch.int32)
        .view(m, groups, 256)
        .sum(dim=2, dtype=torch.int32)
        .contiguous()
    )

    codes_u4 = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    qw_raw = (codes_u4[:, 0::2] | (codes_u4[:, 1::2] << 4)).contiguous()
    ws = (
        (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.05 + 0.08)
        .to(torch.float16)
        .contiguous()
    )
    off = (
        (torch.randn((n, groups), generator=g, dtype=torch.float32) * 2.0 - 7.5)
        .to(torch.float16)
        .contiguous()
    )
    qw_p, ws_p, off_p = _pack_w4a8(qw_raw, ws, off)
    return qx, scale, sx, qw_p, ws_p, off_p, codes_u4, ws, off


def _ref_w4a8_cpu(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    codes_u4: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    seg_parts: int = 1,
) -> torch.Tensor:
    """Exact bit-for-bit FP32 accumulation mirror of `int4_rdna3.w4a8`."""
    m, k = qx.shape
    n = codes_u4.shape[0]
    groups = k // 256
    short, extra = divmod(groups, seg_parts)
    ends = []
    last = -1
    for p in range(seg_parts):
        last += short + (p < extra)
        ends.append(last)
    part = torch.zeros((m, n), dtype=torch.float32)
    total = torch.zeros((m, n), dtype=torch.float32)
    qx_i = qx.to(torch.int32).view(m, groups, 256)
    w_i = codes_u4.to(torch.int32).view(n, groups, 256)
    for g in range(groups):
        dot = (qx_i[:, g, :] @ w_i[:, g, :].t()).to(torch.float32)
        ws_g = ws[:, g].to(torch.float32)[None, :]
        of_g = off[:, g].to(torch.float32)[None, :]
        sx_g = sx[:, g].to(torch.float32)[:, None]
        # Exact FMA order: part = fma(ws, fma(off, sx, dot), part)
        inner = torch.addcmul(dot, of_g, sx_g)
        part = torch.addcmul(part, ws_g, inner)
        if seg_parts > 1 and g in ends:
            total = part.clone() if g == ends[0] else total + part
            part.zero_()
    res = total if seg_parts > 1 else part
    return (res * xs[:, None]).to(torch.bfloat16)


def _ref_swiglu_quant_cpu(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    codes_u4: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
):
    gu = _ref_w4a8_cpu(qx, xs, sx, codes_u4, ws, off, seg_parts=1)
    half_n = gu.shape[1] // 2
    g_bf = gu[:, :half_n].to(torch.float32)
    u_bf = gu[:, half_n:].to(torch.float32)
    act = g_bf / (1.0 + torch.exp(-g_bf))
    if not single_round:
        act = act.to(torch.bfloat16).to(torch.float32)
    h = (act * u_bf).to(torch.bfloat16)
    hf = h.to(torch.float32)
    peak = hf.abs().amax(dim=1)
    sc = (peak / 127.0).clamp(min=2.0**-24).to(torch.float16).to(torch.float32)
    q_out = torch.round(hf / sc[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    sx_out = (
        q_out.to(torch.int32)
        .view(qx.shape[0], half_n // 256, 256)
        .sum(dim=2, dtype=torch.int32)
    )
    return q_out, sc, sx_out


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().view(torch.uint8)
    bb = b.cpu().contiguous().view(torch.uint8)
    return int((ab != bb).sum().item())


def _dump_hsacos(mod) -> int:
    dump_dir = os.environ.get("RG_DUMP", "")
    if not dump_dir:
        return 0
    os.makedirs(dump_dir, exist_ok=True)
    n_dumped = 0
    seen: set[int] = set()
    for k, comp in mod._compiled.items():
        b = (
            comp.binaries()
            if callable(getattr(comp, "binaries", None))
            else getattr(comp, "binaries", None)
        )
        items = (
            list(b.items())
            if isinstance(b, dict)
            else ([(str(k), b)] if isinstance(b, (bytes, bytearray)) else [])
        )
        for name, data in items:
            if not isinstance(data, (bytes, bytearray)) or data[:4] != b"\x7fELF":
                continue
            h = hash(bytes(data))
            if h in seen:
                continue
            seen.add(h)
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))[:120]
            with open(
                os.path.join(dump_dir, f"{n_dumped:03d}_{safe}.hsaco"), "wb"
            ) as f:
                f.write(data)
            n_dumped += 1
    return n_dumped


def run_verify() -> int:
    mod = _setup_imports()
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        if not ok:
            fails += 1
        print(f"VALUE {tag} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    # 1. All 3 W4A8 GEMM engines (`iu8_ks_alds`, `iu4_ks_alds`, `iu8_wlds`) across
    #    odd non-tile-multiple M, k64 & k128, seg_parts in {1, 4}!
    w4a8_cases = [
        ("iu8_128x128_2x4_tm4_tn2_k128_db", 129, 128, 768, 1, 101),
        ("iu8_128x128_2x4_tm4_tn2_k64_db", 131, 128, 768, 1, 102),
        ("iu8_128x64_2x2_tm4_tn2_k64_db", 129, 128, 1024, 4, 103),
        ("iu4_64x128_2x4_tm2_tn2_k64_db", 67, 128, 768, 1, 104),
        ("iu4_64x128_2x4_tm2_tn2_k128_db", 65, 128, 768, 1, 105),
        ("iu4_96x128_2x4_tm3_tn2_k64_db", 97, 128, 768, 1, 106),
        ("iu4_96x128_2x4_tm3_tn2_k128_db", 99, 128, 768, 1, 107),
        ("iu4_64x192_2x4_tm2_tn3_k64_db", 67, 224, 512, 1, 108),
        ("wlds_128x128_2x4_tm4_tn2_k64", 131, 128, 768, 1, 109),
        ("wlds_128x128_2x4_tm4_tn2_k128", 129, 128, 768, 1, 110),
        ("wlds_128x128_4x2_tm2_tn4_k64", 131, 128, 768, 1, 111),
        ("wlds_128x128_4x2_tm2_tn4_k128", 129, 128, 768, 1, 112),
        ("wlds_192x128_4x2_tm3_tn4_k64", 193, 128, 512, 1, 113),
        ("wlds_192x128_4x2_tm3_tn4_k128", 195, 128, 512, 1, 114),
        ("wlds_96x192_2x4_tm3_tn3_k64", 97, 224, 512, 1, 115),
        ("wlds_256x128_4x4_tm4_tn2_k64", 257, 128, 512, 1, 116),
        ("wlds_128x64_2x2_tm4_tn2_k128", 129, 128, 1024, 4, 117),
    ]
    for cname, m, n, k, sp, seed in w4a8_cases:
        qx, xs, sx, qw_p, ws_p, off_p, codes_u4, ws, off = _make_data(m, n, k, seed)
        ref = _ref_w4a8_cpu(qx, xs, sx, codes_u4, ws, off, seg_parts=sp)
        cfg = mod.STRIX_PREFILL_W4A8_CANDIDATES[cname]
        got = mod.strix_prefill_w4a8(
            qx.cuda(),
            xs.cuda(),
            sx.cuda(),
            qw_p.cuda(),
            ws_p.cuda(),
            off_p.cuda(),
            config=cfg,
            seg_parts=sp,
        )
        torch.accelerator.synchronize()
        db = _diff_bytes(got, ref)
        report(f"w4a8_{cname}_m{m}_s{sp}", db == 0, f"diff_bytes={db}")

    # 2. All 3 Fused SwiGLU+Quant engines (`iu8_ks_sw_split`, `iu4_ks_sw_split`,
    # `iu8_wlds_sw`!)
    sw_cases = [
        ("iu8_sw_128x64_2x4_tm4_tn2_k128_db", 129, 512, 768, False, 201),
        ("iu8_sw_128x64_2x4_tm4_tn2_k64_db", 131, 512, 768, True, 202),
        ("iu4_sw_64x64_2x4_tm2_tn2_k64_db", 67, 512, 768, False, 203),
        ("iu4_sw_64x64_2x4_tm2_tn2_k128_db", 65, 512, 768, True, 204),
        ("iu4_sw_96x64_2x4_tm3_tn2_k64_db", 97, 512, 768, False, 205),
        ("iu4_sw_96x64_2x4_tm3_tn2_k128_db", 99, 512, 768, True, 206),
        ("iu4_sw_64x96_2x4_tm2_tn3_k64_db", 65, 1536, 512, False, 207),
        ("wlds_sw_128x64_2x4_tm4_tp1_k64", 131, 512, 768, False, 208),
        ("wlds_sw_128x64_2x4_tm4_tp1_k128", 129, 512, 768, True, 209),
        ("wlds_sw_128x64_4x2_tm2_tp2_k64", 131, 512, 768, False, 210),
        ("wlds_sw_128x64_4x2_tm2_tp2_k128", 129, 512, 768, True, 211),
        ("wlds_sw_192x64_4x2_tm3_tp2_k64", 193, 512, 512, False, 212),
        ("wlds_sw_192x64_4x2_tm3_tp2_k128", 195, 512, 512, True, 213),
        ("wlds_sw_256x64_4x4_tm4_tp1_k64", 257, 512, 512, False, 214),
        ("wlds_sw_96x128_2x4_tm3_tp2_k64", 97, 1024, 512, False, 215),
        ("wlds_sw_64x128_2x4_tm2_tp2_k64", 65, 1024, 512, True, 216),
    ]
    for cname, m, n, k, sr, seed in sw_cases:
        qx, xs, sx, qw_p, ws_p, off_p, codes_u4, ws, off = _make_data(m, n, k, seed)
        ref_q, ref_xs, ref_sx = _ref_swiglu_quant_cpu(
            qx, xs, sx, codes_u4, ws, off, single_round=sr
        )
        cfg = mod.STRIX_PREFILL_SWIGLU_CANDIDATES[cname]
        got_q, got_xs, got_sx = mod.strix_prefill_swiglu_quant(
            qx.cuda(),
            xs.cuda(),
            sx.cuda(),
            qw_p.cuda(),
            ws_p.cuda(),
            off_p.cuda(),
            single_round=sr,
            config=cfg,
        )
        torch.accelerator.synchronize()
        db_q = _diff_bytes(got_q, ref_q)
        db_xs = _diff_bytes(got_xs, ref_xs)
        db_sx = _diff_bytes(got_sx, ref_sx)
        report(
            f"swiglu_{cname}_m{m}_sr{int(sr)}",
            db_q == 0 and db_xs == 0 and db_sx == 0,
            f"db_q={db_q} db_xs={db_xs} db_sx={db_sx}",
        )

    # 3. Direct helper check for adaptive `gpw=39` (`m=257`, `half_n=9984 -> 39 groups`)
    g_h = torch.Generator(device="cpu").manual_seed(309)
    h_big = (torch.randn((257, 9984), generator=g_h, dtype=torch.float32) * 0.6).to(
        torch.bfloat16
    )
    hf_big = h_big.to(torch.float32)
    rp_big = hf_big.abs().amax(dim=1, keepdim=True)
    sc_ref = (
        (rp_big.squeeze(1) / 127.0)
        .clamp(min=2.0**-24)
        .to(torch.float16)
        .to(torch.float32)
    )
    q_ref = torch.round(hf_big / sc_ref[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    sx_ref = q_ref.to(torch.int32).view(257, 39, 256).sum(dim=2, dtype=torch.int32)
    got_q39, got_xs39, got_sx39 = mod.strix_pf_peak_act_quant(
        h_big.cuda(), rp_big.cuda()
    )
    torch.accelerator.synchronize()
    db_39 = (
        _diff_bytes(got_q39, q_ref)
        + _diff_bytes(got_xs39, sc_ref)
        + _diff_bytes(got_sx39, sx_ref)
    )
    report("helper_peak_act_quant_gpw39", db_39 == 0, f"diff_bytes={db_39}")

    # 4. Dynamic-M zero-retrace check (on `iu8_wlds`!)
    c0 = mod.get_compile_count()
    qx, xs, sx, qw_p, ws_p, off_p, codes_u4, ws, off = _make_data(73, 128, 768, 301)
    ref = _ref_w4a8_cpu(qx, xs, sx, codes_u4, ws, off, seg_parts=1)
    got = mod.strix_prefill_w4a8(
        qx.cuda(),
        xs.cuda(),
        sx.cuda(),
        qw_p.cuda(),
        ws_p.cuda(),
        off_p.cuda(),
        config=mod.STRIX_PREFILL_W4A8_CANDIDATES["wlds_128x128_2x4_tm4_tn2_k128"],
        seg_parts=1,
    )
    torch.accelerator.synchronize()
    c1 = mod.get_compile_count()
    db_dyn = _diff_bytes(got, ref)
    report(
        "dynamic_m_zero_retrace",
        c1 == c0 and db_dyn == 0,
        f"new_compiles={c1 - c0} db={db_dyn}",
    )

    # 5. Positive accuracy mutants (`drop_k_tail`) across ALL 3 engines MUST fail!
    for mtag, is_sw, cname in [
        ("iu4_ks", False, "iu4_96x128_2x4_tm3_tn2_k64_db"),
        ("iu8_wlds", False, "wlds_128x128_2x4_tm4_tn2_k128"),
        ("iu8_wlds_sw", True, "wlds_sw_128x64_2x4_tm4_tp1_k128"),
    ]:
        n_m = 512 if is_sw else 128
        qx_m, xs_m, sx_m, qw_m, ws_m, off_m, cu4_m, wsm, offm = _make_data(
            128, n_m, 512, 401
        )
        if is_sw:
            rq, _, _ = _ref_swiglu_quant_cpu(
                qx_m, xs_m, sx_m, cu4_m, wsm, offm, single_round=False
            )
            gq, _, _ = mod.strix_prefill_swiglu_quant(
                qx_m.cuda(),
                xs_m.cuda(),
                sx_m.cuda(),
                qw_m.cuda(),
                ws_m.cuda(),
                off_m.cuda(),
                single_round=False,
                config=mod.STRIX_PREFILL_SWIGLU_CANDIDATES[cname],
                _mutant="drop_k_tail",
            )
            torch.accelerator.synchronize()
            db_m = _diff_bytes(gq, rq)
        else:
            rf = _ref_w4a8_cpu(qx_m, xs_m, sx_m, cu4_m, wsm, offm, seg_parts=1)
            gf = mod.strix_prefill_w4a8(
                qx_m.cuda(),
                xs_m.cuda(),
                sx_m.cuda(),
                qw_m.cuda(),
                ws_m.cuda(),
                off_m.cuda(),
                config=mod.STRIX_PREFILL_W4A8_CANDIDATES[cname],
                seg_parts=1,
                _mutant="drop_k_tail",
            )
            torch.accelerator.synchronize()
            db_m = _diff_bytes(gf, rf)
        report(f"mutant_{mtag}_drop_k_caught", db_m > 1000, f"diff_bytes={db_m}")

    dumped = _dump_hsacos(mod)
    print(f"DUMPED_HSACOS={dumped}", flush=True)
    return 1 if fails else 0


def run_race_control(which: str) -> int:
    mod = _setup_imports()
    if which in mod.STRIX_PREFILL_W4A8_CANDIDATES:
        qx, xs, sx, qw_p, ws_p, off_p, *_ = _make_data(64, 128, 512, 901)
        _ = mod.strix_prefill_w4a8(
            qx.cuda(),
            xs.cuda(),
            sx.cuda(),
            qw_p.cuda(),
            ws_p.cuda(),
            off_p.cuda(),
            config=mod.STRIX_PREFILL_W4A8_CANDIDATES[which],
            seg_parts=1,
            _strip_barrier=True,
        )
    else:
        qx, xs, sx, qw_p, ws_p, off_p, *_ = _make_data(64, 512, 512, 902)
        _ = mod.strix_prefill_swiglu_quant(
            qx.cuda(),
            xs.cuda(),
            sx.cuda(),
            qw_p.cuda(),
            ws_p.cuda(),
            off_p.cuda(),
            single_round=False,
            config=mod.STRIX_PREFILL_SWIGLU_CANDIDATES[which],
            _strip_barrier=True,
        )
    torch.accelerator.synchronize()
    _dump_hsacos(mod)
    print(f"VALUE race_{which}_ran PASS done", flush=True)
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
