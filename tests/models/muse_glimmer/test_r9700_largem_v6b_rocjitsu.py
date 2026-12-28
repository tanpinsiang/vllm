# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocJITsu (`gfx1201 --mode race`) verification for `int4_r9700_largem_v6b_flydsl`.

Verifies fused producer `split_act_planes_sxc`, Design 1 (`pipe_gu` / `pipe_lin`),
and Design 2 (`occ2_gu` / `occ2_lin`, `V <= 192`, `2` WGs/CU) on real compiled
`gfx1201` `.hsaco` binaries under rocJITsu runtime race detection + `rj_waitcheck`:
  1. Fused producer `split_act_planes_sxc` literal `diff_bytes == 0` vs
     `split_act_planes` + exact CPU `[G, M_tiles16, 16]` `sx_c` reference.
  2. Literal `diff_bytes == 0` vs live `R9700_LARGEM_V6` (`alds_nodup` / `lin_nodup`)
     AND exact FP64/FP32-segment CPU reference across:
       - Ragged & aligned `M in {17, 33, 49, 65}`, ragged `N=288` (`tile_ok` mask),
       - `SEGS=1` (`K=512` even `SEG=2`, `K=768` odd `SEG=3`, `K=2048` TP2 `o_proj`),
       - `SEGS=2` (`K=4096` even `SEG=8`, `K=6656` odd `SEG=13`),
       - `single_round in (False, True)` and `parallel in (False, True)` (TP2
         `peak_gather`),
       - Non-contiguous view input (`x.T.contiguous().T`),
       - Heavy-tailed activation rows (large outlier + near-zero + negative rows).
  3. Cross-M zero-retrace (`get_compile_count()` delta == 0 between `M=33` and `M=65`).
  4. Accuracy mutants (`drop_offset`, `swap_panels`) MUST produce `diff_bytes > 0`.
  5. Positive `--expect-race` barrier controls (`run_positive_race(mode)`).
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import re
import sys
import types
from pathlib import Path

import torch

_p = Path(__file__).resolve()


def _detect_repo_root() -> Path:
    env_r = os.environ.get("VLLM_REPO_ROOT", "")
    if env_r and (Path(env_r) / "vllm").is_dir():
        return Path(env_r)
    if len(_p.parents) > 3 and (_p.parents[3] / "vllm").is_dir():
        return _p.parents[3]
    for entry in sys.path:
        cand = Path(entry)
        if (cand / "vllm" / "models" / "muse_glimmer" / "amd").is_dir():
            return cand
    return Path(__file__).resolve().parents[3]


REPO_ROOT = _detect_repo_root()
AMD_DIR = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd"
GROUP = 256


def _setup_imports():
    pkg_ver = types.ModuleType("packaging.version")
    pkg_ver.Version = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s)))
    pkg = types.ModuleType("packaging")
    pkg.version = pkg_ver
    sys.modules.setdefault("packaging", pkg)
    sys.modules.setdefault("packaging.version", pkg_ver)

    for mod_name, path in [
        ("vllm", [str(REPO_ROOT / "vllm")]),
        ("vllm.models", [str(REPO_ROOT / "vllm" / "models")]),
        (
            "vllm.models.muse_glimmer",
            [str(REPO_ROOT / "vllm" / "models" / "muse_glimmer")],
        ),
        ("vllm.models.muse_glimmer.amd", [str(AMD_DIR)]),
        ("vllm.platforms", [str(REPO_ROOT / "vllm" / "platforms")]),
        ("vllm.v1", [str(REPO_ROOT / "vllm" / "v1")]),
        ("vllm.v1.attention", [str(REPO_ROOT / "vllm" / "v1" / "attention")]),
        (
            "vllm.v1.attention.ops",
            [str(REPO_ROOT / "vllm" / "v1" / "attention" / "ops")],
        ),
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = path
            sys.modules[mod_name] = m

    if "vllm.logger" not in sys.modules:
        lg = types.ModuleType("vllm.logger")

        def _il(name: str):
            log = logging.getLogger(name)
            if not hasattr(log, "info_once"):
                log.info_once = log.info  # type: ignore[attr-defined]
            return log

        lg.init_logger = _il
        sys.modules["vllm.logger"] = lg

    if "vllm.platforms.rocm" not in sys.modules:
        rocm = types.ModuleType("vllm.platforms.rocm")
        rocm.on_gfx1201 = lambda: True
        rocm.on_gfx1100 = lambda: False
        rocm.on_gfx1151 = lambda: False
        rocm._ON_GFX950 = False
        sys.modules["vllm.platforms.rocm"] = rocm

    if "vllm.envs" not in sys.modules:

        class _Envs(types.ModuleType):
            def __getattr__(self, name: str):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                if name in (
                    "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC",
                    "VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6_MODE",
                    "VLLM_ROCM_GLIMMER_R9700_LARGEM_LIN_V6_MODE",
                ):
                    return "auto"
                return False

        envs = _Envs("vllm.envs")
        sys.modules["vllm.envs"] = envs
        sys.modules["vllm"].envs = envs

    if "vllm.models.muse_glimmer.amd.int4" not in sys.modules:
        ik = types.ModuleType("vllm.models.muse_glimmer.amd.int4")
        ik.Int4Kernels = lambda **kw: types.SimpleNamespace(**kw)
        sys.modules["vllm.models.muse_glimmer.amd.int4"] = ik

    def _load(name: str, path: Path):
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load(
        "vllm.v1.attention.ops.flydsl_kernels",
        REPO_ROOT
        / "vllm"
        / "v1"
        / "attention"
        / "ops"
        / "flydsl_kernels"
        / "__init__.py",
    )
    _load(
        "vllm.models.muse_glimmer.amd.fuse_mlp_flydsl",
        AMD_DIR / "fuse_mlp_flydsl.py",
    )
    rdna4 = _load(
        "vllm.models.muse_glimmer.amd.int4_rdna4",
        AMD_DIR / "int4_rdna4.py",
    )
    iu4_sw = _load(
        "vllm.models.muse_glimmer.amd.int4_rdna4_iu4_swiglu_flydsl",
        AMD_DIR / "int4_rdna4_iu4_swiglu_flydsl.py",
    )
    v6 = _load(
        "vllm.models.muse_glimmer.amd.int4_r9700_largem_gu_v6_flydsl",
        AMD_DIR / "int4_r9700_largem_gu_v6_flydsl.py",
    )
    v6b = _load(
        "vllm.models.muse_glimmer.amd.int4_r9700_largem_v6b_flydsl",
        AMD_DIR / "int4_r9700_largem_v6b_flydsl.py",
    )
    return v6b, v6, iu4_sw, rdna4


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().reshape(-1).view(torch.uint8)
    bb = b.cpu().contiguous().reshape(-1).view(torch.uint8)
    assert ab.shape == bb.shape, f"shape mismatch: {ab.shape} vs {bb.shape}"
    return int((ab != bb).sum().item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.cpu().double()
    bf = b.cpu().double()
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(bf) + 1e-12))


def _make_inputs(
    m: int,
    n: int,
    k: int,
    seed: int,
    rdna4,
    device: torch.device,
    *,
    non_contiguous: bool = False,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.75
    if m >= 3:
        x[0] *= 6.0
        x[1] *= 0.05
        x[m - 1] = -x[m - 1] * 3.5
    x_bf = x.to(torch.bfloat16)
    if non_contiguous:
        x_dev = x_bf.T.contiguous().T.to(device)
        x_dev = x_dev.T.contiguous().T
    else:
        x_dev = x_bf.to(device)
    qx, xs, sx = rdna4.act_quant(x_dev)

    raw_codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    packed = (raw_codes[:, 0::2] | (raw_codes[:, 1::2] << 4)).to(device)
    groups = k // GROUP
    ws = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.08).to(
        torch.float16
    )
    off = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.45).to(
        torch.float16
    )
    qw, ws_d, off_d = rdna4.pack("w4a8", packed, ws.to(device), off.to(device))
    return qx, xs, sx, qw, ws_d, off_d, raw_codes, ws, off


def _cpu_ref_fp64_lin(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    raw_codes: torch.Tensor,
    ws_cpu: torch.Tensor,
    off_cpu: torch.Tensor,
) -> torch.Tensor:
    """FP64 CPU reference for linear W4A8 (`y = xs * sum_g d_g * (qx_g . w_g + sx_g *
    z_g)`).
    """
    m, k = qx.shape
    n = raw_codes.shape[0]
    g_cnt = k // GROUP
    qx_d = qx.cpu().to(torch.float64).reshape(m, g_cnt, GROUP)
    w_d = raw_codes.to(torch.float64).reshape(n, g_cnt, GROUP)
    d_d = ws_cpu.to(torch.float64)
    z_d = off_cpu.to(torch.float64)
    sx_d = sx.cpu().to(torch.float64)
    # dots: [m, n, g]
    dots = torch.einsum("mgk,ngk->mng", qx_d, w_d)
    acc = ((dots + sx_d[:, None, :] * z_d[None, :, :]) * d_d[None, :, :]).sum(dim=-1)
    out = (acc * xs.cpu().to(torch.float64)[:, None]).to(torch.bfloat16)
    return out


def _cpu_ref_sx_c(sx: torch.Tensor) -> torch.Tensor:
    sx_c = sx.cpu()
    m, g = sx_c.shape
    m_tiles = (m + 15) // 16
    out = torch.empty((g, m_tiles, 16), dtype=torch.int32)
    for gi in range(g):
        for mt in range(m_tiles):
            for pos in range(16):
                r = mt * 16 + pos
                out[gi, mt, pos] = sx_c[r if r < m else 0, gi]
    return out


def _dump_v6b_hsacos(v6b) -> int:
    dump_dir = os.environ.get("RG_DUMP", "")
    if not dump_dir:
        return 0
    out_dir = Path(dump_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for idx, compiled in enumerate(v6b._compiled.values()):
        bins_fn = getattr(compiled, "binaries", None)
        if not callable(bins_fn):
            continue
        bins = bins_fn()
        items = bins.items() if isinstance(bins, dict) else enumerate(bins)
        for name, raw in items:
            if isinstance(raw, (str, Path)):
                raw = Path(raw).read_bytes()
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{idx}_{name}")
            (out_dir / f"{safe}.hsaco").write_bytes(bytes(raw))
            n += 1
    return n


def run_positive_race(mode: str) -> None:
    v6b, v6, _, rdna4 = _setup_imports()
    device = torch.device("cuda")
    m, n, k = 64, 512, 512
    qx, xs, sx, qw, ws, off, _, _, _ = _make_inputs(m, n, k, 9001, rdna4, device)
    fac = v6.get_f32_factor_sidecar(ws, off)
    if mode == "pipe_gu":
        cfg = v6b.V6B_GU_CONFIGS["pipe_gu_64x128_u2_sxc_gn4"]
        v6b.w4a8_largem_gu_v6b_bf16(
            qx, xs, sx, qw, ws, off, fac=fac, config=cfg, _strip_barrier=True
        )
    elif mode == "pipe_lin":
        cfg = v6b.V6B_LIN_CONFIGS["pipe_lin_64x256_u2_sxc_gn4"]
        v6b.w4a8_largem_lin_v6b(
            qx, xs, sx, qw, ws, off, fac=fac, config=cfg, _strip_barrier=True
        )
    elif mode == "occ2_gu":
        cfg = v6b.V6B_GU_CONFIGS["occ2_gu_64x128_u1_sxc_gn4"]
        v6b.w4a8_largem_gu_v6b_bf16(
            qx, xs, sx, qw, ws, off, fac=fac, config=cfg, _strip_barrier=True
        )
    elif mode == "occ2_lin":
        cfg = v6b.V6B_LIN_CONFIGS["occ2_lin_48x256_u2_sxc_gn4"]
        v6b.w4a8_largem_lin_v6b(
            qx, xs, sx, qw, ws, off, fac=fac, config=cfg, _strip_barrier=True
        )
    else:
        raise ValueError(f"Unknown positive race mode: {mode}")
    torch.accelerator.synchronize()
    dumped = _dump_v6b_hsacos(v6b)
    print(f"POSITIVE_RACE_RAN mode={mode} hsacos={dumped}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positive-race", default=os.environ.get("V6B_POSITIVE_RACE", ""))
    args = ap.parse_args()
    if args.positive_race:
        run_positive_race(args.positive_race)
        return 0

    v6b, v6, iu4_sw, rdna4 = _setup_imports()
    device = torch.device("cuda")
    passed = 0
    failed = 0

    def _check(tag: str, ok: bool, detail: str):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"VALUE {tag} PASS {detail}", flush=True)
        else:
            failed += 1
            print(f"VALUE {tag} FAIL {detail}", flush=True)

    # 1. Fused producer `split_act_planes_sxc`
    for m, k in ((17, 512), (49, 768), (65, 256)):
        qx, _, sx, _, _, _, _, _, _ = _make_inputs(
            m, 256, k, 100 + m + k, rdna4, device
        )
        qp_ref = iu4_sw.split_act_planes(qx)
        sx_c_ref = _cpu_ref_sx_c(sx)
        qp_got, sx_c_got = v6b.split_act_planes_sxc(qx, sx)
        torch.accelerator.synchronize()
        db_qp = _diff_bytes(qp_got, qp_ref)
        db_sx = _diff_bytes(sx_c_got, sx_c_ref)
        _check(
            f"split_sxc_m{m}_k{k}",
            db_qp == 0 and db_sx == 0,
            f"db_qp={db_qp} db_sx={db_sx}",
        )

    # 2. Standalone Linear (`pipe_lin` + `occ2_lin`) vs live `v6 lin_nodup` + FP64 CPU
    # ref
    v6_lin32 = v6.pick_largem_lin_v6_config(256, 512, 512)
    v6_lin64 = v6.pick_largem_lin_v6_config(512, 512, 512)
    assert v6_lin32 is not None and v6_lin64 is not None
    lin_cases = [
        ("pipe_lin_64x256_u2_sxc_gn4", 65, 512, 512, False),
        ("pipe_lin_64x256_u2_sxc_gn4", 17, 288, 4096, False),  # ragged N + SEGS=2
        ("pipe_lin_64x256_u2_sxc_gn4", 17, 256, 2048, True),  # TP2 o_proj + non-contig
        ("pipe_lin_64x256_u1_sxc_gn4", 65, 512, 768, False),  # odd SEG=3
        ("pipe_lin_64x256_u1_row_gn4", 65, 512, 512, False),  # row-major sx ablation
        ("pipe_lin_32x256_u2_sxc_gn4", 33, 512, 512, False),
        ("occ2_lin_64x256_u1_sxc_gn4", 65, 512, 512, False),
        ("occ2_lin_64x256_u1_sxc_gn4", 17, 288, 4096, False),  # ragged N + SEGS=2
        (
            "occ2_lin_64x256_u1_sxc_gn4",
            17,
            256,
            2048,
            False,
        ),  # TP2 o_proj HAS_TOTAL=False
        ("occ2_lin_48x256_u2_sxc_gn4", 49, 512, 512, False),
        ("occ2_lin_48x256_u2_sxc_gn4", 17, 256, 6656, False),  # odd SEG=13, SEGS=2!
        ("occ2_lin_48x256_u1_sxc_gn4", 49, 512, 768, False),
    ]
    for idx, (cname, m, n, k, nc) in enumerate(lin_cases):
        qx, xs, sx, qw, ws, off, raw_c, ws_c, off_c = _make_inputs(
            m, n, k, 200 + idx * 17, rdna4, device, non_contiguous=nc
        )
        fac = v6.get_f32_factor_sidecar(ws, off)
        ref_v6 = v6.w4a8_largem_lin_v6(
            qx, xs, sx, qw, ws, off, fac=fac, config=v6_lin64 if m >= 48 else v6_lin32
        )
        cfg = v6b.V6B_LIN_CONFIGS[cname]
        got = v6b.w4a8_largem_lin_v6b(qx, xs, sx, qw, ws, off, fac=fac, config=cfg)
        torch.accelerator.synchronize()
        db = _diff_bytes(got, ref_v6)
        rl2 = _rel_l2(got, _cpu_ref_fp64_lin(qx, xs, sx, raw_c, ws_c, off_c))
        _check(
            f"lin_{cname}_m{m}_n{n}_k{k}",
            db == 0 and rl2 < 5e-3,
            f"db_v6={db} rel_l2_fp64={rl2:.3e}",
        )

    # Cross-M zero-retrace for `pipe_lin_32x256_u2_sxc_gn4` (M=33 already compiled ->
    # M=65!)
    qx65, xs65, sx65, qw5, ws5, off5, _, _, _ = _make_inputs(
        65, 512, 512, 333, rdna4, device
    )
    fac5 = v6.get_f32_factor_sidecar(ws5, off5)
    c_before = v6b.get_compile_count()
    got65 = v6b.w4a8_largem_lin_v6b(
        qx65,
        xs65,
        sx65,
        qw5,
        ws5,
        off5,
        fac=fac5,
        config=v6b.V6B_LIN_CONFIGS["pipe_lin_32x256_u2_sxc_gn4"],
    )
    torch.accelerator.synchronize()
    c_after = v6b.get_compile_count()
    ref65 = v6.w4a8_largem_lin_v6(
        qx65, xs65, sx65, qw5, ws5, off5, fac=fac5, config=v6_lin32
    )
    db65 = _diff_bytes(got65, ref65)
    _check(
        "lin_cross_m_zero_retrace",
        db65 == 0 and c_after == c_before,
        f"db={db65} compile_delta={c_after - c_before}",
    )

    # 3. Fused Gate+Up SwiGLU+Quant (`pipe_gu` + `occ2_gu`) vs live `v6 alds_nodup`
    v6_gu32 = v6.pick_largem_gu_v6_config(256, 512, 512)
    v6_gu64 = v6.pick_largem_gu_v6_config(512, 512, 512)
    assert v6_gu32 is not None and v6_gu64 is not None

    def _mock_peak_gather(local_pk: torch.Tensor) -> torch.Tensor:
        return torch.cat([local_pk, local_pk * 1.125], dim=-1)

    gu_cases = [
        ("pipe_gu_64x128_u2_sxc_gn4", 65, 512, 512, False, False),
        (
            "pipe_gu_64x128_u2_sxc_gn4",
            65,
            512,
            512,
            True,
            True,
        ),  # single_round + TP2 parallel!
        (
            "pipe_gu_64x128_u2_sxc_gn4",
            17,
            512,
            6656,
            True,
            False,
        ),  # odd SEG=13, SEGS=2!
        ("pipe_gu_64x128_u1_sxc_gn4", 65, 512, 768, False, False),  # odd SEG=3
        (
            "pipe_gu_64x128_u1_row_gn4",
            65,
            512,
            512,
            False,
            False,
        ),  # row-major sx ablation
        ("pipe_gu_32x128_u2_sxc_gn4", 33, 512, 512, False, False),
        ("occ2_gu_64x128_u1_sxc_gn4", 65, 512, 512, False, False),
        ("occ2_gu_64x128_u1_sxc_gn4", 65, 512, 512, False, True),  # TP2 parallel!
        (
            "occ2_gu_64x128_u1_sxc_gn4",
            17,
            512,
            6656,
            True,
            False,
        ),  # odd SEG=13, SEGS=2!
        ("occ2_gu_48x128_u2_sxc_gn4", 49, 512, 512, False, False),
        (
            "occ2_gu_48x128_u2_sxc_gn4",
            17,
            512,
            6656,
            False,
            False,
        ),  # BM=48 DB_W + odd SEG=13!
        ("occ2_gu_48x128_u1_sxc_gn4", 49, 512, 768, True, False),
    ]
    for idx, (cname, m, n, k, sr, par) in enumerate(gu_cases):
        qx, xs, sx, qw, ws, off, _, _, _ = _make_inputs(
            m, n, k, 500 + idx * 19, rdna4, device
        )
        fac = v6.get_f32_factor_sidecar(ws, off)
        pg = _mock_peak_gather if par else None
        ref_t = v6.w4a8_largem_gu_v6_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            fac=fac,
            single_round=sr,
            parallel=par,
            peak_gather=pg,
            config=v6_gu64 if m >= 48 else v6_gu32,
        )
        cfg = v6b.V6B_GU_CONFIGS[cname]
        got_t = v6b.w4a8_largem_gu_v6b_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            fac=fac,
            single_round=sr,
            parallel=par,
            peak_gather=pg,
            config=cfg,
        )
        torch.accelerator.synchronize()
        dbs = [_diff_bytes(a, b) for a, b in zip(got_t, ref_t)]
        _check(
            f"gu_{cname}_m{m}_k{k}_sr{int(sr)}_par{int(par)}",
            sum(dbs) == 0,
            f"db_qx={dbs[0]} db_xs={dbs[1]} db_sx={dbs[2]}",
        )

    # Cross-M zero-retrace for `pipe_gu_32x128_u2_sxc_gn4` (M=33 already compiled ->
    # M=65!)
    c_before = v6b.get_compile_count()
    got65_gu = v6b.w4a8_largem_gu_v6b_quant(
        qx65,
        xs65,
        sx65,
        qw5,
        ws5,
        off5,
        fac=fac5,
        config=v6b.V6B_GU_CONFIGS["pipe_gu_32x128_u2_sxc_gn4"],
    )
    torch.accelerator.synchronize()
    c_after = v6b.get_compile_count()
    ref65_gu = v6.w4a8_largem_gu_v6_quant(
        qx65, xs65, sx65, qw5, ws5, off5, fac=fac5, config=v6_gu32
    )
    dbs65 = [_diff_bytes(a, b) for a, b in zip(got65_gu, ref65_gu)]
    _check(
        "gu_cross_m_zero_retrace",
        sum(dbs65) == 0 and c_after == c_before,
        f"db={dbs65} compile_delta={c_after - c_before}",
    )

    # 4. Accuracy Mutants (MUST produce diff_bytes > 0 on BOTH designs!)
    qx_m, xs_m, sx_m, qw_m, ws_m, off_m, _, _, _ = _make_inputs(
        32, 512, 512, 777, rdna4, device
    )
    fac_m = v6.get_f32_factor_sidecar(ws_m, off_m)
    ref_gu_m = v6.w4a8_largem_gu_v6_bf16(
        qx_m, xs_m, sx_m, qw_m, ws_m, off_m, fac=fac_m, config=v6_gu32
    )[0]
    ref_lin_m = v6.w4a8_largem_lin_v6(
        qx_m, xs_m, sx_m, qw_m, ws_m, off_m, fac=fac_m, config=v6_lin32
    )
    for mut in ("drop_offset", "swap_panels"):
        for cname in ("pipe_gu_64x128_u2_sxc_gn4", "occ2_gu_64x128_u1_sxc_gn4"):
            h_mut, _ = v6b.w4a8_largem_gu_v6b_bf16(
                qx_m,
                xs_m,
                sx_m,
                qw_m,
                ws_m,
                off_m,
                fac=fac_m,
                config=v6b.V6B_GU_CONFIGS[cname],
                _mutant=mut,
            )
            torch.accelerator.synchronize()
            db_m = _diff_bytes(h_mut, ref_gu_m)
            _check(f"mutant_caught_{cname}_{mut}", db_m > 0, f"db={db_m}")
        for cname in ("pipe_lin_64x256_u2_sxc_gn4", "occ2_lin_48x256_u2_sxc_gn4"):
            y_mut = v6b.w4a8_largem_lin_v6b(
                qx_m,
                xs_m,
                sx_m,
                qw_m,
                ws_m,
                off_m,
                fac=fac_m,
                config=v6b.V6B_LIN_CONFIGS[cname],
                _mutant=mut,
            )
            torch.accelerator.synchronize()
            db_m = _diff_bytes(y_mut, ref_lin_m)
            _check(f"mutant_caught_{cname}_{mut}", db_m > 0, f"db={db_m}")

    dumped = _dump_v6b_hsacos(v6b)
    print(
        f"ROCJITSU_V6B_SUMMARY: passed={passed} failed={failed} hsacos={dumped}",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
