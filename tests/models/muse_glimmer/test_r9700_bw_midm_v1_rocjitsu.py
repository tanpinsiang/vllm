# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocJITsu (`gfx1201 --mode race`) verification for `int4_r9700_bw_midm_flydsl`.

Verifies Design 1 (`ldsx`, `ldsx_sw`) and Design 2 (`reg`, `reg_sw`) on real
compiled `gfx1201` `.hsaco` binaries under rocJITsu race detection:
  - Literal `diff_bytes == 0` vs exact FP32-segment reference AND `int4_rdna4.w4a8`
    across `M` boundaries (`17, 28, 32, 44, 48, 64`), `N`-tails (`160`), `SEGS=1`
    (`K=512`) and `SEGS=2` (`K=4096`, incl. `wk=2`), `single_round in (False,
    True)`, and TP2 `parallel=True` (`peak_gather`).
  - Realistic heavy-tailed activation distributions (outlier + near-zero rows).
  - Cross-M row invariance (`M=28 == M=32 == M=44 == M=48 == M=64`).
  - Accuracy mutants (`drop_offset`, `nibble_swap`) MUST FAIL parity.
  - Positive `--expect-race` barrier controls (`--positive-race <mode>`).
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
                if name == "VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC":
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
    bw = _load(
        "vllm.models.muse_glimmer.amd.int4_r9700_bw_midm_flydsl",
        AMD_DIR / "int4_r9700_bw_midm_flydsl.py",
    )
    return bw, rdna4


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().reshape(-1).view(torch.uint8)
    bb = b.cpu().contiguous().reshape(-1).view(torch.uint8)
    assert ab.shape == bb.shape
    return int((ab != bb).sum().item())


def _make_inputs(m: int, n: int, k: int, seed: int, rdna4, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.75
    if m >= 3:
        x[0] *= 6.0
        x[1] *= 0.05
        x[m - 1] = -x[m - 1] * 3.5
    x_bf = x.to(torch.bfloat16)

    raw_codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    packed = (raw_codes[:, 0::2] | (raw_codes[:, 1::2] << 4)).to(device)
    groups = k // GROUP
    ws_cpu = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.08).to(
        torch.float16
    )
    off_cpu = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.5).to(
        torch.float16
    )
    qw, ws_p, off_p = rdna4.pack("w4a8", packed, ws_cpu.to(device), off_cpu.to(device))
    qx, xs, sx = rdna4.act_quant(x_bf.to(device))
    return qx, xs, sx, qw, ws_p, off_p, raw_codes, ws_cpu, off_cpu


def _cpu_exact_w4a8_ref(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    raw_codes: torch.Tensor,
    ws_cpu: torch.Tensor,
    off_cpu: torch.Tensor,
    seg_fn,
) -> torch.Tensor:
    """Independent CPU exact FP32 segment-ordered reference matching `int4_rdna4`."""
    m, k = qx.shape
    n = raw_codes.shape[0]
    g = k // GROUP
    seg = seg_fn(g)
    segs = g // seg
    qx_i32 = qx.cpu().to(torch.int32).view(m, g, GROUP)
    w_i32 = raw_codes.cpu().to(torch.int32).view(n, g, GROUP)
    sx_f = sx.cpu().to(torch.float32)
    xs_f = xs.cpu().to(torch.float32)
    ws_f = ws_cpu.cpu().to(torch.float32)
    off_f = off_cpu.cpu().to(torch.float32)

    total = torch.zeros((m, n), dtype=torch.float32)
    for s_i in range(segs):
        part = torch.zeros((m, n), dtype=torch.float32)
        for st in range(seg):
            gi = s_i * seg + st
            dot = (qx_i32[:, gi, :] @ w_i32[:, gi, :].T).to(torch.float32)
            # Exact FMA semantics matching GPU `fma(ws, fma(off, sx, dot), part)`
            val = torch.addcmul(dot, sx_f[:, gi : gi + 1], off_f[:, gi].unsqueeze(0))
            part = torch.addcmul(part, val, ws_f[:, gi].unsqueeze(0))
        total = total + part
    return (total * xs_f.unsqueeze(1)).to(torch.bfloat16)


def _ref_swiglu_peaks(
    y: torch.Tensor, single_round: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    y_cpu = y.cpu()
    half_n = y_cpu.shape[1] // 2
    g = y_cpu[:, :half_n].to(torch.float32)
    u = y_cpu[:, half_n:].to(torch.float32)
    act = g / (1.0 + torch.exp(-g))
    if not single_round:
        act = act.to(torch.bfloat16).to(torch.float32)
    h = (act * u).to(torch.bfloat16)
    row_max = h.to(torch.float32).abs().amax(dim=-1)
    return h, row_max


def _dump_hsacos(mod) -> int:
    dump_dir = os.environ.get("RG_DUMP") or os.environ.get(
        "FLYDSL_RUNTIME_CACHE_DIR", ""
    )
    if not dump_dir:
        return 0
    os.makedirs(dump_dir, exist_ok=True)
    n_dumped = 0
    seen: set[int] = set()
    for k, comp in getattr(mod, "_compiled", {}).items():
        b = (
            comp.binaries()
            if hasattr(comp, "binaries") and callable(comp.binaries)
            else None
        )
        items = (
            list(b.items())
            if isinstance(b, dict)
            else (
                [(f"{k}_{i}", v) for i, v in enumerate(b)]
                if isinstance(b, (list, tuple))
                else []
            )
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


def _cpu_fp64_w4a16_swiglu_ref(
    x_bf: torch.Tensor,
    raw_codes: torch.Tensor,
    ws_cpu: torch.Tensor,
    off_cpu: torch.Tensor,
) -> torch.Tensor:
    """Exact FP64 CPU reference for W4A16 `gate+up` -> `silu(gate) * up` (BF16)."""
    m, k = x_bf.shape
    n = raw_codes.shape[0]
    g = k // GROUP
    x_f = x_bf.cpu().to(torch.float64).view(m, g, GROUP)
    w_f = raw_codes.cpu().to(torch.float64).view(n, g, GROUP)
    ws_f = ws_cpu.cpu().to(torch.float64)
    off_f = off_cpu.cpu().to(torch.float64)
    y = torch.zeros((m, n), dtype=torch.float64)
    for gi in range(g):
        # dequant weight = ws * (code + off)
        w_deq = (w_f[:, gi, :] + off_f[:, gi].unsqueeze(1)) * ws_f[:, gi].unsqueeze(1)
        y = y + (x_f[:, gi, :] @ w_deq.T)
    half_n = n // 2
    g_v = y[:, :half_n]
    u_v = y[:, half_n:]
    h = (g_v / (1.0 + torch.exp(-g_v))) * u_v
    return h.to(torch.bfloat16)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.cpu().to(torch.float64)
    bf = b.cpu().to(torch.float64)
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(bf) + 1e-12))


def _run_positive_race(mode: str, bw, rdna4) -> None:
    device = torch.device("cuda")
    if mode == "ldsx":
        qx, xs, sx, qw, ws, off, *_ = _make_inputs(32, 64, 512, 101, rdna4, device)
        cfg = bw.GEMM_CONFIGS["ldsx_32x64_m2n4_d2_h1"]
        out = bw.r9700_bw_midm_w4a8(
            qx, xs, sx, qw, ws, off, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(f"POS_RACE {mode} ran shape={tuple(out.shape)}", flush=True)
    elif mode == "ldsx_wk2":
        qx, xs, sx, qw, ws, off, *_ = _make_inputs(32, 64, 4096, 102, rdna4, device)
        cfg = bw.GEMM_CONFIGS["ldsx_32x64_m2n4_wk2_d2_h1"]
        out = bw.r9700_bw_midm_w4a8(
            qx, xs, sx, qw, ws, off, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(f"POS_RACE {mode} ran shape={tuple(out.shape)}", flush=True)
    elif mode == "ldsx_sw":
        qx, xs, sx, qw, ws, off, *_ = _make_inputs(48, 128, 512, 103, rdna4, device)
        cfg = bw.SWIGLU_CONFIGS["ldsx_sw_48x64_m3n4_h1"]
        h, pk = bw.r9700_bw_midm_swiglu_peaks(
            qx, xs, sx, qw, ws, off, single_round=False, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(
            f"POS_RACE {mode} ran shape={tuple(h.shape)} pk={tuple(pk.shape)}",
            flush=True,
        )
    elif mode == "reg_wk2":
        qx, xs, sx, qw, ws, off, *_ = _make_inputs(48, 32, 4096, 104, rdna4, device)
        cfg = bw.GEMM_CONFIGS["reg_48x32_m3n1_wt2_wk2_h1"]
        out = bw.r9700_bw_midm_w4a8(
            qx, xs, sx, qw, ws, off, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(f"POS_RACE {mode} ran shape={tuple(out.shape)}", flush=True)
    elif mode == "reg_sw":
        qx, xs, sx, qw, ws, off, *_ = _make_inputs(48, 128, 512, 105, rdna4, device)
        cfg = bw.SWIGLU_CONFIGS["reg_sw_48x64_m3n4_h1"]
        h, pk = bw.r9700_bw_midm_swiglu_peaks(
            qx, xs, sx, qw, ws, off, single_round=False, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(
            f"POS_RACE {mode} ran shape={tuple(h.shape)} pk={tuple(pk.shape)}",
            flush=True,
        )
    elif mode == "reg_wk3":
        qx, xs, sx, qw, ws, off, *_ = _make_inputs(32, 32, 9984, 106, rdna4, device)
        cfg = bw.GEMM_CONFIGS["reg_32x32_m2n1_wt2_wk3_h1"]
        out = bw.r9700_bw_midm_w4a8(
            qx, xs, sx, qw, ws, off, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(f"POS_RACE {mode} ran shape={tuple(out.shape)}", flush=True)
    elif mode == "w4a16_reg_wk2":
        _, _, _, qw, ws, off, *_ = _make_inputs(32, 64, 512, 107, rdna4, device)
        x_bf = torch.randn((32, 512), dtype=torch.bfloat16, device=device)
        cfg = bw.W4A16_SWIGLU_CONFIGS["w4a16_reg_sw_32x32_m2n2_wk2_h1"]
        out = bw.r9700_bw_midm_w4a16_swiglu(
            x_bf, qw, ws, off, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(f"POS_RACE {mode} ran shape={tuple(out.shape)}", flush=True)
    elif mode == "w4a16_ldsx_sw":
        _, _, _, qw, ws, off, *_ = _make_inputs(48, 128, 512, 108, rdna4, device)
        x_bf = torch.randn((48, 512), dtype=torch.bfloat16, device=device)
        cfg = bw.W4A16_SWIGLU_CONFIGS["w4a16_ldsx_sw_48x64_m3n4_h1"]
        out = bw.r9700_bw_midm_w4a16_swiglu(
            x_bf, qw, ws, off, config=cfg, _strip_barrier=True
        )
        torch.accelerator.synchronize()
        print(f"POS_RACE {mode} ran shape={tuple(out.shape)}", flush=True)
    else:
        raise ValueError(f"Unknown positive race mode: {mode!r}")
    n_h = _dump_hsacos(bw)
    print(f"DUMPED_HSACOS={n_h}", flush=True)


def _run_suite(bw, rdna4) -> int:
    device = torch.device("cuda")
    failures = 0

    def report(tag: str, ok: bool, detail: str) -> None:
        nonlocal failures
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"VALUE {tag} {status} {detail}", flush=True)

    # 0. Cross-check CPU exact reference == shipped `int4_rdna4.w4a8()` (`db == 0`)
    for tag, m, n, k in (
        ("ref_vs_rdna4_k512", 32, 128, 512),
        ("ref_vs_rdna4_k4096_segs2", 48, 128, 4096),
    ):
        qx, xs, sx, qw, ws, off, raw_c, ws_c, off_c = _make_inputs(
            m, n, k, 99 + m, rdna4, device
        )
        y_gpu = rdna4.w4a8(qx, xs, sx, qw, ws, off)
        torch.accelerator.synchronize()
        y_cpu = _cpu_exact_w4a8_ref(qx, xs, sx, raw_c, ws_c, off_c, bw.segment_groups)
        db = _diff_bytes(y_gpu, y_cpu)
        report(tag, db == 0, f"M={m} N={n} K={k} diff_bytes={db}")

    # 1. Linear Design 1 (`ldsx`) + Design 2 (`reg`) across SEGS=1 (K=512) & SEGS=2
    # (K=4096)
    linear_cases = [
        ("ldsx_m17_tail_k512", 17, 160, 512, "ldsx_32x64_m2n4_d2_h1"),
        ("ldsx_m28_bn128_tail_k512", 28, 160, 512, "ldsx_32x128_m2n8_d2_h1"),
        ("ldsx_m32_bn32_k512", 32, 96, 512, "ldsx_32x32_m2n2_d2_h1"),
        ("ldsx_m32_bn64_d3_k512", 32, 128, 512, "ldsx_32x64_m2n4_d3_h0"),
        ("ldsx_m44_tail_k512", 44, 160, 512, "ldsx_48x64_m3n4_d2_h1"),
        ("ldsx_m48_gridm2_k512", 48, 128, 512, "ldsx_32x64_m2n4_d2_h1"),
        ("ldsx_m48_bn64_k4096_segs2", 48, 128, 4096, "ldsx_48x64_m3n4_d2_h1"),
        ("ldsx_m32_wk2_k4096", 32, 128, 4096, "ldsx_32x64_m2n4_wk2_d2_h1"),
        ("ldsx_m48_wk2_k4096", 48, 64, 4096, "ldsx_48x32_m3n2_wk2_d2_h0"),
        ("ldsx_m64_bn64_k512", 64, 128, 512, "ldsx_64x64_m4n4_d2_h1"),
        ("reg_m28_wt2_tail_k512", 28, 160, 512, "reg_32x64_m2n2_wt2_h1"),
        ("reg_m32_wt2_wk2_k4096", 32, 64, 4096, "reg_32x32_m2n1_wt2_wk2_h1"),
        ("reg_m44_wt2_k512", 44, 160, 512, "reg_48x64_m3n2_wt2_h0"),
        ("reg_m48_wt2_k4096_segs2", 48, 64, 4096, "reg_48x32_m3n1_wt2_h1"),
        ("reg_m48_wt2_wk2_k4096", 48, 64, 4096, "reg_48x32_m3n1_wt2_wk2_h1"),
        ("reg_m48_wt1_k512", 48, 160, 512, "reg_48x64_m3n4_wt1_h1"),
        ("reg_m64_wt2_k512", 64, 128, 512, "reg_64x64_m4n2_wt2_h1"),
        # TP2-specific shapes: K=2048 (SEGS=1), K=9984 (SEGS=3, wk=3), odd N=96
        ("tp2_o_reg_m32_k2048", 32, 96, 2048, "reg_32x32_m2n1_wt2_h1"),
        ("tp2_o_reg_m48_k2048", 48, 96, 2048, "reg_48x32_m3n1_wt2_h1"),
        ("tp2_down_reg_wk3_m32_k9984", 32, 64, 9984, "reg_32x32_m2n1_wt2_wk3_h1"),
        ("tp2_down_reg_wk3_m48_k9984", 48, 64, 9984, "reg_48x32_m3n1_wt2_wk3_h1"),
        ("tp2_down_ldsx_wk3_m32_k9984", 32, 64, 9984, "ldsx_32x32_m2n2_wk3_d2_h1"),
    ]
    for idx, (tag, m, n, k, cname) in enumerate(linear_cases):
        qx, xs, sx, qw, ws, off, raw_c, ws_c, off_c = _make_inputs(
            m, n, k, 200 + idx, rdna4, device
        )
        ref = _cpu_exact_w4a8_ref(qx, xs, sx, raw_c, ws_c, off_c, bw.segment_groups)
        got = bw.r9700_bw_midm_w4a8(
            qx, xs, sx, qw, ws, off, config=bw.GEMM_CONFIGS[cname]
        )
        torch.accelerator.synchronize()
        db = _diff_bytes(got, ref)
        report(tag, db == 0, f"cfg={cname} M={m} N={n} K={k} diff_bytes={db}")

    # 2. Fused SwiGLU+Peaks Design 1 (`ldsx_sw`) + Design 2 (`reg_sw`)
    swiglu_cases = [
        ("ldsx_sw_m17_wn4_sr0", 17, 256, 512, "ldsx_sw_32x64_m2n4_h1", False),
        ("ldsx_sw_m32_wn2_sr0", 32, 128, 512, "ldsx_sw_32x32_m2n2_h1", False),
        ("ldsx_sw_m32_wn8_sr1", 32, 256, 512, "ldsx_sw_32x128_m2n8_h1", True),
        ("ldsx_sw_m44_wn4_sr0", 44, 256, 512, "ldsx_sw_48x64_m3n4_h0", False),
        ("ldsx_sw_m48_wn4_k4096_sr0", 48, 256, 4096, "ldsx_sw_48x64_m3n4_h1", False),
        ("ldsx_sw_m48_wn4_k4096_sr1", 48, 256, 4096, "ldsx_sw_48x64_m3n4_h1", True),
        ("ldsx_sw_m64_wn4_sr0", 64, 256, 512, "ldsx_sw_64x64_m4n4_h1", False),
        ("reg_sw_m28_wn2_sr0", 28, 128, 512, "reg_sw_32x32_m2n2_h1", False),
        ("reg_sw_m32_wn4_sr1", 32, 256, 512, "reg_sw_32x64_m2n4_h1", True),
        ("reg_sw_m48_wn2_k4096_sr0", 48, 128, 4096, "reg_sw_48x32_m3n2_h1", False),
        ("reg_sw_m48_wn4_k4096_sr1", 48, 256, 4096, "reg_sw_48x64_m3n4_h0", True),
        ("reg_sw_m64_wn4_sr0", 64, 256, 512, "reg_sw_64x64_m4n4_h1", False),
    ]
    for idx, (tag, m, n, k, cname, sr) in enumerate(swiglu_cases):
        qx, xs, sx, qw, ws, off, raw_c, ws_c, off_c = _make_inputs(
            m, n, k, 300 + idx, rdna4, device
        )
        y_ref = _cpu_exact_w4a8_ref(qx, xs, sx, raw_c, ws_c, off_c, bw.segment_groups)
        h_ref, pk_ref = _ref_swiglu_peaks(y_ref, sr)
        h_got, tpk_got = bw.r9700_bw_midm_swiglu_peaks(
            qx, xs, sx, qw, ws, off, single_round=sr, config=bw.SWIGLU_CONFIGS[cname]
        )
        torch.accelerator.synchronize()
        db_h = _diff_bytes(h_got, h_ref)
        pk_got = tpk_got.cpu().amax(dim=-1)
        db_pk = _diff_bytes(pk_got, pk_ref)
        report(
            tag,
            db_h == 0 and db_pk == 0,
            f"cfg={cname} sr={sr} diff_h={db_h} diff_pk={db_pk}",
        )

    # 3. Full fused SwiGLU -> peak_act_quant (TP1 and TP2 parallel=True)
    qx, xs, sx, qw, ws, off, raw_c, ws_c, off_c = _make_inputs(
        48, 512, 512, 400, rdna4, device
    )
    y_ref = _cpu_exact_w4a8_ref(qx, xs, sx, raw_c, ws_c, off_c, bw.segment_groups)
    h_ref, _ = _ref_swiglu_peaks(y_ref, False)
    q_ref, xs_ref, sx_ref = rdna4.act_quant(h_ref.to(device))
    for cname in ("ldsx_sw_48x64_m3n4_h1", "reg_sw_48x64_m3n4_h1"):
        qg, xsg, sxg = bw.r9700_bw_midm_swiglu_quant(
            qx, xs, sx, qw, ws, off, single_round=False, config=bw.SWIGLU_CONFIGS[cname]
        )
        torch.accelerator.synchronize()
        db = (
            _diff_bytes(qg, q_ref) + _diff_bytes(xsg, xs_ref) + _diff_bytes(sxg, sx_ref)
        )
        report(f"tp1_quant_{cname}", db == 0, f"diff_bytes={db}")

        def _fake_gather(local_pk: torch.Tensor) -> torch.Tensor:
            return torch.cat([local_pk, local_pk * 1.5], dim=-1)

        gp_ref = _fake_gather(
            h_ref.to(device).to(torch.float32).abs().amax(dim=-1, keepdim=True)
        )
        qp_ref, xsp_ref, sxp_ref = rdna4.peak_act_quant(h_ref.to(device), gp_ref)
        qp_got, xsp_got, sxp_got = bw.r9700_bw_midm_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=False,
            parallel=True,
            peak_gather=_fake_gather,
            config=bw.SWIGLU_CONFIGS[cname],
        )
        torch.accelerator.synchronize()
        db_p = (
            _diff_bytes(qp_got, qp_ref)
            + _diff_bytes(xsp_got, xsp_ref)
            + _diff_bytes(sxp_got, sxp_ref)
        )
        report(f"tp2_quant_{cname}", db_p == 0, f"diff_bytes={db_p}")

    # 4. Cross-M row invariance (`M=28 == M=32 == M=44 == M=48 == M=64`)
    qx64, xs64, sx64, qw, ws, off, *_ = _make_inputs(64, 128, 512, 500, rdna4, device)
    y64 = bw.r9700_bw_midm_w4a8(
        qx64, xs64, sx64, qw, ws, off, config=bw.GEMM_CONFIGS["ldsx_64x64_m4n4_d2_h1"]
    )
    for m_sub, cname in (
        (28, "ldsx_32x64_m2n4_d2_h1"),
        (32, "reg_32x64_m2n2_wt2_h1"),
        (44, "ldsx_48x64_m3n4_d2_h1"),
        (48, "reg_48x64_m3n2_wt2_h1"),
    ):
        ym = bw.r9700_bw_midm_w4a8(
            qx64[:m_sub],
            xs64[:m_sub],
            sx64[:m_sub],
            qw,
            ws,
            off,
            config=bw.GEMM_CONFIGS[cname],
        )
        torch.accelerator.synchronize()
        db = _diff_bytes(ym, y64[:m_sub])
        report(f"cross_m_inv_{m_sub}_{cname}", db == 0, f"diff_bytes={db}")

    # 5. Accuracy mutants (`drop_offset`, `nibble_swap`) MUST FAIL parity!
    qx, xs, sx, qw, ws, off, raw_c, ws_c, off_c = _make_inputs(
        32, 128, 512, 600, rdna4, device
    )
    y_ref = _cpu_exact_w4a8_ref(qx, xs, sx, raw_c, ws_c, off_c, bw.segment_groups)
    h_ref, _ = _ref_swiglu_peaks(y_ref, False)
    for mut in ("drop_offset", "nibble_swap"):
        ym = bw.r9700_bw_midm_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            config=bw.GEMM_CONFIGS["ldsx_32x64_m2n4_d2_h1"],
            _mutant=mut,
        )
        yr = bw.r9700_bw_midm_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            config=bw.GEMM_CONFIGS["reg_32x64_m2n2_wt2_h1"],
            _mutant=mut,
        )
        hs1, _ = bw.r9700_bw_midm_swiglu_peaks(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            config=bw.SWIGLU_CONFIGS["ldsx_sw_32x64_m2n4_h1"],
            _mutant=mut,
        )
        hs2, _ = bw.r9700_bw_midm_swiglu_peaks(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            config=bw.SWIGLU_CONFIGS["reg_sw_32x64_m2n4_h1"],
            _mutant=mut,
        )
        torch.accelerator.synchronize()
        dbs = (
            _diff_bytes(ym, y_ref),
            _diff_bytes(yr, y_ref),
            _diff_bytes(hs1, h_ref),
            _diff_bytes(hs2, h_ref),
        )
        report(f"mutant_caught_{mut}", all(d > 0 for d in dbs), f"dbs={dbs}")

    # 6. Pointer-only ABI: changing M within same config causes ZERO recompile!
    bw.reset_compile_count()
    cfg_re = bw.GEMM_CONFIGS["ldsx_48x64_m3n4_d2_h1"]
    bw.r9700_bw_midm_w4a8(qx64[:48], xs64[:48], sx64[:48], qw, ws, off, config=cfg_re)
    c0 = bw.get_compile_count()
    bw.r9700_bw_midm_w4a8(qx64[:44], xs64[:44], sx64[:44], qw, ws, off, config=cfg_re)
    bw.r9700_bw_midm_w4a8(qx64[:33], xs64[:33], sx64[:33], qw, ws, off, config=cfg_re)
    c1 = bw.get_compile_count()
    report("pointer_only_zero_recompile", c1 == c0, f"c0={c0} c1={c1}")

    # 7. W4A16 Fused `draft_gu` (Design 1C `w4a16_ldsx_sw` & Design 2C `w4a16_reg_sw`)
    w16_cases = [
        ("w4a16_reg_m17_k512", 17, 256, 512, "w4a16_reg_sw_32x64_m2n4_h1"),
        ("w4a16_reg_m32_wk2_k512", 32, 128, 512, "w4a16_reg_sw_32x32_m2n2_wk2_h1"),
        ("w4a16_reg_m44_k512", 44, 256, 512, "w4a16_reg_sw_48x64_m3n4_h0"),
        ("w4a16_reg_m48_wk2_k1024", 48, 128, 1024, "w4a16_reg_sw_48x32_m3n2_wk2_h1"),
        ("w4a16_reg_m64_k512", 64, 256, 512, "w4a16_reg_sw_64x64_m4n4_h1"),
        ("w4a16_ldsx_m28_k512", 28, 256, 512, "w4a16_ldsx_sw_32x64_m2n4_h1"),
        ("w4a16_ldsx_m48_k1024", 48, 256, 1024, "w4a16_ldsx_sw_48x64_m3n4_h0"),
        ("w4a16_ldsx_m64_k512", 64, 256, 512, "w4a16_ldsx_sw_64x64_m4n4_h1"),
    ]
    for idx, (tag, m, n, k, cname) in enumerate(w16_cases):
        g = torch.Generator(device="cpu").manual_seed(700 + idx)
        x_bf = (torch.randn((m, k), generator=g) * 0.4).to(torch.bfloat16)
        if m >= 3:
            x_bf[0] *= 3.0
            x_bf[1] *= 0.1
        raw_c = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
        packed = (raw_c[:, 0::2] | (raw_c[:, 1::2] << 4)).to(device)
        ws_c = (torch.randn((n, k // GROUP), generator=g) * 0.05).to(torch.float16)
        off_c = (torch.randn((n, k // GROUP), generator=g) * 0.3).to(torch.float16)
        qw_w, ws_w, off_w = rdna4.pack(
            "w4a16", packed, ws_c.to(device), off_c.to(device)
        )
        h_ref = _cpu_fp64_w4a16_swiglu_ref(x_bf, raw_c, ws_c, off_c)
        h_got = bw.r9700_bw_midm_w4a16_swiglu(
            x_bf.to(device), qw_w, ws_w, off_w, config=bw.W4A16_SWIGLU_CONFIGS[cname]
        )
        torch.accelerator.synchronize()
        rl2 = _rel_l2(h_got, h_ref)
        report(
            tag,
            rl2 < 5e-3 and torch.isfinite(h_got.float()).all().item(),
            f"cfg={cname} rel_l2={rl2:.6f}",
        )

    # W4A16 cross-M literal `diff_bytes == 0` invariance (`M=17 == M=32 == M=48 ==
    # M=64`)
    # AND W4A16 accuracy mutants (`drop_offset`, `swap_gu`) caught!
    g = torch.Generator(device="cpu").manual_seed(799)
    x64 = (torch.randn((64, 512), generator=g) * 0.4).to(torch.bfloat16).to(device)
    raw_c = torch.randint(0, 16, (256, 512), generator=g, dtype=torch.uint8)
    packed = (raw_c[:, 0::2] | (raw_c[:, 1::2] << 4)).to(device)
    ws_c = (torch.randn((256, 2), generator=g) * 0.05).to(torch.float16)
    off_c = (torch.randn((256, 2), generator=g) * 0.3).to(torch.float16)
    qw_w, ws_w, off_w = rdna4.pack("w4a16", packed, ws_c.to(device), off_c.to(device))
    h64 = bw.r9700_bw_midm_w4a16_swiglu(
        x64,
        qw_w,
        ws_w,
        off_w,
        config=bw.W4A16_SWIGLU_CONFIGS["w4a16_reg_sw_64x64_m4n4_h1"],
    )
    for m_sub, cname in (
        (17, "w4a16_reg_sw_32x64_m2n4_h1"),
        (32, "w4a16_ldsx_sw_32x64_m2n4_h1"),
        (48, "w4a16_reg_sw_48x64_m3n4_h1"),
    ):
        hm = bw.r9700_bw_midm_w4a16_swiglu(
            x64[:m_sub], qw_w, ws_w, off_w, config=bw.W4A16_SWIGLU_CONFIGS[cname]
        )
        torch.accelerator.synchronize()
        db = _diff_bytes(hm, h64[:m_sub])
        report(f"w4a16_cross_m_inv_{m_sub}_{cname}", db == 0, f"diff_bytes={db}")

    for mut in ("drop_offset", "swap_gu"):
        hm1 = bw.r9700_bw_midm_w4a16_swiglu(
            x64[:32],
            qw_w,
            ws_w,
            off_w,
            config=bw.W4A16_SWIGLU_CONFIGS["w4a16_reg_sw_32x64_m2n4_h1"],
            _mutant=mut,
        )
        hm2 = bw.r9700_bw_midm_w4a16_swiglu(
            x64[:32],
            qw_w,
            ws_w,
            off_w,
            config=bw.W4A16_SWIGLU_CONFIGS["w4a16_ldsx_sw_32x64_m2n4_h1"],
            _mutant=mut,
        )
        torch.accelerator.synchronize()
        rl1, rl2 = _rel_l2(hm1, h64[:32]), _rel_l2(hm2, h64[:32])
        report(
            f"w4a16_mutant_caught_{mut}",
            rl1 > 0.1 and rl2 > 0.1,
            f"rl2=({rl1:.3f},{rl2:.3f})",
        )

    n_h = _dump_hsacos(bw)
    print(f"DUMPED_HSACOS={n_h} SUMMARY failures={failures}", flush=True)
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positive-race", default="")
    args = ap.parse_args()
    bw, rdna4 = _setup_imports()
    if args.positive_race:
        _run_positive_race(args.positive_race, bw, rdna4)
        return 0
    return _run_suite(bw, rdna4)


if __name__ == "__main__":
    sys.exit(main())
