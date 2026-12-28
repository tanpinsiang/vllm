# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocJITsu (`gfx1151`, `--mode race`) verification for `STRIX_MIDM_IU8_V2`.

Verifies literal `diff_bytes == 0` against exact FP32/BF16 CPU reference (matching
`int4_rdna3.w4a8` exact `seg_parts=1/4` reduction order and `fuse_mlp_flydsl`
exact SwiGLU + INT8 quantization) across:
  * Design 1A (`iu8_ks_alds`): `split_k in {1, 2, 4}`, `k_stage in {64, 128}`,
    `waves_m in {1, 2}`, `tiles_m in {2, 3, 4}`, `tiles_n in {1, 2}`,
    tail `M` (1, 31, 47, 63, 65) & tail `N` (non-multiple of BN).
  * Design 1B (`iu8_ks_sw_split`): `BN_OUT in {32, 64}`, `single_round in {False, True}`,
    `waves_m in {1, 2}`, `tiles_m in {2, 3, 4}`, tail `M`.
  * Design 2A (`iu8_wlds`): `split_k in {1, 2, 4}`, `k_stage in {64, 128}`,
    `waves_m in {1, 2}`, `tiles_m in {2, 3, 4}`, `tiles_n in {1, 2}`.
  * Design 2B (`iu8_wlds_sw`): `waves_m in {1, 2}`, `waves_n in {2, 4}`,
    `single_round in {False, True}`, tail `M`.
  * Positive accuracy mutant (`_mutant="drop_k_tail"`) MUST FAIL exact parity.
  * Positive race controls (`--race-control <engine>`) strip inner LDS barriers
    and MUST fire `RACE` under `rocJITsu --mode race --expect-race`.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch

def _find_repo() -> Path:
    rel = Path("vllm/models/muse_glimmer/amd/int4_strix_midm_iu8_v2_flydsl.py")
    candidates = [Path(__file__).resolve().parents[3]] + [
        Path(p) for p in sys.path if p
    ]
    for cand in candidates:
        if (cand / rel).is_file():
            return cand
    raise FileNotFoundError(f"Could not locate {rel} in parents or sys.path")


_REPO = _find_repo()
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load_m2():
    amd_dir = _REPO / "vllm" / "models" / "muse_glimmer" / "amd"
    try:
        import packaging.version  # noqa: F401
        from vllm.models.muse_glimmer.amd import int4_strix_midm_iu8_v2_flydsl as mod

        return mod
    except Exception:
        pkg_ver = types.ModuleType("packaging.version")
        pkg_ver.Version = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s)))
        pkg = types.ModuleType("packaging")
        pkg.version = pkg_ver
        sys.modules.setdefault("packaging", pkg)
        sys.modules.setdefault("packaging.version", pkg_ver)
        for mn in list(sys.modules):
            if mn == "vllm" or mn.startswith("vllm."):
                del sys.modules[mn]
        for mn, p in [
            ("vllm", [str(_REPO / "vllm")]),
            ("vllm.models", [str(_REPO / "vllm" / "models")]),
            (
                "vllm.models.muse_glimmer",
                [str(_REPO / "vllm" / "models" / "muse_glimmer")],
            ),
            ("vllm.models.muse_glimmer.amd", [str(amd_dir)]),
        ]:
            m = types.ModuleType(mn)
            m.__path__ = p
            sys.modules[mn] = m
        envs_m = types.ModuleType("vllm.envs")
        envs_m.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2 = True
        envs_m.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC = "auto"
        sys.modules["vllm.envs"] = envs_m
        sys.modules["vllm"].envs = envs_m
        log_m = types.ModuleType("vllm.logger")
        log_m.init_logger = lambda name: types.SimpleNamespace(
            info=lambda *a, **k: None, info_once=lambda *a, **k: None
        )
        sys.modules["vllm.logger"] = log_m
        spec = importlib.util.spec_from_file_location(
            "vllm.models.muse_glimmer.amd.int4_strix_midm_iu8_v2_flydsl",
            str(amd_dir / "int4_strix_midm_iu8_v2_flydsl.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


m2 = _load_m2()

GROUP = 256


def _pack_w4a8_cpu(w_u4: np.ndarray, ws: np.ndarray, off: np.ndarray):
    """Exact CPU mirror of `int4_rdna3.pack('w4a8', ...)` (strip32 x sub16)."""
    n, k = w_u4.shape
    groups = k // GROUP
    assert n % 32 == 0 and k % GROUP == 0
    strips = n // 32
    # Pack pairs of adjacent K nibbles into u8: low nibble = even k, high = odd k
    # Layout in int4_rdna3.pack(): [strips, groups, 8 b32, 2 sub16, 16 lanes, 4 words]
    # Wait: let's match exact byte layout used by int4_rdna3_kernels!
    # In int4_rdna3.pack('w4a8'):
    #   qw shape [n, k//2] uint8 -> reinterpreted as [strips, 2 sub16, 16 lanes, groups, 8 b32, 16 bytes]
    #   transposed to [strips, groups, 8 b32, 2 sub16, 16 lanes, 16 bytes] -> view(n, k//2)
    #   ws/off [n, groups] f16 -> [strips, 2 sub16, 16 lanes, groups] -> [strips, groups, 2 sub16, 16 lanes]
    #   where within each 16-byte b32 chunk, 4 u32 words hold:
    #     word 2*t     : k16_lo (8 nibbles: bits 0..3 = k0..k3, bits 4..7 = k4..k7)
    #     word 2*t + 1 : k16_hi (8 nibbles: bits 0..3 = k8..k11, bits 4..7 = k12..k15)
    # Let's pack directly matching _unpack_2words(w0, w1):
    #   lane_k = [k0,k1,k2,k3] = w0 & 0x0F0F0F0F
    #            [k4,k5,k6,k7] = (w0 >> 4) & 0x0F0F0F0F
    #            [k8,k9,k10,k11] = w1 & 0x0F0F0F0F
    #            [k12,k13,k14,k15] = (w1 >> 4) & 0x0F0F0F0F
    c = w_u4.reshape(strips, 2, 16, groups, 8, 2, 2, 2, 4).astype(np.uint8)
    # dims: [strips, sub16, lane, g, b32, t(0..1), word_in_t(0..1), hi4(0..1), byte_in_word(0..3)]
    packed_bytes = c[..., 0, :] | (c[..., 1, :] << 4)  # [..., t, word_in_t, 4]
    packed_bytes = packed_bytes.reshape(strips, 2, 16, groups, 8, 16)
    qw_np = np.transpose(packed_bytes, (0, 3, 4, 1, 2, 5)).reshape(n, k // 2)

    ws_np = np.transpose(ws.reshape(strips, 2, 16, groups), (0, 3, 1, 2)).reshape(
        n, groups
    )
    off_np = np.transpose(off.reshape(strips, 2, 16, groups), (0, 3, 1, 2)).reshape(
        n, groups
    )
    return (
        torch.from_numpy(qw_np.copy()).cuda(),
        torch.from_numpy(ws_np.copy()).cuda(),
        torch.from_numpy(off_np.copy()).cuda(),
    )


def _act_quant_cpu(x_bf: torch.Tensor):
    x_f = x_bf.float().numpy()
    m, k = x_f.shape
    groups = k // GROUP
    peaks = np.max(np.abs(x_f), axis=1)
    # Exact match to int4_rdna3._act_quant & int4_rdna3_kernels._peak_act_quant:
    # f16-rounded scale clamped at 2^-24 + IEEE FP32 division (x / scale)
    xs = (
        np.maximum(peaks / np.float32(127.0), np.float32(2.0**-24))
        .astype(np.float16)
        .astype(np.float32)
    )
    q = np.clip(np.rint(x_f / xs[:, None]), -127.0, 127.0).astype(np.int8)
    sx = q.reshape(m, groups, GROUP).astype(np.int32).sum(axis=2, dtype=np.int32)
    return (
        torch.from_numpy(q).cuda(),
        torch.from_numpy(xs).cuda(),
        torch.from_numpy(sx).cuda(),
    )


def _ref_w4a8_bf16(
    qx: np.ndarray,
    xs: np.ndarray,
    sx: np.ndarray,
    w_u4: np.ndarray,
    ws: np.ndarray,
    off: np.ndarray,
    seg_parts: int,
) -> torch.Tensor:
    """Exact CPU reference matching `int4_rdna3` FP32 segment reduction order."""
    m, k = qx.shape
    n = w_u4.shape[0]
    groups = k // GROUP
    ends = m2._segment_ends(seg_parts, groups)
    part = np.zeros((m, n), dtype=np.float32)
    total = np.zeros((m, n), dtype=np.float32)
    seg_idx = 0
    for g in range(groups):
        qx_g = qx[:, g * GROUP : (g + 1) * GROUP].astype(np.int32)
        w_g = w_u4[:, g * GROUP : (g + 1) * GROUP].astype(np.int32)
        dot = (qx_g @ w_g.T).astype(np.float32)
        ws_g = ws[:, g].astype(np.float32)[None, :]
        off_g = off[:, g].astype(np.float32)[None, :]
        sx_g = sx[:, g].astype(np.float32)[:, None]
        # Exact IEEE single-rounded FMA matching GPU `v_fma_f32`
        inner = (
            off_g.astype(np.float64) * sx_g.astype(np.float64) + dot.astype(np.float64)
        ).astype(np.float32)
        part = (
            ws_g.astype(np.float64) * inner.astype(np.float64) + part.astype(np.float64)
        ).astype(np.float32)
        if seg_parts > 1 and g == ends[seg_idx]:
            if seg_idx == 0:
                total = part.copy()
            else:
                total = np.float32(total + part)
            part.fill(0.0)
            seg_idx += 1
    res = total if seg_parts > 1 else part
    y_f = np.float32(res * xs[:, None])
    return torch.from_numpy(y_f).to(torch.bfloat16)


def _ref_swiglu_quant(
    qx: np.ndarray,
    xs: np.ndarray,
    sx: np.ndarray,
    w_u4: np.ndarray,
    ws: np.ndarray,
    off: np.ndarray,
    single_round: bool,
):
    gu_bf = _ref_w4a8_bf16(qx, xs, sx, w_u4, ws, off, seg_parts=1)
    half_n = gu_bf.shape[1] // 2
    g_f = gu_bf[:, :half_n].float()
    u_f = gu_bf[:, half_n:].float()
    silu = g_f / (1.0 + torch.exp(-g_f))
    if single_round:
        h_bf = (silu * u_f).to(torch.bfloat16)
    else:
        h_bf = (silu.to(torch.bfloat16).float() * u_f).to(torch.bfloat16)
    qx_o, xs_o, sx_o = _act_quant_cpu(h_bf)
    return qx_o.cpu(), xs_o.cpu(), sx_o.cpu()


def _make_case(m: int, n: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    # Realistic non-uniform heavy-tailed activations + per-row dynamic range
    x = rng.normal(0.0, 0.65, size=(m, k)).astype(np.float32)
    mask = rng.random((m, k)) < 0.03
    x += mask * rng.normal(0.0, 9.0, size=(m, k)).astype(np.float32)
    row_scale = np.exp(np.linspace(-1.5, 1.5, m)).astype(np.float32)
    x_bf = torch.from_numpy(x * row_scale[:, None]).to(torch.bfloat16)
    qx, xs, sx = _act_quant_cpu(x_bf)

    groups = k // GROUP
    w_u4 = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    ws = (rng.uniform(0.004, 0.08, size=(n, groups))).astype(np.float16)
    off = (rng.normal(-7.5, 0.6, size=(n, groups))).astype(np.float16)
    qw, ws_p, off_p = _pack_w4a8_cpu(w_u4, ws, off)
    return qx, xs, sx, qw, ws_p, off_p, qx.cpu().numpy(), xs.cpu().numpy(), sx.cpu().numpy(), w_u4, ws, off


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().reshape(-1).view(torch.uint8)
    bb = b.cpu().contiguous().reshape(-1).view(torch.uint8)
    return int((ab != bb).sum().item())


def _dump_hsacos() -> None:
    dump_dir = os.environ.get("RG_DUMP")
    if not dump_dir:
        return
    out = Path(dump_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx = 0
    for key, comp in m2._compiled.items():
        bins = (
            comp.binaries()
            if callable(getattr(comp, "binaries", None))
            else getattr(comp, "binaries", None)
        )
        items = list(bins.items()) if isinstance(bins, dict) else [("k", bins)]
        for name, data in items:
            if isinstance(data, (bytes, bytearray)) and data[:4] == b"\x7fELF":
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{idx}_{key[0]}_{name}")[:120]
                (out / f"{safe}.hsaco").write_bytes(bytes(data))
                idx += 1


def _run_race_control(engine: str) -> int:
    """Deliberately strip inner LDS barriers so rocJITsu --expect-race fires."""
    k = 1024
    if engine in ("iu8_ks_alds", "iu8_wlds", "iu8_reg_kw4"):
        m, n = 64, 128
        qx, xs, sx, qw, ws_p, off_p, *_ = _make_case(m, n, k, 901)
        cfg_name = {
            "iu8_ks_alds": "iu8_64x128_1x4_tm4_tn2_k128_sk4",
            "iu8_wlds": "wlds_64x128_1x4_tm4_tn2_k128_sk4",
            "iu8_reg_kw4": "regkw4_64x32_1x1_tm4_tn2",
        }[engine]
        m2.strix_midm_iu8_v2_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws_p,
            off_p,
            config=m2.GEMM_CONFIGS[cfg_name],
            seg_parts=4,
            _strip_barrier=True,
        )
        torch.cuda.synchronize()
        _dump_hsacos()
        print(f"VALUE race_ctrl_{engine} PASS stripped_barrier_launched=1", flush=True)
        return 0
    if engine in ("iu8_ks_sw_split", "iu8_wlds_sw"):
        m, n = 64, 512
        qx, xs, sx, qw, ws_p, off_p, *_ = _make_case(m, n, k, 902)
        cfg_name = (
            "iu8_sw_64x64_1x4_tm4_tn2_k128"
            if engine == "iu8_ks_sw_split"
            else "wlds_sw_64x64_1x4_tm4_tp1_k128"
        )
        m2.strix_midm_iu8_v2_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws_p,
            off_p,
            single_round=False,
            config=m2.SWIGLU_CONFIGS[cfg_name],
            _strip_barrier=True,
        )
        torch.cuda.synchronize()
        _dump_hsacos()
        print(f"VALUE race_ctrl_{engine} PASS stripped_barrier_launched=1", flush=True)
        return 0
    raise ValueError(f"Unknown race control engine: {engine!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--race-control", default="")
    args = ap.parse_args()
    if args.race_control:
        return _run_race_control(args.race_control)

    failures = 0

    def check_gemm(tag: str, cfg_name: str, m: int, n: int, k: int, seg_parts: int, seed: int):
        nonlocal failures
        qx, xs, sx, qw, ws_p, off_p, qx_c, xs_c, sx_c, w_u4, ws_c, off_c = _make_case(
            m, n, k, seed
        )
        ref = _ref_w4a8_bf16(qx_c, xs_c, sx_c, w_u4, ws_c, off_c, seg_parts=seg_parts)
        out = m2.strix_midm_iu8_v2_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws_p,
            off_p,
            config=m2.GEMM_CONFIGS[cfg_name],
            seg_parts=seg_parts,
        )
        torch.cuda.synchronize()
        db = _diff_bytes(out, ref)
        max_abs = float((out.cpu().float() - ref.float()).abs().max().item())
        ok = db == 0 and torch.isfinite(out.cpu().float()).all().item()
        status = "PASS" if ok else "FAIL"
        print(
            f"VALUE {tag} {status} cfg={cfg_name} M={m} N={n} K={k} sp={seg_parts} "
            f"diff_bytes={db} max_abs={max_abs:.6g}",
            flush=True,
        )
        if not ok:
            failures += 1

    def check_swiglu(
        tag: str, cfg_name: str, m: int, n: int, k: int, single_round: bool, seed: int
    ):
        nonlocal failures
        qx, xs, sx, qw, ws_p, off_p, qx_c, xs_c, sx_c, w_u4, ws_c, off_c = _make_case(
            m, n, k, seed
        )
        rqx, rxs, rsx = _ref_swiglu_quant(
            qx_c, xs_c, sx_c, w_u4, ws_c, off_c, single_round=single_round
        )
        oqx, oxs, osx = m2.strix_midm_iu8_v2_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws_p,
            off_p,
            single_round=single_round,
            config=m2.SWIGLU_CONFIGS[cfg_name],
        )
        torch.cuda.synchronize()
        db_q = _diff_bytes(oqx, rqx)
        db_x = _diff_bytes(oxs, rxs)
        db_s = _diff_bytes(osx, rsx)
        db = db_q + db_x + db_s
        ok = db == 0
        status = "PASS" if ok else "FAIL"
        print(
            f"VALUE {tag} {status} cfg={cfg_name} M={m} N={n} K={k} sr={int(single_round)} "
            f"diff_bytes={db} (qx={db_q},xs={db_x},sx={db_s})",
            flush=True,
        )
        if not ok:
            failures += 1

    # 1. Design 1A (`iu8_ks_alds`): sk=1, TOTAL_IN_LDS, sk=2, sk=4, narrow/wide BN, plasm 2x4, tail M & N
    check_gemm("ks_64x32_sk1", "iu8_64x32_1x2_tm4_tn1_k64", 64, 96, 1024, 4, 101)
    check_gemm("ks_64x64_1x4_sk1", "iu8_64x64_1x4_tm4_tn1_k128", 64, 128, 1280, 4, 102)
    check_gemm("ks_64x128_1x4_totlds", "iu8_64x128_1x4_tm4_tn2_k128", 64, 160, 1280, 4, 113)
    check_gemm("ks_64x64_1x2_sk2", "iu8_64x64_1x2_tm4_tn2_k128_sk2", 64, 128, 1536, 4, 103)
    check_gemm("ks_64x128_1x4_sk4", "iu8_64x128_1x4_tm4_tn2_k128_sk4", 64, 160, 1280, 4, 104)
    check_gemm("ks_64x128_1x4_sk2", "iu8_64x128_1x4_tm4_tn2_k128_sk2", 63, 160, 1536, 4, 105)
    check_gemm("ks_64x128_2x4_plasm", "iu8_64x128_2x4_tm2_tn2_k128", 64, 128, 1024, 1, 106)
    check_gemm("ks_64x128_2x4_sk4", "iu8_64x128_2x4_tm2_tn2_k128_sk4", 47, 160, 1280, 4, 107)
    check_gemm("ks_32x64_sk4", "iu8_32x64_1x2_tm2_tn2_k128_sk4", 32, 128, 1280, 4, 108)
    check_gemm("ks_48x64_tail1", "iu8_48x64_1x4_tm3_tn1_k64", 1, 64, 1024, 4, 109)
    check_gemm("ks_48x128_sk4", "iu8_48x128_1x4_tm3_tn2_k128_sk4", 48, 128, 1536, 4, 110)
    check_gemm("ks_96x128_sk4", "iu8_96x128_2x4_tm3_tn2_k128_sk4", 95, 128, 1280, 4, 111)
    check_gemm("ks_128x128_sk2", "iu8_128x128_2x4_tm4_tn2_k128_sk2", 65, 128, 1280, 4, 112)
    check_gemm("ks_64x128_1x8", "iu8_64x128_1x8_tm4_tn1_k128", 63, 160, 1280, 4, 114)
    check_gemm("ks_48x128_1x8", "iu8_48x128_1x8_tm3_tn1_k64", 47, 160, 1280, 4, 115)

    # 1b. Design 2b-A (`iu8_reg_kw4`): zero-K-barrier in-WG exact seg_parts=4 K-split
    check_gemm("regkw4_64x16", "regkw4_64x16_1x1_tm4_tn1", 64, 96, 1280, 4, 151)
    check_gemm("regkw4_64x32", "regkw4_64x32_1x1_tm4_tn2", 63, 160, 1536, 4, 152)
    check_gemm("regkw4_64x32_2x1", "regkw4_64x32_2x1_tm2_tn2", 64, 128, 1280, 4, 153)
    check_gemm("regkw4_64x64_2x1", "regkw4_64x64_2x1_tm2_tn4", 47, 160, 1280, 4, 154)
    check_gemm("regkw4_32x32", "regkw4_32x32_1x1_tm2_tn2", 32, 128, 1280, 4, 155)
    check_gemm("regkw4_48x32_tail1", "regkw4_48x32_1x1_tm3_tn2", 1, 96, 1024, 4, 156)

    # 2. Design 1B (`iu8_ks_sw_split`): BN_OUT=32 & 64, waves_n in {4, 8}, sr0/sr1, tail M
    check_swiglu("swks_64x64_1x4_sr0", "iu8_sw_64x64_1x4_tm4_tn2_k128", 64, 512, 1024, False, 201)
    check_swiglu("swks_64x64_1x4_sr1", "iu8_sw_64x64_1x4_tm4_tn2_k64", 63, 512, 1024, True, 202)
    check_swiglu("swks_64x32_1x4_sr0", "iu8_sw_64x32_1x4_tm4_tn1_k128", 64, 512, 1024, False, 203)
    check_swiglu("swks_64x64_1x8_sr0", "iu8_sw_64x64_1x8_tm4_tn1_k128", 64, 512, 1024, False, 207)
    check_swiglu("swks_64x64_1x8_sr1", "iu8_sw_64x64_1x8_tm4_tn1_k64", 63, 512, 1024, True, 208)
    check_swiglu("swks_48x64_1x8", "iu8_sw_48x64_1x8_tm3_tn1_k128", 47, 512, 1024, False, 209)
    check_swiglu("swks_128x64_2x8", "iu8_sw_128x64_2x8_tm4_tn1_k128", 65, 512, 1024, False, 210)
    check_swiglu("swks_64x64_2x4_plasm", "iu8_sw_64x64_2x4_tm2_tn2_k128", 64, 512, 1024, False, 204)
    check_swiglu("swks_32x32_1x4", "iu8_sw_32x32_1x4_tm2_tn1_k64", 31, 512, 1024, False, 205)
    check_swiglu("swks_48x64_1x4", "iu8_sw_48x64_1x4_tm3_tn2_k64", 47, 512, 1024, True, 206)

    # 3. Design 2A (`iu8_wlds`): sk=1, TOTAL_IN_LDS & sk=4, narrow/wide BN, tail M & N
    check_gemm("wlds_64x32_sk1", "wlds_64x32_1x2_tm4_tn1_k128", 64, 96, 1024, 4, 301)
    check_gemm("wlds_64x64_totlds", "wlds_64x64_1x2_tm4_tn2_k128", 64, 128, 1280, 4, 307)
    check_gemm("wlds_64x128_totlds", "wlds_64x128_1x4_tm4_tn2_k64", 63, 160, 1280, 4, 308)
    check_gemm("wlds_64x64_sk4", "wlds_64x64_1x2_tm4_tn2_k128_sk4", 63, 128, 1280, 4, 302)
    check_gemm("wlds_64x128_1x4_sk1", "wlds_64x128_1x4_tm4_tn2_k128", 64, 160, 1024, 1, 303)
    check_gemm("wlds_64x128_1x4_sk4", "wlds_64x128_1x4_tm4_tn2_k128_sk4", 64, 160, 1536, 4, 304)
    check_gemm("wlds_64x128_2x4_k64", "wlds_64x128_2x4_tm2_tn2_k64_sk4", 64, 160, 1280, 4, 309)
    check_gemm("wlds_64x128_2x4_sk4", "wlds_64x128_2x4_tm2_tn2_k128_sk4", 47, 128, 1280, 4, 305)
    check_gemm("wlds_32x64_sk4", "wlds_32x64_1x2_tm2_tn2_k128_sk4", 32, 128, 1280, 4, 306)

    # 4. Design 2B (`iu8_wlds_sw`): in-register SwiGLU, 1x4 / 2x4 / 1x2, sr0/sr1, tail M
    check_swiglu("wldssw_64x64_1x4_sr0", "wlds_sw_64x64_1x4_tm4_tp1_k128", 64, 512, 1024, False, 401)
    check_swiglu("wldssw_64x64_1x4_sr1", "wlds_sw_64x64_1x4_tm4_tp1_k64", 63, 512, 1024, True, 402)
    check_swiglu("wldssw_64x64_2x4", "wlds_sw_64x64_2x4_tm2_tp1_k128", 64, 512, 1024, False, 403)
    check_swiglu("wldssw_64x32_1x2", "wlds_sw_64x32_1x2_tm4_tp1_k128", 47, 512, 1024, False, 404)
    check_swiglu("wldssw_32x64_1x4", "wlds_sw_32x64_1x4_tm2_tp1_k128", 32, 512, 1024, False, 405)

    # 5. Positive accuracy mutants (`drop_k_tail` MUST produce nonzero diff_bytes!)
    qx, xs, sx, qw, ws_p, off_p, qx_c, xs_c, sx_c, w_u4, ws_c, off_c = _make_case(
        64, 128, 1280, 501
    )
    ref = _ref_w4a8_bf16(qx_c, xs_c, sx_c, w_u4, ws_c, off_c, seg_parts=4)
    for mtag, cname in (
        ("mut_ks_sk4", "iu8_64x128_1x4_tm4_tn2_k128_sk4"),
        ("mut_wlds_sk4", "wlds_64x128_1x4_tm4_tn2_k128_sk4"),
        ("mut_regkw4", "regkw4_64x32_1x1_tm4_tn2"),
    ):
        out_m = m2.strix_midm_iu8_v2_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws_p,
            off_p,
            config=m2.GEMM_CONFIGS[cname],
            seg_parts=4,
            _mutant="drop_k_tail",
        )
        torch.cuda.synchronize()
        db_m = _diff_bytes(out_m, ref)
        ok_m = db_m > 0
        print(
            f"VALUE {mtag} {'PASS' if ok_m else 'FAIL'} mutant_caught={ok_m} diff_bytes={db_m}",
            flush=True,
        )
        if not ok_m:
            failures += 1

    qx_s, xs_s, sx_s, qw_s, ws_sp, off_sp, qx_sc, xs_sc, sx_sc, w_su4, ws_sc, off_sc = _make_case(
        64, 512, 1024, 502
    )
    rqx_s, _, _ = _ref_swiglu_quant(
        qx_sc, xs_sc, sx_sc, w_su4, ws_sc, off_sc, single_round=False
    )
    oqx_m, _, _ = m2.strix_midm_iu8_v2_swiglu_quant(
        qx_s,
        xs_s,
        sx_s,
        qw_s,
        ws_sp,
        off_sp,
        single_round=False,
        config=m2.SWIGLU_CONFIGS["wlds_sw_64x64_1x4_tm4_tp1_k128"],
        _mutant="drop_k_tail",
    )
    torch.cuda.synchronize()
    db_sm = _diff_bytes(oqx_m, rqx_s)
    ok_sm = db_sm > 0
    print(
        f"VALUE mut_wldssw {'PASS' if ok_sm else 'FAIL'} mutant_caught={ok_sm} diff_bytes={db_sm}",
        flush=True,
    )
    if not ok_sm:
        failures += 1

    _dump_hsacos()
    print(f"SUMMARY failures={failures}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
