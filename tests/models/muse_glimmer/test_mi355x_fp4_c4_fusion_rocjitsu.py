# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocJITsu (`--target gfx950 --mode race`) verification for MI355X FP4 c4
fusions:
  1. Kernel 1: Fused `apply_packed_gate` + NVFP4 v4 `o_proj` (`1 <= M <= 32`).
  2. Kernel 2: In-kernel deterministic last-split-K epilogue in NVFP4 v3
     (`sk > 1`, `diff_bytes == 0` vs 2-pass, persistent zeroed counters).
  3. Bonus: `lm_head` `32x128_1x4x1_la2_c2` at `M = 28` (`c4 K=7`) & `M = 32`.

Controlled by env var `RJ_MODE`:
  - `main` (default): full parity, multi-call counter reset, and positive
    accuracy mutants (`drop_gate`, `drop_scale`, `drop_final_scale`).
  - `race_gated_kloop`: positive `--expect-race` control (`inject_race=1` on K1).
  - `race_gated_epi`: positive `--expect-race` control (`inject_race=2` on K1).
  - `race_fsk_kloop`: positive `--expect-race` control (`inject_race=1` on K2).
  - `race_fsk_flag`: positive `--expect-race` control (`inject_race=3` on K2).
"""

import glob
import importlib.util
import os
import shutil
import sys
import types

import torch


def _find_repo() -> str:
    here = os.path.abspath(os.path.dirname(__file__))
    for cand in (
        os.environ.get("VLLM_REPO", ""),
        os.path.abspath(os.path.join(here, "..", "..", "..")),
    ):
        if cand and os.path.isfile(
            os.path.join(cand, "vllm/models/muse_glimmer/amd/nvfp4_v3_flydsl.py")
        ):
            return cand
    raise RuntimeError("Could not locate repo worktree")


def _load_modules():
    wt = _find_repo()
    for pkg in (
        "vllm",
        "vllm.models",
        "vllm.models.muse_glimmer",
        "vllm.models.muse_glimmer.amd",
        "vllm.platforms",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.ops",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [os.path.join(wt, *pkg.split("."))]
            sys.modules[pkg] = m

    envs = types.ModuleType("vllm.envs")
    envs.VLLM_ROCM_GLIMMER_KARG_PRELOAD = True
    envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4 = True
    envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC = ""
    envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ = True
    envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3 = True
    envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE = True
    sys.modules["vllm.envs"] = envs
    sys.modules["vllm"].envs = envs
    sys.modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_rocm=lambda: True
    )
    rocm_mod = types.ModuleType("vllm.platforms.rocm")
    rocm_mod.on_gfx950 = lambda: True
    sys.modules["vllm.platforms.rocm"] = rocm_mod

    _dump_seq = [0]

    def _run_compiled(launch, *args):
        import flydsl.compiler as flyc

        cf = getattr(launch, "_cf", None)
        if cf is None:
            cf = flyc.compile(launch, *args)
            launch._cf = cf
            dump_dir = os.environ.get("RG_DUMP") or os.environ.get("RJ_HSACO_DUMP_DIR")
            if dump_dir and hasattr(cf, "binaries"):
                os.makedirs(dump_dir, exist_ok=True)
                for bname, bbytes in cf.binaries().items():
                    if isinstance(bbytes, (bytes, bytearray)) and bbytes[:4] == b"\x7fELF":
                        _dump_seq[0] += 1
                        safe = bname.replace("/", "_")
                        if not safe.endswith(".hsaco"):
                            safe += ".hsaco"
                        out_name = f"k{_dump_seq[0]:03d}_{safe}"
                        with open(os.path.join(dump_dir, out_name), "wb") as fp:
                            fp.write(bbytes)
        return cf(*args)

    fly_ops = types.ModuleType("vllm.v1.attention.ops.flydsl_kernels")
    fly_ops._run_compiled = _run_compiled
    sys.modules["vllm.v1.attention.ops.flydsl_kernels"] = fly_ops

    def _load(name, rel):
        spec = importlib.util.spec_from_file_location(name, os.path.join(wt, rel))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load(
        "vllm.models.muse_glimmer.amd.kernarg_preload",
        "vllm/models/muse_glimmer/amd/kernarg_preload.py",
    )
    v4 = _load(
        "vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl",
        "vllm/models/muse_glimmer/amd/nvfp4_m16_v4_flydsl.py",
    )
    v3 = _load(
        "vllm.models.muse_glimmer.amd.nvfp4_v3_flydsl",
        "vllm/models/muse_glimmer/amd/nvfp4_v3_flydsl.py",
    )
    return v4, v3


_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _make_nvfp4_inputs(m: int, n: int, k: int, seed: int, device: str = "cuda"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.7).to(
        torch.bfloat16
    )
    # Packed E2M1 weights (arbitrary nibbles 0..15)
    w_u8 = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
    # Valid non-NaN positive E4M3FN scales (bytes 0x10..0x5F -> ~0.0156..15.0)
    s_u8 = torch.randint(0x18, 0x58, (n, k // 16), generator=gen, dtype=torch.uint8)
    g = torch.tensor([0.375], dtype=torch.float32)
    return (
        x.to(device),
        w_u8.to(device),
        s_u8.to(device),
        g.to(device),
    )


def _make_gate(m: int, k: int, stride0: int, seed: int, device: str = "cuda"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Include both moderate and tail values (-8..+8) + exact 0.0 to stress sigmoid.
    buf = (torch.randn((m, stride0), generator=gen, dtype=torch.float32) * 2.5).to(
        torch.bfloat16
    )
    col_off = stride0 - k
    if col_off > 0:
        # Poison unused Q/K/V columns with NaN to prove zero OOB reads in rsrc_gate.
        buf[:, :col_off] = float("nan")
    if m >= 1 and k >= 16:
        buf[0, col_off : col_off + 8] = torch.tensor(
            [-8.0, -3.0, -0.5, 0.0, 0.5, 2.0, 5.0, 10.0], dtype=torch.bfloat16
        )
    buf_gpu = buf.to(device)
    gate = buf_gpu[:, col_off:]
    assert gate.shape == (m, k) and gate.stride(0) == stride0 and gate.stride(-1) == 1
    return gate


def _dequant_nvfp4_fp64(w_u8: torch.Tensor, s_u8: torch.Tensor, g: torch.Tensor):
    w_cpu = w_u8.cpu().to(torch.int64)
    lo = _E2M1_LUT[w_cpu & 0xF]
    hi = _E2M1_LUT[(w_cpu >> 4) & 0xF]
    w_f32 = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    s_f32 = s_u8.cpu().view(torch.float8_e4m3fn).to(torch.float32)
    w_scaled = (w_f32.reshape(w_u8.shape[0], -1, 16) * s_f32[:, :, None]).reshape(
        w_u8.shape[0], -1
    )
    # Match E2M1 * E4M3 -> BF16 input to MFMA, accumulated in FP64, then * g_scale
    return w_scaled.to(torch.bfloat16).to(torch.float64) * g.cpu().to(torch.float64)


def _apply_gate_ref_bf16(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    w = torch.sigmoid(gate.cpu().to(torch.float32)).to(torch.bfloat16)
    return (x.cpu() * w).to(torch.bfloat16)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.cpu().to(torch.float64)
    bf = b.cpu().to(torch.float64)
    diff = (af - bf).pow(2).sum().sqrt().item()
    denom = bf.pow(2).sum().sqrt().item() + 1e-12
    return diff / denom


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    au = a.cpu().contiguous().view(torch.uint8)
    bu = b.cpu().contiguous().view(torch.uint8)
    return int((au != bu).sum().item())


def _dump_hsacos():
    # _run_compiled already dumps every .hsaco compiled in this run to RG_DUMP.
    return


def run_main(v4, v3) -> int:
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        status = "PASS" if ok else "FAIL"
        print(f"VALUE {tag} {status} {detail}", flush=True)
        if not ok:
            fails += 1

    # ------------------------------------------------------------------
    # 1. Kernel 1: Fused apply_packed_gate + NVFP4 v4 o_proj
    # ------------------------------------------------------------------
    k1_cases = [
        ("k1_m1_strided_la1", 1, 64, 512, 1024, v4.CFG_16X32_1X2X4_LA1_C2),
        ("k1_m7_strided_16x16_la1", 7, 64, 512, 1024, v4.CFG_16X16_1X1X4_LA1_C2),
        ("k1_m16_strided_16x32_la1", 16, 128, 1024, 2176, v4.CFG_16X32_1X2X4_LA1_C2),
        ("k1_m16_strided_16x32_la2", 16, 128, 1024, 2176, v4.CFG_16X32_1X2X4_LA2_C2),
        ("k1_m16_contig_16x32_kw8", 16, 128, 2048, 2048, v4.CFG_16X32_1X1X8_LA1_C2),
        ("k1_m28_strided_32x32_la1", 28, 130, 1024, 2176, v4.CFG_32X32_1X2X4_LA1_C2),
        ("k1_m32_strided_32x32_la1", 32, 128, 1024, 2176, v4.CFG_32X32_1X2X4_LA1_C2),
        ("k1_m32_strided_32x32_2x2x2", 32, 128, 1024, 2176, v4.CFG_32X32_2X2X2_LA1_C2),
        ("k1_m32_strided_32x16_2x1x4", 32, 96, 1024, 2176, v4.CFG_32X16_2X1X4_LA1_C2),
        ("k1_m32_glimmer_k4096", 32, 64, 4096, 8704, v4.CFG_32X32_1X2X4_LA1_C2),
        ("k1_m32_glimmer_k4096_la2", 32, 64, 4096, 8704, v4.CFG_32X32_2X2X2_LA2_C2),
        ("k1_m16_glimmer_k4096_la2", 16, 64, 4096, 8704, v4.CFG_16X32_1X2X4_LA2_C2),
    ]
    for idx, (tag, m, n, k, g_stride, cfg) in enumerate(k1_cases):
        x, w, s, g = _make_nvfp4_inputs(m, n, k, seed=100 + idx)
        gate = _make_gate(m, k, g_stride, seed=200 + idx)
        y_fused = v4.nvfp4_w4a16_m16_v4_gated(x, gate, w, s, g, config=cfg)
        x_gated = _apply_gate_ref_bf16(x, gate).to("cuda")
        y_unfused = v4.nvfp4_w4a16_m16_v4(x_gated, w, s, g, config=cfg)
        torch.cuda.synchronize()
        w_ref = _dequant_nvfp4_fp64(w, s, g)
        y_fp64 = x_gated.cpu().to(torch.float64) @ w_ref.T
        rl2_ref = _rel_l2(y_fused, y_fp64)
        rl2_unf = _rel_l2(y_fused, y_unfused)
        db = _diff_bytes(y_fused, y_unfused)
        ok = (
            torch.isfinite(y_fused.cpu()).all().item()
            and rl2_ref <= 3.0e-3
            and rl2_unf <= 1e-4
            and db == 0
        )
        report(
            tag,
            ok,
            f"m={m} n={n} k={k} gstride={g_stride} cfg={cfg.tag} "
            f"rel_l2_fp64={rl2_ref:.2e} rel_l2_unfused={rl2_unf:.2e} db={db}",
        )

    # Positive accuracy mutants on Kernel 1 (MUST diverge clearly!)
    x, w, s, g = _make_nvfp4_inputs(16, 64, 1024, seed=301)
    gate = _make_gate(16, 1024, 2176, seed=302)
    x_gated = _apply_gate_ref_bf16(x, gate).to("cuda")
    y_ref = v4.nvfp4_w4a16_m16_v4(x_gated, w, s, g, config=v4.CFG_16X32_1X2X4_LA1_C2)
    y_mut_gate = v4.nvfp4_w4a16_m16_v4_gated(
        x, gate, w, s, g, config=v4.CFG_16X32_1X2X4_LA1_C2, drop_gate=True
    )
    y_mut_scale = v4.nvfp4_w4a16_m16_v4_gated(
        x, gate, w, s, g, config=v4.CFG_16X32_1X2X4_LA1_C2, drop_scale=True
    )
    torch.cuda.synchronize()
    rl2_mg = _rel_l2(y_mut_gate, y_ref)
    rl2_ms = _rel_l2(y_mut_scale, y_ref)
    report("k1_mutant_drop_gate", rl2_mg > 0.1, f"rel_l2={rl2_mg:.3e} (>0.1 expected)")
    report(
        "k1_mutant_drop_scale", rl2_ms > 0.1, f"rel_l2={rl2_ms:.3e} (>0.1 expected)"
    )

    # ------------------------------------------------------------------
    # 2. Kernel 2: In-kernel deterministic last-split-K epilogue (v3 fsk)
    # ------------------------------------------------------------------
    k2_cases = [
        ("k2_m32_32x128_sk3", 32, 256, 1024, v3.CFG_32X128_1X4X1_SK3),
        ("k2_m28_32x128_sk3_tailn", 28, 258, 1536, v3.CFG_32X128_1X4X1_SK3),
        ("k2_m17_32x64_sk2", 17, 130, 1024, v3.CFG_32X64_1X4X1_SK2),
        ("k2_m16_16x64_sk5", 16, 128, 1536, v3.CFG_16X64_1X4X1_SK5),
        ("k2_m1_16x64_sk5_tailn", 1, 130, 1536, v3.CFG_16X64_1X4X1_SK5),
        ("k2_m16_16x128_sk7", 16, 256, 2048, v3.CFG_16X128_1X4X1_SK7),
        ("k2_m48_64x128_sk3", 48, 256, 1024, v3.CFG_64X128_2X4X1_SK3),
    ]
    for idx, (tag, m, n, k, cfg) in enumerate(k2_cases):
        x, w, s, g = _make_nvfp4_inputs(m, n, k, seed=400 + idx)
        y_2pass = v3.nvfp4_w4a16_v3(x, w, s, g, config=cfg, fused_sk_reduce=False)
        y_fused = v3.nvfp4_w4a16_v3(x, w, s, g, config=cfg, fused_sk_reduce=True)
        torch.cuda.synchronize()
        db = _diff_bytes(y_fused, y_2pass)
        w_ref = _dequant_nvfp4_fp64(w, s, g)
        y_fp64 = x.cpu().to(torch.float64) @ w_ref.T
        rl2 = _rel_l2(y_fused, y_fp64)
        cnt = v3._SPLITK_COUNTERS.get(x.device)
        cnt_max = int(cnt.abs().max().item()) if cnt is not None else -1
        ok = db == 0 and rl2 <= 3.0e-3 and cnt_max == 0
        report(
            tag,
            ok,
            f"m={m} n={n} k={k} cfg={cfg.tag} db={db} rel_l2={rl2:.2e} cnt_max={cnt_max}",
        )

    # Multi-call counter self-reset stress (3 consecutive calls, 0 memset!)
    db_multi = []
    cnt_multi = []
    for rep in range(3):
        x, w, s, g = _make_nvfp4_inputs(32, 256, 1024, seed=500 + rep)
        y_2p = v3.nvfp4_w4a16_v3(
            x, w, s, g, config=v3.CFG_32X128_1X4X1_SK3, fused_sk_reduce=False
        )
        y_f = v3.nvfp4_w4a16_v3(
            x, w, s, g, config=v3.CFG_32X128_1X4X1_SK3, fused_sk_reduce=True
        )
        torch.cuda.synchronize()
        db_multi.append(_diff_bytes(y_f, y_2p))
        cnt_multi.append(int(v3._SPLITK_COUNTERS[x.device].abs().max().item()))
    report(
        "k2_multicall_counter_reset",
        all(d == 0 for d in db_multi) and all(c == 0 for c in cnt_multi),
        f"db={db_multi} cnt_max={cnt_multi}",
    )

    # Positive accuracy mutant on Kernel 2 (drop_final_scale=True -> MUST fail!)
    x, w, s, g = _make_nvfp4_inputs(32, 256, 1024, seed=601)
    y_2p = v3.nvfp4_w4a16_v3(
        x, w, s, g, config=v3.CFG_32X128_1X4X1_SK3, fused_sk_reduce=False
    )
    y_mut = v3.nvfp4_w4a16_v3(
        x,
        w,
        s,
        g,
        config=v3.CFG_32X128_1X4X1_SK3,
        fused_sk_reduce=True,
        drop_final_scale=True,
    )
    torch.cuda.synchronize()
    rl2_k2m = _rel_l2(y_mut, y_2p)
    report(
        "k2_mutant_drop_gscale",
        rl2_k2m > 0.5,
        f"rel_l2={rl2_k2m:.3e} (>0.5 expected)",
    )

    # ------------------------------------------------------------------
    # 3. Bonus: lm_head v4 32x64_1x4x1_la3_c2 vs 32x128_2x4x1_la2_c2 at M=28 & M=32
    # ------------------------------------------------------------------
    for m in (28, 32):
        x, w, s, g = _make_nvfp4_inputs(m, 256, 1024, seed=700 + m)
        y_64 = v4.nvfp4_w4a16_m16_v4(x, w, s, g, config=v4.CFG_32X64_1X4X1_LA3_C2)
        y_128 = v4.nvfp4_w4a16_m16_v4(x, w, s, g, config=v4.CFG_32X128_2X4X1_LA2_C2)
        torch.cuda.synchronize()
        db = _diff_bytes(y_128, y_64)
        w_ref = _dequant_nvfp4_fp64(w, s, g)
        rl2 = _rel_l2(y_64, x.cpu().to(torch.float64) @ w_ref.T)
        report(
            f"bonus_lmhead_m{m}_32x64_la3",
            db == 0 and rl2 <= 3.0e-3,
            f"m={m} db_vs_32x128_2x4={db} rel_l2={rl2:.2e}",
        )

    return 1 if fails else 0


def run_race_control(v4, v3, mode: str) -> int:
    if mode == "race_gated_kloop":
        x, w, s, g = _make_nvfp4_inputs(32, 64, 1024, seed=801)
        gate = _make_gate(32, 1024, 2176, seed=802)
        v4.nvfp4_w4a16_m16_v4_gated(
            x, gate, w, s, g, config=v4.CFG_32X32_1X2X4_LA1_C2, inject_race=1
        )
    elif mode == "race_gated_epi":
        x, w, s, g = _make_nvfp4_inputs(32, 64, 1024, seed=803)
        gate = _make_gate(32, 1024, 2176, seed=804)
        v4.nvfp4_w4a16_m16_v4_gated(
            x, gate, w, s, g, config=v4.CFG_32X32_1X2X4_LA1_C2, inject_race=2
        )
    elif mode == "race_fsk_kloop":
        x, w, s, g = _make_nvfp4_inputs(32, 256, 1024, seed=805)
        v3.nvfp4_w4a16_v3(
            x,
            w,
            s,
            g,
            config=v3.CFG_32X128_1X4X1_SK3,
            fused_sk_reduce=True,
            inject_race=1,
        )
    elif mode == "race_fsk_flag":
        x, w, s, g = _make_nvfp4_inputs(32, 256, 1024, seed=806)
        v3.nvfp4_w4a16_v3(
            x,
            w,
            s,
            g,
            config=v3.CFG_32X128_1X4X1_SK3,
            fused_sk_reduce=True,
            inject_race=3,
        )
    else:
        raise ValueError(f"Unknown RJ_MODE={mode}")
    torch.cuda.synchronize()
    print(f"VALUE {mode} PASS ran_control", flush=True)
    return 0


def main() -> int:
    v4, v3 = _load_modules()
    mode = os.environ.get("RJ_MODE", "main")
    if mode == "main":
        rc = run_main(v4, v3)
    else:
        rc = run_race_control(v4, v3, mode)
    _dump_hsacos()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
