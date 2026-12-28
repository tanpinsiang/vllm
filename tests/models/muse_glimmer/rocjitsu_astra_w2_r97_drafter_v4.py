# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run with rj_run.sh --target gfx1201 --mode race-strict, repo and test dir
on --pythonpath. --control removes the workgroup barriers for --expect-race.
"""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import torch
from test_r9700_bw_midm_v1_rocjitsu import _diff_bytes, _setup_imports


def fixture(m, k, n, rdna):
    # Dyadic operands make each K16 WMMA and activation sum exactly
    # representable in FP32, including the largest FC reduction.
    gen = torch.Generator().manual_seed(419 + m + k)
    raw = torch.randint(16, (n, k), generator=gen, dtype=torch.uint8)
    raw[0] = torch.arange(k) % 16
    x = torch.randint(-4, 5, (k, m), generator=gen).T.float() / 8
    x[1].zero_()
    x[::7, ::53] *= 2
    x = x.bfloat16()
    scale = (2.0 ** torch.randint(-9, -7, (n, k // 256), generator=gen).float()).half()
    offset = (torch.randint(-33, -26, (n, k // 256), generator=gen) / 4).half()
    w = (
        raw.double().view(n, -1, 256) + offset.double().unsqueeze(-1)
    ) * scale.double().unsqueeze(-1)
    weights = w.reshape(n, k).bfloat16().float()
    y = torch.zeros(m, n, dtype=torch.float32)
    for start in range(0, k, 16):
        tile = slice(start, start + 16)
        y.addmm_(x[:, tile].float(), weights[:, tile].T)
    assert torch.equal(y.double(), x.double() @ w.reshape(n, k).T)
    qw = raw[:, ::2] | (raw[:, 1::2] << 4)
    return (x.cuda(), *[t.cuda() for t in rdna.pack("w4a16", qw, scale, offset)]), y


def reference(y, cfg):
    if not cfg.fused:
        return y.bfloat16()
    gate, up = y.chunk(2, 1)
    if cfg.mode in ("native", "tree"):
        gate, up = gate.bfloat16().float(), up.bfloat16().float()
    silu = gate / (1 + torch.exp(-gate))
    if cfg.mode in ("native", "tree"):
        silu = silu.bfloat16().float()
    return (silu * up).bfloat16()


def check(tag, actual, expected):
    diff = _diff_bytes(actual, expected)
    print("VALUE", tag, "FAIL" if diff else "PASS", f"diff_bytes={diff}", flush=True)
    if diff:
        mask = actual.view(torch.int16) != expected.contiguous().view(torch.int16)
        print(actual[mask][:12], expected[mask][:12], flush=True)
        raise AssertionError(tag)


def preset(v4, tp, design):
    from vllm.models.muse_glimmer.amd.presets import resolve_preset

    env = resolve_preset(f"r9700_tp{tp}")
    for key in (
        "INT4_TP",
        "RDNA_DRAFTER_W4A16_V3",
        "RDNA_FLYDSL_W4A16",
        "R9700_BW_MIDM_V1",
    ):
        name = "VLLM_ROCM_GLIMMER_" + key
        setattr(v4.envs, name, env.get(name) == "1")
    name = "VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC"
    setattr(v4.envs, name, env.get(name, "auto"))
    v4.envs.VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4_SPEC = ",".join(
        f"{op}={design}" for op in v4.SHAPES[tp]
    )


def execute(v4, data, cfg):
    result = v4.project(*data, cfg)
    name = "_".join(map(str, cfg))
    for blob in v4._build(cfg)._cf.binaries().values():
        (Path(os.environ["RG_DUMP"]) / (name + ".hsaco")).write_bytes(bytes(blob))
    return result.cpu()


def race_cases(v4, rdna, design, control):
    if control:
        v4._lds_barrier = lambda: None
    seen = set()
    for tp in (1, 2):
        preset(v4, tp, design)
        for m in (32, 64, 96, 17, 33, 65):
            for op, (n, k) in v4.SHAPES[tp].items():
                cfg = v4.select(m, n, k, fused=op == "gu")
                assert cfg is not None and cfg.design == design
                if (cfg, m) in seen:
                    continue
                seen.add((cfg, m))
                data, y = fixture(
                    m, 256 * (6 if cfg.parts == 4 else max(2, 2 * cfg.parts)), 128, rdna
                )
                actual = execute(v4, data, cfg)
                if control:
                    return
                check(
                    f"{design}_tp{tp}_{op}_{m}_{cfg.mode}_p{cfg.parts}",
                    actual,
                    reference(y, cfg),
                )


def incumbent(v4, rdna, bw, lib, data, op, tp, n):
    # Select with the serving width, then launch the same eager kernel on
    # 128 columns. K, group count, row count and M tiling stay unchanged.
    from vllm.models.muse_glimmer.amd import int4_rdna_w4a16_flydsl as one

    x, qw, ws, off = data
    m, k = x.shape
    if op == "gu" and m <= 32:
        if tp == 1:
            pin = bw.pick_r9700_bw_midm_w4a16_swiglu(m, n, k)
            return bw.r9700_bw_midm_w4a16_swiglu(*data, config=pin)
        pin = one.pick_w4a16_swiglu_config(m, n, k, is_gfx12=True)
        return one.w4a16_swiglu(*data, is_gfx12=True, centered=False, config=pin)
    if (tp == 1 and op != "gu") or (
        tp == 2 and (m, n, k) in rdna._R9700_TP2_DRAFTER_V3_WINNERS
    ):
        pin = None
        if tp == 1:
            entry = next(
                pin
                for lo, hi, pin in rdna._DRAFTER_V3_TP1_RANGES[n, k]
                if lo <= m <= hi
            )
            pin = v4.v3.DrafterW4A16V3Config(**entry)
        else:
            pin = v4.v3.pick_drafter_w4a16_v3(m, n, k, is_gfx12=True)
        # N128 would otherwise switch TP2 GU from one segment to four.
        parts = v4.v3._seg_parts_for_n(n)
        with patch.object(v4.v3, "_seg_parts_for_n", return_value=parts):
            y = v4.v3.w4a16_drafter_v3(*data, is_gfx12=True, centered=False, config=pin)
    elif m <= 32:
        pin = one.pick_w4a16_config(m, n, k, is_gfx12=True)
        return one.w4a16_onepass(*data, is_gfx12=True, centered=False, config=pin)
    else:
        y = x.new_empty((m, qw.shape[0]))
        rc = lib.g109_draft(
            *(t.data_ptr() for t in (*data, y)),
            m,
            qw.shape[0],
            k,
            3,
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0
    if op == "gu":
        out = y.new_empty((m, qw.shape[0] // 2))
        torch.ops._C.silu_and_mul(out, y)
        return out
    return y


def check_bw_order(v4, rdna, bw):
    # regsw cancels K0 and K32 in the first WMMA, then adds K16.
    # Consecutive K16 instead loses the small term between the two large ones.
    preset(v4, 1, "lds")
    n, k = v4.SHAPES[1]["gu"]
    x = torch.zeros((32, k), dtype=torch.bfloat16)
    x[:, 0], x[:, 32], x[:, 16] = 2**28, -(2**28), 1
    raw = torch.full((128, k // 2), 0x88, dtype=torch.uint8)
    scale = torch.ones((128, k // 256), dtype=torch.float16)
    data = (x.cuda(), *[t.cuda() for t in rdna.pack("w4a16", raw, scale, -7.5 * scale)])
    cfg = v4.select(32, n, k, fused=True)
    expected = reference(torch.full((32, 128), 0.5), cfg)
    stock = incumbent(v4, rdna, bw, None, data, "gu", 1, n).cpu()
    check("train14_bw_order", stock, expected)
    for design in ("lds", "reg"):
        actual = execute(v4, data, cfg._replace(design=design))
        check(f"{design}_bw_order", actual, stock)


def eager_cases(v4, rdna, bw, native_dir):
    import ctypes

    torch.ops.load_library(str(native_dir / "_C.abi3.so"))
    lib = ctypes.CDLL(str(native_dir / "rdna4_hip_largem.so"))
    lib.g109_draft.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    check_bw_order(v4, rdna, bw)
    torch.manual_seed(1489)
    for tp in (1, 2):
        preset(v4, tp, "lds")
        for m in (32, 64, 96):
            for op, (n, k) in v4.SHAPES[tp].items():
                x = torch.randn((m, k), dtype=torch.bfloat16)
                x[0] *= 4
                x[1] *= 0.003
                raw = torch.randint(256, (128, k // 2), dtype=torch.uint8)
                scale = (torch.rand(128, k // 256) * 0.004).half()
                offset = (torch.randn(128, k // 256) * 0.25 - 7.5).half()
                data = (
                    x.cuda(),
                    *[t.cuda() for t in rdna.pack("w4a16", raw, scale, offset)],
                )
                ref = incumbent(v4, rdna, bw, lib, data, op, tp, n).cpu()
                for d in ("lds", "reg"):
                    cfg = v4.select(m, n, k, fused=op == "gu")._replace(design=d)
                    check(f"train14_tp{tp}_{op}_{m}_{d}", execute(v4, data, cfg), ref)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", choices=("lds", "reg"), default="lds")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--eager-native-dir", type=Path)
    args = parser.parse_args()
    assert os.environ["RG_TARGET"] == "gfx1201"
    bw, rdna = _setup_imports()
    from vllm.models.muse_glimmer.amd import int4_rdna_drafter_w4a16_v4_flydsl as v4

    if args.eager_native_dir:
        eager_cases(v4, rdna, bw, args.eager_native_dir)
    else:
        race_cases(v4, rdna, args.design, args.control)


if __name__ == "__main__":
    main()
