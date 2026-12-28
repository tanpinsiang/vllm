# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-row gfx1100 TP1 schedules. Only explicit op:rows=tile pins run."""

from functools import cache

# Kind distinguishes a linear projection from the fused, half-width output.
OPS = {
    "gu": ("sw", 39936, 6656),
    "down": ("w4a8", 6656, 19968),
    "qkv": ("w4a8", 8704, 6656),
    "o": ("w4a8", 6656, 4096),
    "lm_head": ("w4a8", 202048, 6656),
    "draft_gu": ("draft_sw", 39936, 6656),
    "draft_down": ("w4a16", 6656, 19968),
    "draft_qkv": ("w4a16", 6144, 6656),
    "draft_kv": ("w4a16", 10240, 6656),
    "draft_o": ("w4a16", 6656, 4096),
    "draft_fc": ("w4a16", 6656, 33280),
}


def candidates(op: str, m: int) -> tuple[str, ...]:
    if op not in OPS or m not in (32, 64):
        return ()
    if op.startswith("draft_"):
        return ("wide", "narrow") if m == 64 else ()
    if op == "gu":
        return ("lds", "reg", "wlds", "lds8")
    if op == "lm_head":
        return ("lds", "reg", "wlds")
    return ("lds", "reg", "wlds", "local4")


@cache
def parse_spec(spec: str) -> dict[tuple[str, int, int, int], str]:
    pins = {}
    if not spec:
        return pins
    for entry in spec.split(","):
        key, tile = entry.strip().split("=")
        op, rows = key.split(":")
        m = int(rows)
        if tile not in candidates(op, m):
            raise ValueError(f"Invalid XTX DP2 tile {entry!r}")
        kind, n, k = OPS[op]
        shape = (kind, m, n, k)
        if shape in pins:
            raise ValueError(f"Duplicate XTX DP2 pin {key!r}")
        pins[shape] = tile
    return pins


@cache
def target_config(tile: str, m: int, n: int):
    from .int4_strix_midm_iu8_v2_flydsl import (
        StrixMidmIu8GemmConfig as Gemm,
    )
    from .int4_strix_midm_iu8_v2_flydsl import (
        StrixMidmIu8SwiGluConfig as SwiGlu,
    )

    tm = m // 16
    # Four independent K segments for the narrower projections. The head
    # and both gate/up halves must accumulate sequentially across all K.
    sk = 1 if n > 16384 else 4
    if n == 39936:
        if tile == "wlds":
            return SwiGlu("iu8_wlds_sw", 2, 2, tm // 2, 4, 128)
        if tile == "lds8":
            return SwiGlu("iu8_ks_sw_split", tm, 1, 1, 8, 64, w_depth=4)
        if tile == "reg":
            return SwiGlu("iu8_ks_sw_split", tm, 1, 1, 4, 0, w_depth=2)
        return SwiGlu("iu8_ks_sw_split", tm, 1, 1, 4, 128, w_depth=4)
    if tile == "local4":
        return Gemm("iu8_reg_kw4", tm, 1, 1, 1)
    if tile == "wlds":
        return Gemm("iu8_wlds", 2, 1, tm // 2, 4, 128, sk)
    if tile == "reg":
        return Gemm("iu8_ks_alds", tm, 1, 1, 2, 0, sk, w_depth=2)
    return Gemm("iu8_ks_alds", tm, 1, 1, 4, 128, sk, w_depth=4)


def target(tile, qx, xs, sx, qw, ws, off):
    from . import int4_strix_midm_iu8_v2_flydsl as iu8

    n = ws.shape[0]
    cfg = target_config(tile, qx.shape[0], n)
    if n == 39936:
        from .int4_xtx_v2_flydsl import xtx_v2_peak_act_quant

        h, peaks = iu8.strix_midm_iu8_v2_swiglu_peaks(
            qx, xs, sx, qw, ws, off, config=cfg
        )
        return xtx_v2_peak_act_quant(h, peaks, groups_per_wg=3)
    return iu8.strix_midm_iu8_v2_w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def draft(tile, x, qw, ws, off):
    from .int4_rdna_drafter_w4a16_v3_flydsl import (
        DrafterW4A16V3Config,
        w4a16_drafter_v3,
    )

    # 52 workgroups at BN=128 or 208 at BN=32 for a 6656-column projection.
    cfg = (
        DrafterW4A16V3Config("midm", waves_n=8, waves_m=1, tm=4)
        if tile == "wide"
        else DrafterW4A16V3Config("midm", waves_n=2, waves_m=2, tm=2)
    )
    return w4a16_drafter_v3(
        x,
        qw,
        ws,
        off,
        is_gfx12=False,
        centered=True,
        config=cfg,
        swiglu=ws.shape[0] == 39936,
    )


def warm_up(spec, op, qw, ws, off):
    import torch

    from .int4_rdna3 import act_quant

    for (kind, m, n, k), tile in parse_spec(spec).items():
        if (n, k) != (ws.shape[0], qw.shape[1] * 2):
            continue
        if op == "w4a8" and kind in ("sw", "w4a8"):
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=qw.device)
            target(tile, *act_quant(x), qw, ws, off)
        elif op == "w4a16" and kind in ("draft_sw", "w4a16"):
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=qw.device)
            draft(tile, x, qw, ws, off)
