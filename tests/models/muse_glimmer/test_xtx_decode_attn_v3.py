# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference and gfx1100 rocJITsu fixture for the XTX verification kernels."""

import argparse
import sys
from types import SimpleNamespace

import torch


def reference(
    q,
    kv,
    table,
    paths,
    length,
    *,
    window=0,
    dtype=torch.float32,
    softcap=0.0,
    sinks=None,
):
    prefix = length - 16
    start = max(0, prefix + 1 - window) if window else 0
    keys = torch.arange(start, length, device=q.device)
    pages = table.flatten()[start // 16 : (length + 15) // 16].long()
    cache = kv.index_select(0, pages).transpose(1, 2).reshape(-1, 2, 256)
    cache = cache[start % 16 : start % 16 + keys.numel()].to(dtype)
    k, v = cache.transpose(0, 1).chunk(2, dim=-1)
    mask = keys[None, :] < prefix
    if paths is None:
        depth = torch.arange(16, device=q.device)
        mask = keys[None, :] <= prefix + depth[:, None]
    else:
        depth = paths[:, 0]
        visible = torch.arange(16, device=q.device) <= depth[:, None]
        suffix = torch.zeros((16, 16), device=q.device, dtype=torch.int32)
        suffix.scatter_add_(1, paths[:, 1:].long(), visible.int())
        mask = mask.expand(16, -1).clone()
        mask[:, -16:] = suffix.bool()
    if window:
        mask &= keys[None, :] > prefix + depth[:, None] - window
    qv = q.to(dtype).view(16, 2, 16, 128).transpose(0, 1).flatten(1, 2)
    scores = (qv @ k.transpose(1, 2)) * (128**-0.5)
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    scores.view(2, 16, 16, -1).masked_fill_(~mask[None, :, None, :], -torch.inf)
    if sinks is not None:
        sink = sinks.to(dtype).view(2, 1, 16).expand(2, 16, 16).reshape(2, 256, 1)
        scores = torch.cat((scores, sink), dim=-1)
    result = scores.softmax(-1)[:, :, : v.shape[1]] @ v
    return result.view(2, 16, 16, 128).transpose(0, 1).reshape_as(q)


def check(args):
    import test_xtx_attn_v2_rocjitsu as fixture

    v2, _ = fixture._setup_imports()
    from vllm.v1.attention.ops import xtx_decode_attn_v3_flydsl as v3

    paths, rows, _, _ = fixture._make_branching_tree()
    scale = 128**-0.5
    for length in args.lengths:
        q, kv, table, sl = fixture._make_inputs(16, length - 16, 2, 16, 17 + length)
        original = table.clone()
        tensors = [t.cuda() for t in (q, kv, table, torch.empty_like(q), sl)]
        for mode in args.modes:
            tree = None if mode == "causal" else paths
            kwargs = {}
            if mode == "paths":
                kwargs["paths"] = paths.cuda()
            elif mode == "rows":
                kwargs["tree_rows"] = rows.cuda()
            for window in (0, 2048):
                plans = [p for p in args.plans if (p == "window") == bool(window)]
                if not plans:
                    continue
                if window:
                    # Pages evicted from the left of the window have no mapping.
                    table[:, : max(0, length - 15 - window) // 16] = -1
                    tensors[2] = table.cuda()
                ref = reference(q, kv, table, tree, length, window=window)
                exact = reference(
                    q, kv, table, tree, length, window=window, dtype=torch.float64
                )
                torch.testing.assert_close(ref.double(), exact, rtol=1e-4, atol=2e-5)
                baseline = None
                for plan in plans:
                    if plan == "v2":
                        v2.xtx_long_decode_attn_v2(*tensors, scale, **kwargs)
                    else:
                        v3.xtx_decode_attn_v3(
                            *tensors,
                            scale,
                            **kwargs,
                            plan=plan,
                            _strip_barrier=args.mutant,
                        )
                    out = tensors[3].cpu().double()
                    if baseline is None:
                        baseline = out
                    delta = (out - baseline).norm() / exact.norm()
                    error = (out - exact).norm() / exact.norm()
                    ok = error < 0.004 and delta < 0.006
                    print(
                        f"VALUE {plan}_{mode}_{length}",
                        "PASS" if ok else "FAIL",
                        f"rel_l2={error:.6g} vs_first={delta:.6g} "
                        f"max_abs={(out - exact).abs().max():.6g}",
                        flush=True,
                    )
                if window:
                    table = original.clone()
                    tensors[2] = table.cuda()
    fixture._dump_hsacos(v3, v2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plans", nargs="+", default=["v2", "stream", "pinned", "window"]
    )
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[2048, 32768, 59256, 131072]
    )
    parser.add_argument(
        "--modes", nargs="+", choices=["paths", "rows", "causal"], default=["paths"]
    )
    parser.add_argument("--mutant", action="store_true")
    check(parser.parse_args())


def test_pointer_contract_rejects_wrong_metadata_and_cache_layout():
    from vllm.v1.attention.ops.xtx_decode_attn_v3_flydsl import supports_xtx_decode_v3

    q = torch.empty((16, 32, 128), dtype=torch.bfloat16)
    kv = torch.empty((3, 2, 16, 256), dtype=q.dtype)
    table = torch.arange(3, dtype=torch.int32)
    paths = torch.empty((16, 17), dtype=torch.int32)
    out = torch.empty_like(q)
    length = torch.tensor([41], dtype=torch.int32)
    args = q, kv, table, out, length
    assert supports_xtx_decode_v3(*args, paths=paths)
    assert supports_xtx_decode_v3(*args, tree_rows=paths[:, :2].contiguous())
    assert not supports_xtx_decode_v3(*args, tree_rows=paths[:, :2])
    assert not supports_xtx_decode_v3(*args, paths=paths.long())
    assert not supports_xtx_decode_v3(*args, paths=paths[:1])
    assert not supports_xtx_decode_v3(q, kv.transpose(1, 2), table, out, length)
    assert not supports_xtx_decode_v3(q, kv, table, out, length.expand(2))
    assert not supports_xtx_decode_v3(q[:8], kv, table, out[:8], length)
    assert not supports_xtx_decode_v3(q, kv, table.long(), out, length)


def test_full_and_window_are_independent_opt_ins(monkeypatch):
    import pytest

    from vllm import envs

    key = "VLLM_ROCM_GLIMMER_XTX_DECODE_ATTN_V3"
    swa = key + "_SWA"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv(swa, raising=False)
    full_mode = envs.environment_variables[key]
    window_mode = envs.environment_variables[swa]
    assert (full_mode(), window_mode()) == (0, False)
    monkeypatch.setenv(swa, "1")
    assert (full_mode(), window_mode()) == (0, True)
    for mode in (1, 2):
        monkeypatch.setenv(key, str(mode))
        assert (full_mode(), window_mode()) == (mode, True)
    monkeypatch.setenv(key, "3")
    with pytest.raises(ValueError):
        full_mode()


def test_branching_window_uses_depth_and_counts_sink_once():
    from test_xtx_attn_v2_rocjitsu import _make_branching_tree, _make_inputs

    paths = _make_branching_tree()[0]
    q, kv, table, _ = _make_inputs(16, 2051, 2, 16, 41)
    sinks = torch.linspace(-1, 9, 32)
    out = reference(
        q,
        kv,
        table,
        paths,
        2067,
        window=2048,
        dtype=torch.float64,
        softcap=2.0,
        sinks=sinks,
    )
    for row, head in ((0, 1), (12, 31), (15, 22)):
        depth = int(paths[row, 0])
        prefix = list(range(2051 + depth + 1 - 2048, 2051))
        positions = torch.tensor(
            prefix + [2051 + i for i in paths[row, 1 : depth + 2].tolist()]
        )
        assert len(positions) == 2048
        data = kv[table[0, positions // 16].long(), head // 16, positions % 16].double()
        scores = (data[:, :128] @ q[row, head].double()) * (128**-0.5)
        weights = (2 * (scores / 2).tanh()).exp()
        expected = (weights @ data[:, 128:]) / (
            weights.sum() + sinks[head].double().exp()
        )
        torch.testing.assert_close(out[row, head], expected, atol=1e-12, rtol=1e-12)


def test_xtx_tp1_warmup_covers_only_pinned_v3_variants(monkeypatch):
    from vllm.models.muse_glimmer.amd.presets import resolve_preset
    from vllm.models.muse_glimmer.amd.warmup_rdna_common import (
        _warmup_xtx_long_decode_attn_v2,
    )
    from vllm.v1.attention.ops import (
        xtx_decode_attn_v3_flydsl as v3,
    )
    from vllm.v1.attention.ops import (
        xtx_long_decode_attn_v2_flydsl as v2,
    )

    preset = resolve_preset("xtx_tp1")
    for suffix in (
        "XTX_LONG_DECODE_ATTN_V2",
        "XTX_DECODE_ATTN_V3",
        "XTX_DECODE_ATTN_V3_SWA",
    ):
        key = "VLLM_ROCM_GLIMMER_" + suffix
        monkeypatch.setenv(key, preset[key])
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setitem(
        sys.modules, "vllm.platforms.rocm", SimpleNamespace(on_gfx1100=lambda: True)
    )
    monkeypatch.setattr(v2, "is_xtx_long_decode_attn_v2_supported", lambda _: True)
    monkeypatch.setattr(v2, "warm_up_xtx_long_decode_attn_v2", lambda *a, **kw: None)
    monkeypatch.setattr(v3, "_compiled", {})
    monkeypatch.setattr(v3, "fx", SimpleNamespace(Int64=int, Stream=int))
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        v3.rdna,
        "_build_strix_decode_s1",
        lambda variant, hkv, block, mode, swa, strip, *, xtx_native: (
            (variant, mode, swa),
            None,
        ),
    )
    monkeypatch.setattr(v3, "_build_merge", lambda splits: ("merge", splits))
    compiled = []
    launches = []

    def fake_compile(kernel, *args):
        compiled.append(kernel)
        return lambda *args: launches.append(kernel)

    monkeypatch.setattr(v3, "flyc", SimpleNamespace(compile=fake_compile))
    layer = SimpleNamespace(
        impl=SimpleNamespace(head_size=128),
        kv_cache=torch.empty((1, 2, 16, 256), dtype=torch.bfloat16),
    )
    runner = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"full": layer}),
        attn_groups=[[SimpleNamespace(layer_names=["full"])]],
    )
    _warmup_xtx_long_decode_attn_v2(runner)
    split_kernels = [("rg2_db_bc32_qpin", mode, False) for mode in range(3)]
    merge_kernel = ("merge", 36)
    assert compiled == [split_kernels[0], merge_kernel, *split_kernels[1:]]

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    launches.clear()
    q = torch.empty((16, 32, 128), dtype=torch.bfloat16)
    table = torch.zeros((1, 1), dtype=torch.int32)
    lengths = torch.tensor([16], dtype=torch.int32)
    out = torch.empty_like(q)
    for kwargs in (
        {},
        {"paths": torch.zeros((16, 17), dtype=torch.int32)},
        {"tree_rows": torch.zeros((16, 2), dtype=torch.int32)},
    ):
        v3.xtx_decode_attn_v3(
            q, layer.kv_cache, table, out, lengths, 128**-0.5, plan="pinned", **kwargs
        )
    assert launches == [
        split_kernels[0],
        merge_kernel,
        split_kernels[1],
        merge_kernel,
        split_kernels[2],
        merge_kernel,
    ]
    assert len(compiled) == 4
