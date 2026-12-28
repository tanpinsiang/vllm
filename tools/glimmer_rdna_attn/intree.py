# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare ROCM_RDNA_ATTN and Triton through forward and graph replay."""

import os
import sys
import types

import torch
from lib import Case, D, dev

import vllm.envs as envs
import vllm.v1.attention.backends.rocm_rdna_attn as B
import vllm.v1.attention.ops.rocm_rdna_hip as hip
from vllm.platforms.rocm import _get_backend_priorities, on_gfx1100
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

if len(sys.argv) > 1:
    os.environ["VLLM_ROCM_RDNA_ATTN_EXT"] = sys.argv[1]
on = os.environ.get("VLLM_ROCM_RDNA_ATTN_GLIMMER", "0")
print(
    "switch",
    on,
    "backends",
    [b.name for b in _get_backend_priorities(False, False)][:3],
    "supported",
    B.RocmRdnaAttentionBackend.supports_compute_capability(None),
    "non-causal",
    B.RocmRdnaAttentionBackend.supports_non_causal(),
    "decode builds",
    len(hip.variants()),
    "max rows",
    hip.max_decode_tokens(),
)


def meta(c):
    kv, a = c.hkv, 128 // c.hkv * 8
    return B.RocmRdnaMetadata(
        num_actual_tokens=c.n,
        max_query_len=max(c.Ms),
        query_start_loc=c.starts,
        max_seq_len=max(c.lens),
        seq_lens=c.seq,
        block_table=c.bt,
        seq_threshold_3D=128 // kv,
        num_par_softmax_segments=16,
        softmax_segm_output=torch.empty(a, c.hq, 16, D, device=dev),
        softmax_segm_max=torch.empty(a, c.hq, 16, device=dev),
        softmax_segm_expsum=torch.empty(a, c.hq, 16, device=dev),
        causal=c.causal,
        query_start_loc_cpu=c.starts.cpu(),
        seq_lens_cpu=c.seq.cpu(),
        num_decodes=0,
        num_decode_tokens=0,
    )


layer = types.SimpleNamespace(
    use_mm_prefix=False,
    _k_scale=torch.ones(1, device=dev),
    _v_scale=torch.ones(1, device=dev),
    _q_scale=None,
)
bad = 0
xtx = envs.VLLM_ROCM_RDNA_ATTN_GLIMMER and on_gfx1100()
for name, lens, M, hkv, win in (
    ("decode 1", [8191], 1, 2, 0),
    ("decode 1 window", [2055], 1, 2, 2048),
    ("verify 16", [8191], 16, 2, 0),
    ("verify 16 window", [4099], 16, 2, 2048),
    ("verify 12 window", [4099], 12, 2, 2048),
    ("verify 12 boundary", [2075], 12, 2, 2048),
    ("batch verify 12", [4099, 100, 2075], 12, 2, 2048),
    ("batch verify 16", [8191, 100, 2055], 16, 2, 2048),
    ("batch verify 4", [77, 3000], 4, 2, 0),
    ("drafter 16", [4099], 16, 8, 2048),
    ("drafter batch", [4099, 60, 2060], 16, 8, 2048),
    ("prefill 512", [8191], 512, 2, 0),
    ("prefill 512 window", [8191], 512, 2, 2048),
    ("mixed prefill", [700, 5000, 90], [300, 512, 90], 2, 2048),
):
    c = Case(lens, M, 32, hkv, win, causal=hkv != 8, seed=3)
    kw = dict(
        num_heads=32,
        head_size=D,
        scale=D**-0.5,
        num_kv_heads=hkv,
        alibi_slopes=None,
        sliding_window=win or None,
        kv_cache_dtype="auto",
    )
    im, tr = B.RocmRdnaAttentionImpl(**kw), TritonAttentionImpl(**kw)
    im._max_seqs = 16
    md = meta(c)
    o1, o2 = torch.zeros_like(c.q), torch.zeros_like(c.q)
    im.forward(layer, c.q, c.q, c.q, c.kv, md, o1)
    tr.forward(layer, c.q, c.q, c.q, c.kv, md, o2)
    torch.accelerator.synchronize()
    d = ((o1 - o2).float().norm(dim=-1) / o2.float().norm(dim=-1)).max().item()
    kernel, fallback = im.kernel_calls, im.fallback_calls
    g_ok = "-"
    if isinstance(M, int) and M <= 16 and im.kernel_calls:
        k0 = im.kernel_calls
        g = torch.cuda.CUDAGraph()
        o3 = torch.zeros_like(c.q)
        keep = c.seq.clone()
        c.seq.fill_(M)
        with torch.cuda.graph(g):
            im.forward(layer, c.q, c.q, c.q, c.kv, md, o3)
        c.seq.copy_(keep)
        same = 0
        for _ in range(20):
            o3.zero_()
            g.replay()
            same += int(torch.equal(o3, o1))
        torch.accelerator.synchronize()
        g_ok = f"{same}/20" + (
            "" if im.kernel_calls == k0 + 1 else " (graph fell back)"
        )
    use_kernel = isinstance(M, int) and M <= 16
    routing_ok = not xtx or (kernel, fallback) == (int(use_kernel), int(not use_kernel))
    expected_replay = "20/20" if xtx and use_kernel else g_ok
    ok = (
        d < 1.5e-2 and g_ok in ("-", "20/20") and g_ok == expected_replay and routing_ok
    )
    bad += not ok
    print(
        f"{name:20s} kernel {kernel} fallback {fallback} vs Triton {d:.1e} "
        f"replay==eager {g_ok} {'' if ok else 'BAD'} {im._rejected or ''}",
        flush=True,
    )
print("bad", bad)
raise SystemExit(bool(bad))
