import ctypes, sys, os, torch, importlib.util
from pathlib import Path

import vllm.v1.attention.ops as _ops
def _overlay(mod, path):
    spec = importlib.util.spec_from_file_location(mod, path)
    m = importlib.util.module_from_spec(spec); sys.modules[mod] = m; spec.loader.exec_module(m)
    setattr(_ops, mod.rsplit(".", 1)[1], m); return m
src = Path("/w/src")
if (src / "triton_unified_attention.py").is_file():
    _overlay(
        "vllm.v1.attention.ops.triton_attention_helpers",
        src / "triton_attention_helpers.py",
    )
    import vllm.platforms.rocm as _r

    if not hasattr(_r, "on_gfx1201"):
        _r.on_gfx1201 = lambda: False
    TU = _overlay(
        "vllm.v1.attention.ops.triton_unified_attention",
        src / "triton_unified_attention.py",
    )
else:
    from vllm.v1.attention.ops import triton_unified_attention as TU
D = 128; PAGE = 16; BF = torch.bfloat16; dev = torch.device(os.environ.get("DEV", "cuda"))
P = ctypes.c_void_p; I = ctypes.c_int
class LaunchArgs(ctypes.Structure):
    _fields_ = [(n, P) for n in ("q","kv","bt","acc","m","l","cnt","out","seq_lens")] + [("bt_width", I), ("scale", ctypes.c_float), ("stream", P), ("mm_ranges", P), ("mm_capacity", I)] + [(n, I) for n in ("nseq","bt_stride","acc_stride","ml_stride","cnt_stride","mm_stride")] + [("query_padding", I), ("tree_rows", P), ("verify_rows", I)]
class PrefillArgs(ctypes.Structure):
    _fields_ = [(n, P) for n in ("q","kv","bt","out","seq_lens","partial_o","partial_ml","counters")] + [("num_tokens", I), ("max_seq_len", I), ("scale", ctypes.c_float), ("stream", P), ("mm_ranges", P), ("num_mm_ranges", I), ("plan", P), ("query_start", P), ("num_entries", I), ("bt_stride", I), ("head_group", I)]
_libs = {}
def lib(path):
    if path not in _libs: _libs[path] = ctypes.CDLL(path)
    return _libs[path]
SCALE = D ** -0.5
class Case:
    """nseq requests, M query rows each, lengths S (total incl. the M rows), causal or not, window (0: full)."""
    def __init__(s, lens, M, hq, hkv, win, causal=True, seed=0, poison=True, amp=1.0, page=16, gen=None):
        PAGE = s.page = page; dv = 'cpu' if gen is not None else dev
        g = gen if gen is not None else torch.Generator(device=dev).manual_seed(seed)
        s.lens, s.hq, s.hkv, s.win, s.causal = lens, hq, hkv, win, causal
        s.Ms = [M] * len(lens) if isinstance(M, int) else M
        s.n = sum(s.Ms); n = len(lens); s.nseq = n
        width = max(-(-L // PAGE) for L in lens)
        s.bt = torch.zeros(n, width + 1, dtype=torch.int32, device=dv)
        nxt = 1
        for i, L in enumerate(lens):
            np_ = -(-L // PAGE)
            first = max(0, L - s.Ms[i] - (win - 1)) // PAGE if win else 0
            cnt = np_ - first
            s.bt[i, first:np_] = torch.arange(nxt, nxt + cnt, device=dv, dtype=torch.int32); nxt += cnt
        perm = torch.cat([torch.zeros(1, device=dv, dtype=torch.long), 1 + torch.randperm(nxt - 1, generator=g, device=dv)]).int()
        s.bt = perm[s.bt.long()]
        s.kv = torch.empty(nxt, hkv, PAGE, 2 * D, device=dv, dtype=BF).normal_(generator=g)
        s.q = torch.empty(s.n, hq, D, device=dv, dtype=BF).normal_(generator=g) * amp
        if poison:
            s.kv[0] = float("nan")   # the null block
            for i, L in enumerate(lens):  # past the end of the last page
                if L % PAGE: s.kv[int(s.bt[i, L // PAGE]), :, L % PAGE:] = float("nan")
                if win:
                    lo = max(0, L - s.Ms[i] - (win - 1))
                    if lo % PAGE: s.kv[int(s.bt[i, lo // PAGE]), :, :lo % PAGE] = float("nan")
        s.seq = torch.tensor(lens, dtype=torch.int32, device=dv)
        s.starts = torch.tensor([0] + list(torch.tensor(s.Ms).cumsum(0)), dtype=torch.int32, device=dv)
        s.out = torch.zeros_like(s.q)
        if gen is not None:
            for a in ('bt', 'kv', 'q', 'seq', 'starts', 'out'): setattr(s, a, getattr(s, a).to(dev))
_scr = {}
def triton_scratch(hq, rows=64 * 8, seg=16):
    k = (hq, rows)
    if k not in _scr:
        _scr[k] = (torch.empty(rows, hq, seg, D, device=dev), torch.empty(rows, hq, seg, device=dev), torch.empty(rows, hq, seg, device=dev))
    return _scr[k]
class _E: pass
def run_triton(c, out=None, rows=None):
    kv = c.kv.transpose(1, 2); k, v = kv.split(D, -1)
    thr = 128 // c.hkv
    a, b, e = triton_scratch(c.hq, rows or thr * 8)
    TU.unified_attention(q=c.q, k=k, v=v, out=c.out if out is None else out, cu_seqlens_q=c.starts, max_seqlen_q=max(c.Ms), seqused_k=c.seq, max_seqlen_k=max(c.lens),
        softmax_scale=SCALE, causal=c.causal, window_size=(c.win - 1, 0) if c.win else (-1, -1), block_table=c.bt, softcap=0,
        q_descale=None, k_descale=ONE.expand(c.nseq, c.hkv), v_descale=ONE.expand(c.nseq, c.hkv), seq_threshold_3D=thr, num_par_softmax_segments=16,
        softmax_segm_output=a, softmax_segm_max=b, softmax_segm_expsum=e)
ONE = torch.ones(1, device=dev)
MMALL = torch.tensor([1, 0, 2**31 - 1], dtype=torch.int32, device=dev)
_ds = {}
def decode_scratch(f, nseq):
    """f: DecodeConfig fields."""
    hd, hq, hkv, win, M, dt, pg, seg, rg = f[:9]
    rows = -(-(hq // hkv * M // rg) // 16) * 16
    n = hkv * rg * seg * rows
    k = (n, hkv * rg, nseq)
    if k not in _ds:
        _ds[k] = (torch.empty(nseq, n, hd, device=dev), torch.empty(nseq, n, device=dev), torch.empty(nseq, n, device=dev), torch.zeros(nseq, 4 * hkv * rg, dtype=torch.int32, device=dev))
    return _ds[k]
def run_decode(c, so, f, batched, out=None):
    acc, m, l, cnt = decode_scratch(f, c.nseq if batched else 1)
    o = c.out if out is None else out
    nc = not c.causal
    a = LaunchArgs(c.q.data_ptr(), c.kv.data_ptr(), c.bt.data_ptr(), acc.data_ptr(), m.data_ptr(), l.data_ptr(), cnt.data_ptr(), o.data_ptr(), c.seq.data_ptr(),
        c.bt.shape[1], SCALE, torch.cuda.current_stream().cuda_stream, MMALL.data_ptr() if nc else None, 1 if nc else 0,
        c.nseq, c.bt.shape[1], acc[0].numel(), m[0].numel(), cnt[0].numel(), 0)
    lib(so).launch(ctypes.byref(a))
_ps = {}
def run_prefill(c, so, f, out=None):
    hd, hq, hkv, win, dt, pg, minq, waves, kt, hds, vt, db, kw, seg, hg = f
    rows = 2 * 4 * 48 * (waves // (hds * kw) * 16)
    if rows not in _ps:
        _ps[rows] = (torch.empty(rows, hd, device=dev), torch.empty(2 * rows, device=dev), torch.zeros(4 * rows, dtype=torch.int32, device=dev))
    po, pml, cn = _ps[rows]
    o = c.out if out is None else out
    nc = not c.causal
    a = PrefillArgs(c.q.data_ptr(), c.kv.data_ptr(), c.bt.data_ptr(), o.data_ptr(), c.seq.data_ptr(), po.data_ptr(), pml.data_ptr(), cn.data_ptr(), c.n, max(c.lens), SCALE,
        torch.cuda.current_stream().cuda_stream, MMALL[1:].data_ptr() if nc else None, 1 if nc else 0, None, None, 0, 0, 0)
    lib(so).launch(ctypes.byref(a))
