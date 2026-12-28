"""Accuracy against an FP64 CPU reference, determinism, broken copies.
  mkref:  DEV=cpu python exact.py ref           (no GPU; writes /w/refs)
  check:  python exact.py run <so dir> <pattern|pattern> [mutant]"""
import glob, os, sys
from lib import *
from ticket import graph_time
RD = "/w/refs"
SHAPES = [(2, 0), (2, 2048), (8, 2048)]
def lens_for(win, M):
    # shorter than the window; page edges; window edges on, before and inside a page; long
    return [x for x in dict.fromkeys([M, M + 1, 100 + M, 2047, 2048, 2049, 2048 + M, 2055 + M, 4099, 8191]) if x >= M]
def cases(hkv, win):
    for M in (1, 4, 8, 16, 37, 512) if hkv == 2 else (16, 37, 512):
        ls = lens_for(win, M) if M <= 37 else [512, 2049, 2567, 8191]
        for i, L in enumerate(ls): yield M, [L], i, (1.0, 6.0)[i % 2]
        if M <= 16: yield M, ls[:4], 50, 6.0; yield M, ls[4:], 51, 1.0; yield M, ls[::-1], 52, 1.0
def ref(c):
    """FP64; only visible keys are read, so NaN pages cannot matter."""
    kv, q, bt = c.kv.cpu().double(), c.q.cpu().double(), c.bt.cpu().long()
    out = torch.zeros(c.n, c.hq, D, dtype=torch.float64); g = c.hq // c.hkv; st = c.starts.cpu().tolist()
    for i, L in enumerate(c.lens):
        M = c.Ms[i]; ctx = L - M; lo0 = max(0, ctx - (c.win - 1)) if c.win else 0
        pos = torch.arange(lo0, L); rows = kv[bt[i, pos // c.page], :, pos % c.page]
        p = ctx + torch.arange(M)[:, None]; k = pos[None]
        vis = (k <= p) if c.causal else torch.ones(M, len(pos), dtype=torch.bool)
        if c.win: vis = vis & (k > p - c.win)
        for h in range(c.hq):
            K, V = rows[:, h // g, :D], rows[:, h // g, D:]
            s = (q[st[i]:st[i] + M, h] @ K.T * SCALE).masked_fill(~vis, float("-inf"))
            out[st[i]:st[i] + M, h] = s.softmax(-1) @ V
    return out
def case(hkv, win, M, lens, seed, amp):
    g = torch.Generator().manual_seed(seed * 1000 + M + hkv)
    return Case(lens, M, 32, hkv, win, causal=hkv != 8, amp=amp, gen=g)
def err(x, r):
    x = x.cpu().double()
    if not torch.isfinite(x).all(): return float("inf"), float("inf")
    e = (x - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
    return e.mean().item(), e.max().item()
if sys.argv[1] == "ref":
    os.makedirs(RD, exist_ok=True)
    for hkv, win in SHAPES:
        for M, lens, seed, amp in cases(hkv, win):
            torch.save(ref(case(hkv, win, M, lens, seed, amp)), f"{RD}/{hkv}_{win}_{M}_{seed}.pt")
    print("refs done")
elif sys.argv[1] == "run":
    root, pat = sys.argv[2], sys.argv[3]; mutant = len(sys.argv) > 4; bad = tot = 0; tri = {}
    for so in sorted(sum([glob.glob(f"{root}/{p}.so") for p in pat.split("|")], [])):
        nm = os.path.basename(so)[:-3]; kind, *f = nm.split("_"); f = [int(x) for x in f]
        hkv, win = f[2], f[3]; w = [0.] * 4; det = 0; nbad = 0; n = 0
        for M, lens, seed, amp in cases(hkv, win):
            if kind != "p" and M != f[4]: continue
            if kind == "p" and M < 16: continue
            if (kind == "db") != (len(lens) > 1): continue
            c = case(hkv, win, M, lens, seed, amp); r = torch.load(f"{RD}/{hkv}_{win}_{M}_{seed}.pt")
            run = (lambda: run_prefill(c, so, f)) if kind == "p" else (lambda: run_decode(c, so, f, kind == "db"))
            c.out.fill_(float("nan")); run(); torch.cuda.synchronize(); mean, mx = err(c.out, r); first = c.out.clone(); nd = 0
            for _ in range(20): c.out.zero_(); run(); nd += int(not torch.equal(c.out, first))
            key = (hkv, win, M, seed)
            if key not in tri: c.out.zero_(); run_triton(c); torch.cuda.synchronize(); tri[key] = err(c.out, r)
            tm, tx = tri[key]; n += 1
            ok = mx <= max(4e-3, 1.25 * tx) and mean <= max(2.5e-3, 1.25 * tm) and nd == 0
            if not ok:
                nbad += 1
                if nbad <= 2: print("  BAD", nm, "M", M, "lens", lens, "amp", amp, f"mean {mean:.2e} max {mx:.2e} nondet {nd}/20 triton {tm:.2e}/{tx:.2e}")
            w = [max(w[0], mean), max(w[1], mx), max(w[2], tm), max(w[3], tx)]; det = max(det, nd)
        bad += nbad; tot += n
        print(f"{'MUTANT ' if mutant else ''}{nm}: {n - nbad}/{n} pass, worst mean {w[0]:.2e} max {w[1]:.2e} | triton {w[2]:.2e} {w[3]:.2e} | nondet {det}/20", flush=True)
    print(f"cases {tot} bad {bad}")
