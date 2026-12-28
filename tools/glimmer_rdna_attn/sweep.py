import glob, json, os, sys, time
from lib import *
from ticket import graph_time
root = sys.argv[1]; pat = sys.argv[2]; Ss = [int(x) for x in sys.argv[3].split(",")]; pM = int(sys.argv[4]) if len(sys.argv) > 4 else 512
def cases(hq, hkv, win, M, S, causal=True):
    n = 13 if (S <= 32768 or win) else 5
    if win and hkv == 2 and M <= 16: n = 39
    return [Case([S], M, hq, hkv, win, causal=causal, seed=i, poison=False) for i in range(n)]
res = {}
for so in sorted(glob.glob(f"{root}/{pat}.so")):
    nm = os.path.basename(so)[:-3]; kind, *f = nm.split("_"); f = [int(x) for x in f]
    M = f[4] if kind == "d" else pM
    for S in Ss:
        if S < M: continue
        key = (kind, f[1], f[2], f[3], M, S)
        if key not in res:
            cs = cases(f[1], f[2], f[3], M, S, f[2] != 8); torch.cuda.empty_cache()
            res[key] = (cs, []); lo, hi = graph_time(lambda: [run_triton(c) for c in cs], reps=20 if kind == "d" else 4)
            res[key][1].append((lo / len(cs), "TRITON"))
            for k2 in list(res):
                if k2 != key and k2[1:5] == key[1:5] and False: pass
        cs, r = res[key]
        fn = (lambda: [run_decode(c, so, f, False) for c in cs]) if kind == "d" else (lambda: [run_prefill(c, so, f) for c in cs])
        lo, hi = graph_time(fn, reps=20 if kind == "d" else 4)
        r.append((lo / len(cs), nm)); print(f"  {nm} S={S} {lo/len(cs):.1f}..{hi/len(cs):.1f}", file=sys.stderr, flush=True)
for key, (cs, r) in res.items():
    keys = min(key[5], key[3] or key[5]); fl = keys * 512 * key[2] / 960e9 * 1e6
    print(key, f"floor {fl:.1f} us | " + " | ".join(f"{t:.1f} {n}" for t, n in sorted(r)[:5]) + f" | TRITON {[t for t, n in r if n == 'TRITON'][0]:.1f}", flush=True)
