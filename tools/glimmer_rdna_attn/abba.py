"""One arm in a fresh process: abba.py <T|H>. Whole-step graphs: 52 target layers in model order (3 window layers, then a full one), 5 drafter layers, and prefill chunks."""
import json, sys
from lib import *
from ticket import graph_time
arm = sys.argv[1]; Fs = {}
for l in open("/w/sweepf.txt"):
    kind, nm, f = l.split(); f = [int(x) for x in f.split(",")]
    if kind == "decode": Fs["d", f[2], f[3], f[4]] = (f"/w/sof/{nm}.so", f)
    elif kind == "prefill": Fs.setdefault(("p", f[2], f[3]), []).append((f"/w/sof/{nm}.so", f))
def run(c, M):
    if arm == "T": return run_triton(c)
    if M <= 16: return run_decode(c, *Fs["d", c.hkv, c.win, M], False)
    return run_prefill(c, *Fs["p", c.hkv, c.win][-1])
out = {}
for S in (2048, 8192, 32768, 131072):
    for M in (1, 4, 8, 16):
        cs = [Case([S], M, 32, 2, 0 if i % 4 == 3 else 2048, seed=i, poison=False) for i in range(52)]
        out[f"step S={S} M={M}"] = graph_time(lambda: [run(c, M) for c in cs], reps=20 if arm == "H" or M < 16 else 5)[0] / 1e3
        del cs; torch.cuda.empty_cache()
cs = [Case([8192], 16, 32, 8, 2048, causal=False, seed=i, poison=False) for i in range(5)]
out["drafter 5 layers M=16"] = graph_time(lambda: [run(c, 16) for c in cs])[0] / 1e3
for M in (512, 2048):
    for S in (2048, 8192, 32768):
        r = []
        for win in (0, 2048):
            cs = [Case([S], M, 32, 2, win, seed=i, poison=False) for i in range(3)]
            r.append(graph_time(lambda: [run(c, M) for c in cs], reps=3)[0] / 3e3)
        out[f"chunk {M} at S={S} (13 full + 39 window)"] = 13 * r[0] + 39 * r[1]
print("ABBA", arm, json.dumps({k: round(v, 3) for k, v in out.items()}), flush=True)
