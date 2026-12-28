"""16-row verification: Triton as shipped, split-KV allowed up to 16 rows (MAX_3D_QUERY_LEN), and the 2D kernel with a 64-row tile."""
from lib import *
from ticket import graph_time
import triton
orig = dict(TU._GFX1100_2D_CONFIGS)
for S in (2048, 8192, 32768):
    for hkv, win, ca in ((2, 0, True), (2, 2048, True), (8, 2048, False)):
        cs = [Case([S], 16, 32, hkv, win, causal=ca, seed=i, poison=False) for i in range(13)]
        r = {}
        for nm in ("shipped", "3d16", "2d64"):
            TU.MAX_3D_QUERY_LEN = 16 if nm == "3d16" else 8
            TU._GFX1100_2D_CONFIGS = dict(orig)
            if nm == "2d64": TU._GFX1100_2D_CONFIGS[128] = ((64, 32, 4, 1),) + orig[128][1:]
            r[nm] = round(graph_time(lambda: [run_triton(c) for c in cs], reps=10)[0] / 13, 1)
        print("twin", dict(S=S, hkv=hkv, win=win), r, flush=True)
