import time, json, sys
from lib import *
def graph_time(fn, reps=20, k=3):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    for _ in range(3): g.replay()
    torch.cuda.synchronize(); ts = []
    for _ in range(k):
        t = time.perf_counter()
        for _ in range(reps): g.replay()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / reps * 1e6)
    return min(ts), max(ts)
if __name__ == "__main__":
    # per call: L distinct layers in one graph, so the KV does not sit in the Infinity Cache
    PG = int(sys.argv[1])
    for S in (2048, 8192, 32768, 131072):
        for win in (0, 2048):
            nl = 13 if S <= 32768 else 6
            if win: nl = 39
            base = None
            for M in (1, 4, 8, 16):
                cs = [Case([S], M, 32, 2, win, seed=i, poison=False, page=PG) for i in range(nl)]
                lo, hi = graph_time(lambda: [run_triton(c) for c in cs])
                keys = min(S, win or S); fl = keys * 1024 / 960e9 * 1e6
                print(json.dumps(dict(page=PG, S=S, win=win, M=M, us_per_call=round(lo / nl, 1), hi=round(hi / nl, 1), floor_us=round(fl, 1), ratio=round(lo / nl / fl, 1))), flush=True)
                del cs; torch.cuda.empty_cache()
    for S in (2048, 8192, 32768):
        cs = [Case([S], 16, 32, 8, 2048, causal=False, seed=i, poison=False, page=PG) for i in range(5)]
        lo, hi = graph_time(lambda: [run_triton(c) for c in cs])
        print(json.dumps(dict(page=PG, drafter=1, S=S, M=16, us_per_call=round(lo / 5, 1), hi=round(hi / 5, 1))), flush=True)
    for S, M in ((512, 512), (2048, 2048), (8192, 2048), (32768, 2048), (131072, 2048), (8192, 512), (32768, 512)):
        for win in (0, 2048):
            cs = [Case([S], M, 32, 2, win, seed=i, poison=False, page=PG) for i in range(3)]
            lo, hi = graph_time(lambda: [run_triton(c) for c in cs], reps=5)
            print(json.dumps(dict(page=PG, prefill=1, S=S, M=M, win=win, us_per_call=round(lo / 3, 1), hi=round(hi / 3, 1))), flush=True)
            del cs; torch.cuda.empty_cache()
