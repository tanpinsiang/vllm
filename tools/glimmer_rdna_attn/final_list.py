import json
K = json.load(open("knobs.json"))["Gfx1100"]; L = []
for sh in ("2_0", "2_2048", "8_2048"):
    hkv, win = map(int, sh.split("_"))
    for M in ((1, 4, 8, 16) if hkv == 2 else (16,)):
        for tab, p in (("decode", "d_"), ("decode_batch", "db_")):
            f = [128, 32, hkv, win, M, 1, 16] + K[tab][sh][str(M)]; L.append((tab, p + "_".join(map(str, f)), ",".join(map(str, f))))
    for k in K["prefill"][sh]:
        f = [128, 32, hkv, win, 1, 16] + k; f[6] = 16; L.append(("prefill", "p_" + "_".join(map(str, f)), ",".join(map(str, f))))
print("\n".join(" ".join(x) for x in L))
