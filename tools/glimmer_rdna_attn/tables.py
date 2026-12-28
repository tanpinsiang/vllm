"""Write Muse Glimmer's entries into csrc/rocm/rdna_*_configs.h of a worktree: tables.py <worktree> [knobs.json]"""
import json, re, sys
wt = sys.argv[1]
K = json.load(open(sys.argv[2]))
def dec(hkv, win, M, dt, k): return f"    {{HeadDim::k128, 32, {hkv}, {win}, {M}, Dtype::{dt}, 16, {', '.join(map(str, k))}}},\n"
def pre(hkv, win, dt, k): return f"    {{HeadDim::k128, 32, {hkv}, {win}, Dtype::{dt}, 16, {', '.join(map(str, k))}}},\n"
SH = [(2, 0), (2, 2048), (8, 2048)]
MS = [1, 2, 3, 4, 5, 6, 7, 8, 16]
def knob(tab, hkv, win, M):
    t = K[ARCH][tab][f"{hkv}_{win}"]
    return t[str(min(int(m) for m in t if int(m) >= M))]
def decode_lines(arch, tab):
    global ARCH; ARCH = arch
    out = ""
    for hkv, win in SH:
        for M in MS:
            if arch == "Gfx1151" and win == 0 and M <= 8: continue  # already there
            for dt in ("kFp16", "kBf16"): out += dec(hkv, win, M, dt, knob(tab, hkv, win, M))
    return out
def prefill_lines(arch):
    out = ""
    for hkv, win in SH:
        if arch == "Gfx1151" and win == 0: continue
        for dt in ("kFp16", "kBf16"):
            for k in K[arch]["prefill"][f"{hkv}_{win}"]: out += pre(hkv, win, dt, k)
    return out
def batch_lines(arch):
    # one cell per mean M step: the build of that many tokens
    out = ""
    for hkv, win in SH:
        if arch == "Gfx1151" and win == 0: continue
        for mm, minq, hg in K[arch]["prefill_batch"][f"{hkv}_{win}"]: out += f"    {{HeadDim::k128, 32, {hkv}, {win}, 16, {mm}, 0, {minq}, {hg}}},\n"
    return out
for f, typ, stem, fn in (("decode", "DecodeConfig", "Decode", lambda a: decode_lines(a, "decode")), ("decode_batch", "DecodeConfig", "DecodeBatch", lambda a: decode_lines(a, "decode_batch")),
                         ("prefill", "PrefillConfig", "Prefill", prefill_lines), ("prefill_batch", "PrefillBatchConfig", "PrefillBatch", batch_lines)):
    p = f"{wt}/csrc/rocm/rdna_{f}_configs.h"; s = open(p).read()
    M0, M1 = "    // Muse Glimmer (VLLM_ROCM_RDNA_ATTN_GLIMMER).\n", "    // Muse Glimmer end.\n"
    s = re.sub(re.escape(M0) + ".*?" + re.escape(M1), "", s, flags=re.S)
    s = re.sub(rf"\ninline constexpr {typ} kGfx1100{stem}Configs\[\] = \{{\n.*?\n\}};\n", "\n", s, flags=re.S).replace("\n\n\n", "\n\n")
    a = re.search(rf"inline constexpr {typ} kGfx1151{stem}Configs\[\] = \{{\n.*?\n\}};\n", s, flags=re.S)
    s = s[:a.end() - 3] + M0 + fn("Gfx1151") + M1 + "};\n" + s[a.end():]
    i = s.index("// clang-format on")
    s = s[:i] + f"inline constexpr {typ} kGfx1100{stem}Configs[] = {{\n" + fn("Gfx1100") + "};\n" + s[i:]
    old = re.search(rf"k{stem}Configs\[\] = \{{(.*?)\}};", s[i:], flags=re.S)
    if "kGfx1100" not in old.group(1):
        s = s[:i] + s[i:].replace(f"kGfx1201{stem}Configs}};", f"kGfx1201{stem}Configs,\n    kGfx1100{stem}Configs}};", 1)
    open(p, "w").write(s)
