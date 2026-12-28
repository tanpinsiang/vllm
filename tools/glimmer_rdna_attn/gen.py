"""Generate one shared library per (kernel, config): gen.py <list.txt> <outdir> <arch>
Each line: kind(decode|decode_batch|prefill) name f0,f1,...
"""
import sys, os, subprocess, concurrent.futures as cf, time
lst, out, arch = sys.argv[1:4]
extra = sys.argv[4:]
SRC = os.environ.get("SRC", "/w/src")
os.makedirs(out, exist_ok=True)
HD = {64: "k64", 96: "k96", 128: "k128", 256: "k256", 512: "k512"}
def unit(kind, name, f):
    f = [int(x) for x in f.split(",")]
    if kind.startswith("decode"):
        f_s = [f"HeadDim::{HD[f[0]]}"] + [str(x) for x in f[1:5]] + [["Dtype::kFp16", "Dtype::kBf16"][f[5]]] + [str(x) for x in f[6:]]
        b = "true" if kind == "decode_batch" else "false"
        return f'''#include "rdna_decode_attn.cu"
using namespace rdna;
inline constexpr DecodeConfig kC = {{{", ".join(f_s)}}};
extern "C" void launch(const LaunchArgs* a) {{ launch_decode<kC, {b}, Arch::kGfx1151>(*a); }}
extern "C" int lds() {{ return Decode<kC, {b}>::kLds; }}
'''
    f_s = [f"HeadDim::{HD[f[0]]}"] + [str(x) for x in f[1:4]] + [["Dtype::kFp16", "Dtype::kBf16"][f[4]]] + [str(x) for x in f[5:]]
    return f'''#include "rdna_prefill_attn.cu"
using namespace rdna;
inline constexpr PrefillConfig kC = {{{", ".join(f_s)}}};
extern "C" void launch(const PrefillArgs* a) {{ launch_prefill<kC, Arch::kGfx1151>(*a); }}
'''
def build(job):
    kind, name, f = job
    so = f"{out}/{name}.so"
    if os.path.exists(so): return name, 0, ""
    src = f"{out}/{name}.hip"
    open(src, "w").write(unit(kind, name, f))
    t = time.time()
    r = subprocess.run(["nice", "hipcc", f"--offload-arch={arch}", "-O3", "-g0", "-std=c++20", "-fPIC", "-shared",
        "-Wno-unused-variable", f"-I{SRC}", *extra, "-o", so, src], capture_output=True, text=True)
    return name, time.time() - t, r.stderr if r.returncode else ""
jobs = [l.split() for l in open(lst) if l.strip() and l[0] != "#"]
with cf.ThreadPoolExecutor(int(os.environ.get("J", "10"))) as ex:
    for name, t, err in ex.map(build, jobs):
        if err: print("FAIL", name, err[:1500], flush=True)
        else: print("ok", name, f"{t:.1f}s", flush=True)
