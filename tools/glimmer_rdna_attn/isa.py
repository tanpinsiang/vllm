"""isa.py <so>...: VGPRs, spills, LDS, WMMA count and target of each kernel in a HIP shared library."""
import subprocess, sys, re, tempfile, os, glob
B = subprocess.run(["bash","-c","dirname $(dirname $(readlink -f $(which hipcc)))"],capture_output=True,text=True).stdout.strip()
LL = f"{B}/lib/llvm/bin"
for so in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([f"{LL}/llvm-objcopy", f"--dump-section=.hip_fatbin={d}/fat", so, f"{d}/x"], check=True)
        ids = subprocess.run([f"{LL}/clang-offload-bundler","--list","--type=o",f"--input={d}/fat"],capture_output=True,text=True).stdout.split()
        t = [i for i in ids if "amdgcn" in i][0]
        subprocess.run([f"{LL}/clang-offload-bundler","--unbundle","--type=o",f"--input={d}/fat",f"--targets={t}",f"--output={d}/co"],check=True)
        n = subprocess.run([f"{LL}/llvm-readelf","--notes",f"{d}/co"],capture_output=True,text=True).stdout
        s = subprocess.run([f"{LL}/llvm-objdump","-d",f"{d}/co"],capture_output=True,text=True).stdout
        g = lambda k: re.findall(rf"\.{k}: +(\d+)", n)
        print(os.path.basename(so), t.split("--")[-1], "vgpr", g("vgpr_count"), "vspill", g("vgpr_spill_count"), "scratch", g("private_segment_fixed_size"), "lds", g("group_segment_fixed_size"), "wave", g("wavefront_size"),
              "wmma_bf16", len(re.findall(r"v_wmma_f32_16x16x16_bf16", s)), "wmma_other", len(re.findall(r"v_wmma_(?!f32_16x16x16_bf16)", s)), "scratch_ops", len(re.findall(r"scratch_(?:load|store)", s)))
