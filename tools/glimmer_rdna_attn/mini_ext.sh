#!/bin/bash
# mini_ext.sh <worktree> <out.so> <arch> <Family>: the RDNA attention registry and one GPU family's d128 builds as a torch extension, without the rest of vLLM.
set -e
WT=$1; OUT=$2; ARCH=$3; FAM=$4; B=$(dirname $OUT)/obj_$ARCH; mkdir -p $B
R=$WT/csrc/rocm; UP=$(echo $ARCH | tr a-z A-Z)
{ echo '#include <torch/csrc/stable/library.h>'; echo '#include "ops.h"'; echo 'STABLE_TORCH_LIBRARY_FRAGMENT(_gl15_rdna_attn, rocm_ops) {'
  awk '/^STABLE_TORCH_LIBRARY_FRAGMENT/{s=1} /^STABLE_TORCH_LIBRARY_IMPL/{s=0} s&&/#ifdef VLLM_ROCM_RDNA_ATTN/{f=1;next} f&&/#endif/{f=0} s&&f' $R/torch_bindings.cpp
  echo '}'; echo 'STABLE_TORCH_LIBRARY_IMPL(_gl15_rdna_attn, CUDA, rocm_ops) {'
  grep -E 'impl\("rdna_(decode|prefill)_attn"' $R/torch_bindings.cpp; echo '}'
  awk '/^STABLE_TORCH_LIBRARY_IMPL\(_rocm_C, CompositeExplicitAutograd/{f=1} f' $R/torch_bindings.cpp | grep -v '^#' | head -40 | sed 's/(_rocm_C, /(_gl15_rdna_attn, /'; } > $B/bind.cpp
TI=$(python -c "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))" 2>/dev/null)
TL=$(python -c "import torch,os; print(os.path.join(os.path.dirname(torch.__file__),'lib'))" 2>/dev/null)
bash $(dirname $0)/hipify_min.sh $WT $B
F="--offload-arch=$ARCH -O3 -g0 -std=c++20 -fPIC -Wno-unused-variable -DUSE_ROCM -DVLLM_ROCM_RDNA_ATTN -DVLLM_RDNA_ATTN_$UP -DVLLM_SKIP_SKINNY_GEMMS -DTORCH_TARGET_VERSION=0x020d000000000000 $EXTRA -I$B/hip -I$R -I$WT/csrc $TI"
pids=()
for k in decode decode_batch prefill; do for d in Fp16 Bf16; do
  [ -n "$REG_ONLY" ] && continue
  printf '#include "rdna_attn_instances.cuh"\nusing namespace rdna;\nstatic const bool kRegistered = register_%s<Arch::k%s, HeadDim::k128, Dtype::k%s>();\n' $k $FAM $d > $B/${k}_$d.hip
  (nice hipcc $F -c -x hip $B/${k}_$d.hip -o $B/${k}_$d.o > $B/${k}_$d.log 2>&1) &
  pids+=("$!")
done; done
(nice hipcc $F -c -x hip $B/hip/rdna_registry.cu -o $B/reg.o > $B/reg.log 2>&1) &
pids+=("$!")
(nice hipcc $F -c -x hip $B/bind.cpp -o $B/bind.o > $B/bind.log 2>&1) &
pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then
  cat "$B"/*.log >&2
  exit 1
fi
nice hipcc -shared -Wl,-Bsymbolic --offload-arch=$ARCH -o $OUT $B/*.o -L$TL -ltorch -ltorch_cpu -lc10 && ls -la $OUT
