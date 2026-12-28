#!/bin/bash
# hipify_min.sh <worktree on the box> <obj dir>: hipified copies of torch_utils.h and rdna_registry.cu for mini_ext.sh (vLLM's CMake runs hipify over all sources).
set -e; mkdir -p $2/hip
for f in csrc/torch_utils.h csrc/rocm/rdna_registry.cu; do
  sed -e 's/<cuda_runtime.h>/<hip\/hip_runtime.h>/' -e 's/<cublas_v2.h>/<cstdint>/' -e 's/\bcublasHandle_t\b/void*/g' -e 's/\bcudaDeviceProp\b/hipDeviceProp_t/g' -e 's/\bcuda\([A-Z]\)/hip\1/g' -e 's/\bCUDA_\(SUCCESS\)/hip\1/g' $1/$f > $2/hip/$(basename $f)
done
