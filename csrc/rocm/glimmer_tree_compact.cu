// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
constexpr unsigned kColumns = 128;

__global__ void compact_tree_rows(const int64_t* table, const int32_t* path,
                                  const int32_t* count) {
  const auto* row = table + 8 * blockIdx.x;
  auto* values = reinterpret_cast<uint16_t*>(row[0]);
  auto* slots = reinterpret_cast<const int64_t*>(row[1]);
  const int64_t col = blockIdx.y * kColumns + threadIdx.x;
  const int64_t page_size = row[7];
  if (col >= row[6]) return;

  const int64_t offset = col / row[5] * row[4] + col % row[5];
  // One thread owns this column for every row. The accepted rows are ordered
  // and distinct, so each write only overlaps a source already consumed.
  for (int dst = 1; dst < *count; ++dst) {
    const int src = path[dst];
    if (src == dst) continue;
    int64_t from = src * row[3];
    int64_t to = dst * row[3];
    if (page_size) {
      const int64_t src_slot = slots[src];
      const int64_t dst_slot = slots[dst];
      if (src_slot < 0 || dst_slot < 0) continue;
      from = src_slot / page_size * row[2] + src_slot % page_size * row[3];
      to = dst_slot / page_size * row[2] + dst_slot % page_size * row[3];
    }
    values[to + offset] = values[from + offset];
  }
}
}  // namespace

// Same descriptors, path and count as the Triton implementation. The caller
// owns all buffers and supplies the stream used by target verification.
extern "C" hipError_t glimmer_compact_tree_rows(
    const int64_t* table, const int32_t* path, const int32_t* count,
    unsigned planes, unsigned width, hipStream_t stream) {
  dim3 grid(planes, (width + kColumns - 1) / kColumns);
  hipLaunchKernelGGL(compact_tree_rows, grid, dim3(kColumns), 0, stream, table,
                     path, count);
  return hipGetLastError();
}
