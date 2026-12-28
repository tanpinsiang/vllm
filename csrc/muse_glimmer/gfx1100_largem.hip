// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace {
using Int4 = int __attribute__((ext_vector_type(4)));
using Int8 = int __attribute__((ext_vector_type(8)));
using Short16 = short __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

constexpr int kGroup = 256;
constexpr unsigned kNibbleMask = 0x0f0f0f0f;

__device__ inline uint16_t to_bf16(float value) {
    unsigned bits = __builtin_bit_cast(unsigned, value);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

__device__ inline int index_or_last(int index, int bound) {
    return index < bound ? index : bound - 1;
}

// The existing RDNA3 weight layout keeps 32 outputs in each K32 strip.
__device__ inline int weight_index(int col, int strip, int k) {
    return (col / 32) * (k / 32) * 32 + strip * 32 + col % 32;
}

__device__ inline Short16 centered_codes(unsigned lo, unsigned hi) {
    Int8 packed;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned nibbles = (i < 2 ? lo : hi) >> (4 * (i % 2));
        unsigned index = nibbles & 0x07070707;
        unsigned low = __builtin_amdgcn_perm(0xf0d0b090, 0x6020c000, index);
        unsigned high = __builtin_amdgcn_perm(0x40404040, 0x40403f3f, index);
        high ^= (nibbles << 4) & 0x80808080;
        packed[2 * i] = __builtin_amdgcn_perm(high, low, 0x05010400);
        packed[2 * i + 1] = __builtin_amdgcn_perm(high, low, 0x07030602);
    }
    return __builtin_bit_cast(Short16, packed);
}

template<int BM, int BN, int RM, int BK, bool A16, int Mutant>
__global__ void lds_wmma(
    const uint4* __restrict__ activation, const float* __restrict__ xs,
    const void* __restrict__ sums, const uint4* __restrict__ codes,
    const __half* __restrict__ scales, const __half* __restrict__ offsets,
    uint16_t* __restrict__ output, int m, int n, int k) {
    constexpr int kRowWaves = BM / (16 * RM);
    constexpr int kThreads = 32 * kRowWaves * (BN / 16);
    constexpr int kWords = A16 ? 2 : 1;
    __shared__ uint4 a_lds[BK / 16 * BM * kWords];
    __shared__ uint4 b_lds[BK / 32 * BN];

    const int tid = threadIdx.x;
    const int wave = tid / 32;
    const int lane = tid % 32;
    const int slot = lane % 16;
    const int half = lane / 16;
    const int base_m = blockIdx.y * BM;
    const int base_n = blockIdx.x * BN;
    const int local_m = wave % kRowWaves * RM * 16;
    const int local_n = wave / kRowWaves * 16 + slot;
    const int col = base_n + local_n;
    const int ng = k / kGroup;
    const int partitions = n > 16384 ? 1 : 4;
    Float8 total[RM] = {};

    int first = 0;
    for (int split = 0; split < partitions; ++split) {
        const int count = ng / partitions + (split < ng % partitions);
        Float8 partial[RM] = {};
        for (int group = first; group < first + count; ++group) {
            Float8 fdot[RM] = {};
            Int8 idot[RM] = {};
            for (int chunk = 0; chunk < kGroup; chunk += BK) {
                int start = group * kGroup + chunk;
                for (int i = tid; i < BK / 16 * BM * kWords; i += kThreads) {
                    int row = index_or_last(base_m + (i / kWords) % BM, m);
                    int step = i / (BM * kWords);
                    int at = (row * k + start + step * 16) / 16 * kWords + i % kWords;
                    a_lds[i] = activation[at];
                }
                for (int i = tid; i < BK / 32 * BN; i += kThreads) {
                    int column = index_or_last(base_n + i % BN, n);
                    b_lds[i] = codes[weight_index(column, start / 32 + i / BN, k)];
                }
                __syncthreads();
                #pragma unroll 2
                for (int step = 0; step < BK / 16; ++step) {
                    const uint4 w = b_lds[(step / 2) * BN + local_n];
                    const unsigned lo = step % 2 ? w.z : w.x;
                    const unsigned hi = step % 2 ? w.w : w.y;
                    #pragma unroll
                    for (int tile = 0; tile < RM; ++tile) {
                        const int ai = (step * BM + local_m + tile * 16 + slot) * kWords;
                        if constexpr (A16) {
                            struct Pair { uint4 a, b; };
                            const Pair a{a_lds[ai], a_lds[ai + 1]};
                            fdot[tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                                __builtin_bit_cast(Short16, a), centered_codes(lo, hi),
                                fdot[tile]);
                        } else {
                            const Int4 b{static_cast<int>(lo & kNibbleMask),
                                         static_cast<int>((lo >> 4) & kNibbleMask),
                                         static_cast<int>(hi & kNibbleMask),
                                         static_cast<int>((hi >> 4) & kNibbleMask)};
                            idot[tile] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                true, __builtin_bit_cast(Int4, a_lds[ai]), false, b,
                                idot[tile], false);
                        }
                    }
                }
                __syncthreads();
            }
            const int bounded_col = index_or_last(col, n);
            const int factor = (bounded_col / 32 * ng + group) * 32 + bounded_col % 32;
            const float scale = __half2float(scales[factor]);
            float offset = __half2float(offsets[factor]) + (A16 ? 7.5f : 0.0f);
            if constexpr (Mutant != 0) offset = -offset;
            #pragma unroll
            for (int tile = 0; tile < RM; ++tile) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = index_or_last(base_m + local_m + tile * 16 + i * 2 + half, m);
                    float sum;
                    float dot;
                    if constexpr (A16) {
                        sum = static_cast<const float*>(sums)[row * ng + group];
                        dot = fdot[tile][i];
                    } else {
                        sum = static_cast<const int*>(sums)[row * ng + group];
                        dot = idot[tile][i];
                    }
                    partial[tile][i] = fmaf(scale, fmaf(offset, sum, dot), partial[tile][i]);
                }
            }
        }
        first += count;
        #pragma unroll
        for (int tile = 0; tile < RM; ++tile) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                total[tile][i] += partial[tile][i];
            }
        }
    }
    if (col < n) {
        #pragma unroll
        for (int tile = 0; tile < RM; ++tile) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = base_m + local_m + tile * 16 + i * 2 + half;
                if (row < m) {
                    float v = total[tile][i];
                    if constexpr (!A16) v *= xs[row];
                    output[row * n + col] = to_bf16(v);
                }
            }
        }
    }
}

template<int BM, int BN, int RM, int BK, bool A16, int Mutant=0>
void launch(const void* x, const float* xs, const void* sums,
            const void* weights, const __half* scale, const __half* offset,
            uint16_t* out, int m, int n, int k, hipStream_t stream) {
    dim3 blocks((n + BN - 1) / BN, (m + BM - 1) / BM);
    constexpr int threads = BM / (16 * RM) * (BN / 16) * 32;
    hipLaunchKernelGGL((lds_wmma<BM, BN, RM, BK, A16, Mutant>), blocks,
                       dim3(threads), 0, stream, static_cast<const uint4*>(x),
                       xs, sums, static_cast<const uint4*>(weights), scale,
                       offset, out, m, n, k);
}

template<bool A16>
int dispatch(const void* x, const float* xs, const void* sum,
             const void* weights, const __half* scale, const __half* off,
             uint16_t* out, int m, int n, int k, int tile, hipStream_t stream) {
    if (m < 1 || n < 32 || n % 32 || k < 256 || k % 256) return hipErrorInvalidValue;
    if (tile == 0) launch<32,64,1,64,A16>(x,xs,sum,weights,scale,off,out,m,n,k,stream);
    else if (tile == 1) launch<64,64,2,64,A16>(x,xs,sum,weights,scale,off,out,m,n,k,stream);
    else if (tile == 2) launch<64,32,2,128,A16>(x,xs,sum,weights,scale,off,out,m,n,k,stream);
    else if (tile == 3) launch<128,32,2,64,A16>(x,xs,sum,weights,scale,off,out,m,n,k,stream);
    else if (tile == 4) launch<16,64,1,128,A16>(x,xs,sum,weights,scale,off,out,m,n,k,stream);
    else if (tile == -1) launch<32,64,1,64,A16,1>(x,xs,sum,weights,scale,off,out,m,n,k,stream);
    else return hipErrorInvalidValue;
    return hipPeekAtLastError();
}
} // namespace

extern "C" int glimmer_gfx1100_largem(
    const void* x, const float* xs, const void* sum, const void* weights,
    const __half* scale, const __half* off, uint16_t* out,
    int m, int n, int k, int tile, int a16, hipStream_t stream) {
    if (a16) return dispatch<true>(x,xs,sum,weights,scale,off,out,m,n,k,tile,stream);
    return dispatch<false>(x,xs,sum,weights,scale,off,out,m,n,k,tile,stream);
}
