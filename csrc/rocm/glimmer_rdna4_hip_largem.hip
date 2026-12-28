// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

using i2 = int __attribute__((ext_vector_type(2)));
using i8 = int __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));
using s8 = short __attribute__((ext_vector_type(8)));

__device__ inline i2 pair(unsigned a, unsigned b) { return i2{static_cast<int>(a), static_cast<int>(b)}; }

constexpr unsigned nibble_mask = 0x0f0f0f0f;
constexpr int groupsize = 256;

__device__ inline unsigned short bf16(float x) {
    unsigned bits = __builtin_bit_cast(unsigned, x);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

// Same layout as int4_rdna4.pack. Each K32 strip holds 32 outputs.
__device__ inline int word_index(int n, int k32, int k) {
    return n / 32 * (k * 4) + k32 * 128 + (n % 32) * 4;
}
__device__ inline int factor_index(int n, int group, int groups) {
    return (n / 32 * groups + group) * 32 + n % 32;
}
__device__ inline int bounded(int x, int bound) { return x < bound ? x : 0; }

__device__ inline i8 iu4(i2 a, i2 b, i8 c, bool sign_a) {
    if (sign_a) return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, false, b, c, false);
    return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, a, false, b, c, false);
}
__device__ inline i8 iu8(i2 a, i2 b, i8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, c, false);
}
__device__ inline f8 bf(s8 a, s8 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

template<int BM, int BN, int WR, int WC, bool INT8, int STAGES>
__global__ void target_w4a8(const uint32_t* __restrict__ x, const float* __restrict__ xs,
                           const int* __restrict__ sum, const uint32_t* __restrict__ weight,
                           const __half* __restrict__ scale, const __half* __restrict__ offset,
                           uint16_t* __restrict__ out, int m, int n, int k, int segment) {
    constexpr int waves = BM / (16*WR) * (BN / (16*WC));
    constexpr int threads = waves * 32;
    constexpr int blocks_k = 4;  // One LDS half per K128 strip.
    constexpr int bands = BM / (16*WR);
    __shared__ alignas(16) uint32_t a_lds[STAGES][blocks_k*2*BM*4];
    __shared__ alignas(16) uint32_t b_lds[STAGES][blocks_k*2*BN*2];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int pos = lane & 15, half = lane >> 4;
    int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    int row[WR], col[WC];
    #pragma unroll
    for (int i=0;i<WR;++i) row[i] = m0 + ((wave % bands)*WR+i)*16 + pos;
    #pragma unroll
    for (int j=0;j<WC;++j) col[j] = n0 + ((wave / bands)*WC+j)*16 + pos;
    f8 total[WR][WC] = {};
    int groups = k / groupsize;
    for (int seg=0;seg<groups;seg+=segment) {
        f8 part[WR][WC] = {};
        for (int g=seg;g<seg+segment;++g) {
            i8 high[WR][WC] = {}, low[WR][WC] = {};
            #pragma unroll
            for (int chunk=0;chunk<2;++chunk) {
                const int stage = chunk % STAGES;
                const int k32 = g * 8 + chunk * blocks_k;
                for (int copy=tid;copy<blocks_k*2*BM;copy+=threads) {
                    int row_id = copy % BM, h = copy / BM % 2, b = copy / (BM*2);
                    int at = bounded(m0+row_id,m) * (k/4) + (k32+b)*8 + h*4;
                    uint4 a = *reinterpret_cast<const uint4*>(x+at);
                    if constexpr (INT8) {
                        // Each K16 WMMA uses the lower and upper K8 in
                        // opposite halves of the wave, unlike the K32 IU4.
                        auto* dst = a_lds[stage]+(b*2*BM+row_id)*4 + h*2;
                        *reinterpret_cast<uint2*>(dst) = make_uint2(a.x,a.y);
                        *reinterpret_cast<uint2*>(dst+BM*4) = make_uint2(a.z,a.w);
                    } else {
                        a = make_uint4(((a.x >> 4) & nibble_mask) | (a.y & ~nibble_mask),
                                       ((a.z >> 4) & nibble_mask) | (a.w & ~nibble_mask),
                                       (a.x & nibble_mask) | ((a.y << 4) & ~nibble_mask),
                                       (a.z & nibble_mask) | ((a.w << 4) & ~nibble_mask));
                        *reinterpret_cast<uint4*>(a_lds[stage]+copy*4) = a;
                    }
                }
                for (int copy=tid;copy<blocks_k*BN;copy+=threads) {
                    int c = copy % BN, b = copy / BN;
                    uint4 w = *reinterpret_cast<const uint4*>(
                        weight + word_index(bounded(n0+c,n), k32+b, k));
                    auto* dst = b_lds[stage]+(b*2*BN+c)*2;
                    *reinterpret_cast<uint2*>(dst) = make_uint2(w.x,w.y);
                    *reinterpret_cast<uint2*>(dst+BN*2) = make_uint2(w.z,w.w);
                }
                __syncthreads();
                #pragma unroll 2
                for (int b=0;b<blocks_k;++b) {
                    uint4 a[WR];
                    uint2 w[WC];
                    #pragma unroll
                    for (int i=0;i<WR;++i) {
                        a[i] = *reinterpret_cast<const uint4*>(
                            a_lds[stage]+((b*2+half)*BM+row[i]-m0)*4);
                    }
                    #pragma unroll
                    for (int j=0;j<WC;++j) {
                        if constexpr (!INT8) {
                            w[j] = *reinterpret_cast<const uint2*>(
                                b_lds[stage]+((b*2+half)*BN+col[j]-n0)*2);
                        }
                    }
                    #pragma unroll
                    for (int i=0;i<WR;++i) {
                        #pragma unroll
                        for (int j=0;j<WC;++j) {
                            if constexpr (INT8) {
                                const auto* w0 = b_lds[stage]+((b*2)*BN+col[j]-n0)*2;
                                unsigned b0 = w0[half], b1 = w0[BN*2+half];
                                high[i][j] = iu8(pair(a[i].x,a[i].y),
                                    pair(b0 & nibble_mask,(b0 >> 4) & nibble_mask),high[i][j]);
                                high[i][j] = iu8(pair(a[i].z,a[i].w),
                                    pair(b1 & nibble_mask,(b1 >> 4) & nibble_mask),high[i][j]);
                            } else {
                                i2 wb=pair(w[j].x,w[j].y);
                                high[i][j] = iu4(pair(a[i].x,a[i].y),wb,high[i][j],true);
                                low[i][j] = iu4(pair(a[i].z,a[i].w),wb,low[i][j],false);
                            }
                        }
                    }
                }
                if constexpr (STAGES == 1) __syncthreads();
            }
            #pragma unroll
            for (int j=0;j<WC;++j) {
                int idx = factor_index(bounded(col[j],n),g,groups);
                float off = __half2float(offset[idx]), qscale = __half2float(scale[idx]);
                #pragma unroll
                for (int i=0;i<WR;++i) {
                    #pragma unroll
                    for (int e=0;e<8;++e) {
                        int r = row[i]-pos+half*8+e;
                        float axsum = static_cast<float>(sum[bounded(r,m)*groups+g]);
                        int dot = high[i][j][e];
                        if constexpr (!INT8) dot = dot * 16 + low[i][j][e];
                        float value = fmaf(off,axsum,static_cast<float>(dot));
                        part[i][j][e] = fmaf(qscale,value,part[i][j][e]);
                    }
                }
            }
        }
        #pragma unroll
        for (int i=0;i<WR;++i)
            #pragma unroll
            for (int j=0;j<WC;++j)
                total[i][j] += part[i][j];
    }
    #pragma unroll
    for (int i=0;i<WR;++i) {
        #pragma unroll
        for (int e=0;e<8;++e) {
            int r = row[i]-pos+half*8+e;
            if(r<m) {
                #pragma unroll
                for (int j=0;j<WC;++j)
                    if(col[j]<n) out[r*n+col[j]] = bf16(total[i][j][e]*xs[r]);
            }
        }
    }
}

__device__ inline uint4 expand(unsigned w, float scale, float offset) {
    uint4 v;
    auto* dst = reinterpret_cast<unsigned*>(&v);
    #pragma unroll
    for (int j=0;j<4;++j) {
        int j0 = 2*j, j1 = j0+1;
        float a = static_cast<float>((w >> ((j0%4*2+j0/4)*4)) & 15);
        float b = static_cast<float>((w >> ((j1%4*2+j1/4)*4)) & 15);
        dst[j] = unsigned(bf16((a+offset)*scale)) |
                 (unsigned(bf16((b+offset)*scale)) << 16);
    }
    return v;
}

template<int BM, int BN, int WR, int WC, int BK>
__global__ void draft_w4a16(const uint32_t* __restrict__ x, const uint32_t* __restrict__ weight,
                            const __half* __restrict__ scale, const __half* __restrict__ offset,
                            uint16_t* __restrict__ out, int m, int n, int k) {
    constexpr int waves = BM/(16*WR)*(BN/(16*WC));
    constexpr int threads = waves*32;
    constexpr int bands = BM/(16*WR);
    __shared__ alignas(16) uint4 a_lds[BM*BK/8];
    __shared__ alignas(16) uint4 b_lds[BN*BK/8];
    int thread = threadIdx.x, wave = thread / 32;
    int pos = thread % 16, half = (thread % 32)/16;
    int m0 = blockIdx.x*BM, n0 = blockIdx.y*BN;
    int local_r[WR], local_c[WC];
    #pragma unroll
    for(int i=0;i<WR;++i) local_r[i] = (wave%bands*WR+i)*16 + pos;
    #pragma unroll
    for(int j=0;j<WC;++j) local_c[j] = (wave/bands*WC+j)*16 + pos;
    f8 acc[WR][WC] = {};
    for(int z=0;z<k;z+=BK) {
        for (int i=thread;i<BM*BK/8;i+=threads) {
            int r=bounded(m0+i%BM,m);
            a_lds[i] = *reinterpret_cast<const uint4*>(x+r*(k/2)+z/2+(i/BM)*4);
        }
        for (int i=thread;i<BN*BK/32;i+=threads) {
            int c = i % BN, b = i / BN;
            int out_col = bounded(n0+c,n);
            int f = factor_index(out_col,z/256,k/256);
            float s = __half2float(scale[f]), o = __half2float(offset[f]);
            auto v = *reinterpret_cast<const uint4*>(weight+word_index(out_col,z/32+b,k));
            b_lds[(b*4+0)*BN+c] = expand(v.x,s,o);
            b_lds[(b*4+1)*BN+c] = expand(v.y,s,o);
            b_lds[(b*4+2)*BN+c] = expand(v.z,s,o);
            b_lds[(b*4+3)*BN+c] = expand(v.w,s,o);
        }
        __syncthreads();
        #pragma unroll
        for(int z16=0;z16<BK/16;++z16) {
            s8 a[WR], b[WC];
            #pragma unroll
            for(int i=0;i<WR;++i)
                a[i] = __builtin_bit_cast(s8,a_lds[(2*z16+half)*BM+local_r[i]]);
            #pragma unroll
            for(int j=0;j<WC;++j)
                b[j] = __builtin_bit_cast(s8,b_lds[(2*z16+half)*BN+local_c[j]]);
            #pragma unroll
            for(int i=0;i<WR;++i)
                #pragma unroll
                for(int j=0;j<WC;++j) acc[i][j]=bf(a[i],b[j],acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<WR;++i)
        #pragma unroll
        for(int j=0;j<WC;++j)
            #pragma unroll
            for(int e=0;e<8;++e) {
                int r=m0+local_r[i]-pos+half*8+e, c=n0+local_c[j];
                if(r<m && c<n) out[r*n+c]=bf16(acc[i][j][e]);
            }
}

#define TCASE(ID,BM,BN,WR,WC,I,S) case ID: \
    target_w4a8<BM,BN,WR,WC,I,S><<<dim3((m+BM-1)/BM,(n+BN-1)/BN), (BM/(16*WR))*(BN/(16*WC))*32,0,st>>>( \
    (const uint32_t*)x,(const float*)xs,(const int*)s,(const uint32_t*)w,(const __half*)sc,(const __half*)off,(uint16_t*)y,m,n,k,seg); break
extern "C" int g109_target(const void* x,const void* xs,const void* s,const void* w,const void* sc,
                           const void* off,void* y,int m,int n,int k,int seg,int id,hipStream_t st) {
    switch(id) {
        TCASE(1,64,128,1,2,false,1);
        TCASE(9,64,128,1,2,false,2);
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
#define DCASE(ID,BM,BN,WR,WC,BK) case ID: \
    draft_w4a16<BM,BN,WR,WC,BK><<<dim3((m+BM-1)/BM,(n+BN-1)/BN), (BM/(16*WR))*(BN/(16*WC))*32,0,st>>>( \
    (const uint32_t*)x,(const uint32_t*)w,(const __half*)sc,(const __half*)off,(uint16_t*)y,m,n,k); break
extern "C" int g109_draft(const void* x,const void* w,const void* sc,const void* off,
                          void* y,int m,int n,int k,int id,hipStream_t st) {
    switch(id) {
        DCASE(3,64,128,2,2,64);
        DCASE(5,32,128,1,2,64);
        DCASE(7,128,128,2,2,64);
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
