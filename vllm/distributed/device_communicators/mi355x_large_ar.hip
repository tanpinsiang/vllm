// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Exact large-message TP2 BF16 all-reduce for MI355X (gfx950 / CDNA4, wave64, XGMI).
//
// Design:
//  * Zero copy-in: reads local `in` directly, pushes to peer IPC scratch, reduces
//    `in + my_scratch -> out`. No pointer registration required; safe for both eager
//    prefill and HIP graph capture/replay. Safe in-place (`in == out`).
//  * Device-resident per-block sequence counters (`seq_ctrs[b]`) advance on GPU with
//    zero host participation -> 100% HIP graph replay safe, supports arbitrary mixed
//    shapes and varying grid sizes across launches (each block `b` owns private flags
//    and ring slots).
//  * Two memory layouts sharing one IPC buffer:
//    (A) 4-slot per-block pipelined ring (`plain_ring`, `coded_ring`): unbounded message
//        size (12 MiB, 48 MiB, 96 MiB, 192 MiB+), overlapping push(j) with reduce(j-1).
//    (B) Double-buffered full-message multi-chunk push (`plain_dblbuf`, `coded_dblbuf`):
//        zero per-chunk done_seq writes (single launch-level credit check per block),
//        for messages up to 64 MiB.
//  * Exact lossless BF16 wave64 shared-exponent codec (`arc64_u4`):
//    Each lane encodes 4 consecutive 16B chunks (32 BF16 values -> 3 Vec4 packed +
//    1 base byte = 76.56% of wire bytes, ~12.25 b/val) using 16B coalesced Vec4
//    stores/loads and zero cross-lane data shuffles. Groups containing subnormals,
//    Inf/NaN, or exponent span > 14 set base=0xFF and spill their 4th dword per chunk
//    as a coalesced Vec4 -> 100% bit-exact across all 65,536 uint16 bit patterns.
//  * Bit-exact BF16 sum on both ranks matching AITER `cross_device_reduce_2stage`:
//    unpacked FP32 add ordered (rank0 + rank1) + hardware `v_cvt_pk_bf16_f32` RNE.

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

using Vec4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kMaxBlocks = 256u;
constexpr uint32_t kRingDepth = 4u;
constexpr uint32_t kMaxTileN16 = 8192u;  // 128 KiB raw payload per ring tile

// Ring slot layout (256-byte aligned, sized for worst-case coded tile + <256-chunk tail):
//   packed_u4 : 3 * (kMaxTileN16 / 4) Vec4   (98,304 B)
//   bases_u32 : (kMaxTileN16 / 16)    uint32 ( 2,048 B)
//   spill_u4  : (kMaxTileN16 / 4)     Vec4   (32,768 B)
//   tail_u4   : 256                   Vec4   ( 4,096 B)
constexpr size_t kSlotPackedOff = 0u;
constexpr size_t kSlotPackedBytes = (size_t)12u * kMaxTileN16;
constexpr size_t kSlotBasesOff = kSlotPackedBytes;
constexpr size_t kSlotBasesBytes = (size_t)kMaxTileN16 / 4u;
constexpr size_t kSlotSpillOff = (kSlotBasesOff + kSlotBasesBytes + 255u) & ~size_t(255u);
constexpr size_t kSlotSpillBytes = (size_t)4u * kMaxTileN16;
constexpr size_t kSlotTailOff = (kSlotSpillOff + kSlotSpillBytes + 255u) & ~size_t(255u);
constexpr size_t kSlotTailBytes = 256u * 16u;
constexpr size_t kRingSlotBytes = (kSlotTailOff + kSlotTailBytes + 255u) & ~size_t(255u);

// Total ring IPC scratch per rank: kMaxBlocks * kRingDepth * kRingSlotBytes (~134 MiB).
constexpr size_t kRingScratchBytes =
    (size_t)kMaxBlocks * (size_t)kRingDepth * kRingSlotBytes;

// Double-buffered full-message mode uses the exact same IPC buffer split into 2 halves.
// Each half is ~67 MiB: covers raw payloads up to 64 MiB OR coded payloads up to 64 MiB
// (64 MiB coded worst-case = 48 MiB packed + 1 MiB bases + 16 MiB spill + 1 MiB tail = 66 MiB).
constexpr size_t kDblBufHalfBytes = (kRingScratchBytes / 2u) & ~size_t(255u);
constexpr uint32_t kDblBufMaxN16 = 4194304u;  // 64 MiB
constexpr uint32_t kDblBufMaxChunks = 16u;

// Sub-offsets within one double-buffer half for coded full-message mode (up to 64 MiB):
constexpr size_t kDblPackedOff = 0u;
constexpr size_t kDblBasesOff = (size_t)12u * kDblBufMaxN16;
constexpr size_t kDblSpillOff =
    (kDblBasesOff + (size_t)kDblBufMaxN16 / 4u + 255u) & ~size_t(255u);
constexpr size_t kDblTailOff =
    (kDblSpillOff + (size_t)4u * kDblBufMaxN16 + 255u) & ~size_t(255u);
static_assert(kDblTailOff + (size_t)kMaxBlocks * 256u * 16u <= kDblBufHalfBytes,
              "Coded double-buffer layout must fit in half scratch");

struct alignas(64) BlockFlags {
    uint32_t ready_seq;
    uint32_t done_seq;
    uint32_t pad[14];
};
static_assert(sizeof(BlockFlags) == 64, "BlockFlags must be 64B");

constexpr uint64_t kSpinMax = 4000000000ULL;

__device__ __forceinline__ bool seq_behind(uint32_t flag, uint32_t want) {
    return (int32_t)(flag - want) < 0;
}

template <int StoreMode>
__device__ __forceinline__ void store_v4(Vec4* dst, Vec4 v) {
    if constexpr (StoreMode >= 1) {
        __builtin_nontemporal_store(v, dst);
    } else {
        *dst = v;
    }
}

template <int StoreMode>
__device__ __forceinline__ void store_u32(uint32_t* dst, uint32_t v) {
    if constexpr (StoreMode >= 1) {
        __builtin_nontemporal_store(v, dst);
    } else {
        *dst = v;
    }
}

template <int LoadMode>
__device__ __forceinline__ Vec4 load_v4(const Vec4* src) {
    if constexpr (LoadMode == 2) {
        return __builtin_nontemporal_load(src);
    } else {
        return *src;
    }
}

template <int LoadMode>
__device__ __forceinline__ uint32_t load_u32(const uint32_t* src) {
    if constexpr (LoadMode == 2) {
        return __builtin_nontemporal_load(src);
    } else {
        return *src;
    }
}

// Drain all in-flight vector memory ops on every wave before workgroup barrier.
__device__ __forceinline__ void wave_drain_vmem() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// SyncMode 0: full __ATOMIC_RELEASE system fence (buffer_wbl2 sc0 sc1) — safe for all allocs.
// SyncMode 1: relaxed system store (for Uncached / StoreMode==2 coherent IPC scratch).
template <int SyncMode>
__device__ __forceinline__ void publish_ready(BlockFlags* peer_flag, uint32_t sq) {
    wave_drain_vmem();
    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (SyncMode == 0) {
            __scoped_atomic_store_n(&peer_flag->ready_seq, sq,
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        } else {
            __scoped_atomic_store_n(&peer_flag->ready_seq, sq,
                                    __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        }
    }
}

template <int SyncMode>
__device__ __forceinline__ void wait_ready(const BlockFlags* my_flag, uint32_t sq) {
    if (threadIdx.x == 0) {
        uint64_t spins = 0;
        while (seq_behind(__scoped_atomic_load_n(&my_flag->ready_seq,
                                                 __ATOMIC_RELAXED,
                                                 __MEMORY_SCOPE_SYSTEM),
                          sq)) {
            if (++spins > kSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
        if constexpr (SyncMode == 0) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
    }
    __syncthreads();
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ void wait_done(const BlockFlags* my_flag, uint32_t need_done) {
    if (threadIdx.x == 0) {
        uint64_t spins = 0;
        while (seq_behind(__scoped_atomic_load_n(&my_flag->done_seq,
                                                 __ATOMIC_RELAXED,
                                                 __MEMORY_SCOPE_SYSTEM),
                          need_done)) {
            if (++spins > kSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void publish_done(BlockFlags* peer_flag, uint32_t sq) {
    wave_drain_vmem();
    __syncthreads();
    if (threadIdx.x == 0) {
        __scoped_atomic_store_n(&peer_flag->done_seq, sq,
                                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
}

// Bit-exact BF16x2 add matching AITER `cross_device_reduce_2stage` on gfx950:
// unpack lo/hi BF16 -> FP32, FP32 add, hardware `v_cvt_pk_bf16_f32` RNE pack.
__device__ __forceinline__ uint32_t add_bf16x2_exact(uint32_t a, uint32_t b) {
    const float a_lo = __uint_as_float(a << 16);
    const float a_hi = __uint_as_float(a & 0xffff0000u);
    const float b_lo = __uint_as_float(b << 16);
    const float b_hi = __uint_as_float(b & 0xffff0000u);
    const __hip_bfloat162 r = __float22bfloat162_rn(make_float2(a_lo + b_lo, a_hi + b_hi));
    uint32_t out;
    __builtin_memcpy(&out, &r, sizeof(out));
    return out;
}

__device__ __forceinline__ Vec4 add_bf16x8_exact(Vec4 a, Vec4 b) {
    return Vec4{
        add_bf16x2_exact(a[0], b[0]),
        add_bf16x2_exact(a[1], b[1]),
        add_bf16x2_exact(a[2], b[2]),
        add_bf16x2_exact(a[3], b[3])};
}

__device__ __forceinline__ Vec4 add_bf16x8_ordered(Vec4 local_v, Vec4 peer_v, int rank) {
    return rank == 0 ? add_bf16x8_exact(local_v, peer_v)
                     : add_bf16x8_exact(peer_v, local_v);
}

// =========================================================================
// arc64_u4: Wave64 4-chunk-per-lane lossless BF16 shared-exponent codec
// =========================================================================

__device__ __forceinline__ void arc_encode_chunk8(Vec4 v, uint32_t base, uint32_t out3[3]) {
    uint32_t c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t u = (v[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
        const uint32_t e = (u >> 7) & 0xffu;
        const uint32_t m = u & 0x7fu;
        const uint32_t sg = u >> 15;
        const uint32_t off = e ? ((e - base + 1u) & 15u) : 0u;
        c[i] = (sg << 11) | (m << 4) | off;
    }
    out3[0] = c[0] | (c[1] << 12) | (c[2] << 24);
    out3[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
    out3[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
}

__device__ __forceinline__ Vec4 arc_decode_chunk8(const uint32_t w[3], uint32_t base) {
    uint32_t c[8];
    c[0] = w[0] & 0xfffu;
    c[1] = (w[0] >> 12) & 0xfffu;
    c[2] = (w[0] >> 24) | ((w[1] & 0xfu) << 8);
    c[3] = (w[1] >> 4) & 0xfffu;
    c[4] = (w[1] >> 16) & 0xfffu;
    c[5] = (w[1] >> 28) | ((w[2] & 0xffu) << 4);
    c[6] = (w[2] >> 8) & 0xfffu;
    c[7] = w[2] >> 20;
    uint32_t u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t off = c[i] & 15u;
        const uint32_t exp = off ? (base + off - 1u) : 0u;
        u[i] = ((c[i] >> 11) << 15) | (exp << 7) | ((c[i] >> 4) & 0x7fu);
    }
    return Vec4{
        u[0] | (u[1] << 16),
        u[2] | (u[3] << 16),
        u[4] | (u[5] << 16),
        u[6] | (u[7] << 16)};
}

template <int StoreMode>
__device__ __forceinline__ void arc64_push_range(
    const Vec4* __restrict__ in4,
    uint32_t s0,
    uint32_t cnt,
    Vec4* __restrict__ packed_u4,
    uint32_t* __restrict__ bases_u32,
    Vec4* __restrict__ spill_u4,
    Vec4* __restrict__ tail_u4,
    uint32_t g_base) {
    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t nwaves = nt >> 6;

    const uint32_t ngroups = cnt >> 8;
    for (uint32_t lg = wave; lg < ngroups; lg += nwaves) {
        const uint32_t g = g_base + lg;
        const uint32_t k0 = s0 + (lg << 8);
        Vec4 v[4];
        v[0] = in4[k0 + lane];
        v[1] = in4[k0 + 64u + lane];
        v[2] = in4[k0 + 128u + lane];
        v[3] = in4[k0 + 192u + lane];

        uint32_t emin = 255u, emax = 0u, bad = 0u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t u = (v[c][i >> 1] >> ((i & 1) * 16)) & 0xffffu;
                const uint32_t e = (u >> 7) & 0xffu;
                const uint32_t m = u & 0x7fu;
                if (e) {
                    emin = (e < emin) ? e : emin;
                    emax = (e > emax) ? e : emax;
                }
                bad |= (uint32_t)(e == 0u && m != 0u) | (uint32_t)(e == 255u);
            }
        }
        const uint32_t base_cand = (emin == 255u) ? 1u : emin;
        const uint32_t base = (bad || emax > base_cand + 14u) ? 0xFFu : base_cand;
        const bool raw = (base == 0xFFu);

        uint32_t w[4][3];
        if (!raw) {
#pragma unroll
            for (int c = 0; c < 4; ++c) arc_encode_chunk8(v[c], base, w[c]);
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                w[c][0] = v[c][0];
                w[c][1] = v[c][1];
                w[c][2] = v[c][2];
            }
        }

        const Vec4 p0{w[0][0], w[0][1], w[0][2], w[1][0]};
        const Vec4 p1{w[1][1], w[1][2], w[2][0], w[2][1]};
        const Vec4 p2{w[2][2], w[3][0], w[3][1], w[3][2]};

        const uint32_t pbase = g * 192u;
        store_v4<StoreMode>(&packed_u4[pbase + lane], p0);
        store_v4<StoreMode>(&packed_u4[pbase + 64u + lane], p1);
        store_v4<StoreMode>(&packed_u4[pbase + 128u + lane], p2);

        const uint32_t s_lane = (lane & 15u) << 2;
        const uint32_t b0 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((s_lane + 0u) << 2), (int)base);
        const uint32_t b1 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((s_lane + 1u) << 2), (int)base);
        const uint32_t b2 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((s_lane + 2u) << 2), (int)base);
        const uint32_t b3 = (uint32_t)__builtin_amdgcn_ds_bpermute((int)((s_lane + 3u) << 2), (int)base);
        if (lane < 16u) {
            store_u32<StoreMode>(&bases_u32[g * 16u + lane],
                                 b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }

        if (raw) {
            const Vec4 sp{v[0][3], v[1][3], v[2][3], v[3][3]};
            store_v4<StoreMode>(&spill_u4[g * 64u + lane], sp);
        }
    }

    const uint32_t tail_start = ngroups << 8;
    const uint32_t tail_cnt = cnt - tail_start;
    for (uint32_t i = tid; i < tail_cnt; i += nt) {
        store_v4<StoreMode>(&tail_u4[i], in4[s0 + tail_start + i]);
    }
}

template <int LoadMode>
__device__ __forceinline__ void arc64_reduce_range(
    const Vec4* __restrict__ in4,
    Vec4* __restrict__ out4,
    uint32_t s0,
    uint32_t cnt,
    const Vec4* __restrict__ packed_u4,
    const uint32_t* __restrict__ bases_u32,
    const Vec4* __restrict__ spill_u4,
    const Vec4* __restrict__ tail_u4,
    uint32_t g_base,
    int rank) {
    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t nwaves = nt >> 6;

    const uint32_t ngroups = cnt >> 8;
    for (uint32_t lg = wave; lg < ngroups; lg += nwaves) {
        const uint32_t g = g_base + lg;
        const uint32_t k0 = s0 + (lg << 8);
        const uint32_t pbase = g * 192u;
        const uint32_t bw = load_u32<LoadMode>(&bases_u32[g * 16u + (lane >> 2)]);
        const uint32_t base = (bw >> ((lane & 3u) * 8u)) & 0xffu;

        const Vec4 p0 = load_v4<LoadMode>(&packed_u4[pbase + lane]);
        const Vec4 p1 = load_v4<LoadMode>(&packed_u4[pbase + 64u + lane]);
        const Vec4 p2 = load_v4<LoadMode>(&packed_u4[pbase + 128u + lane]);

        const uint32_t w[4][3] = {
            {p0[0], p0[1], p0[2]},
            {p0[3], p1[0], p1[1]},
            {p1[2], p1[3], p2[0]},
            {p2[1], p2[2], p2[3]},
        };

        if (base == 0xFFu) {
            const Vec4 sp = load_v4<LoadMode>(&spill_u4[g * 64u + lane]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t idx = k0 + (uint32_t)(c * 64) + lane;
                const Vec4 pv{w[c][0], w[c][1], w[c][2], sp[c]};
                out4[idx] = add_bf16x8_ordered(in4[idx], pv, rank);
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t idx = k0 + (uint32_t)(c * 64) + lane;
                const Vec4 pv = arc_decode_chunk8(w[c], base);
                out4[idx] = add_bf16x8_ordered(in4[idx], pv, rank);
            }
        }
    }

    const uint32_t tail_start = ngroups << 8;
    const uint32_t tail_cnt = cnt - tail_start;
    for (uint32_t i = tid; i < tail_cnt; i += nt) {
        const uint32_t idx = s0 + tail_start + i;
        const Vec4 pv = load_v4<LoadMode>(&tail_u4[i]);
        out4[idx] = add_bf16x8_ordered(in4[idx], pv, rank);
    }
}

// =========================================================================
// Plain unrolled push / reduce helpers (4x 16B = 64B in flight per thread)
// =========================================================================

template <int StoreMode>
__device__ __forceinline__ void plain_push_tile(
    const Vec4* __restrict__ in4,
    uint32_t s0,
    uint32_t cnt,
    Vec4* __restrict__ dst4) {
    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const uint32_t stride4 = nt * 4u;
    uint32_t i = tid;
    for (; i + nt * 3u < cnt; i += stride4) {
        const Vec4 v0 = in4[s0 + i];
        const Vec4 v1 = in4[s0 + i + nt];
        const Vec4 v2 = in4[s0 + i + nt * 2u];
        const Vec4 v3 = in4[s0 + i + nt * 3u];
        store_v4<StoreMode>(&dst4[i], v0);
        store_v4<StoreMode>(&dst4[i + nt], v1);
        store_v4<StoreMode>(&dst4[i + nt * 2u], v2);
        store_v4<StoreMode>(&dst4[i + nt * 3u], v3);
    }
    for (; i < cnt; i += nt) {
        store_v4<StoreMode>(&dst4[i], in4[s0 + i]);
    }
}

template <int LoadMode>
__device__ __forceinline__ void plain_reduce_tile(
    const Vec4* __restrict__ in4,
    Vec4* __restrict__ out4,
    uint32_t s0,
    uint32_t cnt,
    const Vec4* __restrict__ src4,
    int rank) {
    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const uint32_t stride4 = nt * 4u;
    uint32_t i = tid;
    for (; i + nt * 3u < cnt; i += stride4) {
        const Vec4 a0 = in4[s0 + i];
        const Vec4 a1 = in4[s0 + i + nt];
        const Vec4 a2 = in4[s0 + i + nt * 2u];
        const Vec4 a3 = in4[s0 + i + nt * 3u];
        const Vec4 b0 = load_v4<LoadMode>(&src4[i]);
        const Vec4 b1 = load_v4<LoadMode>(&src4[i + nt]);
        const Vec4 b2 = load_v4<LoadMode>(&src4[i + nt * 2u]);
        const Vec4 b3 = load_v4<LoadMode>(&src4[i + nt * 3u]);
        out4[s0 + i] = add_bf16x8_ordered(a0, b0, rank);
        out4[s0 + i + nt] = add_bf16x8_ordered(a1, b1, rank);
        out4[s0 + i + nt * 2u] = add_bf16x8_ordered(a2, b2, rank);
        out4[s0 + i + nt * 3u] = add_bf16x8_ordered(a3, b3, rank);
    }
    for (; i < cnt; i += nt) {
        const Vec4 a = in4[s0 + i];
        const Vec4 b = load_v4<LoadMode>(&src4[i]);
        out4[s0 + i] = add_bf16x8_ordered(a, b, rank);
    }
}

// =========================================================================
// Kernel 1: Pipelined 4-slot Ring Push (Plain or Coded, Unbounded Size)
// =========================================================================
template <bool Coded, int StoreMode, int SyncMode>
__global__ __launch_bounds__(512) void mi355x_ar_ring_push_kernel(
    const Vec4* __restrict__ in4,
    Vec4* __restrict__ out4,
    char* __restrict__ peer_scratch,
    const char* __restrict__ my_scratch,
    BlockFlags* __restrict__ peer_flags,
    const BlockFlags* __restrict__ my_flags,
    uint32_t* __restrict__ seq_ctrs,
    uint32_t n16,
    uint32_t tile_n16,
    int rank) {
    const uint32_t b = blockIdx.x;
    const uint32_t nb = gridDim.x;

    const uint32_t per_blk = (((n16 + nb - 1u) / nb) + 255u) & ~255u;
    const uint32_t b_start = b * per_blk;
    if (b_start >= n16) return;
    const uint32_t b_end = (b_start + per_blk < n16) ? (b_start + per_blk) : n16;
    const uint32_t b_cnt = b_end - b_start;
    const uint32_t ntiles = (b_cnt + tile_n16 - 1u) / tile_n16;

    __shared__ uint32_t s_base_seq;
    if (threadIdx.x == 0) {
        const uint32_t old = seq_ctrs[b];
        seq_ctrs[b] = old + ntiles;
        s_base_seq = old + 1u;
    }
    __syncthreads();
    const uint32_t base_seq = s_base_seq;

    const size_t blk_off = (size_t)b * (size_t)kRingDepth * kRingSlotBytes;
    char* const peer_blk = peer_scratch + blk_off;
    const char* const my_blk = my_scratch + blk_off;
    BlockFlags* const pf = &peer_flags[b];
    const BlockFlags* const mf = &my_flags[b];
    constexpr int kLoadMode = (StoreMode == 2) ? 2 : 0;

    for (uint32_t step = 0; step <= ntiles; ++step) {
        if (step < ntiles) {
            const uint32_t sq = base_seq + step;
            const uint32_t slot = (sq - 1u) & (kRingDepth - 1u);
            const uint32_t s0 = b_start + step * tile_n16;
            const uint32_t e0 = (s0 + tile_n16 < b_end) ? (s0 + tile_n16) : b_end;
            const uint32_t cnt = e0 - s0;

            wait_done(mf, sq - kRingDepth);
            char* const pslot = peer_blk + (size_t)slot * kRingSlotBytes;
            if constexpr (Coded) {
                arc64_push_range<StoreMode>(
                    in4, s0, cnt,
                    reinterpret_cast<Vec4*>(pslot + kSlotPackedOff),
                    reinterpret_cast<uint32_t*>(pslot + kSlotBasesOff),
                    reinterpret_cast<Vec4*>(pslot + kSlotSpillOff),
                    reinterpret_cast<Vec4*>(pslot + kSlotTailOff),
                    0u);
            } else {
                plain_push_tile<StoreMode>(in4, s0, cnt, reinterpret_cast<Vec4*>(pslot));
            }
            publish_ready<SyncMode>(pf, sq);
        }

        if (step > 0) {
            const uint32_t j = step - 1u;
            const uint32_t sq = base_seq + j;
            const uint32_t slot = (sq - 1u) & (kRingDepth - 1u);
            const uint32_t s0 = b_start + j * tile_n16;
            const uint32_t e0 = (s0 + tile_n16 < b_end) ? (s0 + tile_n16) : b_end;
            const uint32_t cnt = e0 - s0;

            wait_ready<SyncMode>(mf, sq);
            const char* const mslot = my_blk + (size_t)slot * kRingSlotBytes;
            if constexpr (Coded) {
                arc64_reduce_range<kLoadMode>(
                    in4, out4, s0, cnt,
                    reinterpret_cast<const Vec4*>(mslot + kSlotPackedOff),
                    reinterpret_cast<const uint32_t*>(mslot + kSlotBasesOff),
                    reinterpret_cast<const Vec4*>(mslot + kSlotSpillOff),
                    reinterpret_cast<const Vec4*>(mslot + kSlotTailOff),
                    0u, rank);
            } else {
                plain_reduce_tile<kLoadMode>(in4, out4, s0, cnt,
                                             reinterpret_cast<const Vec4*>(mslot), rank);
            }
            publish_done(pf, sq);
        }
    }
}

// =========================================================================
// Kernel 2: Double-Buffered Full-Message Push (Plain or Coded, <= 64 MiB)
// =========================================================================
// Zero per-chunk done_seq traffic: checks launch credit once at entry,
// pipelines chunk push(j) with reduce(j-1), and writes done_seq once at exit.
template <bool Coded, int StoreMode, int SyncMode>
__global__ __launch_bounds__(512) void mi355x_ar_dblbuf_push_kernel(
    const Vec4* __restrict__ in4,
    Vec4* __restrict__ out4,
    char* __restrict__ peer_scratch,
    const char* __restrict__ my_scratch,
    BlockFlags* __restrict__ peer_flags,
    const BlockFlags* __restrict__ my_flags,
    uint32_t* __restrict__ seq_ctrs,
    uint32_t n16,
    uint32_t nchunks,
    int rank) {
    const uint32_t b = blockIdx.x;
    const uint32_t nb = gridDim.x;
    const uint32_t per_blk = (((n16 + nb - 1u) / nb) + 255u) & ~255u;
    const uint32_t b_start = b * per_blk;
    if (b_start >= n16) return;
    const uint32_t b_end = (b_start + per_blk < n16) ? (b_start + per_blk) : n16;
    const uint32_t b_cnt = b_end - b_start;
    // Align chunk size to 256 chunks so coded chunks map cleanly to global group offsets.
    const uint32_t align_mask = Coded ? 255u : 63u;
    const uint32_t chunk_n16 = (((b_cnt + nchunks - 1u) / nchunks) + align_mask) & ~align_mask;
    const uint32_t actual_chunks = (b_cnt + chunk_n16 - 1u) / chunk_n16;

    __shared__ uint32_t s_base_seq, s_parity, s_launch_id;
    if (threadIdx.x == 0) {
        const uint32_t lid = seq_ctrs[b + kMaxBlocks] + 1u;
        seq_ctrs[b + kMaxBlocks] = lid;
        const uint32_t old = seq_ctrs[b];
        seq_ctrs[b] = old + actual_chunks;
        s_base_seq = old + 1u;
        s_launch_id = lid;
        s_parity = lid & 1u;
    }
    __syncthreads();
    const uint32_t base_seq = s_base_seq;
    const uint32_t parity = s_parity;
    const uint32_t launch_id = s_launch_id;

    BlockFlags* const pf = &peer_flags[b];
    const BlockFlags* const mf = &my_flags[b];
    wait_done(mf, launch_id - 2u);

    char* const peer_half = peer_scratch + (size_t)parity * kDblBufHalfBytes;
    const char* const my_half = my_scratch + (size_t)parity * kDblBufHalfBytes;
    constexpr int kLoadMode = (StoreMode == 2) ? 2 : 0;

    for (uint32_t step = 0; step <= actual_chunks; ++step) {
        if (step < actual_chunks) {
            const uint32_t sq = base_seq + step;
            const uint32_t s0 = b_start + step * chunk_n16;
            const uint32_t e0 = (s0 + chunk_n16 < b_end) ? (s0 + chunk_n16) : b_end;
            const uint32_t cnt = e0 - s0;
            if constexpr (Coded) {
                arc64_push_range<StoreMode>(
                    in4, s0, cnt,
                    reinterpret_cast<Vec4*>(peer_half + kDblPackedOff),
                    reinterpret_cast<uint32_t*>(peer_half + kDblBasesOff),
                    reinterpret_cast<Vec4*>(peer_half + kDblSpillOff),
                    reinterpret_cast<Vec4*>(peer_half + kDblTailOff) + (size_t)b * 256u,
                    s0 >> 8);
            } else {
                plain_push_tile<StoreMode>(in4, s0, cnt,
                                           reinterpret_cast<Vec4*>(peer_half) + s0);
            }
            publish_ready<SyncMode>(pf, sq);
        }
        if (step > 0) {
            const uint32_t j = step - 1u;
            const uint32_t sq = base_seq + j;
            const uint32_t s0 = b_start + j * chunk_n16;
            const uint32_t e0 = (s0 + chunk_n16 < b_end) ? (s0 + chunk_n16) : b_end;
            const uint32_t cnt = e0 - s0;
            wait_ready<SyncMode>(mf, sq);
            if constexpr (Coded) {
                arc64_reduce_range<kLoadMode>(
                    in4, out4, s0, cnt,
                    reinterpret_cast<const Vec4*>(my_half + kDblPackedOff),
                    reinterpret_cast<const uint32_t*>(my_half + kDblBasesOff),
                    reinterpret_cast<const Vec4*>(my_half + kDblSpillOff),
                    reinterpret_cast<const Vec4*>(my_half + kDblTailOff) + (size_t)b * 256u,
                    s0 >> 8, rank);
            } else {
                plain_reduce_tile<kLoadMode>(in4, out4, s0, cnt,
                                             reinterpret_cast<const Vec4*>(my_half) + s0, rank);
            }
        }
    }
    publish_done(pf, launch_id);
}

// =========================================================================
// Kernel 3: Bit-Exact Local Add + RMSNorm matching AITER local_device_load_rmsnorm
// =========================================================================

template <int TNUM>
__device__ __forceinline__ void exact_smem_reduce_sum(float* smem_addr) {
#pragma unroll
    for (int stride = TNUM / 2; stride > 32; stride >>= 1) {
        if ((int)threadIdx.x < stride) {
            smem_addr[threadIdx.x] += smem_addr[threadIdx.x + stride];
        }
        __syncthreads();
    }
    volatile float* v_smem = smem_addr;
    if (threadIdx.x < 32u) {
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 32];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 16];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 8];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 4];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 2];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 1];
    }
    __syncthreads();
}

template <int TNUM, int NLOOP, bool GEMMA_NORM>
__global__ __launch_bounds__(TNUM, 1) void mi355x_exact_add_rmsnorm_kernel(
    const Vec4* __restrict__ ar_out,
    const Vec4* __restrict__ res_in,
    Vec4* __restrict__ res_out,
    Vec4* __restrict__ norm_out,
    const Vec4* __restrict__ weight,
    float eps,
    int m,
    int n) {
    __shared__ float smem[TNUM];
    const int in_pack_count = n / 8;

    for (int bid = blockIdx.x; bid < m; bid += gridDim.x) {
        float square_sum = 0.0f;
        float rms_inp_f32[NLOOP][8];
        Vec4 w_arr[NLOOP];
#pragma unroll
        for (int n_iter = 0; n_iter < NLOOP; ++n_iter) {
            const int col_pack = n_iter * TNUM + (int)threadIdx.x;
            if (col_pack < in_pack_count) {
                const int read_idx = bid * in_pack_count + col_pack;
                const Vec4 a_pk = ar_out[read_idx];
                const Vec4 r_pk = res_in[read_idx];
                w_arr[n_iter] = weight[col_pack];
                float sq[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t au = (a_pk[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
                    const uint32_t ru = (r_pk[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
                    const float x = __uint_as_float(au << 16) + __uint_as_float(ru << 16);
                    rms_inp_f32[n_iter][i] = x;
                    sq[i] = x * x;
                }
                float ps = sq[0];
#pragma unroll
                for (int i = 1; i < 8; ++i) ps += sq[i];
                square_sum += ps;
            }
        }
        smem[threadIdx.x] = square_sum;
        __syncthreads();
        exact_smem_reduce_sum<TNUM>(smem);
        const float denom = rsqrtf(smem[0] / (float)n + eps);
        // All waves must read smem[0] before the next row reuses it.
        __syncthreads();
#pragma unroll
        for (int n_iter = 0; n_iter < NLOOP; ++n_iter) {
            const int col_pack = n_iter * TNUM + (int)threadIdx.x;
            if (col_pack < in_pack_count) {
                Vec4 res_v;
                Vec4 out_v;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float x0 = rms_inp_f32[n_iter][2 * p];
                    const float x1 = rms_inp_f32[n_iter][2 * p + 1];
                    const uint32_t wd = w_arr[n_iter][p];
                    float w0 = __uint_as_float((wd & 0xffffu) << 16);
                    float w1 = __uint_as_float(wd & 0xffff0000u);
                    if constexpr (GEMMA_NORM) {
                        w0 += 1.0f;
                        w1 += 1.0f;
                    }
                    const __hip_bfloat162 r2 = __float22bfloat162_rn(make_float2(x0, x1));
                    const __hip_bfloat162 o2 =
                        __float22bfloat162_rn(make_float2(x0 * w0 * denom, x1 * w1 * denom));
                    uint32_t rbits, obits;
                    __builtin_memcpy(&rbits, &r2, 4);
                    __builtin_memcpy(&obits, &o2, 4);
                    res_v[p] = rbits;
                    out_v[p] = obits;
                }
                const int read_idx = bid * in_pack_count + col_pack;
                res_out[read_idx] = res_v;
                norm_out[read_idx] = out_v;
            }
        }
    }
}

}  // namespace

// =========================================================================
// C ABI
// =========================================================================

extern "C" {

uint64_t mi355x_ar_scratch_bytes() {
    return (uint64_t)kRingScratchBytes;
}

uint64_t mi355x_ar_flags_bytes() {
    return (uint64_t)kMaxBlocks * sizeof(BlockFlags);
}

uint64_t mi355x_ar_seq_bytes() {
    return (uint64_t)(2u * kMaxBlocks) * sizeof(uint32_t);
}

uint32_t mi355x_ar_max_blocks() {
    return kMaxBlocks;
}

uint32_t mi355x_ar_max_tile_n16() {
    return kMaxTileN16;
}

// alloc_mode: 0 = hipMalloc, 1 = hipDeviceMallocUncached, 2 = hipDeviceMallocFinegrained
int mi355x_ar_ipc_alloc(uint64_t nbytes, int alloc_mode, void** out_ptr, void* out_handle64) {
    void* p = nullptr;
    hipError_t err;
    if (alloc_mode == 1) {
        err = hipExtMallocWithFlags(&p, (size_t)nbytes, hipDeviceMallocUncached);
    } else if (alloc_mode == 2) {
        err = hipExtMallocWithFlags(&p, (size_t)nbytes, hipDeviceMallocFinegrained);
    } else {
        err = hipMalloc(&p, (size_t)nbytes);
    }
    if (err != hipSuccess) return (int)err;
    err = hipMemset(p, 0, (size_t)nbytes);
    if (err != hipSuccess) {
        (void)hipFree(p);
        return (int)err;
    }
    hipIpcMemHandle_t h;
    err = hipIpcGetMemHandle(&h, p);
    if (err != hipSuccess) {
        (void)hipFree(p);
        return (int)err;
    }
    *out_ptr = p;
    __builtin_memcpy(out_handle64, &h, sizeof(h));
    return 0;
}

int mi355x_ar_ipc_open(const void* handle64, void** out_ptr) {
    hipIpcMemHandle_t h;
    __builtin_memcpy(&h, handle64, sizeof(h));
    void* p = nullptr;
    hipError_t err = hipIpcOpenMemHandle(&p, h, hipIpcMemLazyEnablePeerAccess);
    if (err != hipSuccess) return (int)err;
    *out_ptr = p;
    return 0;
}

int mi355x_ar_ipc_close(void* ptr) {
    return ptr ? (int)hipIpcCloseMemHandle(ptr) : 0;
}

int mi355x_ar_ipc_free(void* ptr) {
    return ptr ? (int)hipFree(ptr) : 0;
}

int mi355x_ar_alloc_zero(uint64_t nbytes, void** out_ptr) {
    void* p = nullptr;
    hipError_t err = hipMalloc(&p, (size_t)nbytes);
    if (err != hipSuccess) return (int)err;
    err = hipMemset(p, 0, (size_t)nbytes);
    if (err != hipSuccess) {
        (void)hipFree(p);
        return (int)err;
    }
    *out_ptr = p;
    return 0;
}

int mi355x_ar_reset_state(void* my_flags, void* seq_ctrs, hipStream_t stream) {
    hipError_t e1 = hipMemsetAsync(my_flags, 0, mi355x_ar_flags_bytes(), stream);
    if (e1 != hipSuccess) return (int)e1;
    hipError_t e2 = hipMemsetAsync(seq_ctrs, 0, mi355x_ar_seq_bytes(), stream);
    return (int)e2;
}

// Launch dispatcher:
//   mode:
//     0  = plain_ring      (cached stores, full release/acquire)
//     1  = plain_ring_nt   (NT Vec4 stores, full release/acquire)
//     2  = plain_ring_sc   (sc0 sc1 stores/loads, relaxed flag — Uncached IPC)
//     3  = coded_ring      (arc64_u4, cached stores, full release/acquire)
//     4  = coded_ring_nt   (arc64_u4, NT Vec4 stores, full release/acquire)
//     5  = coded_ring_sc   (arc64_u4, sc0 sc1 stores/loads, relaxed flag — Uncached IPC)
//     6  = plain_dblbuf    (<= 64 MiB, cached stores, full release/acquire)
//     7  = plain_dblbuf_nt (<= 64 MiB, NT Vec4 stores, full release/acquire)
//     8  = plain_dblbuf_sc (<= 64 MiB, sc0 sc1 stores/loads, relaxed flag)
//     9  = coded_dblbuf    (<= 64 MiB, arc64_u4, cached stores, full release/acquire)
//     10 = coded_dblbuf_nt (<= 64 MiB, arc64_u4, NT Vec4 stores, full release/acquire)
//     11 = coded_dblbuf_sc (<= 64 MiB, arc64_u4, sc0 sc1 stores/loads, relaxed flag)
int mi355x_ar_launch(
    const void* in_ptr,
    void* out_ptr,
    uint32_t n16,
    void* peer_scratch,
    const void* my_scratch,
    void* peer_flags,
    const void* my_flags,
    void* seq_ctrs,
    int rank,
    int mode,
    uint32_t blocks,
    uint32_t threads,
    uint32_t tile_n16,
    hipStream_t stream) {
    if (n16 == 0) return 0;
    if (blocks == 0 || blocks > kMaxBlocks) return -1;
    if (threads != 256 && threads != 512) return -2;

    const Vec4* in4 = reinterpret_cast<const Vec4*>(in_ptr);
    Vec4* out4 = reinterpret_cast<Vec4*>(out_ptr);
    char* pscr = reinterpret_cast<char*>(peer_scratch);
    const char* mscr = reinterpret_cast<const char*>(my_scratch);
    BlockFlags* pf = reinterpret_cast<BlockFlags*>(peer_flags);
    const BlockFlags* mf = reinterpret_cast<const BlockFlags*>(my_flags);
    uint32_t* sq = reinterpret_cast<uint32_t*>(seq_ctrs);

    if (mode >= 6 && mode <= 11) {
        if (n16 > kDblBufMaxN16) return -3;
        uint32_t nchunks = tile_n16;  // tile_n16 carries nchunks (1..16)
        if (nchunks == 0) nchunks = 4u;
        if (nchunks > kDblBufMaxChunks) nchunks = kDblBufMaxChunks;
        switch (mode) {
            case 6:
                mi355x_ar_dblbuf_push_kernel<false, 0, 0><<<blocks, threads, 0, stream>>>(
                    in4, out4, pscr, mscr, pf, mf, sq, n16, nchunks, rank);
                break;
            case 7:
                mi355x_ar_dblbuf_push_kernel<false, 1, 0><<<blocks, threads, 0, stream>>>(
                    in4, out4, pscr, mscr, pf, mf, sq, n16, nchunks, rank);
                break;
            case 8:
                mi355x_ar_dblbuf_push_kernel<false, 2, 0><<<blocks, threads, 0, stream>>>(
                    in4, out4, pscr, mscr, pf, mf, sq, n16, nchunks, rank);
                break;
            case 9:
                mi355x_ar_dblbuf_push_kernel<true, 0, 0><<<blocks, threads, 0, stream>>>(
                    in4, out4, pscr, mscr, pf, mf, sq, n16, nchunks, rank);
                break;
            case 10:
                mi355x_ar_dblbuf_push_kernel<true, 1, 0><<<blocks, threads, 0, stream>>>(
                    in4, out4, pscr, mscr, pf, mf, sq, n16, nchunks, rank);
                break;
            case 11:
                mi355x_ar_dblbuf_push_kernel<true, 2, 0><<<blocks, threads, 0, stream>>>(
                    in4, out4, pscr, mscr, pf, mf, sq, n16, nchunks, rank);
                break;
        }
        return (int)hipGetLastError();
    }

    if (tile_n16 == 0 || tile_n16 > kMaxTileN16) tile_n16 = 4096u;
    if (tile_n16 >= 256u) tile_n16 &= ~255u;

    switch (mode) {
        case 0:
            mi355x_ar_ring_push_kernel<false, 0, 0><<<blocks, threads, 0, stream>>>(
                in4, out4, pscr, mscr, pf, mf, sq, n16, tile_n16, rank);
            break;
        case 1:
            mi355x_ar_ring_push_kernel<false, 1, 0><<<blocks, threads, 0, stream>>>(
                in4, out4, pscr, mscr, pf, mf, sq, n16, tile_n16, rank);
            break;
        case 2:
            mi355x_ar_ring_push_kernel<false, 2, 0><<<blocks, threads, 0, stream>>>(
                in4, out4, pscr, mscr, pf, mf, sq, n16, tile_n16, rank);
            break;
        case 3:
            mi355x_ar_ring_push_kernel<true, 0, 0><<<blocks, threads, 0, stream>>>(
                in4, out4, pscr, mscr, pf, mf, sq, n16, tile_n16, rank);
            break;
        case 4:
            mi355x_ar_ring_push_kernel<true, 1, 0><<<blocks, threads, 0, stream>>>(
                in4, out4, pscr, mscr, pf, mf, sq, n16, tile_n16, rank);
            break;
        case 5:
            mi355x_ar_ring_push_kernel<true, 2, 0><<<blocks, threads, 0, stream>>>(
                in4, out4, pscr, mscr, pf, mf, sq, n16, tile_n16, rank);
            break;
        default:
            return -4;
    }
    return (int)hipGetLastError();
}

int mi355x_ar_launch_add_rmsnorm(
    const void* ar_out,
    const void* res_in,
    void* res_out,
    void* norm_out,
    const void* weight,
    float eps,
    int m,
    int n,
    int gemma_norm,
    hipStream_t stream) {
    if (m <= 0 || n <= 0 || (n % 8) != 0) return -1;
    const int packs = n / 8;
    const int grid = (m < 256) ? m : 256;
    const Vec4* ao = reinterpret_cast<const Vec4*>(ar_out);
    const Vec4* ri = reinterpret_cast<const Vec4*>(res_in);
    Vec4* ro = reinterpret_cast<Vec4*>(res_out);
    Vec4* no = reinterpret_cast<Vec4*>(norm_out);
    const Vec4* w = reinterpret_cast<const Vec4*>(weight);

    if (packs <= 256) {
        if (gemma_norm)
            mi355x_exact_add_rmsnorm_kernel<256, 1, true><<<grid, 256, 0, stream>>>(
                ao, ri, ro, no, w, eps, m, n);
        else
            mi355x_exact_add_rmsnorm_kernel<256, 1, false><<<grid, 256, 0, stream>>>(
                ao, ri, ro, no, w, eps, m, n);
    } else if (packs <= 512) {
        if (gemma_norm)
            mi355x_exact_add_rmsnorm_kernel<512, 1, true><<<grid, 512, 0, stream>>>(
                ao, ri, ro, no, w, eps, m, n);
        else
            mi355x_exact_add_rmsnorm_kernel<512, 1, false><<<grid, 512, 0, stream>>>(
                ao, ri, ro, no, w, eps, m, n);
    } else if (packs <= 1024) {
        if (gemma_norm)
            mi355x_exact_add_rmsnorm_kernel<512, 2, true><<<grid, 512, 0, stream>>>(
                ao, ri, ro, no, w, eps, m, n);
        else
            mi355x_exact_add_rmsnorm_kernel<512, 2, false><<<grid, 512, 0, stream>>>(
                ao, ri, ro, no, w, eps, m, n);
    } else {
        return -2;
    }
    return (int)hipGetLastError();
}

}  // extern "C"
