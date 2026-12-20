// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// gfx1201 TP2. Alternate inboxes so a peer cannot overwrite unread data.
// Each wave publishes an epoch and a checksum for its own 512-byte stripe.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
using Vec = unsigned __attribute__((ext_vector_type(4)));
constexpr unsigned N = (512 * 1024) / 16;
struct Slot {
  Vec data[N];
  unsigned long long tag[N / 32];
  unsigned wake;
};
struct State {
  unsigned next, done;
  unsigned long long epoch;
};

__device__ unsigned long long checksum(Vec x, unsigned long long epoch) {
  unsigned v = x[0] ^ __builtin_rotateleft32(x[1], 7) ^
               __builtin_rotateleft32(x[2], 15) ^
               __builtin_rotateleft32(x[3], 23);
  v *= (threadIdx.x * 2 + 1);
#pragma unroll
  for (int j = 1; j < 32; j *= 2) v += __shfl_xor(v, j);
  return ((unsigned long long)epoch << 32) | (v ^ (epoch >> 32));
}
__device__ Vec sum(Vec a, Vec b) {
  Vec y;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned av = a[j], bv = b[j];
    float2 x = __bfloat1622float2(*reinterpret_cast<__hip_bfloat162*>(&av));
    float2 z = __bfloat1622float2(*reinterpret_cast<__hip_bfloat162*>(&bv));
    auto result = __float22bfloat162_rn(make_float2(x.x + z.x, x.y + z.y));
    y[j] = *reinterpret_cast<unsigned*>(&result);
  }
  return y;
}
template <int Threads, int U>
__global__ void exchange(Vec* out, const Vec* in, unsigned count, Slot* inbox,
                         Slot* dest, State* s, int rank) {
  __shared__ unsigned ticket;
  unsigned tid = threadIdx.x;
  unsigned long long epoch = s->epoch + 1;

  auto &tx = dest[epoch & 1], &rx = inbox[epoch & 1];
  if (tid == 0) {
    if (!blockIdx.x)
      __hip_atomic_store(&dest[0].wake, unsigned(epoch), __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    // Assign tickets in arrival order to avoid circular residency waits.
    ticket = atomicInc(&s->next, gridDim.x - 1);
  }
  // Wait for the LDS ticket store before any wave reads it.
  __syncthreads();
  unsigned base = ticket * Threads * U + tid;
  Vec local[U];
#pragma unroll
  for (int j = 0; j < U; j++) {
    unsigned i = base + j * Threads;
    local[j] = Vec{};
    if (i < count) {
      local[j] = in[i];
      __builtin_nontemporal_store(local[j], tx.data + i);
    }
  }
  // Every wave drains its own stores before publishing the check word.
  asm volatile("s_wait_storecnt 0" ::: "memory");
  __builtin_amdgcn_s_barrier();
#pragma unroll
  for (int j = 0; j < U; j++) {
    unsigned i = base + j * Threads;
    auto tag = checksum(local[j], epoch);
    if (i < count && tid % 32 == 0)
      __hip_atomic_store(tx.tag + i / 32, tag, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
  }
#pragma unroll
  for (int j = 0; j < U; j++) {
    unsigned i = base + j * Threads;
    if ((i & ~31u) < count) {
      Vec peer;
      for (unsigned spins = 0;; spins++) {
        auto tag = __hip_atomic_load(rx.tag + i / 32, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM);
        tag = __shfl(tag, 0);
        peer = i < count ? *(volatile Vec*)(rx.data + i) : Vec{};
        if (tag == checksum(peer, epoch)) break;
        if (spins >= (1u << 24)) {
          if (tid % 32 == 0)
            printf("RDNA TP2 all-reduce timeout rank %d epoch %llu stripe %u\n",
                   rank, epoch, i / 32);
          __builtin_trap();
        }
        __builtin_amdgcn_s_sleep(1);
      }
      if (i < count) out[i] = rank ? sum(peer, local[j]) : sum(local[j], peer);
    }
  }
  __syncthreads();
  if (tid == 0 && atomicInc(&s->done, gridDim.x - 1) == gridDim.x - 1)
    s->epoch = epoch;
}
extern "C" unsigned space() { return sizeof(Slot) * 2; }
extern "C" int regmem(void* p, void** gpu) {
  auto err = hipHostRegister(p, space() * 2, hipHostRegisterMapped);
  if (err) return err;
  return hipHostGetDevicePointer(gpu, p, 0);
}
extern "C" int unreg(void* p) { return hipHostUnregister(p); }
extern "C" void launch(Vec* out, const Vec* in, unsigned n, Slot* rx, Slot* tx,
                       State* s, int rank, hipStream_t stream) {
#define RUN(T, U)                                                             \
  exchange<T, U><<<(n + T * U - 1) / (T * U), T, 0, stream>>>(out, in, n, rx, \
                                                              tx, s, rank)
  if (n <= 4096)
    RUN(128, 1);
  else if (n <= 16384)
    RUN(256, 2);
  else
    RUN(256, 4);
}

#ifdef VLLM_RDNA_AR_LARGE
#include <cstddef>
#include <cstdint>

// Each block exchanges tiles through four IPC slots. Device-side sequence
// counters advance during graph replay without host intervention.
constexpr unsigned kLargeMaxBlocks = 64u;
constexpr unsigned kLargeRingDepth = 4u;
constexpr unsigned kLargeMaxTileN16 = 4096u;  // 64 KiB payload per tile
// Slot layout sized for worst-case coded tile (packed 12*N + bases N/8 + spill 4*N):
// 49152 + 512 + 16384 = 66048 bytes (multiple of 256 bytes, >= 65536 plain tile).
constexpr size_t kLargeSlotPackedBytes = 12u * kLargeMaxTileN16;
constexpr size_t kLargeSlotBasesBytes = kLargeMaxTileN16 / 8u;
constexpr size_t kLargeSlotSpillOff =
    (kLargeSlotPackedBytes + kLargeSlotBasesBytes + 15u) & ~size_t(15u);
constexpr size_t kLargeSlotBytes =
    (kLargeSlotSpillOff + 4u * kLargeMaxTileN16 + 255u) & ~size_t(255u);

constexpr unsigned kLargeChkSalt = 0x6C8E9CF5u;
constexpr unsigned kLargeChkBaseTag = 0x40000000u;
constexpr unsigned kLargeChkSpillTag = 0x80000000u;
constexpr unsigned long long kLargeSpinMax = 4000000000ULL;
constexpr unsigned long long kLargeChkDeadline = 200000000ULL;  // ~2 s @ 100 MHz

struct alignas(64) LargeBlockFlags {
  unsigned ready_seq;
  unsigned done_seq;
  unsigned chk[kLargeRingDepth];
  unsigned pad[16 - 2 - kLargeRingDepth];
};
static_assert(sizeof(LargeBlockFlags) == 64, "LargeBlockFlags must be 64B");

// LDS-only barrier on gfx1201: avoids flushing/invalidating vector caches.
__device__ __forceinline__ void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
  asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ unsigned archk_mix(unsigned v, unsigned idx) {
  unsigned x = v ^ (idx * 0x9E3779B9u);
  x ^= x >> 16;
  x *= 0x85EBCA6Bu;
  x ^= x >> 13;
  x *= 0xC2B2AE35u;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ unsigned archk_vec(Vec v, unsigned dword_idx) {
  return archk_mix(v[0], dword_idx) + archk_mix(v[1], dword_idx + 1u) +
         archk_mix(v[2], dword_idx + 2u) + archk_mix(v[3], dword_idx + 3u);
}

__device__ __forceinline__ unsigned xor_lane1(unsigned v) {
#if defined(__GFX12__)
  return (unsigned)__builtin_amdgcn_mov_dpp((int)v, 0xb1, 0xf, 0xf, true);
#else
  return __shfl_xor(v, 1, 32);
#endif
}

__device__ __forceinline__ unsigned xor_lane2(unsigned v) {
#if defined(__GFX12__)
  return (unsigned)__builtin_amdgcn_mov_dpp((int)v, 0x4e, 0xf, 0xf, true);
#else
  return __shfl_xor(v, 2, 32);
#endif
}

__device__ __forceinline__ unsigned wave_sum_u32(unsigned v) {
  v += xor_lane1(v);
  v += xor_lane2(v);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 16, 32);
  return v;
}

__device__ __forceinline__ bool seq_behind(unsigned flag, unsigned want) {
  return (int)(flag - want) < 0;
}

template <bool NTStore>
__device__ __forceinline__ void store_vec(Vec* dst, Vec v) {
  if constexpr (NTStore) {
    __builtin_nontemporal_store(v, dst);
  } else {
    *dst = v;
  }
}

template <bool NTStore>
__device__ __forceinline__ void store_u32(unsigned* dst, unsigned v) {
  if constexpr (NTStore) {
    __builtin_nontemporal_store(v, dst);
  } else {
    *dst = v;
  }
}

// Wave-SoA lossless BF16 chunk codec (~12.125 bits/value, 0 bit loss on all 65536 patterns).
// 8 adjacent lanes (64 BF16 values) share a 1-byte base exponent; each value stores
// [sign(1) | mantissa(7) | exp_off(4)] where exp_off==0 is exact +/-0.0 and 1..15 is
// base..base+14. Any group with subnormals, Inf/NaN, or exponent span > 14 sets base=0xFF
// and transmits its 4 dwords raw (3 in packed, 4th in spill).
struct ArcEnc {
  unsigned w[3];
  unsigned base;
};

__device__ __forceinline__ ArcEnc arc_enc_group8(Vec v) {
  const unsigned d[4] = {v[0], v[1], v[2], v[3]};
  unsigned emin = 255u, emax = 0u, bad = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = (d[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
    const unsigned e = (u >> 7) & 0xffu;
    const unsigned m = u & 0x7fu;
    if (e) {
      emin = e < emin ? e : emin;
      emax = e > emax ? e : emax;
    }
    bad |= (unsigned)(e == 0u && m != 0u) | (unsigned)(e == 255u);
  }
  {
    const unsigned a1 = xor_lane1(emin), b1 = xor_lane1(emax), c1 = xor_lane1(bad);
    emin = a1 < emin ? a1 : emin;
    emax = b1 > emax ? b1 : emax;
    bad |= c1;
    const unsigned a2 = xor_lane2(emin), b2 = xor_lane2(emax), c2 = xor_lane2(bad);
    emin = a2 < emin ? a2 : emin;
    emax = b2 > emax ? b2 : emax;
    bad |= c2;
    const unsigned a4 = __shfl_xor(emin, 4, 32);
    const unsigned b4 = __shfl_xor(emax, 4, 32);
    const unsigned c4 = __shfl_xor(bad, 4, 32);
    emin = a4 < emin ? a4 : emin;
    emax = b4 > emax ? b4 : emax;
    bad |= c4;
  }
  ArcEnc r;
  const unsigned base = (emin == 255u) ? 1u : emin;
  r.base = (bad || emax > base + 14u) ? 0xFFu : base;
  if (r.base == 0xFFu) {
    r.w[0] = d[0];
    r.w[1] = d[1];
    r.w[2] = d[2];
    return r;
  }
  unsigned c[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = (d[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
    const unsigned e = (u >> 7) & 0xffu;
    const unsigned m = u & 0x7fu;
    const unsigned sg = u >> 15;
    c[i] = (sg << 11) | (m << 4) | (e ? (e - base + 1u) & 15u : 0u);
  }
  r.w[0] = c[0] | (c[1] << 12) | (c[2] << 24);
  r.w[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
  r.w[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
  return r;
}

__device__ __forceinline__ Vec arc_dec_group8(unsigned w0, unsigned w1,
                                              unsigned w2, unsigned base) {
  unsigned c[8];
  c[0] = w0 & 0xfffu;
  c[1] = (w0 >> 12) & 0xfffu;
  c[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
  c[3] = (w1 >> 4) & 0xfffu;
  c[4] = (w1 >> 16) & 0xfffu;
  c[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
  c[6] = (w2 >> 8) & 0xfffu;
  c[7] = w2 >> 20;
  unsigned u[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned off = c[i] & 15u;
    u[i] = ((c[i] >> 11) << 15) | ((off ? base + off - 1u : 0u) << 7) |
           ((c[i] >> 4) & 0x7fu);
  }
  Vec v;
  v[0] = u[0] | (u[1] << 16);
  v[1] = u[2] | (u[3] << 16);
  v[2] = u[4] | (u[5] << 16);
  v[3] = u[6] | (u[7] << 16);
  return v;
}

struct ArcSlotPtrs {
  Vec* packed_v4;
  Vec* bases_v4;
  unsigned* spill;
};

__device__ __forceinline__ ArcSlotPtrs arc_slot_ptrs(char* slot_base) {
  return ArcSlotPtrs{
      reinterpret_cast<Vec*>(slot_base),
      reinterpret_cast<Vec*>(slot_base + kLargeSlotPackedBytes),
      reinterpret_cast<unsigned*>(slot_base + kLargeSlotSpillOff),
  };
}

__device__ __forceinline__ char* large_slot_addr(char* scratch_base, unsigned b,
                                                 unsigned slot) {
  return scratch_base +
         ((size_t)b * kLargeRingDepth + (size_t)slot) * kLargeSlotBytes;
}

__device__ __forceinline__ unsigned pack_wave_bases(unsigned base) {
  const unsigned b0 = __shfl(base, 0, 32);
  const unsigned b1 = __shfl(base, 8, 32);
  const unsigned b2 = __shfl(base, 16, 32);
  const unsigned b3 = __shfl(base, 24, 32);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Write one 4-pass quad-stripe (128 Vec = 2 KiB -> 3 x 512B coalesced 128-bit stores + 16B bases).
template <int NT, bool NTStore>
__device__ __forceinline__ unsigned arc_soa4_put(
    const ArcSlotPtrs& dst, const Vec* __restrict__ in_tile, unsigned t_len,
    unsigned q) {
  constexpr unsigned kNW = NT / 32;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5;
  const unsigned off0 = tid + q * (4u * NT);
  if (off0 >= t_len) return 0u;

  const unsigned qw = q * kNW + wave;
  const unsigned q_vec_base = qw * 96u;  // 3 * 32 Vecs per wave per quad-group
  unsigned h = 0u;

  Vec pk0, pk1, pk2, bw_vec;

  // Pass 0
  {
    const Vec v0 = in_tile[off0];
    const ArcEnc e0 = arc_enc_group8(v0);
    pk0[0] = e0.w[0];
    pk0[1] = e0.w[1];
    pk0[2] = e0.w[2];
    bw_vec[0] = pack_wave_bases(e0.base);
    if (e0.base == 0xFFu) {
      store_u32<NTStore>(dst.spill + off0, v0[3]);
      h += archk_mix(v0[3], kLargeChkSpillTag + off0);
    }
  }
  // Pass 1
  {
    const unsigned o1 = off0 + NT;
    const Vec v1 = (o1 < t_len) ? in_tile[o1] : Vec{};
    const ArcEnc e1 = arc_enc_group8(v1);
    pk0[3] = e1.w[0];
    store_vec<NTStore>(dst.packed_v4 + q_vec_base + lane, pk0);
    h += archk_vec(pk0, (q_vec_base + lane) * 4u);
    pk1[0] = e1.w[1];
    pk1[1] = e1.w[2];
    bw_vec[1] = pack_wave_bases(e1.base);
    if (e1.base == 0xFFu) {
      store_u32<NTStore>(dst.spill + o1, v1[3]);
      h += archk_mix(v1[3], kLargeChkSpillTag + o1);
    }
  }
  // Pass 2
  {
    const unsigned o2 = off0 + 2u * NT;
    const Vec v2 = (o2 < t_len) ? in_tile[o2] : Vec{};
    const ArcEnc e2 = arc_enc_group8(v2);
    pk1[2] = e2.w[0];
    pk1[3] = e2.w[1];
    store_vec<NTStore>(dst.packed_v4 + q_vec_base + 32u + lane, pk1);
    h += archk_vec(pk1, (q_vec_base + 32u + lane) * 4u);
    pk2[0] = e2.w[2];
    bw_vec[2] = pack_wave_bases(e2.base);
    if (e2.base == 0xFFu) {
      store_u32<NTStore>(dst.spill + o2, v2[3]);
      h += archk_mix(v2[3], kLargeChkSpillTag + o2);
    }
  }
  // Pass 3
  {
    const unsigned o3 = off0 + 3u * NT;
    const Vec v3 = (o3 < t_len) ? in_tile[o3] : Vec{};
    const ArcEnc e3 = arc_enc_group8(v3);
    pk2[1] = e3.w[0];
    pk2[2] = e3.w[1];
    pk2[3] = e3.w[2];
    store_vec<NTStore>(dst.packed_v4 + q_vec_base + 64u + lane, pk2);
    h += archk_vec(pk2, (q_vec_base + 64u + lane) * 4u);
    bw_vec[3] = pack_wave_bases(e3.base);
    if (e3.base == 0xFFu) {
      store_u32<NTStore>(dst.spill + o3, v3[3]);
      h += archk_mix(v3[3], kLargeChkSpillTag + o3);
    }
  }

  if (lane == 0u) {
    store_vec<NTStore>(dst.bases_v4 + qw, bw_vec);
    h += archk_vec(bw_vec, kLargeChkBaseTag + qw * 4u);
  }
  return h;
}

// Single-pass 128-bit coalesced checksum + decode of one 4-pass quad-stripe.
template <int NT>
__device__ __forceinline__ void arc_soa4_sum_get(
    const ArcSlotPtrs& src, unsigned t_len, unsigned q, unsigned& hh,
    Vec& out0, Vec& out1, Vec& out2, Vec& out3) {
  constexpr unsigned kNW = NT / 32;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5;
  const unsigned off0 = tid + q * (4u * NT);
  if (off0 >= t_len) return;

  const unsigned qw = q * kNW + wave;
  const unsigned q_vec_base = qw * 96u;

  // Issue all 4 128-bit loads in flight together (non-volatile; cache inv on retry).
  const Vec bw_vec = src.bases_v4[qw];
  const Vec pk0 = src.packed_v4[q_vec_base + lane];
  const Vec pk1 = src.packed_v4[q_vec_base + 32u + lane];
  const Vec pk2 = src.packed_v4[q_vec_base + 64u + lane];

  if (lane == 0u) hh += archk_vec(bw_vec, kLargeChkBaseTag + qw * 4u);
  hh += archk_vec(pk0, (q_vec_base + lane) * 4u) +
        archk_vec(pk1, (q_vec_base + 32u + lane) * 4u) +
        archk_vec(pk2, (q_vec_base + 64u + lane) * 4u);

  const unsigned grp_shift = (lane >> 3) * 8u;
  const unsigned base0 = (bw_vec[0] >> grp_shift) & 0xffu;
  const unsigned base1 = (bw_vec[1] >> grp_shift) & 0xffu;
  const unsigned base2 = (bw_vec[2] >> grp_shift) & 0xffu;
  const unsigned base3 = (bw_vec[3] >> grp_shift) & 0xffu;

  if (base0 == 0xFFu) {
    const unsigned sp = src.spill[off0];
    hh += archk_mix(sp, kLargeChkSpillTag + off0);
    out0 = Vec{pk0[0], pk0[1], pk0[2], sp};
  } else {
    out0 = arc_dec_group8(pk0[0], pk0[1], pk0[2], base0);
  }
  if (base1 == 0xFFu) {
    const unsigned o1 = off0 + NT;
    const unsigned sp = src.spill[o1];
    hh += archk_mix(sp, kLargeChkSpillTag + o1);
    out1 = Vec{pk0[3], pk1[0], pk1[1], sp};
  } else {
    out1 = arc_dec_group8(pk0[3], pk1[0], pk1[1], base1);
  }
  if (base2 == 0xFFu) {
    const unsigned o2 = off0 + 2u * NT;
    const unsigned sp = src.spill[o2];
    hh += archk_mix(sp, kLargeChkSpillTag + o2);
    out2 = Vec{pk1[2], pk1[3], pk2[0], sp};
  } else {
    out2 = arc_dec_group8(pk1[2], pk1[3], pk2[0], base2);
  }
  if (base3 == 0xFFu) {
    const unsigned o3 = off0 + 3u * NT;
    const unsigned sp = src.spill[o3];
    hh += archk_mix(sp, kLargeChkSpillTag + o3);
    out3 = Vec{pk2[1], pk2[2], pk2[3], sp};
  } else {
    out3 = arc_dec_group8(pk2[1], pk2[2], pk2[3], base3);
  }
}

// ----------------------------------------------------------------------------
// Kernel 1: Pipelined 1-shot P2P Push (plain or ARC-coded, NTStore option)
// ----------------------------------------------------------------------------
template <int NT, int TileN16, bool Coded, bool NTStore>
__global__ __launch_bounds__(NT) void large_p2p_push_kernel(
    Vec* __restrict__ out, const Vec* __restrict__ in, unsigned n16,
    char* __restrict__ my_scratch, char* __restrict__ peer_scratch,
    LargeBlockFlags* __restrict__ my_flags,
    LargeBlockFlags* __restrict__ peer_flags,
    unsigned* __restrict__ peer_wake, unsigned* __restrict__ local_seq,
    int rank) {
  static_assert(TileN16 % NT == 0, "TileN16 must be a multiple of NT");
  static_assert(NT % 32 == 0, "NT must be a multiple of 32");
  constexpr int kPasses = TileN16 / NT;
  constexpr unsigned kNW = NT / 32;

  const unsigned b = blockIdx.x;
  const unsigned nb = gridDim.x;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5;

  // Wake peer PCIe link as early as possible.
  if (tid == 0u && b == 0u)
    __hip_atomic_store(peer_wake, 1u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);

  unsigned start, end;
  if constexpr (Coded) {
    const unsigned total_waves = n16 >> 5;
    const unsigned waves_per_blk = (total_waves + nb - 1u) / nb;
    start = b * waves_per_blk * 32u;
    if (start >= n16) return;
    end = start + waves_per_blk * 32u;
    if (end > n16) end = n16;
  } else {
    const unsigned per_blk = (n16 + nb - 1u) / nb;
    start = b * per_blk;
    if (start >= n16) return;
    end = start + per_blk;
    if (end > n16) end = n16;
  }

  const unsigned blk_words = end - start;
  const unsigned num_tiles = (blk_words + TileN16 - 1u) / TileN16;

  __shared__ unsigned s_seq0;
  __shared__ unsigned s_ck_put[2][kNW];
  __shared__ unsigned s_ck_chk[kNW];
  __shared__ unsigned s_ck_ok;

  if (tid == 0u) s_seq0 = atomicAdd(&local_seq[b], num_tiles);
  lds_barrier();
  const unsigned seq0 = s_seq0;

#pragma nounroll
  for (unsigned step = 0u; step <= num_tiles; ++step) {
    // ---- Stage A: Push tile `step` to peer's ring slot ----
    if (step < num_tiles) {
      const unsigned j = step;
      const unsigned seq = seq0 + 1u + j;
      const unsigned slot = seq & (kLargeRingDepth - 1u);
      const unsigned t_start = start + j * TileN16;
      const unsigned t_end =
          (t_start + TileN16 < end) ? (t_start + TileN16) : end;
      const unsigned t_len = t_end - t_start;

      // Credit check: ensure peer finished reading this ring slot.
      if (tid == 0u) {
        const unsigned need = seq - kLargeRingDepth;
        unsigned long long spins = 0ULL;
        while (seq_behind(__hip_atomic_load(&my_flags[b].done_seq,
                                            __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_SYSTEM),
                          need)) {
          if (++spins > kLargeSpinMax) __builtin_trap();
          __builtin_amdgcn_s_sleep(1);
        }
      }
      lds_barrier();

      char* const dst_raw = large_slot_addr(peer_scratch, b, slot);
      unsigned hck = 0u;
      if constexpr (Coded) {
        const ArcSlotPtrs dst = arc_slot_ptrs(dst_raw);
#pragma nounroll
        for (unsigned q = 0u; q < 2u; ++q) {
          hck += arc_soa4_put<NT, NTStore>(dst, in + t_start, t_len, q);
        }
      } else {
        Vec* const dst = reinterpret_cast<Vec*>(dst_raw);
#pragma unroll 4
        for (int p = 0; p < kPasses; ++p) {
          const unsigned off = tid + (unsigned)(p * NT);
          if (off < t_len) {
            const Vec v = in[t_start + off];
            store_vec<NTStore>(dst + off, v);
            hck += archk_vec(v, off * 4u);
          }
        }
      }

      hck = wave_sum_u32(hck);
      if (lane == 0u) s_ck_put[j & 1u][wave] = hck;
      // Drain every wave's global stores before publishing ready_seq.
      asm volatile("s_wait_storecnt 0" ::: "memory");
      lds_barrier();

      if (tid == 0u) {
        unsigned total = 0u;
#pragma unroll
        for (unsigned w = 0u; w < kNW; ++w) total += s_ck_put[j & 1u][w];
        __hip_atomic_store(&peer_flags[b].chk[slot],
                           total + seq * kLargeChkSalt, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&peer_flags[b].ready_seq, seq, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }

    // ---- Stage B: Wait + verify + register-cache + ack + reduce tile `step - 1` ----
    if (step > 0u) {
      const unsigned j = step - 1u;
      const unsigned seq = seq0 + 1u + j;
      const unsigned slot = seq & (kLargeRingDepth - 1u);
      const unsigned t_start = start + j * TileN16;
      const unsigned t_end =
          (t_start + TileN16 < end) ? (t_start + TileN16) : end;
      const unsigned t_len = t_end - t_start;

      if (tid == 0u) {
        unsigned long long spins = 0ULL;
        while (seq_behind(__hip_atomic_load(&my_flags[b].ready_seq,
                                            __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_SYSTEM),
                          seq)) {
          if (++spins > kLargeSpinMax) __builtin_trap();
          __builtin_amdgcn_s_sleep(1);
        }
      }
      lds_barrier();

      char* const src_raw = large_slot_addr(my_scratch, b, slot);
      static_assert(kPasses == 8, "Scalarized register cache expects kPasses == 8");
      Vec pv0{}, pv1{}, pv2{}, pv3{}, pv4{}, pv5{}, pv6{}, pv7{};
      const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ULL;

      for (;;) {
        asm volatile("" ::: "memory");
        const unsigned want =
            (tid == 0u) ? __hip_atomic_load(&my_flags[b].chk[slot],
                                            __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0u;
        unsigned h = 0u;
        if constexpr (Coded) {
          const ArcSlotPtrs src = arc_slot_ptrs(src_raw);
          arc_soa4_sum_get<NT>(src, t_len, 0u, h, pv0, pv1, pv2, pv3);
          arc_soa4_sum_get<NT>(src, t_len, 1u, h, pv4, pv5, pv6, pv7);
        } else {
          const Vec* const src = reinterpret_cast<const Vec*>(src_raw);
#pragma nounroll
          for (int p = 0; p < kPasses; ++p) {
            const unsigned off = tid + (unsigned)(p * NT);
            if (off < t_len) {
              const Vec pv = src[off];
              h += archk_vec(pv, off * 4u);
              if (p == 0) pv0 = pv;
              else if (p == 1) pv1 = pv;
              else if (p == 2) pv2 = pv;
              else if (p == 3) pv3 = pv;
              else if (p == 4) pv4 = pv;
              else if (p == 5) pv5 = pv;
              else if (p == 6) pv6 = pv;
              else pv7 = pv;
            }
          }
        }

        h = wave_sum_u32(h);
        if (lane == 0u) s_ck_chk[wave] = h;
        lds_barrier();

        if (tid == 0u) {
          unsigned total = 0u;
#pragma unroll
          for (unsigned w = 0u; w < kNW; ++w) total += s_ck_chk[w];
          const bool ok = (total + seq * kLargeChkSalt) == want;
          if (!ok && (wall_clock64() - t0) > kLargeChkDeadline) {
            printf("RDNA large AR chk timeout rank %d blk %u seq %u\n", rank, b,
                   seq);
            __builtin_trap();
          }
          s_ck_ok = ok ? 1u : 0u;
        }
        lds_barrier();
        if (s_ck_ok) break;
        lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
      }

      // All peer bytes of `slot` are now in VGPRs (`pv0..pv7`) across all waves;
      // release the ring slot back to the peer before local reduce+store.
      if (tid == 0u) {
        __hip_atomic_store(&peer_flags[b].done_seq, seq, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
      }

#pragma nounroll
      for (int p = 0; p < kPasses; ++p) {
        const unsigned off = tid + (unsigned)(p * NT);
        if (off < t_len) {
          const Vec loc = in[t_start + off];
          const Vec pv = (p == 0) ? pv0 : (p == 1) ? pv1 : (p == 2) ? pv2
                       : (p == 3) ? pv3 : (p == 4) ? pv4 : (p == 5) ? pv5
                       : (p == 6) ? pv6 : pv7;
          out[t_start + off] = rank ? sum(pv, loc) : sum(loc, pv);
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Kernel 2: Pipelined 1-shot P2P Pull (plain or ARC-coded)
// Local rank stages tile into its own IPC slot; peer pulls over PCIe P2P.
// ----------------------------------------------------------------------------
template <int NT, int TileN16, bool Coded>
__global__ __launch_bounds__(NT) void large_p2p_pull_kernel(
    Vec* __restrict__ out, const Vec* __restrict__ in, unsigned n16,
    char* __restrict__ my_scratch, char* __restrict__ peer_scratch,
    LargeBlockFlags* __restrict__ my_flags,
    LargeBlockFlags* __restrict__ peer_flags,
    unsigned* __restrict__ peer_wake, unsigned* __restrict__ local_seq,
    int rank) {
  static_assert(TileN16 % NT == 0, "TileN16 must be a multiple of NT");
  static_assert(NT % 32 == 0, "NT must be a multiple of 32");
  constexpr int kPasses = TileN16 / NT;
  constexpr unsigned kNW = NT / 32;

  const unsigned b = blockIdx.x;
  const unsigned nb = gridDim.x;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5;

  if (tid == 0u && b == 0u)
    __hip_atomic_store(peer_wake, 1u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);

  unsigned start, end;
  if constexpr (Coded) {
    const unsigned total_waves = n16 >> 5;
    const unsigned waves_per_blk = (total_waves + nb - 1u) / nb;
    start = b * waves_per_blk * 32u;
    if (start >= n16) return;
    end = start + waves_per_blk * 32u;
    if (end > n16) end = n16;
  } else {
    const unsigned per_blk = (n16 + nb - 1u) / nb;
    start = b * per_blk;
    if (start >= n16) return;
    end = start + per_blk;
    if (end > n16) end = n16;
  }

  const unsigned blk_words = end - start;
  const unsigned num_tiles = (blk_words + TileN16 - 1u) / TileN16;

  __shared__ unsigned s_seq0;
  __shared__ unsigned s_ck_put[2][kNW];
  __shared__ unsigned s_ck_chk[kNW];
  __shared__ unsigned s_ck_ok;

  if (tid == 0u) s_seq0 = atomicAdd(&local_seq[b], num_tiles);
  lds_barrier();
  const unsigned seq0 = s_seq0;

#pragma nounroll
  for (unsigned step = 0u; step <= num_tiles; ++step) {
    // ---- Stage A: Stage tile `step` into LOCAL my_scratch ----
    if (step < num_tiles) {
      const unsigned j = step;
      const unsigned seq = seq0 + 1u + j;
      const unsigned slot = seq & (kLargeRingDepth - 1u);
      const unsigned t_start = start + j * TileN16;
      const unsigned t_end =
          (t_start + TileN16 < end) ? (t_start + TileN16) : end;
      const unsigned t_len = t_end - t_start;

      // Credit check: ensure peer finished pulling from our ring slot.
      if (tid == 0u) {
        const unsigned need = seq - kLargeRingDepth;
        unsigned long long spins = 0ULL;
        while (seq_behind(__hip_atomic_load(&my_flags[b].done_seq,
                                            __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_SYSTEM),
                          need)) {
          if (++spins > kLargeSpinMax) __builtin_trap();
          __builtin_amdgcn_s_sleep(1);
        }
      }
      lds_barrier();

      char* const dst_raw = large_slot_addr(my_scratch, b, slot);
      unsigned hck = 0u;
      if constexpr (Coded) {
        const ArcSlotPtrs dst = arc_slot_ptrs(dst_raw);
#pragma nounroll
        for (unsigned q = 0u; q < 2u; ++q) {
          hck += arc_soa4_put<NT, false>(dst, in + t_start, t_len, q);
        }
      } else {
        Vec* const dst = reinterpret_cast<Vec*>(dst_raw);
#pragma unroll 4
        for (int p = 0; p < kPasses; ++p) {
          const unsigned off = tid + (unsigned)(p * NT);
          if (off < t_len) {
            const Vec v = in[t_start + off];
            dst[off] = v;
            hck += archk_vec(v, off * 4u);
          }
        }
      }

      hck = wave_sum_u32(hck);
      if (lane == 0u) s_ck_put[j & 1u][wave] = hck;
      asm volatile("s_wait_storecnt 0" ::: "memory");
      lds_barrier();

      if (tid == 0u) {
        unsigned total = 0u;
#pragma unroll
        for (unsigned w = 0u; w < kNW; ++w) total += s_ck_put[j & 1u][w];
        __hip_atomic_store(&peer_flags[b].chk[slot],
                           total + seq * kLargeChkSalt, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&peer_flags[b].ready_seq, seq, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }

    // ---- Stage B: Pull tile `step - 1` from PEER peer_scratch + reduce ----
    if (step > 0u) {
      const unsigned j = step - 1u;
      const unsigned seq = seq0 + 1u + j;
      const unsigned slot = seq & (kLargeRingDepth - 1u);
      const unsigned t_start = start + j * TileN16;
      const unsigned t_end =
          (t_start + TileN16 < end) ? (t_start + TileN16) : end;
      const unsigned t_len = t_end - t_start;

      if (tid == 0u) {
        unsigned long long spins = 0ULL;
        while (seq_behind(__hip_atomic_load(&my_flags[b].ready_seq,
                                            __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_SYSTEM),
                          seq)) {
          if (++spins > kLargeSpinMax) __builtin_trap();
          __builtin_amdgcn_s_sleep(1);
        }
      }
      lds_barrier();

      char* const src_raw = large_slot_addr(peer_scratch, b, slot);
      static_assert(kPasses == 8, "Scalarized register cache expects kPasses == 8");
      Vec pv0{}, pv1{}, pv2{}, pv3{}, pv4{}, pv5{}, pv6{}, pv7{};
      const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ULL;

      for (;;) {
        asm volatile("" ::: "memory");
        const unsigned want =
            (tid == 0u) ? __hip_atomic_load(&my_flags[b].chk[slot],
                                            __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0u;
        unsigned h = 0u;
        if constexpr (Coded) {
          const ArcSlotPtrs src = arc_slot_ptrs(src_raw);
          arc_soa4_sum_get<NT>(src, t_len, 0u, h, pv0, pv1, pv2, pv3);
          arc_soa4_sum_get<NT>(src, t_len, 1u, h, pv4, pv5, pv6, pv7);
        } else {
          const Vec* const src = reinterpret_cast<const Vec*>(src_raw);
#pragma nounroll
          for (int p = 0; p < kPasses; ++p) {
            const unsigned off = tid + (unsigned)(p * NT);
            if (off < t_len) {
              const Vec pv = src[off];
              h += archk_vec(pv, off * 4u);
              if (p == 0) pv0 = pv;
              else if (p == 1) pv1 = pv;
              else if (p == 2) pv2 = pv;
              else if (p == 3) pv3 = pv;
              else if (p == 4) pv4 = pv;
              else if (p == 5) pv5 = pv;
              else if (p == 6) pv6 = pv;
              else pv7 = pv;
            }
          }
        }

        h = wave_sum_u32(h);
        if (lane == 0u) s_ck_chk[wave] = h;
        lds_barrier();

        if (tid == 0u) {
          unsigned total = 0u;
#pragma unroll
          for (unsigned w = 0u; w < kNW; ++w) total += s_ck_chk[w];
          const bool ok = (total + seq * kLargeChkSalt) == want;
          if (!ok && (wall_clock64() - t0) > kLargeChkDeadline) {
            printf("RDNA large pull AR chk timeout rank %d blk %u seq %u\n",
                   rank, b, seq);
            __builtin_trap();
          }
          s_ck_ok = ok ? 1u : 0u;
        }
        lds_barrier();
        if (s_ck_ok) break;
        lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
      }

      if (tid == 0u) {
        __hip_atomic_store(&peer_flags[b].done_seq, seq, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
      }

#pragma nounroll
      for (int p = 0; p < kPasses; ++p) {
        const unsigned off = tid + (unsigned)(p * NT);
        if (off < t_len) {
          const Vec loc = in[t_start + off];
          const Vec pv = (p == 0) ? pv0 : (p == 1) ? pv1 : (p == 2) ? pv2
                       : (p == 3) ? pv3 : (p == 4) ? pv4 : (p == 5) ? pv5
                       : (p == 6) ? pv6 : pv7;
          out[t_start + off] = rank ? sum(pv, loc) : sum(loc, pv);
        }
      }
    }
  }
}

extern "C" unsigned long long large_scratch_bytes(unsigned max_blocks) {
  if (max_blocks < 1u) max_blocks = 1u;
  if (max_blocks > kLargeMaxBlocks) max_blocks = kLargeMaxBlocks;
  return (unsigned long long)max_blocks * kLargeRingDepth * kLargeSlotBytes;
}

extern "C" unsigned long long large_flags_bytes(unsigned max_blocks) {
  if (max_blocks < 1u) max_blocks = 1u;
  if (max_blocks > kLargeMaxBlocks) max_blocks = kLargeMaxBlocks;
  // The first cache line holds the PCIe link wake word.
  return (unsigned long long)(max_blocks + 1u) * sizeof(LargeBlockFlags);
}

static_assert(sizeof(hipIpcMemHandle_t) == 64, "hipIpcMemHandle_t != 64B");

extern "C" int ipc_alloc(unsigned long long bytes, int finegrained, void** ptr,
                         void* handle64) {
  *ptr = nullptr;
  // ROCm IPC allocations should be page-aligned (4 KiB).
  size_t alloc_bytes = ((size_t)bytes + 4095u) & ~size_t(4095u);
  unsigned flags =
      finegrained ? hipDeviceMallocFinegrained : hipDeviceMallocUncached;
  hipError_t err = hipExtMallocWithFlags(ptr, alloc_bytes, flags);
  if (err != hipSuccess) return (int)err;
  err = hipMemset(*ptr, 0, alloc_bytes);
  if (err != hipSuccess) {
    (void)hipFree(*ptr);
    *ptr = nullptr;
    return (int)err;
  }
  err = hipDeviceSynchronize();
  if (err != hipSuccess) {
    (void)hipFree(*ptr);
    *ptr = nullptr;
    return (int)err;
  }
  err = hipIpcGetMemHandle(reinterpret_cast<hipIpcMemHandle_t*>(handle64),
                           *ptr);
  if (err != hipSuccess) {
    (void)hipFree(*ptr);
    *ptr = nullptr;
    return (int)err;
  }
  return 0;
}

extern "C" int ipc_open(const void* handle64, int peer_dev, void** ptr) {
  *ptr = nullptr;
  if (peer_dev >= 0) {
    hipError_t pe = hipDeviceEnablePeerAccess(peer_dev, 0);
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
      return (int)pe;
    }
    if (pe == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
  }
  hipError_t err = hipIpcOpenMemHandle(
      ptr, *reinterpret_cast<const hipIpcMemHandle_t*>(handle64),
      hipIpcMemLazyEnablePeerAccess);
  return (int)err;
}

extern "C" int ipc_close(void* ptr) {
  return ptr ? (int)hipIpcCloseMemHandle(ptr) : 0;
}

extern "C" int ipc_free(void* ptr) { return ptr ? (int)hipFree(ptr) : 0; }

// mode:
//   1 = coded_push
//   2 = plain_push
//   3 = plain_push_nt
//   4 = coded_push_nt (default when enabled)
//   5 = plain_pull
//   6 = coded_pull
// tile_kb: 32 (TileN16=2048, NT=256) or 64 (TileN16=4096, NT=512)
extern "C" void launch_large(Vec* out, const Vec* in, unsigned n16,
                             char* my_scratch, char* peer_scratch,
                             LargeBlockFlags* my_flags,
                             LargeBlockFlags* peer_flags,
                             unsigned* local_seq, int rank, int mode,
                             unsigned max_blocks, int tile_kb,
                             hipStream_t stream) {
  if (n16 == 0u) return;
  if (max_blocks < 1u) max_blocks = 1u;
  if (max_blocks > kLargeMaxBlocks) max_blocks = kLargeMaxBlocks;

  // Automatic fallback to plain if n16 is not a multiple of 32 words (512 B).
  if ((n16 & 31u) != 0u) {
    if (mode == 1) mode = 2;
    else if (mode == 4) mode = 3;
    else if (mode == 6) mode = 5;
  }

  const unsigned tile_n16 = (tile_kb == 32) ? 2048u : 4096u;
  unsigned nb = (n16 + tile_n16 - 1u) / tile_n16;
  if (nb < 4u) nb = 4u;
  if (nb > max_blocks) nb = max_blocks;
  if (mode == 1 || mode == 4 || mode == 6) {
    const unsigned waves = n16 >> 5;
    if (nb > waves) nb = waves;
  } else {
    if (nb > n16) nb = n16;
  }
  if (nb < 1u) nb = 1u;

  // Wake word occupies cache line 0; per-block flags occupy [1 .. max_blocks].
  unsigned* peer_wake = reinterpret_cast<unsigned*>(peer_flags);
  LargeBlockFlags* my_blk_flags = my_flags + 1;
  LargeBlockFlags* peer_blk_flags = peer_flags + 1;

#define LAUNCH_PUSH(NT_, TN_, CODED_, NTS_)                                   \
  large_p2p_push_kernel<NT_, TN_, CODED_, NTS_><<<nb, NT_, 0, stream>>>(      \
      out, in, n16, my_scratch, peer_scratch, my_blk_flags, peer_blk_flags,   \
      peer_wake, local_seq, rank)
#define LAUNCH_PULL(NT_, TN_, CODED_)                                         \
  large_p2p_pull_kernel<NT_, TN_, CODED_><<<nb, NT_, 0, stream>>>(            \
      out, in, n16, my_scratch, peer_scratch, my_blk_flags, peer_blk_flags,   \
      peer_wake, local_seq, rank)

  if (tile_kb == 32) {
    switch (mode) {
      case 1: LAUNCH_PUSH(256, 2048, true, false); break;
      case 2: LAUNCH_PUSH(256, 2048, false, false); break;
      case 3: LAUNCH_PUSH(256, 2048, false, true); break;
      case 4: LAUNCH_PUSH(256, 2048, true, true); break;
      case 5: LAUNCH_PULL(256, 2048, false); break;
      case 6: LAUNCH_PULL(256, 2048, true); break;
      default: LAUNCH_PUSH(256, 2048, true, false); break;
    }
  } else {
    switch (mode) {
      case 1: LAUNCH_PUSH(512, 4096, true, false); break;
      case 2: LAUNCH_PUSH(512, 4096, false, false); break;
      case 3: LAUNCH_PUSH(512, 4096, false, true); break;
      case 4: LAUNCH_PUSH(512, 4096, true, true); break;
      case 5: LAUNCH_PULL(512, 4096, false); break;
      case 6: LAUNCH_PULL(512, 4096, true); break;
      default: LAUNCH_PUSH(512, 4096, true, false); break;
    }
  }

#undef LAUNCH_PUSH
#undef LAUNCH_PULL
}
#endif  // VLLM_RDNA_AR_LARGE
