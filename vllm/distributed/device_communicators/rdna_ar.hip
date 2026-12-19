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
