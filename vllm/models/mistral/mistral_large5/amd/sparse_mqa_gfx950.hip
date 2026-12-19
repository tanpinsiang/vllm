// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// CDNA4 sparse MQA. Dequantize scaled E4M3 to BF16 in registers,
// accumulate the online softmax and merge splits in FP32.

#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <c10/core/DeviceGuard.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

namespace {

using bf16 = __bf16;
using bf16x2 = __bf16 __attribute__((ext_vector_type(2)));
using bf16x4 = __bf16 __attribute__((ext_vector_type(4)));
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using float4_v = float __attribute__((ext_vector_type(4)));

constexpr int HEAD_SIZE = 256;
constexpr int FP8_ROW_BYTES = 528;
constexpr float LOG2E_F = 1.44269504088896340736f;
constexpr float LOGE2_F = 0.69314718055994530942f;

__device__ __forceinline__ bf16x8 cvt_8fp8_to_bf16x8(uint32_t lo, uint32_t hi,
                                                     float scale) {
  bf16x2 p0 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(lo, scale, false);
  bf16x2 p1 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(lo, scale, true);
  bf16x2 p2 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(hi, scale, false);
  bf16x2 p3 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(hi, scale, true);
  bf16x8 out = {p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]};
  return out;
}

__device__ __forceinline__ void ds_read_tr16_quad_sync(
    uint32_t off0_a, uint32_t off1_a, uint32_t off0_b, uint32_t off1_b,
    bf16x8& out_a, bf16x8& out_b) {
  uint64_t lo_a, hi_a, lo_b, hi_b;
  asm volatile(
      "ds_read_b64_tr_b16 %0, %4\n\t"
      "ds_read_b64_tr_b16 %1, %5\n\t"
      "ds_read_b64_tr_b16 %2, %6\n\t"
      "ds_read_b64_tr_b16 %3, %7\n\t"
      "s_waitcnt lgkmcnt(0)\n\t"
      : "=&v"(lo_a), "=&v"(hi_a), "=&v"(lo_b), "=&v"(hi_b)
      : "v"(off0_a), "v"(off1_a), "v"(off0_b), "v"(off1_b)
      : "memory");
  union {
    uint64_t u[2];
    bf16x8 b;
  } ua, ub;
  ua.u[0] = lo_a;
  ua.u[1] = hi_a;
  out_a = ua.b;
  ub.u[0] = lo_b;
  ub.u[1] = hi_b;
  out_b = ub.b;
}

__device__ __forceinline__ void lds_wait_0() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

__device__ __forceinline__ float warp16_max(float v) {
  v = fmaxf(v, __shfl_xor(v, 8, 16));
  v = fmaxf(v, __shfl_xor(v, 4, 16));
  v = fmaxf(v, __shfl_xor(v, 2, 16));
  v = fmaxf(v, __shfl_xor(v, 1, 16));
  return v;
}

__device__ __forceinline__ float warp16_sum(float v) {
  v += __shfl_xor(v, 8, 16);
  v += __shfl_xor(v, 4, 16);
  v += __shfl_xor(v, 2, 16);
  v += __shfl_xor(v, 1, 16);
  return v;
}

constexpr int WAVE_V_BF16 = 32 * 128;  // 8192 B
constexpr int P_STRIDE = 40;           // 80 B (16B aligned)
constexpr int WAVE_LDS_BYTES = 9472;   // 8192 + 1280 B

// Each wave handles a consecutive 32-key block in the split.
template <int WARPS, bool IS_TP2>
__global__ __launch_bounds__(WARPS * 64) void sparse_mqa_fp8_full_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kv,
    const int32_t* __restrict__ indices, const int32_t* __restrict__ counts,
    bf16* __restrict__ out, float* __restrict__ max_out,
    float* __restrict__ lse_out, float* __restrict__ mid_acc,
    float* __restrict__ mid_max, float* __restrict__ mid_lse,
    int64_t q_token_stride, int64_t q_head_stride, int64_t kv_row_stride,
    int64_t idx_token_stride, int64_t out_token_stride, int64_t out_head_stride,
    int64_t num_rows, int num_tokens, int num_heads, int topk, int num_splits,
    float scale_log2, int xcd_group_size) {
  extern __shared__ uint8_t smem_raw[];

  int token, split;
  if (xcd_group_size > 0) {
    int wg_id = blockIdx.x;
    int xcd = wg_id & 7;
    int local_wg = wg_id >> 3;
    int split_per_group = xcd_group_size * num_splits;
    int g_local = local_wg / split_per_group;
    int rem = local_wg - g_local * split_per_group;
    int g = g_local * 8 + xcd;
    split = rem / xcd_group_size;
    int t_in_g = rem - split * xcd_group_size;
    token = g * xcd_group_size + t_in_g;
    if (token >= num_tokens) return;
  } else {
    split = blockIdx.x;
    token = blockIdx.y;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane = tid & 63;
  const int col = lane & 15;
  const int grp = lane >> 4;

  const uint32_t wave_lds_base = (uint32_t)(warp_id * WAVE_LDS_BYTES);
  bf16* lds_V = reinterpret_cast<bf16*>(smem_raw + wave_lds_base);
  bf16* lds_P = reinterpret_cast<bf16*>(smem_raw + wave_lds_base +
                                        WAVE_V_BF16 * sizeof(bf16));

  int chunk = ((topk + 32 * num_splits - 1) / (32 * num_splits)) * 32;
  int lo = split * chunk;
  int hi = min(lo + chunk, min(topk, counts[token]));
  float prev[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float* maxima = reinterpret_cast<float*>(smem_raw + WARPS * WAVE_LDS_BYTES);
  int phase = 0;

  bf16x8 q_reg[8];
  if (col < num_heads) {
    const bf16* q_row_ptr =
        q + (int64_t)token * q_token_stride + (int64_t)col * q_head_stride;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const bf16* p = q_row_ptr + l * 64 + grp * 16;
      uint4 v0 = *reinterpret_cast<const uint4*>(p);
      uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
      q_reg[2 * l + 0] = *reinterpret_cast<const bf16x8*>(&v0);
      q_reg[2 * l + 1] = *reinterpret_cast<const bf16x8*>(&v1);
    }
  } else {
    bf16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = zero8;
  }

  float4_v acc[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = {0.0f, 0.0f, 0.0f, 0.0f};
  float max_logit[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float total_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const int32_t* idx_row = indices + (int64_t)token * idx_token_stride;

  const int tr_r0 = grp * 8 + (col >> 2);
  const int tr_r1 = grp * 8 + 4 + (col >> 2);
  const int tr_c_in_blk = (col & 3) * 4;
  const uint32_t base_r0 =
      wave_lds_base + (uint32_t)((tr_r0 * 128 + tr_c_in_blk) * 2);
  const uint32_t base_r1 =
      wave_lds_base + (uint32_t)((tr_r1 * 128 + tr_c_in_blk) * 2);
  const int xor_r0 = tr_r0 & 7;
  const int xor_r1 = tr_r1 & 7;

  const int r0 = col, r1 = 16 + col;
  const int sw0_a = (grp) ^ (r0 & 7), sw0_b = (4 + grp) ^ (r0 & 7);
  const int sw1_a = (grp) ^ (r1 & 7), sw1_b = (4 + grp) ^ (r1 & 7);

  constexpr int STEP = WARPS * 32;
  int pos = lo + warp_id * 32;
  int32_t next_row0 = (pos + col < hi) ? idx_row[pos + col] : -1;
  int32_t next_row1 = (pos + 16 + col < hi) ? idx_row[pos + 16 + col] : -1;

  for (int base = lo; base < hi; base += STEP, pos += STEP) {
    int32_t row0 = next_row0;
    int32_t row1 = next_row1;
    int next_pos = pos + STEP;
    if (base + STEP < hi) {
      next_row0 = (next_pos + col < hi) ? idx_row[next_pos + col] : -1;
      next_row1 =
          (next_pos + 16 + col < hi) ? idx_row[next_pos + 16 + col] : -1;
    }

    bool valid0 = (row0 >= 0) && ((int64_t)row0 < num_rows);
    bool valid1 = (row1 >= 0) && ((int64_t)row1 < num_rows);
    const uint8_t* ptr0 =
        valid0 ? (kv + (int64_t)row0 * kv_row_stride) : nullptr;
    const uint8_t* ptr1 =
        valid1 ? (kv + (int64_t)row1 * kv_row_stride) : nullptr;

    uint4 k0[4], k1[4], v0[4], v1[4];
    float4 s0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 s1 = {0.0f, 0.0f, 0.0f, 0.0f};

    if (valid0) {
      k0[0] = *reinterpret_cast<const uint4*>(ptr0 + 0 + grp * 16);
      k0[1] = *reinterpret_cast<const uint4*>(ptr0 + 64 + grp * 16);
      k0[2] = *reinterpret_cast<const uint4*>(ptr0 + 128 + grp * 16);
      k0[3] = *reinterpret_cast<const uint4*>(ptr0 + 192 + grp * 16);
      s0 = *reinterpret_cast<const float4*>(ptr0 + 512);
    } else {
      k0[0] = k0[1] = k0[2] = k0[3] = make_uint4(0, 0, 0, 0);
    }
    if (valid1) {
      k1[0] = *reinterpret_cast<const uint4*>(ptr1 + 0 + grp * 16);
      k1[1] = *reinterpret_cast<const uint4*>(ptr1 + 64 + grp * 16);
      k1[2] = *reinterpret_cast<const uint4*>(ptr1 + 128 + grp * 16);
      k1[3] = *reinterpret_cast<const uint4*>(ptr1 + 192 + grp * 16);
      s1 = *reinterpret_cast<const float4*>(ptr1 + 512);
    } else {
      k1[0] = k1[1] = k1[2] = k1[3] = make_uint4(0, 0, 0, 0);
    }
    if (valid0) {
      v0[0] = *reinterpret_cast<const uint4*>(ptr0 + 256 + 0 + grp * 16);
      v0[1] = *reinterpret_cast<const uint4*>(ptr0 + 256 + 64 + grp * 16);
      v0[2] = *reinterpret_cast<const uint4*>(ptr0 + 256 + 128 + grp * 16);
      v0[3] = *reinterpret_cast<const uint4*>(ptr0 + 256 + 192 + grp * 16);
    } else {
      v0[0] = v0[1] = v0[2] = v0[3] = make_uint4(0, 0, 0, 0);
    }
    if (valid1) {
      v1[0] = *reinterpret_cast<const uint4*>(ptr1 + 256 + 0 + grp * 16);
      v1[1] = *reinterpret_cast<const uint4*>(ptr1 + 256 + 64 + grp * 16);
      v1[2] = *reinterpret_cast<const uint4*>(ptr1 + 256 + 128 + grp * 16);
      v1[3] = *reinterpret_cast<const uint4*>(ptr1 + 256 + 192 + grp * 16);
    } else {
      v1[0] = v1[1] = v1[2] = v1[3] = make_uint4(0, 0, 0, 0);
    }

    float4_v logits0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float4_v logits1 = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float sk0 = (l < 2) ? s0.x : s0.y;
      logits0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
          q_reg[2 * l + 0], cvt_8fp8_to_bf16x8(k0[l].x, k0[l].y, sk0), logits0,
          0, 0, 0);
      logits0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
          q_reg[2 * l + 1], cvt_8fp8_to_bf16x8(k0[l].z, k0[l].w, sk0), logits0,
          0, 0, 0);
      float sk1 = (l < 2) ? s1.x : s1.y;
      logits1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
          q_reg[2 * l + 0], cvt_8fp8_to_bf16x8(k1[l].x, k1[l].y, sk1), logits1,
          0, 0, 0);
      logits1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
          q_reg[2 * l + 1], cvt_8fp8_to_bf16x8(k1[l].z, k1[l].w, sk1), logits1,
          0, 0, 0);
    }

    // Use the running maximum through this block when rounding P to
    // BF16, as in sequential online softmax. Alternate buffers so waves
    // can publish the next tile while peers finish reading this one.
    float* tile = maxima + phase;
    phase ^= WARPS * 16;
    if (!IS_TP2 || grp < 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float m = warp16_max(fmaxf(valid0 ? logits0[i] : -INFINITY,
                                   valid1 ? logits1[i] : -INFINITY));
        if (col == 0) tile[warp_id * 16 + grp * 4 + i] = m * scale_log2;
      }
    }
    __syncthreads();
    if (!IS_TP2 || grp < 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int row_h = grp * 4 + i;
        bool h_valid = (row_h < num_heads);
        float l0 = (h_valid && valid0) ? (logits0[i] * scale_log2) : -INFINITY;
        float l1 = (h_valid && valid1) ? (logits1[i] * scale_log2) : -INFINITY;
        float next_max = prev[i];
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
          prev[i] = fmaxf(prev[i], tile[w * 16 + row_h]);
          if (w == warp_id) next_max = prev[i];
        }
        float safe_max = (next_max == -INFINITY) ? 0.0f : next_max;
        float rescale = exp2f(max_logit[i] - safe_max);
        float p0 = (h_valid && valid0) ? exp2f(l0 - safe_max) : 0.0f;
        float p1 = (h_valid && valid1) ? exp2f(l1 - safe_max) : 0.0f;
        total_sum[i] = total_sum[i] * rescale + warp16_sum(p0 + p1);
        max_logit[i] = next_max;
#pragma unroll
        for (int d = 0; d < 16; ++d) acc[d][i] *= rescale;
        lds_P[row_h * P_STRIDE + col] = (bf16)p0;
        lds_P[row_h * P_STRIDE + 16 + col] = (bf16)p1;
      }
    }
    lds_wait_0();
    bf16x8 a_P = (IS_TP2 && col >= 8) ? bf16x8{0, 0, 0, 0, 0, 0, 0, 0}
                                      : *reinterpret_cast<const bf16x8*>(
                                            &lds_P[col * P_STRIDE + grp * 8]);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float sv0 = (half == 0) ? s0.z : s0.w;
      float sv1 = (half == 0) ? s1.z : s1.w;
      *reinterpret_cast<bf16x8*>(&lds_V[r0 * 128 + sw0_a * 16 + 0]) =
          cvt_8fp8_to_bf16x8(v0[2 * half + 0].x, v0[2 * half + 0].y, sv0);
      *reinterpret_cast<bf16x8*>(&lds_V[r0 * 128 + sw0_a * 16 + 8]) =
          cvt_8fp8_to_bf16x8(v0[2 * half + 0].z, v0[2 * half + 0].w, sv0);
      *reinterpret_cast<bf16x8*>(&lds_V[r0 * 128 + sw0_b * 16 + 0]) =
          cvt_8fp8_to_bf16x8(v0[2 * half + 1].x, v0[2 * half + 1].y, sv0);
      *reinterpret_cast<bf16x8*>(&lds_V[r0 * 128 + sw0_b * 16 + 8]) =
          cvt_8fp8_to_bf16x8(v0[2 * half + 1].z, v0[2 * half + 1].w, sv0);
      *reinterpret_cast<bf16x8*>(&lds_V[r1 * 128 + sw1_a * 16 + 0]) =
          cvt_8fp8_to_bf16x8(v1[2 * half + 0].x, v1[2 * half + 0].y, sv1);
      *reinterpret_cast<bf16x8*>(&lds_V[r1 * 128 + sw1_a * 16 + 8]) =
          cvt_8fp8_to_bf16x8(v1[2 * half + 0].z, v1[2 * half + 0].w, sv1);
      *reinterpret_cast<bf16x8*>(&lds_V[r1 * 128 + sw1_b * 16 + 0]) =
          cvt_8fp8_to_bf16x8(v1[2 * half + 1].x, v1[2 * half + 1].y, sv1);
      *reinterpret_cast<bf16x8*>(&lds_V[r1 * 128 + sw1_b * 16 + 8]) =
          cvt_8fp8_to_bf16x8(v1[2 * half + 1].z, v1[2 * half + 1].w, sv1);
      lds_wait_0();

#pragma unroll
      for (int d_blk = 0; d_blk < 8; d_blk += 2) {
        uint32_t off0_a = base_r0 + (uint32_t)(((d_blk + 0) ^ xor_r0) * 32);
        uint32_t off1_a = base_r1 + (uint32_t)(((d_blk + 0) ^ xor_r1) * 32);
        uint32_t off0_b = base_r0 + (uint32_t)(((d_blk + 1) ^ xor_r0) * 32);
        uint32_t off1_b = base_r1 + (uint32_t)(((d_blk + 1) ^ xor_r1) * 32);
        bf16x8 b_Va, b_Vb;
        ds_read_tr16_quad_sync(off0_a, off1_a, off0_b, off1_b, b_Va, b_Vb);
        acc[half * 8 + d_blk + 0] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
            a_P, b_Va, acc[half * 8 + d_blk + 0], 0, 0, 0);
        acc[half * 8 + d_blk + 1] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
            a_P, b_Vb, acc[half * 8 + d_blk + 1], 0, 0, 0);
      }
    }
  }

  constexpr int H_MAX = IS_TP2 ? 8 : 16;
  float* smem_max = reinterpret_cast<float*>(smem_raw);
  float* smem_lse = smem_max + WARPS * 16;
  float* smem_acc = smem_lse + WARPS * 16;

  __syncthreads();
  if (!IS_TP2 || grp < 2) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int h = grp * 4 + i;
      bool nonempty = (total_sum[i] > 0.0f);
      float denom = nonempty ? total_sum[i] : 1.0f;
      float inv_denom = 1.0f / denom;
      float* dst_s = &smem_acc[(warp_id * H_MAX + h) * HEAD_SIZE];
#pragma unroll
      for (int d = 0; d < 16; ++d) dst_s[d * 16 + col] = acc[d][i] * inv_denom;
      if (col == 0) {
        smem_max[warp_id * 16 + h] = max_logit[i] * LOGE2_F;
        smem_lse[warp_id * 16 + h] =
            nonempty ? ((max_logit[i] + log2f(denom)) * LOGE2_F) : -INFINITY;
      }
    }
  }
  __syncthreads();

  const int col4 = lane * 4;
  for (int h = warp_id; h < num_heads; h += WARPS) {
    float ml = -INFINITY, mm = -INFINITY;
    float ls[WARPS];
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      ls[w] = smem_lse[w * 16 + h];
      ml = fmaxf(ml, ls[w]);
      mm = fmaxf(mm, smem_max[w * 16 + h]);
    }
    bool valid = (ml != -INFINITY);
    float safe_ml = valid ? ml : 0.0f;
    float ws[WARPS];
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      ws[w] = expf(ls[w] - safe_ml);
      tot += ws[w];
    }
    float inv_tot = valid ? (1.0f / tot) : 0.0f;

    float4 res = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      float4 a = *reinterpret_cast<const float4*>(
          &smem_acc[(w * H_MAX + h) * HEAD_SIZE + col4]);
      res.x = fmaf(a.x, ws[w], res.x);
      res.y = fmaf(a.y, ws[w], res.y);
      res.z = fmaf(a.z, ws[w], res.z);
      res.w = fmaf(a.w, ws[w], res.w);
    }
    res.x *= inv_tot;
    res.y *= inv_tot;
    res.z *= inv_tot;
    res.w *= inv_tot;

    if (num_splits == 1) {
      bf16x4 out4 = {(bf16)res.x, (bf16)res.y, (bf16)res.z, (bf16)res.w};
      *reinterpret_cast<bf16x4*>(out + (int64_t)token * out_token_stride +
                                 (int64_t)h * out_head_stride + col4) = out4;
      if (lane == 0) {
        int64_t s_idx = (int64_t)token * num_heads + h;
        max_out[s_idx] = mm;
        lse_out[s_idx] = valid ? (ml + logf(tot)) : INFINITY;
      }
    } else {
      int64_t m_base =
          (((int64_t)token * num_splits + split) * num_heads + h) * HEAD_SIZE +
          col4;
      *reinterpret_cast<float4*>(mid_acc + m_base) = res;
      if (lane == 0) {
        int64_t s_idx = ((int64_t)token * num_splits + split) * num_heads + h;
        mid_max[s_idx] = mm;
        mid_lse[s_idx] = valid ? (ml + logf(tot)) : -INFINITY;
      }
    }
  }
}

// One workgroup per head and token. Use four waves for 16 splits.
__global__ __launch_bounds__(256, 4) void sparse_mqa_merge_4warp_kernel(
    const float* __restrict__ mid_acc, const float* __restrict__ mid_max,
    const float* __restrict__ mid_lse, bf16* __restrict__ out,
    float* __restrict__ max_out, float* __restrict__ lse_out,
    int64_t out_token_stride, int64_t out_head_stride, int num_heads,
    int num_splits) {
  __shared__ float s_w[64];
  __shared__ float s_inv_tot;

  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t base_t = (int64_t)token * num_splits * num_heads + head;

  if (tid < 64) {
    float my_lse = (tid < num_splits)
                       ? mid_lse[base_t + (int64_t)tid * num_heads]
                       : -INFINITY;
    float my_max = (tid < num_splits)
                       ? mid_max[base_t + (int64_t)tid * num_heads]
                       : -INFINITY;
    float ml = my_lse, mm = my_max;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
      ml = fmaxf(ml, __shfl_xor(ml, off, 64));
      mm = fmaxf(mm, __shfl_xor(mm, off, 64));
    }
    bool valid = (ml != -INFINITY);
    float safe_ml = valid ? ml : 0.0f;
    float w = (tid < num_splits) ? expf(my_lse - safe_ml) : 0.0f;
    float tot = w;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 64);
    if (tid < num_splits) s_w[tid] = w;
    if (tid == 0) {
      s_inv_tot = valid ? (1.0f / tot) : 0.0f;
      int64_t o_idx = (int64_t)token * num_heads + head;
      max_out[o_idx] = mm;
      lse_out[o_idx] = valid ? (ml + logf(tot)) : INFINITY;
    }
  }
  __syncthreads();

  float acc = 0.0f;
  const int64_t split_stride = (int64_t)num_heads * HEAD_SIZE;
  const float* p = mid_acc + base_t * HEAD_SIZE + tid;
  int s = 0;
  for (; s + 3 < num_splits; s += 4) {
    float v0 = p[(s + 0) * split_stride];
    float v1 = p[(s + 1) * split_stride];
    float v2 = p[(s + 2) * split_stride];
    float v3 = p[(s + 3) * split_stride];
    acc = fmaf(v0, s_w[s + 0], acc);
    acc = fmaf(v1, s_w[s + 1], acc);
    acc = fmaf(v2, s_w[s + 2], acc);
    acc = fmaf(v3, s_w[s + 3], acc);
  }
  for (; s < num_splits; ++s) {
    acc = fmaf(p[s * split_stride], s_w[s], acc);
  }
  out[(int64_t)token * out_token_stride + (int64_t)head * out_head_stride +
      tid] = (bf16)(acc * s_inv_tot);
}

__global__ __launch_bounds__(64, 4) void sparse_mqa_merge_1wave_kernel(
    const float* __restrict__ mid_acc, const float* __restrict__ mid_max,
    const float* __restrict__ mid_lse, bf16* __restrict__ out,
    float* __restrict__ max_out, float* __restrict__ lse_out,
    int64_t out_token_stride, int64_t out_head_stride, int num_heads,
    int num_splits) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t base_t = (int64_t)token * num_splits * num_heads + head;

  float my_lse = (lane < num_splits)
                     ? mid_lse[base_t + (int64_t)lane * num_heads]
                     : -INFINITY;
  float my_max = (lane < num_splits)
                     ? mid_max[base_t + (int64_t)lane * num_heads]
                     : -INFINITY;
  float ml = my_lse, mm = my_max;
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    ml = fmaxf(ml, __shfl_xor(ml, off, 64));
    mm = fmaxf(mm, __shfl_xor(mm, off, 64));
  }
  bool valid = (ml != -INFINITY);
  float safe_ml = valid ? ml : 0.0f;
  float my_w = (lane < num_splits) ? expf(my_lse - safe_ml) : 0.0f;
  float tot = my_w;
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 64);
  float inv_tot = valid ? (1.0f / tot) : 0.0f;

  float4 acc4 = {0.0f, 0.0f, 0.0f, 0.0f};
  const int col4 = lane * 4;
  const int64_t split_stride = (int64_t)num_heads * HEAD_SIZE;
  const float* p = mid_acc + base_t * HEAD_SIZE + col4;

  int s = 0;
  for (; s + 3 < num_splits; s += 4) {
    float w0 = __shfl(my_w, s + 0, 64);
    float w1 = __shfl(my_w, s + 1, 64);
    float w2 = __shfl(my_w, s + 2, 64);
    float w3 = __shfl(my_w, s + 3, 64);
    float4 v0 =
        *reinterpret_cast<const float4*>(p + (int64_t)(s + 0) * split_stride);
    float4 v1 =
        *reinterpret_cast<const float4*>(p + (int64_t)(s + 1) * split_stride);
    float4 v2 =
        *reinterpret_cast<const float4*>(p + (int64_t)(s + 2) * split_stride);
    float4 v3 =
        *reinterpret_cast<const float4*>(p + (int64_t)(s + 3) * split_stride);
    acc4.x =
        fmaf(v0.x, w0, fmaf(v1.x, w1, fmaf(v2.x, w2, fmaf(v3.x, w3, acc4.x))));
    acc4.y =
        fmaf(v0.y, w0, fmaf(v1.y, w1, fmaf(v2.y, w2, fmaf(v3.y, w3, acc4.y))));
    acc4.z =
        fmaf(v0.z, w0, fmaf(v1.z, w1, fmaf(v2.z, w2, fmaf(v3.z, w3, acc4.z))));
    acc4.w =
        fmaf(v0.w, w0, fmaf(v1.w, w1, fmaf(v2.w, w2, fmaf(v3.w, w3, acc4.w))));
  }
  for (; s < num_splits; ++s) {
    float w = __shfl(my_w, s, 64);
    float4 v = *reinterpret_cast<const float4*>(p + (int64_t)s * split_stride);
    acc4.x = fmaf(v.x, w, acc4.x);
    acc4.y = fmaf(v.y, w, acc4.y);
    acc4.z = fmaf(v.z, w, acc4.z);
    acc4.w = fmaf(v.w, w, acc4.w);
  }

  bf16x4 out4 = {(bf16)(acc4.x * inv_tot), (bf16)(acc4.y * inv_tot),
                 (bf16)(acc4.z * inv_tot), (bf16)(acc4.w * inv_tot)};
  *reinterpret_cast<bf16x4*>(out + (int64_t)token * out_token_stride +
                             (int64_t)head * out_head_stride + col4) = out4;
  if (lane == 0) {
    int64_t o_idx = (int64_t)token * num_heads + head;
    max_out[o_idx] = mm;
    lse_out[o_idx] = valid ? (ml + logf(tot)) : INFINITY;
  }
}

std::vector<torch::Tensor> sparse_mqa_fp8_gfx950_fwd(
    torch::Tensor q, torch::Tensor kv, torch::Tensor indices, double sm_scale,
    torch::Tensor counts, c10::optional<torch::Tensor> out_opt, int units) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == HEAD_SIZE &&
              q.scalar_type() == torch::kBFloat16);
  const c10::DeviceGuard guard(q.device());
  const int tokens = q.size(0), heads = q.size(1);
  TORCH_CHECK(heads >= 1 && heads <= 16 && q.stride(2) == 1);
  TORCH_CHECK(kv.device() == q.device() && kv.dim() == 3 && kv.size(1) == 1 &&
              kv.size(2) == FP8_ROW_BYTES && kv.stride(2) == 1);
  TORCH_CHECK(indices.device() == q.device() && indices.dim() == 3 &&
              indices.size(0) == tokens && indices.size(1) == 1 &&
              indices.stride(2) == 1);
  TORCH_CHECK(counts.device() == q.device() && counts.dim() == 1 &&
              counts.size(0) == tokens && counts.is_contiguous());
  auto out = out_opt.has_value() ? out_opt.value() : torch::empty_like(q);
  TORCH_CHECK(out.device() == q.device() && out.sizes() == q.sizes() &&
              out.stride(2) == 1 && out.scalar_type() == q.scalar_type());
  auto opts = q.options().dtype(torch::kFloat32);
  auto max_logits = torch::empty({tokens, heads}, opts);
  auto lse = torch::empty_like(max_logits);
  if (tokens == 0) return {out, max_logits, lse};

  // Fix the reduction tree by shape, independent of index values and occupancy.
  const int topk = indices.size(2);
  const int64_t num_rows = kv.size(0);
  const bool is_tp2 = heads <= 8;
  const int target = std::min(units / tokens, topk / 128);
  const int num_splits = target >= 16  ? 16
                         : target >= 8 ? 8
                         : target >= 4 ? 4
                         : target >= 2 ? 2
                                       : 1;
  const int warps = num_splits >= 16 ? 4 : 8;
  const int xcd_group = tokens >= 32 && tokens % 4 == 0 ? 4 : 0;
  const int64_t n = (int64_t)tokens * num_splits * heads;
  // Stream-ordered storage also belongs to the graph pool during capture.
  auto scratch = torch::empty({num_splits > 1 ? n * (HEAD_SIZE + 2) : 0}, opts);
  float* mid_acc_ptr = scratch.data_ptr<float>();
  float* mid_max_ptr = num_splits > 1 ? mid_acc_ptr + n * HEAD_SIZE : nullptr;
  float* mid_lse_ptr = num_splits > 1 ? mid_max_ptr + n : nullptr;
  const int32_t* counts_ptr = counts.data_ptr<int32_t>();
  const float scale_log2 = sm_scale * LOG2E_F;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid;
  if (xcd_group > 0) {
    int num_groups = (tokens + xcd_group - 1) / xcd_group;
    int groups_per_xcd = (num_groups + 7) / 8;
    grid = dim3(groups_per_xcd * 8 * xcd_group * num_splits, 1, 1);
  } else {
    grid = dim3(num_splits, tokens, 1);
  }

  size_t smem_main = (size_t)warps * (WAVE_LDS_BYTES + 32 * sizeof(float));
  size_t smem_red =
      ((size_t)warps * 32 + (size_t)warps * (is_tp2 ? 8 : 16) * HEAD_SIZE) *
      sizeof(float);
  size_t smem = (smem_red > smem_main) ? smem_red : smem_main;

#define LAUNCH_FULL(W, TP2)                                                    \
  hipLaunchKernelGGL(                                                          \
      (sparse_mqa_fp8_full_kernel<W, TP2>), grid, dim3(W * 64), smem, stream,  \
      reinterpret_cast<const bf16*>(q.data_ptr()), kv.data_ptr<uint8_t>(),     \
      indices.data_ptr<int32_t>(), counts_ptr,                                 \
      reinterpret_cast<bf16*>(out.data_ptr()), max_logits.data_ptr<float>(),   \
      lse.data_ptr<float>(), mid_acc_ptr, mid_max_ptr, mid_lse_ptr,            \
      q.stride(0), q.stride(1), kv.stride(0), indices.stride(0),               \
      out.stride(0), out.stride(1), num_rows, tokens, heads, topk, num_splits, \
      scale_log2, xcd_group)

  if (warps == 8) {
    if (is_tp2)
      LAUNCH_FULL(8, true);
    else
      LAUNCH_FULL(8, false);
  } else {
    if (is_tp2)
      LAUNCH_FULL(4, true);
    else
      LAUNCH_FULL(4, false);
  }
#undef LAUNCH_FULL

  if (num_splits > 1) {
    if (warps == 4) {
      hipLaunchKernelGGL(sparse_mqa_merge_4warp_kernel, dim3(tokens, heads),
                         dim3(256), 0, stream, mid_acc_ptr, mid_max_ptr,
                         mid_lse_ptr, reinterpret_cast<bf16*>(out.data_ptr()),
                         max_logits.data_ptr<float>(), lse.data_ptr<float>(),
                         out.stride(0), out.stride(1), heads, num_splits);
    } else {
      hipLaunchKernelGGL(sparse_mqa_merge_1wave_kernel, dim3(tokens, heads),
                         dim3(64), 0, stream, mid_acc_ptr, mid_max_ptr,
                         mid_lse_ptr, reinterpret_cast<bf16*>(out.data_ptr()),
                         max_logits.data_ptr<float>(), lse.data_ptr<float>(),
                         out.stride(0), out.stride(1), heads, num_splits);
    }
  }

  auto error = hipGetLastError();
  TORCH_CHECK(error == hipSuccess, hipGetErrorString(error));
  return {out, max_logits, lse};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sparse_mqa_fp8_gfx950_fwd", &sparse_mqa_fp8_gfx950_fwd,
        "Sparse MQA FP8 forward for MI355X (gfx950)");
}
