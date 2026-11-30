// SPDX-License-Identifier: Apache-2.0
// Fused sm_86 (Ampere) CUDA kernels for Inkling-2-Mini conv_mix and attn_res.
//
// Matches vllm/models/inkling2/nvidia/ops/{sconv,attn_res,conv_mix,norm}.py:
//   - W = 4 static short conv with scale = 5**-0.5, bf16 tap weights,
//     padding-row (slot < 0) cache-skip & zero taps, intra-batch vs paged-cache
//     tap lookup, and exact fp32 residual/addend rounding order.
//   - Fused single-CTA-per-token multi-query AttnRes + optional RMSNorm with
//     non-FTZ rsqrt.approx.f32 and register-resident stack sources (read once)
//     for the Inkling-2-Mini D == 2304 fast path (288 threads = 9 warps,
//     8 channels/thread, 16-byte uint4/float4 vectorized loads/stores).
//   - Clean generic fallback kernel for arbitrary D, N_STACK, Q, or alignment.

#include "ops_sm86.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <cstdlib>

namespace inkling2_sm86 {
namespace {

constexpr int D_FAST = 2304;
constexpr int THREADS_FAST = 288;              // 9 warps, 8 channels/thread
constexpr int WARPS_FAST = THREADS_FAST / 32;  // 9
constexpr int BLOCK_GENERIC = 256;             // 8 warps
constexpr float kConvScale = 0.44721359549995793f;  // 5**-0.5

static inline bool is_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// INKLING2_CONV_TAIL=1: vLLM's InklingConvTailManager skips writing vLLM's null
// block 0 (slot < cache_N). Read once per host launch so tests can toggle the
// env var at runtime; the bool is passed as a kernel parameter, which bakes the
// right value into a captured CUDA graph.
static inline bool conv_tail_enabled() {
  const char* v = std::getenv("INKLING2_CONV_TAIL");
  return v != nullptr && (v[0] == '1' && v[1] == '\0');
}

// Non-FTZ rsqrt.approx.f32 matching vllm/models/inkling2/nvidia/ops/norm.py:18.
__device__ __forceinline__ float rsqrt_approx(float x) {
  float out;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float bf_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&f)[8]) {
  f[0] = bf_lo(v.x);
  f[1] = bf_hi(v.x);
  f[2] = bf_lo(v.y);
  f[3] = bf_hi(v.y);
  f[4] = bf_lo(v.z);
  f[5] = bf_hi(v.z);
  f[6] = bf_lo(v.w);
  f[7] = bf_hi(v.w);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&f)[8]) {
  uint4 u;
  u.x = pack_bf16x2(f[0], f[1]);
  u.y = pack_bf16x2(f[2], f[3]);
  u.z = pack_bf16x2(f[4], f[5]);
  u.w = pack_bf16x2(f[6], f[7]);
  return u;
}

constexpr int pow2_ceil(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

template <int NV>
constexpr int smem_stride_for_nv() {
  return NV <= 32 ? 32 : 64;
}

// Warp-wide transposing reduce-scatter for N <= 32 values across 32 lanes.
// Lane l receives the 32-lane sum of in[l % pow2_ceil(N)] (0 if l % P >= N).
template <int N>
__device__ __forceinline__ float warp_reduce_scatter32(const float* in) {
  constexpr int P = pow2_ceil(N);
  static_assert(P <= 32, "N must be <= 32");
  const int lane = threadIdx.x & 31;
  float t[P];
#pragma unroll
  for (int i = 0; i < P; ++i) {
    t[i] = (i < N) ? in[i] : 0.0f;
  }
#pragma unroll
  for (int o = 16; o >= P; o >>= 1) {
#pragma unroll
    for (int i = 0; i < P; ++i) {
      t[i] += __shfl_xor_sync(0xffffffffu, t[i], o);
    }
  }
#pragma unroll
  for (int o = P / 2; o >= 1; o >>= 1) {
    const bool up = (lane & o) != 0;
#pragma unroll
    for (int i = 0; i < o; ++i) {
      const float send = up ? t[i] : t[i + o];
      const float keep = up ? t[i + o] : t[i];
      t[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
    }
  }
  return t[0];
}

// Single-barrier CTA reduction + broadcast for NV in 1..64 values over NW warps.
// `scratch` must hold NW * smem_stride_for_nv<NV>() floats and must not be
// overwritten by a subsequent reduction without an intervening barrier.
template <int NV, int NW>
__device__ __forceinline__ void block_sum_bcast(float (&v)[NV], float* scratch) {
  static_assert(NV >= 1 && NV <= 64, "NV must be in 1..64");
  constexpr int STRIDE = smem_stride_for_nv<NV>();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  if constexpr (NV < 6) {
#pragma unroll
    for (int i = 0; i < NV; ++i) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
      }
    }
    if (lane < NV) {
      float mine = v[0];
#pragma unroll
      for (int i = 1; i < NV; ++i) {
        mine = (lane == i) ? v[i] : mine;
      }
      scratch[warp * STRIDE + lane] = mine;
    }
  } else if constexpr (NV <= 32) {
    const float part = warp_reduce_scatter32<NV>(v);
    if (lane < NV) {
      scratch[warp * STRIDE + lane] = part;
    }
  } else {
    const float part0 = warp_reduce_scatter32<32>(v);
    scratch[warp * STRIDE + lane] = part0;
    constexpr int REM = (NV > 32) ? (NV - 32) : 1;
    if constexpr (REM < 6) {
      float rem_v[REM];
#pragma unroll
      for (int i = 0; i < REM; ++i) {
        float x = v[32 + i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          x += __shfl_xor_sync(0xffffffffu, x, o);
        }
        rem_v[i] = x;
      }
      if (lane < REM) {
        float mine = rem_v[0];
#pragma unroll
        for (int i = 1; i < REM; ++i) {
          mine = (lane == i) ? rem_v[i] : mine;
        }
        scratch[warp * STRIDE + 32 + lane] = mine;
      }
    } else {
      const float part1 = warp_reduce_scatter32<REM>(v + 32);
      if (lane < REM) {
        scratch[warp * STRIDE + 32 + lane] = part1;
      }
    }
  }

  __syncthreads();

  constexpr int N0 = NV <= 32 ? NV : 32;
  float s0 = 0.0f;
  if (lane < N0) {
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      s0 += scratch[w * STRIDE + lane];
    }
  }
#pragma unroll
  for (int i = 0; i < N0; ++i) {
    v[i] = __shfl_sync(0xffffffffu, s0, i);
  }

  if constexpr (NV > 32) {
    constexpr int REM = (NV > 32) ? (NV - 32) : 1;
    float s1 = 0.0f;
    if (lane < REM) {
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        s1 += scratch[w * STRIDE + 32 + lane];
      }
    }
#pragma unroll
    for (int i = 0; i < REM; ++i) {
      v[32 + i] = __shfl_sync(0xffffffffu, s1, i);
    }
  }
}

// ============================================================================
// Fast path (D == 2304, N_STACK in 0..6, Q in 1..4, 1 CTA per token, 288 thr)
// ============================================================================

template <int NS, int Q>
__device__ __forceinline__ void attn_res_fast_body(
    int64_t t,
    int64_t T,
    const __nv_bfloat16* __restrict__ stack_ptr,
    int64_t stack_stride_s,
    const float (&s_last)[8],
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const float* __restrict__ norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    float eps,
    float norm_eps,
    bool normalize_values,
    float* __restrict__ smem_red1,
    float* __restrict__ smem_red2) {
  constexpr int N_STACK = NS - 1;
  constexpr int NV = NS + Q * NS;
  const int c0 = threadIdx.x * 8;
  const int64_t row_off = t * D_FAST + c0;

  // Read stack sources ONCE into registers as packed uint4 (4 regs/source).
  uint4 s_stack[N_STACK > 0 ? N_STACK : 1];
  if constexpr (N_STACK > 0) {
#pragma unroll
    for (int n = 0; n < N_STACK; ++n) {
      s_stack[n] = *reinterpret_cast<const uint4*>(
          stack_ptr + static_cast<int64_t>(n) * stack_stride_s + row_off);
    }
  }

  // Pass 1: shared sum_sq[0..NS-1] and dot[0..Q-1][0..NS-1] in one reduction.
  float red[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) red[i] = 0.0f;

#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 qa = *reinterpret_cast<const float4*>(
        queries + static_cast<int64_t>(q) * D_FAST + c0);
    const float4 qb = *reinterpret_cast<const float4*>(
        queries + static_cast<int64_t>(q) * D_FAST + c0 + 4);
    const float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};

    if constexpr (N_STACK > 0) {
#pragma unroll
      for (int n = 0; n < N_STACK; ++n) {
        float sn[8];
        unpack_bf16x8(s_stack[n], sn);
        if (q == 0) {
          float ss = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) ss = fmaf(sn[i], sn[i], ss);
          red[n] = ss;
        }
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) d = fmaf(qv[i], sn[i], d);
        red[NS + q * NS + n] = d;
      }
    }
    if (q == 0) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(s_last[i], s_last[i], ss);
      red[N_STACK] = ss;
    }
    {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d = fmaf(qv[i], s_last[i], d);
      red[NS + q * NS + N_STACK] = d;
    }
  }

  block_sum_bcast<NV, WARPS_FAST>(red, smem_red1);

  constexpr float inv_D = 1.0f / static_cast<float>(D_FAST);
  float inv_rms[NS];
#pragma unroll
  for (int n = 0; n < NS; ++n) {
    inv_rms[n] = rsqrt_approx(fmaf(red[n], inv_D, eps));
  }

  const bool apply_norm = (norm_w_bf16 != nullptr) || (norm_w_fp32 != nullptr);

  if (!apply_norm) {
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      float p[NS];
      float mx = -CUDART_INF_F;
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        float lg = red[NS + q * NS + n] * inv_rms[n];
        p[n] = lg;
        mx = fmaxf(mx, lg);
      }
      float sum_p = 0.0f;
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        p[n] = expf(p[n] - mx);
        sum_p += p[n];
      }
      const float inv_sum = __fdiv_rn(1.0f, sum_p);
      if (normalize_values) {
#pragma unroll
        for (int n = 0; n < NS; ++n) p[n] *= inv_rms[n];
      }
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if constexpr (N_STACK > 0) {
#pragma unroll
        for (int n = 0; n < N_STACK; ++n) {
          float sn[8];
          unpack_bf16x8(s_stack[n], sn);
          const float pn = p[n];
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] = fmaf(pn, sn[i], acc[i]);
        }
      }
      {
        const float pn = p[N_STACK];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(pn, s_last[i], acc[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] *= inv_sum;

      float* dst = out_fp32 + (static_cast<int64_t>(q) * T + t) * D_FAST + c0;
      *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    return;
  }

  // RMSNorm path: accumulate mix[Q][8] and reduce out_ss[Q] in one barrier.
  float mix[Q][8];
  float out_ss[Q];
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    float p[NS];
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int n = 0; n < NS; ++n) {
      float lg = red[NS + q * NS + n] * inv_rms[n];
      p[n] = lg;
      mx = fmaxf(mx, lg);
    }
    float sum_p = 0.0f;
#pragma unroll
    for (int n = 0; n < NS; ++n) {
      p[n] = expf(p[n] - mx);
      sum_p += p[n];
    }
    const float inv_sum = __fdiv_rn(1.0f, sum_p);
    if (normalize_values) {
#pragma unroll
      for (int n = 0; n < NS; ++n) p[n] *= inv_rms[n];
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (N_STACK > 0) {
#pragma unroll
      for (int n = 0; n < N_STACK; ++n) {
        float sn[8];
        unpack_bf16x8(s_stack[n], sn);
        const float pn = p[n];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(pn, sn[i], acc[i]);
      }
    }
    {
      const float pn = p[N_STACK];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(pn, s_last[i], acc[i]);
    }
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] *= inv_sum;
      mix[q][i] = acc[i];
      ss = fmaf(acc[i], acc[i], ss);
    }
    out_ss[q] = ss;
  }

  block_sum_bcast<Q, WARPS_FAST>(out_ss, smem_red2);

#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float out_rstd =
        rsqrt_approx(__fdiv_rn(out_ss[q], static_cast<float>(D_FAST)) + norm_eps);
    float nw[8];
    if (norm_w_bf16 != nullptr) {
      const uint4 nw_u4 = *reinterpret_cast<const uint4*>(
          norm_w_bf16 + static_cast<int64_t>(q) * norm_stride + c0);
      unpack_bf16x8(nw_u4, nw);
    } else {
      const float4 wa = *reinterpret_cast<const float4*>(
          norm_w_fp32 + static_cast<int64_t>(q) * norm_stride + c0);
      const float4 wb = *reinterpret_cast<const float4*>(
          norm_w_fp32 + static_cast<int64_t>(q) * norm_stride + c0 + 4);
      nw[0] = wa.x;
      nw[1] = wa.y;
      nw[2] = wa.z;
      nw[3] = wa.w;
      nw[4] = wb.x;
      nw[5] = wb.y;
      nw[6] = wb.z;
      nw[7] = wb.w;
    }
    float out_f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_f[i] = mix[q][i] * out_rstd * nw[i];
    }
    *reinterpret_cast<uint4*>(
        out_bf16 + (static_cast<int64_t>(q) * T + t) * D_FAST + c0) =
        pack_bf16x8(out_f);
  }
}

template <int NS, int Q>
__global__ void __launch_bounds__(THREADS_FAST, 2) conv_mix_fast_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int64_t stride_x,
    const __nv_bfloat16* __restrict__ conv_w_bf16,
    const float* __restrict__ conv_w_fp32,
    __nv_bfloat16* __restrict__ cache_ptr,
    int64_t stride_c_blk,
    int64_t stride_c_h,
    int64_t stride_c_n,
    int64_t cache_N,
    int64_t stream_offset,
    int64_t stream_width,
    bool vec_cache,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    int64_t stride_bt,
    int64_t max_blocks,
    const int32_t* __restrict__ seq_idx,
    const int64_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ query_start,
    __nv_bfloat16* __restrict__ conv_out_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const __nv_bfloat16* __restrict__ addend_ptr,
    const __nv_bfloat16* __restrict__ stack_ptr,
    int64_t stack_stride_s,
    const __nv_bfloat16* __restrict__ last_ptr,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const float* __restrict__ norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int64_t T,
    float norm_eps,
    float eps,
    bool skip_block0,
    const float* __restrict__ steer_bias,
    const float* __restrict__ steer_gain,
    const int32_t* __restrict__ steer_flag) {
  constexpr int NV = NS + Q * NS;
  __shared__ float smem_red1[WARPS_FAST * smem_stride_for_nv<NV>()];
  __shared__ float smem_red2[WARPS_FAST * 32];

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int c0 = threadIdx.x * 8;

  // Token metadata (uniform across the CTA).
  const int64_t slot = slot_mapping[t];
  const bool valid = (slot >= 0);
  const bool store_cache = valid && (!skip_block0 || slot >= cache_N);
  const int64_t pos = positions[t];
  const int64_t req = static_cast<int64_t>(seq_idx[t]);
  const int64_t qstart = static_cast<int64_t>(query_start[t]);

  // Load current input x[t, c0..c0+7].
  const uint4 cur_u4 = *reinterpret_cast<const uint4*>(x_ptr + t * stride_x + c0);
  float cur_f[8];
  unpack_bf16x8(cur_u4, cur_f);

  // Write current input to paged conv cache if valid.
  int64_t cache_col0 = 0;
  if (vec_cache) {
    const int64_t head = static_cast<int64_t>(c0) / stream_width;
    const int64_t col = stream_offset + (static_cast<int64_t>(c0) % stream_width);
    cache_col0 = head * stride_c_h + col;
    if (store_cache) {
      const int64_t dst_off =
          (slot / cache_N) * stride_c_blk + (slot % cache_N) * stride_c_n + cache_col0;
      *reinterpret_cast<uint4*>(cache_ptr + dst_off) = cur_u4;
    }
  } else if (store_cache) {
    const int64_t dst_base =
        (slot / cache_N) * stride_c_blk + (slot % cache_N) * stride_c_n;
    const __nv_bfloat16* cur_bp = reinterpret_cast<const __nv_bfloat16*>(&cur_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int64_t c = static_cast<int64_t>(c0 + i);
      const int64_t head = c / stream_width;
      const int64_t col = stream_offset + (c % stream_width);
      cache_ptr[dst_base + head * stride_c_h + col] = cur_bp[i];
    }
  }

  // Load 4-tap conv weights for channels c0..c0+7 (cast to bf16 -> fp32).
  float cw[8][4];
  if (conv_w_bf16 != nullptr) {
    const uint4* wp = reinterpret_cast<const uint4*>(conv_w_bf16 + c0 * 4);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float tmp[8];
      unpack_bf16x8(wp[g], tmp);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        cw[2 * g + 0][k] = tmp[k];
        cw[2 * g + 1][k] = tmp[4 + k];
      }
    }
  } else {
    const float4* wp = reinterpret_cast<const float4*>(conv_w_fp32 + c0 * 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 w4 = wp[i];
      cw[i][0] = __bfloat162float(__float2bfloat16_rn(w4.x));
      cw[i][1] = __bfloat162float(__float2bfloat16_rn(w4.y));
      cw[i][2] = __bfloat162float(__float2bfloat16_rn(w4.z));
      cw[i][3] = __bfloat162float(__float2bfloat16_rn(w4.w));
    }
  }

  // 4-tap static conv accumulation.
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int lag = 3 - k;
    const int64_t src = pos - lag;
    const int64_t row = t - lag;
    if (valid && src >= 0) {
      float xt[8];
      if (row >= qstart && row >= 0) {
        if (lag == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) xt[i] = cur_f[i];
        } else {
          const uint4 x_u4 =
              *reinterpret_cast<const uint4*>(x_ptr + row * stride_x + c0);
          unpack_bf16x8(x_u4, xt);
        }
      } else {
        int64_t lblk = src / cache_N;
        if (lblk >= max_blocks) lblk = max_blocks - 1;
        const int64_t blk =
            static_cast<int64_t>(block_table[req * stride_bt + lblk]);
        const int64_t c_base =
            blk * stride_c_blk + (src % cache_N) * stride_c_n;
        if (vec_cache) {
          const uint4 c_u4 =
              *reinterpret_cast<const uint4*>(cache_ptr + c_base + cache_col0);
          unpack_bf16x8(c_u4, xt);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int64_t c = static_cast<int64_t>(c0 + i);
            const int64_t head = c / stream_width;
            const int64_t col = stream_offset + (c % stream_width);
            xt[i] = __bfloat162float(cache_ptr[c_base + head * stride_c_h + col]);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[i] = fmaf(xt[i], cw[i][k], acc[i]);
      }
    }
  }

  // Scale, round to bf16, apply optional residual steering, then (residual + addend) + y update.
  float y_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = __fmul_rn(__fadd_rn(acc[i], cur_f[i]), kConvScale);
    y_f[i] = __bfloat162float(__float2bfloat16_rn(v));
  }
  if (steer_flag != nullptr && *steer_flag != 0) {
    const float4 ba = *reinterpret_cast<const float4*>(steer_bias + c0);
    const float4 bb = *reinterpret_cast<const float4*>(steer_bias + c0 + 4);
    const float4 ga = *reinterpret_cast<const float4*>(steer_gain + c0);
    const float4 gb = *reinterpret_cast<const float4*>(steer_gain + c0 + 4);
    const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
    const float gv[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      y_f[i] = __bfloat162float(
          __float2bfloat16_rn(fmaf(y_f[i], 1.0f + gv[i], bv[i])));
    }
  }

  const int64_t row_off = t * D_FAST + c0;
  if (addend_ptr != nullptr || residual_ptr != nullptr) {
    float racc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (addend_ptr != nullptr) {
      const uint4 a_u4 = *reinterpret_cast<const uint4*>(addend_ptr + row_off);
      unpack_bf16x8(a_u4, racc);
    }
    if (residual_ptr != nullptr) {
      float r_f[8];
      const uint4 r_u4 = *reinterpret_cast<const uint4*>(residual_ptr + row_off);
      unpack_bf16x8(r_u4, r_f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        racc[i] = __fadd_rn(r_f[i], racc[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      y_f[i] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(racc[i], y_f[i])));
    }
  }

  // Write conv_out[t, c0..c0+7] (residual has already been read if aliased).
  *reinterpret_cast<uint4*>(conv_out_ptr + row_off) = pack_bf16x8(y_f);

  // Build final AttnRes source in registers: last + y_bf16 (or y_bf16).
  float s_last[8];
  if (last_ptr != nullptr) {
    float l_f[8];
    const uint4 l_u4 = *reinterpret_cast<const uint4*>(last_ptr + row_off);
    unpack_bf16x8(l_u4, l_f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_last[i] = __fadd_rn(l_f[i], y_f[i]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_last[i] = y_f[i];
    }
  }

  attn_res_fast_body<NS, Q>(
      t,
      T,
      stack_ptr,
      stack_stride_s,
      s_last,
      queries,
      norm_w_bf16,
      norm_w_fp32,
      norm_stride,
      out_bf16,
      out_fp32,
      eps,
      norm_eps,
      /*normalize_values=*/true,
      smem_red1,
      smem_red2);
}

template <int NS, int Q>
__global__ void __launch_bounds__(THREADS_FAST, 2) attn_res_fast_kernel(
    const __nv_bfloat16* __restrict__ stack_ptr,
    int64_t stack_stride_s,
    const __nv_bfloat16* __restrict__ last_ptr,
    const __nv_bfloat16* __restrict__ addend_ptr,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const float* __restrict__ norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int64_t T,
    float norm_eps,
    bool normalize_values,
    float eps) {
  constexpr int NV = NS + Q * NS;
  __shared__ float smem_red1[WARPS_FAST * smem_stride_for_nv<NV>()];
  __shared__ float smem_red2[WARPS_FAST * 32];

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t row_off = t * D_FAST + threadIdx.x * 8;

  float s_last[8];
  const uint4 l_u4 = *reinterpret_cast<const uint4*>(last_ptr + row_off);
  unpack_bf16x8(l_u4, s_last);
  if (addend_ptr != nullptr) {
    float a_f[8];
    const uint4 a_u4 = *reinterpret_cast<const uint4*>(addend_ptr + row_off);
    unpack_bf16x8(a_u4, a_f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_last[i] = __fadd_rn(s_last[i], a_f[i]);
    }
  }

  attn_res_fast_body<NS, Q>(
      t,
      T,
      stack_ptr,
      stack_stride_s,
      s_last,
      queries,
      norm_w_bf16,
      norm_w_fp32,
      norm_stride,
      out_bf16,
      out_fp32,
      eps,
      norm_eps,
      normalize_values,
      smem_red1,
      smem_red2);
}

// ============================================================================
// Generic fallback kernels (any D > 0, N_STACK >= 0, Q >= 1, any alignment)
// ============================================================================

template <int BLOCK>
__device__ __forceinline__ float block_reduce_sum(float val, float* warp_buf) {
  constexpr int NW = BLOCK / 32;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, o);
  }
  if (lane == 0) {
    warp_buf[warp] = val;
  }
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    total += warp_buf[w];
  }
  __syncthreads();
  return total;
}

template <typename SrcT>
__device__ __forceinline__ float load_as_f32(const SrcT* p, int64_t idx);

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(
    const __nv_bfloat16* p, int64_t idx) {
  return __bfloat162float(p[idx]);
}

template <>
__device__ __forceinline__ float load_as_f32<float>(const float* p, int64_t idx) {
  return p[idx];
}

template <typename SrcT>
__device__ __forceinline__ void attn_res_generic_body(
    int64_t t,
    int64_t T,
    int64_t D,
    int64_t N_STACK,
    int64_t Q,
    const SrcT* __restrict__ stack_ptr,
    int64_t stack_stride_s,
    int64_t stack_stride_t,
    const SrcT* __restrict__ last_ptr,
    const SrcT* __restrict__ addend_ptr,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const float* __restrict__ norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    float eps,
    float norm_eps,
    bool normalize_values,
    float* __restrict__ smem) {
  const int tid = threadIdx.x;
  const int64_t NS = N_STACK + 1;
  float* inv_rms = smem;
  float* probs = smem + NS;
  float* warp_buf = smem + 2 * NS;
  __shared__ float s_inv_sum;

  const int64_t row_off = t * D;
  const int64_t stack_row_off = t * stack_stride_t;
  const float inv_D = 1.0f / static_cast<float>(D);

  auto load_src = [&](int64_t n, int64_t c) -> float {
    if (n < N_STACK) {
      return load_as_f32(stack_ptr, n * stack_stride_s + stack_row_off + c);
    }
    float v = load_as_f32(last_ptr, row_off + c);
    if (addend_ptr != nullptr) {
      v = __fadd_rn(v, load_as_f32(addend_ptr, row_off + c));
    }
    return v;
  };

  // Pass 1a: per-source inverse RMS (shared across all Q queries).
  for (int64_t n = 0; n < NS; ++n) {
    float ss = 0.0f;
    for (int64_t c = tid; c < D; c += BLOCK_GENERIC) {
      const float v = load_src(n, c);
      ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum<BLOCK_GENERIC>(ss, warp_buf);
    if (tid == 0) {
      inv_rms[n] = rsqrt_approx(fmaf(ss, inv_D, eps));
    }
  }
  __syncthreads();

  const bool apply_norm = (norm_w_bf16 != nullptr) || (norm_w_fp32 != nullptr);

  // Per-query dot products, softmax, mix, and optional RMSNorm.
  for (int64_t q = 0; q < Q; ++q) {
    const float* q_row = queries + q * D;
    for (int64_t n = 0; n < NS; ++n) {
      float d = 0.0f;
      for (int64_t c = tid; c < D; c += BLOCK_GENERIC) {
        d = fmaf(q_row[c], load_src(n, c), d);
      }
      d = block_reduce_sum<BLOCK_GENERIC>(d, warp_buf);
      if (tid == 0) {
        probs[n] = d * inv_rms[n];
      }
    }
    __syncthreads();

    if (tid == 0) {
      float mx = -CUDART_INF_F;
      for (int64_t n = 0; n < NS; ++n) {
        mx = fmaxf(mx, probs[n]);
      }
      float sum_p = 0.0f;
      for (int64_t n = 0; n < NS; ++n) {
        const float e = expf(probs[n] - mx);
        probs[n] = e;
        sum_p += e;
      }
      s_inv_sum = __fdiv_rn(1.0f, sum_p);
      if (normalize_values) {
        for (int64_t n = 0; n < NS; ++n) {
          probs[n] *= inv_rms[n];
        }
      }
    }
    __syncthreads();

    const float inv_sum = s_inv_sum;
    const int64_t out_base = (q * T + t) * D;

    if (apply_norm) {
      float out_ss = 0.0f;
      for (int64_t c = tid; c < D; c += BLOCK_GENERIC) {
        float acc = 0.0f;
        for (int64_t n = 0; n < NS; ++n) {
          acc = fmaf(probs[n], load_src(n, c), acc);
        }
        acc *= inv_sum;
        out_ss = fmaf(acc, acc, out_ss);
      }
      out_ss = block_reduce_sum<BLOCK_GENERIC>(out_ss, warp_buf);
      const float out_rstd =
          rsqrt_approx(__fdiv_rn(out_ss, static_cast<float>(D)) + norm_eps);

      for (int64_t c = tid; c < D; c += BLOCK_GENERIC) {
        float acc = 0.0f;
        for (int64_t n = 0; n < NS; ++n) {
          acc = fmaf(probs[n], load_src(n, c), acc);
        }
        acc *= inv_sum;
        const float w = (norm_w_bf16 != nullptr)
                            ? __bfloat162float(norm_w_bf16[q * norm_stride + c])
                            : norm_w_fp32[q * norm_stride + c];
        const float res = acc * out_rstd * w;
        if (out_bf16 != nullptr) {
          out_bf16[out_base + c] = __float2bfloat16_rn(res);
        } else {
          out_fp32[out_base + c] = res;
        }
      }
    } else {
      for (int64_t c = tid; c < D; c += BLOCK_GENERIC) {
        float acc = 0.0f;
        for (int64_t n = 0; n < NS; ++n) {
          acc = fmaf(probs[n], load_src(n, c), acc);
        }
        out_fp32[out_base + c] = acc * inv_sum;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(BLOCK_GENERIC) conv_mix_generic_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int64_t stride_x,
    const __nv_bfloat16* __restrict__ conv_w_bf16,
    const float* __restrict__ conv_w_fp32,
    __nv_bfloat16* __restrict__ cache_ptr,
    int64_t stride_c_blk,
    int64_t stride_c_h,
    int64_t stride_c_n,
    int64_t cache_N,
    int64_t stream_offset,
    int64_t stream_width,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    int64_t stride_bt,
    int64_t max_blocks,
    const int32_t* __restrict__ seq_idx,
    const int64_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ query_start,
    __nv_bfloat16* __restrict__ conv_out_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const __nv_bfloat16* __restrict__ addend_ptr,
    const __nv_bfloat16* __restrict__ stack_ptr,
    int64_t stack_stride_s,
    int64_t stack_stride_t,
    const __nv_bfloat16* __restrict__ last_ptr,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const float* __restrict__ norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int64_t T,
    int64_t D,
    int64_t N_STACK,
    int64_t Q,
    float norm_eps,
    float eps,
    bool skip_block0,
    const float* __restrict__ steer_bias,
    const float* __restrict__ steer_gain,
    const int32_t* __restrict__ steer_flag) {
  extern __shared__ float smem[];

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;

  const int64_t slot = slot_mapping[t];
  const bool valid = (slot >= 0);
  const bool store_cache = valid && (!skip_block0 || slot >= cache_N);
  const int64_t pos = positions[t];
  const int64_t req = static_cast<int64_t>(seq_idx[t]);
  const int64_t qstart = static_cast<int64_t>(query_start[t]);

  const int64_t dst_base =
      valid ? ((slot / cache_N) * stride_c_blk + (slot % cache_N) * stride_c_n) : 0;

  // Precompute per-tap cache bases once per CTA.
  int tap_mode[4];  // 0 = zero, 1 = intra-batch x, 2 = cached
  int64_t tap_base[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int lag = 3 - k;
    const int64_t src = pos - lag;
    const int64_t row = t - lag;
    if (valid && src >= 0) {
      if (row >= qstart && row >= 0) {
        tap_mode[k] = 1;
        tap_base[k] = row * stride_x;
      } else {
        int64_t lblk = src / cache_N;
        if (lblk >= max_blocks) lblk = max_blocks - 1;
        const int64_t blk =
            static_cast<int64_t>(block_table[req * stride_bt + lblk]);
        tap_mode[k] = 2;
        tap_base[k] = blk * stride_c_blk + (src % cache_N) * stride_c_n;
      }
    } else {
      tap_mode[k] = 0;
      tap_base[k] = 0;
    }
  }

  const int64_t row_off = t * D;
  for (int64_t c = tid; c < D; c += BLOCK_GENERIC) {
    const __nv_bfloat16 cur_b = x_ptr[t * stride_x + c];
    const float cur_f = __bfloat162float(cur_b);
    const int64_t head = c / stream_width;
    const int64_t col = stream_offset + (c % stream_width);
    const int64_t cache_col = head * stride_c_h + col;

    if (store_cache) {
      cache_ptr[dst_base + cache_col] = cur_b;
    }

    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (tap_mode[k] != 0) {
        const float xt =
            (tap_mode[k] == 1)
                ? ((k == 3) ? cur_f : __bfloat162float(x_ptr[tap_base[k] + c]))
                : __bfloat162float(cache_ptr[tap_base[k] + cache_col]);
        const float w =
            (conv_w_bf16 != nullptr)
                ? __bfloat162float(conv_w_bf16[c * 4 + k])
                : __bfloat162float(__float2bfloat16_rn(conv_w_fp32[c * 4 + k]));
        acc = fmaf(xt, w, acc);
      }
    }

    const float y_f = __fmul_rn(__fadd_rn(acc, cur_f), kConvScale);
    __nv_bfloat16 y_b = __float2bfloat16_rn(y_f);
    if (steer_flag != nullptr && *steer_flag != 0) {
      const float sv = fmaf(__bfloat162float(y_b), 1.0f + steer_gain[c], steer_bias[c]);
      y_b = __float2bfloat16_rn(sv);
    }

    if (addend_ptr != nullptr || residual_ptr != nullptr) {
      float racc =
          (addend_ptr != nullptr) ? __bfloat162float(addend_ptr[row_off + c]) : 0.0f;
      if (residual_ptr != nullptr) {
        racc = __fadd_rn(__bfloat162float(residual_ptr[row_off + c]), racc);
      }
      y_b = __float2bfloat16_rn(__fadd_rn(racc, __bfloat162float(y_b)));
    }

    conv_out_ptr[row_off + c] = y_b;
  }

  // Matches conv_mix.py:110-118: last = conv_out if last is None else last;
  // addend = None if last is None else conv_out.
  const __nv_bfloat16* ar_last = (last_ptr == nullptr) ? conv_out_ptr : last_ptr;
  const __nv_bfloat16* ar_addend = (last_ptr == nullptr) ? nullptr : conv_out_ptr;

  attn_res_generic_body<__nv_bfloat16>(
      t,
      T,
      D,
      N_STACK,
      Q,
      stack_ptr,
      stack_stride_s,
      stack_stride_t,
      ar_last,
      ar_addend,
      queries,
      norm_w_bf16,
      norm_w_fp32,
      norm_stride,
      out_bf16,
      out_fp32,
      eps,
      norm_eps,
      /*normalize_values=*/true,
      smem);
}

template <typename SrcT>
__global__ void __launch_bounds__(BLOCK_GENERIC) attn_res_generic_kernel(
    const SrcT* __restrict__ stack_ptr,
    int64_t stack_stride_s,
    int64_t stack_stride_t,
    const SrcT* __restrict__ last_ptr,
    const SrcT* __restrict__ addend_ptr,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const float* __restrict__ norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int64_t T,
    int64_t D,
    int64_t N_STACK,
    int64_t Q,
    float norm_eps,
    bool normalize_values,
    float eps) {
  extern __shared__ float smem[];
  const int64_t t = static_cast<int64_t>(blockIdx.x);

  attn_res_generic_body<SrcT>(
      t,
      T,
      D,
      N_STACK,
      Q,
      stack_ptr,
      stack_stride_s,
      stack_stride_t,
      last_ptr,
      addend_ptr,
      queries,
      norm_w_bf16,
      norm_w_fp32,
      norm_stride,
      out_bf16,
      out_fp32,
      eps,
      norm_eps,
      normalize_values,
      smem);
}

// ============================================================================
// Template dispatch helpers for fast path (NS in 1..7, Q in 1..4)
// ============================================================================

template <int NS>
void dispatch_conv_mix_fast_q(
    int64_t Q,
    int64_t T,
    cudaStream_t stream,
    const __nv_bfloat16* x_ptr,
    int64_t stride_x,
    const __nv_bfloat16* conv_w_bf16,
    const float* conv_w_fp32,
    __nv_bfloat16* cache_ptr,
    int64_t stride_c_blk,
    int64_t stride_c_h,
    int64_t stride_c_n,
    int64_t cache_N,
    int64_t stream_offset,
    int64_t stream_width,
    bool vec_cache,
    const int64_t* positions,
    const int32_t* block_table,
    int64_t stride_bt,
    int64_t max_blocks,
    const int32_t* seq_idx,
    const int64_t* slot_mapping,
    const int32_t* query_start,
    __nv_bfloat16* conv_out_ptr,
    const __nv_bfloat16* residual_ptr,
    const __nv_bfloat16* addend_ptr,
    const __nv_bfloat16* stack_ptr,
    int64_t stack_stride_s,
    const __nv_bfloat16* last_ptr,
    const float* queries,
    const __nv_bfloat16* norm_w_bf16,
    const float* norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    float norm_eps,
    float eps,
    bool skip_block0,
    const float* steer_bias,
    const float* steer_gain,
    const int32_t* steer_flag) {
  dim3 grid(static_cast<unsigned int>(T));
  dim3 block(THREADS_FAST);
  switch (Q) {
    case 1:
      conv_mix_fast_kernel<NS, 1><<<grid, block, 0, stream>>>(
          x_ptr, stride_x, conv_w_bf16, conv_w_fp32, cache_ptr,
          stride_c_blk, stride_c_h, stride_c_n, cache_N,
          stream_offset, stream_width, vec_cache,
          positions, block_table, stride_bt, max_blocks,
          seq_idx, slot_mapping, query_start,
          conv_out_ptr, residual_ptr, addend_ptr,
          stack_ptr, stack_stride_s, last_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride,
          out_bf16, out_fp32, T, norm_eps, eps, skip_block0,
          steer_bias, steer_gain, steer_flag);
      break;
    case 2:
      conv_mix_fast_kernel<NS, 2><<<grid, block, 0, stream>>>(
          x_ptr, stride_x, conv_w_bf16, conv_w_fp32, cache_ptr,
          stride_c_blk, stride_c_h, stride_c_n, cache_N,
          stream_offset, stream_width, vec_cache,
          positions, block_table, stride_bt, max_blocks,
          seq_idx, slot_mapping, query_start,
          conv_out_ptr, residual_ptr, addend_ptr,
          stack_ptr, stack_stride_s, last_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride,
          out_bf16, out_fp32, T, norm_eps, eps, skip_block0,
          steer_bias, steer_gain, steer_flag);
      break;
    case 3:
      conv_mix_fast_kernel<NS, 3><<<grid, block, 0, stream>>>(
          x_ptr, stride_x, conv_w_bf16, conv_w_fp32, cache_ptr,
          stride_c_blk, stride_c_h, stride_c_n, cache_N,
          stream_offset, stream_width, vec_cache,
          positions, block_table, stride_bt, max_blocks,
          seq_idx, slot_mapping, query_start,
          conv_out_ptr, residual_ptr, addend_ptr,
          stack_ptr, stack_stride_s, last_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride,
          out_bf16, out_fp32, T, norm_eps, eps, skip_block0,
          steer_bias, steer_gain, steer_flag);
      break;
    case 4:
      conv_mix_fast_kernel<NS, 4><<<grid, block, 0, stream>>>(
          x_ptr, stride_x, conv_w_bf16, conv_w_fp32, cache_ptr,
          stride_c_blk, stride_c_h, stride_c_n, cache_N,
          stream_offset, stream_width, vec_cache,
          positions, block_table, stride_bt, max_blocks,
          seq_idx, slot_mapping, query_start,
          conv_out_ptr, residual_ptr, addend_ptr,
          stack_ptr, stack_stride_s, last_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride,
          out_bf16, out_fp32, T, norm_eps, eps, skip_block0,
          steer_bias, steer_gain, steer_flag);
      break;
  }
}

template <int NS>
void dispatch_attn_res_fast_q(
    int64_t Q,
    int64_t T,
    cudaStream_t stream,
    const __nv_bfloat16* stack_ptr,
    int64_t stack_stride_s,
    const __nv_bfloat16* last_ptr,
    const __nv_bfloat16* addend_ptr,
    const float* queries,
    const __nv_bfloat16* norm_w_bf16,
    const float* norm_w_fp32,
    int64_t norm_stride,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    float norm_eps,
    bool normalize_values,
    float eps) {
  dim3 grid(static_cast<unsigned int>(T));
  dim3 block(THREADS_FAST);
  switch (Q) {
    case 1:
      attn_res_fast_kernel<NS, 1><<<grid, block, 0, stream>>>(
          stack_ptr, stack_stride_s, last_ptr, addend_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride, out_bf16, out_fp32,
          T, norm_eps, normalize_values, eps);
      break;
    case 2:
      attn_res_fast_kernel<NS, 2><<<grid, block, 0, stream>>>(
          stack_ptr, stack_stride_s, last_ptr, addend_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride, out_bf16, out_fp32,
          T, norm_eps, normalize_values, eps);
      break;
    case 3:
      attn_res_fast_kernel<NS, 3><<<grid, block, 0, stream>>>(
          stack_ptr, stack_stride_s, last_ptr, addend_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride, out_bf16, out_fp32,
          T, norm_eps, normalize_values, eps);
      break;
    case 4:
      attn_res_fast_kernel<NS, 4><<<grid, block, 0, stream>>>(
          stack_ptr, stack_stride_s, last_ptr, addend_ptr, queries,
          norm_w_bf16, norm_w_fp32, norm_stride, out_bf16, out_fp32,
          T, norm_eps, normalize_values, eps);
      break;
  }
}

}  // namespace

// ============================================================================
// Public entry points
// ============================================================================

torch::Tensor conv_mix_cuda(
    const torch::Tensor& x,
    const torch::Tensor& conv_weight,
    torch::Tensor& cache,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_idx,
    const torch::Tensor& slot_mapping,
    const torch::Tensor& query_start,
    int64_t stream_offset,
    int64_t stream_width,
    torch::Tensor& conv_out,
    const std::optional<torch::Tensor>& residual,
    const std::optional<torch::Tensor>& addend,
    const torch::Tensor& stack,
    const std::optional<torch::Tensor>& last,
    const torch::Tensor& queries,
    const std::optional<torch::Tensor>& norm_weight,
    double norm_eps,
    double eps,
    const std::optional<torch::Tensor>& steer_bias,
    const std::optional<torch::Tensor>& steer_gain,
    const std::optional<torch::Tensor>& steer_flag) {
  TORCH_CHECK(conv_out.is_cuda() && x.is_cuda() && cache.is_cuda(),
              "conv_mix_cuda: tensors must be on CUDA");
  TORCH_CHECK(conv_out.dim() == 2 && conv_out.is_contiguous(),
              "conv_mix_cuda: conv_out must be contiguous 2D [T, D]");
  TORCH_CHECK(conv_out.scalar_type() == torch::kBFloat16 &&
                  x.scalar_type() == torch::kBFloat16 &&
                  cache.scalar_type() == torch::kBFloat16,
              "conv_mix_cuda: x, cache, and conv_out must be bfloat16");

  const int64_t T = conv_out.size(0);
  const int64_t D = conv_out.size(1);
  const int64_t Q = queries.size(0);
  const bool has_norm = norm_weight.has_value() && norm_weight->defined();

  const auto out_dtype = has_norm ? conv_out.scalar_type() : torch::kFloat32;
  auto out = torch::empty(
      {Q, T, D}, torch::TensorOptions().dtype(out_dtype).device(conv_out.device()));

  if (T == 0 || Q == 0 || D == 0) {
    return out;
  }

  TORCH_CHECK(x.dim() == 2 && x.size(0) == T && x.size(1) == D && x.stride(1) == 1,
              "conv_mix_cuda: x must be [T, D] with stride(1) == 1");
  TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.size(0) == D &&
                  conv_weight.size(1) == 4 && conv_weight.is_contiguous(),
              "conv_mix_cuda: conv_weight must be contiguous [D, 4]");
  TORCH_CHECK(conv_weight.scalar_type() == torch::kBFloat16 ||
                  conv_weight.scalar_type() == torch::kFloat32,
              "conv_mix_cuda: conv_weight must be bf16 or fp32");
  TORCH_CHECK(cache.dim() == 4 && cache.stride(3) == 1 &&
                  D == cache.size(1) * stream_width,
              "conv_mix_cuda: invalid cache shape/stride");
  TORCH_CHECK(positions.is_contiguous() && positions.scalar_type() == torch::kInt64 &&
                  slot_mapping.is_contiguous() &&
                  slot_mapping.scalar_type() == torch::kInt64,
              "conv_mix_cuda: positions and slot_mapping must be contiguous int64");
  TORCH_CHECK(seq_idx.is_contiguous() && seq_idx.scalar_type() == torch::kInt32 &&
                  query_start.is_contiguous() &&
                  query_start.scalar_type() == torch::kInt32,
              "conv_mix_cuda: seq_idx and query_start must be contiguous int32");
  TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  block_table.scalar_type() == torch::kInt32,
              "conv_mix_cuda: block_table must be 2D int32 with stride(1) == 1");
  TORCH_CHECK(stack.dim() == 3 && stack.size(1) == T && stack.size(2) == D &&
                  stack.stride(2) == 1 && stack.scalar_type() == torch::kBFloat16,
              "conv_mix_cuda: stack must be bf16 [N_STACK, T, D] with stride(2) == 1");
  TORCH_CHECK(queries.dim() == 2 && queries.size(1) == D && queries.is_contiguous() &&
                  queries.scalar_type() == torch::kFloat32,
              "conv_mix_cuda: queries must be contiguous fp32 [Q, D]");

  const bool has_res = residual.has_value() && residual->defined();
  const bool has_addend = addend.has_value() && addend->defined();
  const bool has_last = last.has_value() && last->defined();

  const __nv_bfloat16* res_ptr = nullptr;
  if (has_res) {
    TORCH_CHECK(residual->is_contiguous() && residual->sizes() == conv_out.sizes() &&
                    residual->scalar_type() == torch::kBFloat16,
                "conv_mix_cuda: residual must be contiguous bf16 [T, D]");
    res_ptr = reinterpret_cast<const __nv_bfloat16*>(
        residual->data_ptr<at::BFloat16>());
  }
  const __nv_bfloat16* addend_ptr = nullptr;
  if (has_addend) {
    TORCH_CHECK(addend->is_contiguous() && addend->sizes() == conv_out.sizes() &&
                    addend->scalar_type() == torch::kBFloat16,
                "conv_mix_cuda: addend must be contiguous bf16 [T, D]");
    addend_ptr = reinterpret_cast<const __nv_bfloat16*>(
        addend->data_ptr<at::BFloat16>());
  }
  const __nv_bfloat16* last_ptr = nullptr;
  if (has_last) {
    TORCH_CHECK(last->is_contiguous() && last->sizes() == conv_out.sizes() &&
                    last->scalar_type() == torch::kBFloat16,
                "conv_mix_cuda: last must be contiguous bf16 [T, D]");
    last_ptr = reinterpret_cast<const __nv_bfloat16*>(
        last->data_ptr<at::BFloat16>());
  }

  const __nv_bfloat16* norm_w_bf16 = nullptr;
  const float* norm_w_fp32 = nullptr;
  int64_t norm_stride = D;
  if (has_norm) {
    const auto& nw = *norm_weight;
    TORCH_CHECK(nw.stride(-1) == 1 &&
                    ((nw.dim() == 2 && nw.size(0) == Q && nw.size(1) == D) ||
                     (nw.dim() == 1 && Q == 1 && nw.size(0) == D)),
                "conv_mix_cuda: norm_weight must be [Q, D] (or [D] for Q==1) with stride(-1)==1");
    norm_stride = (nw.dim() == 2) ? nw.stride(0) : D;
    if (nw.scalar_type() == torch::kBFloat16) {
      norm_w_bf16 = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
    } else if (nw.scalar_type() == torch::kFloat32) {
      norm_w_fp32 = nw.data_ptr<float>();
    } else {
      TORCH_CHECK(false, "conv_mix_cuda: norm_weight must be bf16 or fp32");
    }
  }

  const c10::cuda::CUDAGuard device_guard(conv_out.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* x_ptr =
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const int64_t stride_x = x.stride(0);
  const __nv_bfloat16* conv_w_bf16 =
      (conv_weight.scalar_type() == torch::kBFloat16)
          ? reinterpret_cast<const __nv_bfloat16*>(conv_weight.data_ptr<at::BFloat16>())
          : nullptr;
  const float* conv_w_fp32 = (conv_weight.scalar_type() == torch::kFloat32)
                                 ? conv_weight.data_ptr<float>()
                                 : nullptr;
  auto* cache_ptr =
      reinterpret_cast<__nv_bfloat16*>(cache.data_ptr<at::BFloat16>());
  const int64_t stride_c_blk = cache.stride(0);
  const int64_t stride_c_h = cache.stride(1);
  const int64_t stride_c_n = cache.stride(2);
  const int64_t cache_N = cache.size(2);
  const int64_t stride_bt = block_table.stride(0);
  const int64_t max_blocks = block_table.size(1);

  auto* conv_out_ptr =
      reinterpret_cast<__nv_bfloat16*>(conv_out.data_ptr<at::BFloat16>());
  const int64_t N_STACK = stack.size(0);
  const __nv_bfloat16* stack_ptr =
      (N_STACK > 0)
          ? reinterpret_cast<const __nv_bfloat16*>(stack.data_ptr<at::BFloat16>())
          : nullptr;
  const int64_t stack_stride_s = stack.stride(0);
  const int64_t stack_stride_t = stack.stride(1);
  const float* queries_ptr = queries.data_ptr<float>();

  __nv_bfloat16* out_bf16 =
      has_norm ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
               : nullptr;
  float* out_fp32 = has_norm ? nullptr : out.data_ptr<float>();

  const bool has_steer =
      steer_flag.has_value() && steer_flag->defined() &&
      steer_bias.has_value() && steer_bias->defined() &&
      steer_gain.has_value() && steer_gain->defined();
  const float* steer_bias_ptr = nullptr;
  const float* steer_gain_ptr = nullptr;
  const int32_t* steer_flag_ptr = nullptr;
  if (has_steer) {
    TORCH_CHECK(steer_bias->is_cuda() && steer_bias->is_contiguous() &&
                    steer_bias->scalar_type() == torch::kFloat32 &&
                    steer_bias->dim() == 1 && steer_bias->size(0) == D,
                "conv_mix_cuda: steer_bias must be contiguous fp32 [D]");
    TORCH_CHECK(steer_gain->is_cuda() && steer_gain->is_contiguous() &&
                    steer_gain->scalar_type() == torch::kFloat32 &&
                    steer_gain->dim() == 1 && steer_gain->size(0) == D,
                "conv_mix_cuda: steer_gain must be contiguous fp32 [D]");
    TORCH_CHECK(steer_flag->is_cuda() && steer_flag->scalar_type() == torch::kInt32 &&
                    steer_flag->numel() >= 1,
                "conv_mix_cuda: steer_flag must be int32[1+] on CUDA");
    steer_bias_ptr = steer_bias->data_ptr<float>();
    steer_gain_ptr = steer_gain->data_ptr<float>();
    steer_flag_ptr = steer_flag->data_ptr<int32_t>();
  }

  const bool fast_ok =
      (D == D_FAST) && (N_STACK >= 0 && N_STACK <= 6) && (Q >= 1 && Q <= 4) &&
      (stride_x % 8 == 0) && is_aligned16(x_ptr) && is_aligned16(conv_out_ptr) &&
      is_aligned16(queries_ptr) &&
      (conv_w_bf16 ? is_aligned16(conv_w_bf16) : is_aligned16(conv_w_fp32)) &&
      (!has_res || is_aligned16(res_ptr)) &&
      (!has_addend || is_aligned16(addend_ptr)) &&
      (!has_last || is_aligned16(last_ptr)) &&
      (!has_steer || (is_aligned16(steer_bias_ptr) && is_aligned16(steer_gain_ptr))) &&
      (N_STACK == 0 || ((T == 1 || stack_stride_t == D_FAST) &&
                        (stack_stride_s % 8 == 0) && is_aligned16(stack_ptr))) &&
      (!has_norm ||
       (norm_w_bf16 ? ((norm_stride % 8 == 0) && is_aligned16(norm_w_bf16))
                    : ((norm_stride % 4 == 0) && is_aligned16(norm_w_fp32)))) &&
      (has_norm ? is_aligned16(out_bf16) : is_aligned16(out_fp32));

  const bool skip_block0 = conv_tail_enabled();

  if (fast_ok) {
    const bool vec_cache = (stream_width % 8 == 0) && (stream_offset % 8 == 0) &&
                           (stride_c_blk % 8 == 0) && (stride_c_h % 8 == 0) &&
                           (stride_c_n % 8 == 0) && is_aligned16(cache_ptr);
    const int64_t NS = N_STACK + 1;
    switch (NS) {
#define LAUNCH_CM(NS_VAL)                                                  \
  case NS_VAL:                                                             \
    dispatch_conv_mix_fast_q<NS_VAL>(                                      \
        Q, T, stream, x_ptr, stride_x, conv_w_bf16, conv_w_fp32,           \
        cache_ptr, stride_c_blk, stride_c_h, stride_c_n, cache_N,          \
        stream_offset, stream_width, vec_cache,                            \
        positions.data_ptr<int64_t>(), block_table.data_ptr<int32_t>(),    \
        stride_bt, max_blocks, seq_idx.data_ptr<int32_t>(),                \
        slot_mapping.data_ptr<int64_t>(), query_start.data_ptr<int32_t>(), \
        conv_out_ptr, res_ptr, addend_ptr, stack_ptr, stack_stride_s,      \
        last_ptr, queries_ptr, norm_w_bf16, norm_w_fp32, norm_stride,      \
        out_bf16, out_fp32, static_cast<float>(norm_eps),                  \
        static_cast<float>(eps), skip_block0, steer_bias_ptr,              \
        steer_gain_ptr, steer_flag_ptr);                                   \
    break;
      LAUNCH_CM(1)
      LAUNCH_CM(2)
      LAUNCH_CM(3)
      LAUNCH_CM(4)
      LAUNCH_CM(5)
      LAUNCH_CM(6)
      LAUNCH_CM(7)
#undef LAUNCH_CM
    }
  } else {
    const int64_t NS = N_STACK + 1;
    const size_t smem_bytes =
        static_cast<size_t>(2 * NS + (BLOCK_GENERIC / 32)) * sizeof(float);
    conv_mix_generic_kernel<<<dim3(static_cast<unsigned int>(T)),
                              dim3(BLOCK_GENERIC), smem_bytes, stream>>>(
        x_ptr, stride_x, conv_w_bf16, conv_w_fp32, cache_ptr,
        stride_c_blk, stride_c_h, stride_c_n, cache_N,
        stream_offset, stream_width,
        positions.data_ptr<int64_t>(), block_table.data_ptr<int32_t>(),
        stride_bt, max_blocks, seq_idx.data_ptr<int32_t>(),
        slot_mapping.data_ptr<int64_t>(), query_start.data_ptr<int32_t>(),
        conv_out_ptr, res_ptr, addend_ptr,
        stack_ptr, stack_stride_s, stack_stride_t, last_ptr, queries_ptr,
        norm_w_bf16, norm_w_fp32, norm_stride, out_bf16, out_fp32,
        T, D, N_STACK, Q, static_cast<float>(norm_eps), static_cast<float>(eps),
        skip_block0, steer_bias_ptr, steer_gain_ptr, steer_flag_ptr);
  }

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor attn_res_cuda(
    const torch::Tensor& stack,
    const torch::Tensor& last,
    const std::optional<torch::Tensor>& addend,
    const torch::Tensor& queries,
    const std::optional<torch::Tensor>& norm_weight,
    double norm_eps,
    bool normalize_values,
    double eps) {
  TORCH_CHECK(last.is_cuda() && stack.is_cuda() && queries.is_cuda(),
              "attn_res_cuda: tensors must be on CUDA");
  TORCH_CHECK(last.dim() == 2 && last.is_contiguous(),
              "attn_res_cuda: last must be contiguous 2D [T, D]");
  TORCH_CHECK(last.scalar_type() == torch::kBFloat16 ||
                  last.scalar_type() == torch::kFloat32,
              "attn_res_cuda: last must be bf16 or fp32");

  const int64_t T = last.size(0);
  const int64_t D = last.size(1);
  const int64_t Q = queries.size(0);
  const bool has_norm = norm_weight.has_value() && norm_weight->defined();

  const auto out_dtype = has_norm ? last.scalar_type() : torch::kFloat32;
  auto out = torch::empty(
      {Q, T, D}, torch::TensorOptions().dtype(out_dtype).device(last.device()));

  if (T == 0 || Q == 0 || D == 0) {
    return out;
  }

  TORCH_CHECK(stack.dim() == 3 && stack.size(1) == T && stack.size(2) == D &&
                  stack.stride(2) == 1 && stack.scalar_type() == last.scalar_type(),
              "attn_res_cuda: stack must match last dtype and [N_STACK, T, D]");
  TORCH_CHECK(queries.dim() == 2 && queries.size(1) == D && queries.is_contiguous() &&
                  queries.scalar_type() == torch::kFloat32,
              "attn_res_cuda: queries must be contiguous fp32 [Q, D]");

  const bool has_addend = addend.has_value() && addend->defined();
  if (has_addend) {
    TORCH_CHECK(addend->is_contiguous() && addend->sizes() == last.sizes() &&
                    addend->scalar_type() == last.scalar_type(),
                "attn_res_cuda: addend must be contiguous [T, D] matching last dtype");
  }

  const __nv_bfloat16* norm_w_bf16 = nullptr;
  const float* norm_w_fp32 = nullptr;
  int64_t norm_stride = D;
  if (has_norm) {
    const auto& nw = *norm_weight;
    TORCH_CHECK(nw.stride(-1) == 1 &&
                    ((nw.dim() == 2 && nw.size(0) == Q && nw.size(1) == D) ||
                     (nw.dim() == 1 && Q == 1 && nw.size(0) == D)),
                "attn_res_cuda: norm_weight must be [Q, D] (or [D] for Q==1) with stride(-1)==1");
    norm_stride = (nw.dim() == 2) ? nw.stride(0) : D;
    if (nw.scalar_type() == torch::kBFloat16) {
      norm_w_bf16 = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
    } else if (nw.scalar_type() == torch::kFloat32) {
      norm_w_fp32 = nw.data_ptr<float>();
    } else {
      TORCH_CHECK(false, "attn_res_cuda: norm_weight must be bf16 or fp32");
    }
  }

  const c10::cuda::CUDAGuard device_guard(last.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  const int64_t N_STACK = stack.size(0);
  const int64_t stack_stride_s = stack.stride(0);
  const int64_t stack_stride_t = stack.stride(1);
  const float* queries_ptr = queries.data_ptr<float>();

  if (last.scalar_type() == torch::kBFloat16) {
    const __nv_bfloat16* stack_ptr =
        (N_STACK > 0)
            ? reinterpret_cast<const __nv_bfloat16*>(stack.data_ptr<at::BFloat16>())
            : nullptr;
    const auto* last_ptr =
        reinterpret_cast<const __nv_bfloat16*>(last.data_ptr<at::BFloat16>());
    const __nv_bfloat16* addend_ptr =
        has_addend
            ? reinterpret_cast<const __nv_bfloat16*>(addend->data_ptr<at::BFloat16>())
            : nullptr;
    __nv_bfloat16* out_bf16 =
        has_norm ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
                 : nullptr;
    float* out_fp32 = has_norm ? nullptr : out.data_ptr<float>();

    const bool fast_ok =
        (D == D_FAST) && (N_STACK >= 0 && N_STACK <= 6) && (Q >= 1 && Q <= 4) &&
        is_aligned16(last_ptr) && is_aligned16(queries_ptr) &&
        (!has_addend || is_aligned16(addend_ptr)) &&
        (N_STACK == 0 || ((T == 1 || stack_stride_t == D_FAST) &&
                          (stack_stride_s % 8 == 0) && is_aligned16(stack_ptr))) &&
        (!has_norm ||
         (norm_w_bf16 ? ((norm_stride % 8 == 0) && is_aligned16(norm_w_bf16))
                      : ((norm_stride % 4 == 0) && is_aligned16(norm_w_fp32)))) &&
        (has_norm ? is_aligned16(out_bf16) : is_aligned16(out_fp32));

    if (fast_ok) {
      const int64_t NS = N_STACK + 1;
      switch (NS) {
#define LAUNCH_AR(NS_VAL)                                                   \
  case NS_VAL:                                                              \
    dispatch_attn_res_fast_q<NS_VAL>(                                       \
        Q, T, stream, stack_ptr, stack_stride_s, last_ptr, addend_ptr,      \
        queries_ptr, norm_w_bf16, norm_w_fp32, norm_stride, out_bf16,       \
        out_fp32, static_cast<float>(norm_eps), normalize_values,           \
        static_cast<float>(eps));                                           \
    break;
        LAUNCH_AR(1)
        LAUNCH_AR(2)
        LAUNCH_AR(3)
        LAUNCH_AR(4)
        LAUNCH_AR(5)
        LAUNCH_AR(6)
        LAUNCH_AR(7)
#undef LAUNCH_AR
      }
    } else {
      const int64_t NS = N_STACK + 1;
      const size_t smem_bytes =
          static_cast<size_t>(2 * NS + (BLOCK_GENERIC / 32)) * sizeof(float);
      attn_res_generic_kernel<__nv_bfloat16>
          <<<dim3(static_cast<unsigned int>(T)), dim3(BLOCK_GENERIC), smem_bytes,
             stream>>>(
              stack_ptr, stack_stride_s, stack_stride_t, last_ptr, addend_ptr,
              queries_ptr, norm_w_bf16, norm_w_fp32, norm_stride,
              out_bf16, out_fp32, T, D, N_STACK, Q,
              static_cast<float>(norm_eps), normalize_values,
              static_cast<float>(eps));
    }
  } else {
    // fp32 source fallback
    const float* stack_ptr = (N_STACK > 0) ? stack.data_ptr<float>() : nullptr;
    const float* last_ptr = last.data_ptr<float>();
    const float* addend_ptr = has_addend ? addend->data_ptr<float>() : nullptr;
    float* out_fp32 = out.data_ptr<float>();
    const int64_t NS = N_STACK + 1;
    const size_t smem_bytes =
        static_cast<size_t>(2 * NS + (BLOCK_GENERIC / 32)) * sizeof(float);
    attn_res_generic_kernel<float>
        <<<dim3(static_cast<unsigned int>(T)), dim3(BLOCK_GENERIC), smem_bytes,
           stream>>>(
            stack_ptr, stack_stride_s, stack_stride_t, last_ptr, addend_ptr,
            queries_ptr, norm_w_bf16, norm_w_fp32, norm_stride,
            nullptr, out_fp32, T, D, N_STACK, Q,
            static_cast<float>(norm_eps), normalize_values,
            static_cast<float>(eps));
  }

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace inkling2_sm86
