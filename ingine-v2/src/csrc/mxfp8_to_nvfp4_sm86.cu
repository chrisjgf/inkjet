// SPDX-License-Identifier: Apache-2.0
// Load-time MXFP8 -> NVFP4 expert conversion kernel for sm_86 (Ampere).
//
// Adapted from MLTQ/Squidling's mxfp8_to_nvfp4 (Apache-2.0): converts Inkling-2-Mini's
// last 4 MXFP8 MoE layers (L20-L23) on GPU at load time into native NVFP4 weights,
// E4M3 16-element block scales, and per-expert FP32 outer scales (`amax / (6 * 448)`),
// ready for HummingExperts(..., nvfp4=True) with tuned sm_86 NVFP4 tiles and fused SiTU.

#include "ops_sm86.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace inkling2_sm86 {
namespace {

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  return __half2float(__half(
      __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
  return s ? __uint_as_float(static_cast<uint32_t>(s) << 23)
           : __uint_as_float(0x00400000u);
}

__device__ __forceinline__ uint8_t quant_e2m1(float x) {
  const uint8_t sgn = (x < 0.f) ? 8u : 0u;
  const float a = fabsf(x);
  uint8_t mag;
  if (a < 1.75f) {
    if (a < 0.75f) {
      mag = (a < 0.25f) ? 0u : 1u;
    } else {
      mag = (a < 1.25f) ? 2u : 3u;
    }
  } else {
    if (a < 3.5f) {
      mag = (a < 2.5f) ? 4u : 5u;
    } else {
      mag = (a < 5.0f) ? 6u : 7u;
    }
  }
  return static_cast<uint8_t>(sgn | mag);
}

// Pass 1: 1 block (256 threads) per expert -> per-expert amax -> global_scale = amax / (6 * 448).
__global__ void mxfp8_expert_amax_kernel(
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_scale,
    int64_t R,
    int64_t K,
    float* __restrict__ global_scale) {
  const int64_t e = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t blocks32 = R * (K / 32);
  const uint8_t* ew = mx_w + e * R * K;
  const uint8_t* es = mx_scale + e * blocks32;

  float mx = 0.f;
  for (int64_t b = tid; b < blocks32; b += 256) {
    const float sc = e8m0_to_f32(es[b]);
    const uint8_t* wp = ew + b * 32;
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      bmax = fmaxf(bmax, fabsf(e4m3_to_f32(wp[i])));
    }
    mx = fmaxf(mx, bmax * sc);
  }

  for (int o = 16; o > 0; o >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid < 8) {
    float v = sm[tid];
    for (int o = 4; o > 0; o >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
    }
    if (tid == 0) {
      global_scale[e] = (v > 0.f) ? (v / (6.0f * 448.0f)) : 1.0f;
    }
  }
}

// Pass 2: 1 thread per 16-element NVFP4 block -> E4M3 block scale + 8 packed E2M1 bytes.
__global__ void mxfp8_to_nvfp4_pack_kernel(
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_scale,
    const float* __restrict__ global_scale,
    int64_t E,
    int64_t R,
    int64_t K,
    uint8_t* __restrict__ nv_w,
    uint8_t* __restrict__ nv_scale) {
  const int64_t blocks16_per_e = R * (K / 16);
  const int64_t total_blocks16 = E * blocks16_per_e;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks16) return;

  const int64_t e = idx / blocks16_per_e;
  const float fac = global_scale[e];
  const float mx_sc = e8m0_to_f32(mx_scale[idx >> 1]);
  const uint8_t* src = mx_w + idx * 16;

  float v[16];
  float bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = e4m3_to_f32(src[i]) * mx_sc;
    bmax = fmaxf(bmax, fabsf(v[i]));
  }
  const float raw_sc = (fac > 0.f) ? fminf(448.0f, bmax / (6.0f * fac)) : 0.f;
  const __nv_fp8_storage_t sc_fp8 =
      __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
  nv_scale[idx] = static_cast<uint8_t>(sc_fp8);
  const float eff_sc = e4m3_to_f32(static_cast<uint8_t>(sc_fp8)) * fac;
  const float inv_sc = (eff_sc > 0.f) ? (1.0f / eff_sc) : 0.f;

  uint8_t* dst = nv_w + idx * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t c0 = quant_e2m1(v[2 * i] * inv_sc);
    const uint8_t c1 = quant_e2m1(v[2 * i + 1] * inv_sc);
    dst[i] = static_cast<uint8_t>(c0 | (c1 << 4));
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mxfp8_to_nvfp4_cuda(
    const torch::Tensor& mx_w,
    const torch::Tensor& mx_scale) {
  TORCH_CHECK(mx_w.is_cuda() && mx_scale.is_cuda(), "mxfp8_to_nvfp4: CUDA tensors required");
  TORCH_CHECK(mx_w.dim() == 3 && mx_scale.dim() == 3, "mxfp8_to_nvfp4: expected 3D [E, R, K]");
  TORCH_CHECK(mx_w.is_contiguous() && mx_scale.is_contiguous(), "mxfp8_to_nvfp4: contiguous required");
  TORCH_CHECK(
      mx_w.scalar_type() == torch::kUInt8 || mx_w.scalar_type() == torch::kFloat8_e4m3fn,
      "mxfp8_to_nvfp4: mx_w must be uint8 or float8_e4m3fn");
  TORCH_CHECK(mx_scale.scalar_type() == torch::kUInt8, "mxfp8_to_nvfp4: mx_scale must be uint8");

  const int64_t E = mx_w.size(0);
  const int64_t R = mx_w.size(1);
  const int64_t K = mx_w.size(2);
  TORCH_CHECK(K > 0 && (K % 32) == 0, "mxfp8_to_nvfp4: K must be a positive multiple of 32");
  TORCH_CHECK(
      mx_scale.size(0) == E && mx_scale.size(1) == R && mx_scale.size(2) == K / 32,
      "mxfp8_to_nvfp4: mx_scale shape mismatch");

  c10::cuda::CUDAGuard device_guard(mx_w.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(mx_w.device());
  auto opts_fp8 = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(mx_w.device());
  auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(mx_w.device());

  auto nv_w = torch::empty({E, R, K / 2}, opts_u8);
  auto nv_scale = torch::empty({E, R, K / 16}, opts_fp8);
  auto global_scale = torch::empty({E}, opts_f32);

  if (E > 0 && R > 0) {
    const auto* mx_w_ptr = reinterpret_cast<const uint8_t*>(mx_w.data_ptr());
    const auto* mx_s_ptr = mx_scale.data_ptr<uint8_t>();
    mxfp8_expert_amax_kernel<<<static_cast<unsigned>(E), 256, 0, stream>>>(
        mx_w_ptr, mx_s_ptr, R, K, global_scale.data_ptr<float>());

    const int64_t total_blocks16 = E * R * (K / 16);
    const unsigned grid = static_cast<unsigned>((total_blocks16 + 255) / 256);
    mxfp8_to_nvfp4_pack_kernel<<<grid, 256, 0, stream>>>(
        mx_w_ptr,
        mx_s_ptr,
        global_scale.data_ptr<float>(),
        E,
        R,
        K,
        nv_w.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(nv_scale.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return {nv_w, nv_scale, global_scale};
}

}  // namespace inkling2_sm86
