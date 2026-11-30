// SPDX-License-Identifier: Apache-2.0
// Zero-restart, CUDA-graph-safe residual steering op for sm_86 (Ampere).
//
// Matches MLTQ/Squidling's `apply_steering` semantics:
//   if (*active_flag != 0): y[t, c] = fmaf(y[t, c], 1.0f + gain[c], bias[c])
// Because the gate lives in persistent device memory (`active_flag`), steering
// profiles can be hot-swapped live on running TP2 workers with zero CUDA graph
// recapture and zero KV-cache loss.

#include "ops_sm86.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace inkling2_sm86 {
namespace {

__global__ void apply_steering_f32_kernel(
    float* __restrict__ y,
    int64_t rows,
    int64_t cols,
    const float* __restrict__ bias,
    const float* __restrict__ gain,
    const int32_t* __restrict__ active_flag) {
  if (*active_flag == 0) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * cols;
  if (idx >= total) return;
  const int64_t c = idx % cols;
  y[idx] = fmaf(y[idx], 1.0f + gain[c], bias[c]);
}

__global__ void apply_steering_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    int64_t rows,
    int64_t cols,
    const float* __restrict__ bias,
    const float* __restrict__ gain,
    const int32_t* __restrict__ active_flag) {
  if (*active_flag == 0) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * cols;
  if (idx >= total) return;
  const int64_t c = idx % cols;
  const float v = __bfloat162float(y[idx]);
  y[idx] = __float2bfloat16_rn(fmaf(v, 1.0f + gain[c], bias[c]));
}

}  // namespace

void apply_steering_cuda(
    torch::Tensor& y,
    const torch::Tensor& bias,
    const torch::Tensor& gain,
    const torch::Tensor& active_flag) {
  TORCH_CHECK(y.is_cuda() && bias.is_cuda() && gain.is_cuda() && active_flag.is_cuda(),
              "apply_steering_: CUDA tensors required");
  TORCH_CHECK(y.dim() == 2 && y.is_contiguous(), "apply_steering_: y must be contiguous 2D [T, H]");
  TORCH_CHECK(bias.dim() == 1 && gain.dim() == 1 && bias.size(0) == y.size(1) && gain.size(0) == y.size(1),
              "apply_steering_: bias/gain must be 1D [H]");
  TORCH_CHECK(bias.scalar_type() == torch::kFloat32 && gain.scalar_type() == torch::kFloat32,
              "apply_steering_: bias/gain must be float32");
  TORCH_CHECK(active_flag.scalar_type() == torch::kInt32 && active_flag.numel() >= 1,
              "apply_steering_: active_flag must be int32[1+]");

  const int64_t rows = y.size(0);
  const int64_t cols = y.size(1);
  const int64_t total = rows * cols;
  if (total == 0) return;

  c10::cuda::CUDAGuard device_guard(y.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  constexpr int kThreads = 256;
  const unsigned grid = static_cast<unsigned>((total + kThreads - 1) / kThreads);
  const float* b_ptr = bias.data_ptr<float>();
  const float* g_ptr = gain.data_ptr<float>();
  const int32_t* f_ptr = active_flag.data_ptr<int32_t>();

  if (y.scalar_type() == torch::kFloat32) {
    apply_steering_f32_kernel<<<grid, kThreads, 0, stream>>>(
        y.data_ptr<float>(), rows, cols, b_ptr, g_ptr, f_ptr);
  } else if (y.scalar_type() == torch::kBFloat16) {
    apply_steering_bf16_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        rows, cols, b_ptr, g_ptr, f_ptr);
  } else {
    TORCH_CHECK(false, "apply_steering_: y must be float32 or bfloat16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace inkling2_sm86
