// SPDX-License-Identifier: Apache-2.0
// sm_86 fused TP2 MoE router + select + align kernels (ingine-v2).
//
// route_align_tp_cuda: 1..8 tokens (decode), single launch<<<128, 288>>> —
//   CTA per global expert (1..128): dot(gate_weight[expert], x[t]) for t < T,
//   reduce across the 9 warps, write g_logits[t * 128 + expert], __threadfence(),
//   then the last CTA (done == 128) selects top-8 over ALL 128 global experts
//   (sigmoid(l) + bias[e], tie-break e_a < e_b), computes the exact log-softmax
//   over the 8 selected raw logits x route_scale, maps to local expert ids via
//   [e_start, e_end), and aligns the local-expert rows (block_size BM in {8, 16})
//   with a deterministic stable-rank shared-memory scan (no cross-warp atomics).
//
// select_align_tp_cuda: 1..64 tokens (verify/prefill), <<<(T + 3) / 4, 128>>> —
//   each warp handles one token: sums partials[0..G-1, t, e] over the G groups,
//   selects top-8 over the 128 global experts, maps to local ids, then the last
//   CTA (done == gridDim.x) loads out_ids into shared memory, scans 0..T*8 - 1 in
//   row order for deterministic s_rank + s_counts, aligns, and scatters. No
//   g_counts/g_row_rank cross-CTA races; sorted_ids is 100% deterministic for
//   all 1 <= T <= 64.
//
// Both paths share parallel_align_local (prefix sum across tid < 128) and never
// call .item() on expert_bounds.

#include "ops_sm86.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

namespace inkling2_sm86 {
namespace {

constexpr int kTopK = 8;  // top-k experts per token

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
  return v;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    out[i * 2] = f.x;
    out[i * 2 + 1] = f.y;
  }
}

__device__ __forceinline__ bool is_better_sel(float s_a, int e_a, float s_b, int e_b) {
  return (s_a > s_b) || (s_a == s_b && e_a < e_b);
}

// Prefix-sum align over tid < 128 (4 warps); only tid < num_local contributes
// (tid >= num_local: c == 0, nmb == 0). Writes s_starts[tid] = mb0 * BM,
// expert_ids[mb0 + b] = tid for active blocks, and on tid == 127 writes
// *s_total_mb = mb0 + nmb and num_padded[0] = tot * BM. s_total_mb must be
// initialized by the caller before this is called.
template <int BM>
__device__ __forceinline__ void parallel_align_local(
    int tid,
    int num_local,
    const int32_t* s_counts,
    int32_t* s_starts,
    int32_t* s_total_mb,
    int32_t* expert_ids,
    int32_t* num_padded)
{
  __shared__ int32_t s_warp_tot[4];
  const int c = (tid < num_local) ? s_counts[tid] : 0;
  const int nmb = (c + (BM - 1)) / BM;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (tid < 128) {
    int v = nmb;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int x = __shfl_up_sync(0xffffffff, v, off);
      if (lane >= off) v += x;
    }
    if (lane == 31) s_warp_tot[wid] = v;
    s_starts[tid] = v - nmb;
  }
  __syncthreads();
  if (tid < 128) {
    int base = 0;
    if (wid >= 1) base += s_warp_tot[0];
    if (wid >= 2) base += s_warp_tot[1];
    if (wid >= 3) base += s_warp_tot[2];
    int mb0 = base + s_starts[tid];
    s_starts[tid] = mb0 * BM;
    if (nmb > 0) {
      for (int b = 0; b < nmb; ++b) expert_ids[mb0 + b] = tid;
    }
    if (tid == 127) {
      const int tot = mb0 + nmb;
      *s_total_mb = tot;
      num_padded[0] = tot * BM;
    }
  }
}

// Top-8 selection over the 4 loaded logits (e0..e3), shared by both kernels.
// Returns my_id/my_l on lane == k (k in 0..7); masks the winner's score so each
// k picks the next best. Softmax weight is computed separately by weight_softmax_8.
__device__ __forceinline__ void select_and_softmax(
    float s0, float s1, float s2, float s3,
    float l0, float l1, float l2, float l3,
    int e0, int e1, int e2, int e3,
    float& my_l_out, int& my_id_out)
{
  int my_id = 0; float my_l = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bs = s0; int be = e0; float bl = l0;
    if (is_better_sel(s1, e1, bs, be)) { bs = s1; be = e1; bl = l1; }
    if (is_better_sel(s2, e2, bs, be)) { bs = s2; be = e2; bl = l2; }
    if (is_better_sel(s3, e3, bs, be)) { bs = s3; be = e3; bl = l3; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float os = __shfl_xor_sync(0xffffffff, bs, off);
      int oe = __shfl_xor_sync(0xffffffff, be, off);
      float ol = __shfl_xor_sync(0xffffffff, bl, off);
      if (is_better_sel(os, oe, bs, be)) { bs = os; be = oe; bl = ol; }
    }
    if (e0 == be) s0 = -1e38f;
    else if (e1 == be) s1 = -1e38f;
    else if (e2 == be) s2 = -1e38f;
    else if (e3 == be) s3 = -1e38f;
    if ((threadIdx.x & 31) == k) { my_id = be; my_l = bl; }
  }
  my_id_out = my_id; my_l_out = my_l;
}

// Exact log-softmax over the 8 selected raw logits (lane < 8) x route_scale.
__device__ __forceinline__ float weight_softmax_8(float my_l, float route_scale)
{
  float lp = fminf(my_l, 0.0f) - log1pf(expf(-fabsf(my_l)));
  float m = lp;
  m = fmaxf(m, __shfl_xor_sync(0xff, m, 4));
  m = fmaxf(m, __shfl_xor_sync(0xff, m, 2));
  m = fmaxf(m, __shfl_xor_sync(0xff, m, 1));
  float sh = expf(lp - m);
  float r2 = sh + __shfl_xor_sync(0xff, sh, 2);
  float r4 = r2 + __shfl_xor_sync(0xff, r2, 1);
  float tot = r4 + __shfl_xor_sync(0xff, r4, 4);
  return expf(lp - (m + logf(tot))) * route_scale;
}

// Mirrors sm80_route_align_1k_v6_kernel (lines 1538-1547): local experts only.
__device__ __forceinline__ int local_expert_id(int global_id, int e_start, int e_end, bool pad)
{
  return (!pad && global_id >= e_start && global_id < e_end) ? (global_id - e_start) : -1;
}

template <int MAX_T, int BM>
__global__ void __launch_bounds__(288, 2) route_align_tp_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ bias,
    const int32_t* __restrict__ expert_bounds,
    const bool* __restrict__ is_pad,
    float* __restrict__ g_logits,
    int32_t* __restrict__ g_counter,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_src2dst,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_padded,
    int T,
    int max_pad,
    int max_mb,
    int num_local_experts,
    float route_scale)
{
  // grid=128 (1 global expert/CTA), 288 threads (9 warps x 8 cols = 2304 exact)
  const int expert = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + (int64_t)expert * 2304) + tid);
  float wf[8];
  unpack_bf16x8(wv, wf);

  __shared__ float s_part[9][MAX_T];
  #pragma unroll
  for (int t = 0; t < MAX_T; ++t) {
    if (t < T) {
      uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (int64_t)t * 2304) + tid);
      float xf[8];
      unpack_bf16x8(xv, xf);
      float acc = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc = __fmaf_rn(xf[i], wf[i], acc);
      acc = warp_sum(acc);
      if (lane == 0) s_part[wid][t] = acc;
    }
  }
  __syncthreads();
  if (wid == 0 && lane < T) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 9; ++w) tot += s_part[w][lane];
    g_logits[lane * 128 + expert] = tot;
  }
  __threadfence();
  __syncthreads();

  __shared__ bool is_last;
  if (tid == 0) {
    int done = atomicAdd(g_counter, 1) + 1;
    is_last = (done == 128);
    if (is_last) g_counter[0] = 0;
  }
  __syncthreads();
  if (!is_last) return;

  const int e_start = expert_bounds[0];
  const int e_end = expert_bounds[1];
  const int numel = T * kTopK;

  __shared__ float s_bias[128];
  __shared__ int32_t s_counts[128];
  __shared__ int32_t s_starts[128];
  __shared__ int32_t s_row_exp[MAX_T * 8];
  __shared__ int32_t s_row_rank[MAX_T * 8];
  __shared__ int32_t s_total_mb;
  if (tid < 128) { s_bias[tid] = bias[tid]; s_counts[tid] = 0; }
  __syncthreads();

  if (wid < T) {
    const int t = wid;
    const bool pad = (is_pad != nullptr) && is_pad[t];
    const int e0 = lane, e1 = lane + 32, e2 = lane + 64, e3 = lane + 96;
    const int base = t * 128;
    float l0 = __ldcg(g_logits + base + e0);
    float l1 = __ldcg(g_logits + base + e1);
    float l2 = __ldcg(g_logits + base + e2);
    float l3 = __ldcg(g_logits + base + e3);
    float s0 = __fdiv_rn(1.0f, 1.0f + expf(-l0)) + s_bias[e0];
    float s1 = __fdiv_rn(1.0f, 1.0f + expf(-l1)) + s_bias[e1];
    float s2 = __fdiv_rn(1.0f, 1.0f + expf(-l2)) + s_bias[e2];
    float s3 = __fdiv_rn(1.0f, 1.0f + expf(-l3)) + s_bias[e3];
    float my_l; int my_id;
    select_and_softmax(s0, s1, s2, s3, l0, l1, l2, l3, e0, e1, e2, e3, my_l, my_id);
    if (lane < 8) {
      const float w = weight_softmax_8(my_l, route_scale);
      const int row = t * 8 + lane;
      const int local = local_expert_id(my_id, e_start, e_end, pad);
      out_ids[row] = local;
      out_weights[row] = w;
      out_src2dst[row] = (local >= 0) ? row : -1;
      s_row_exp[row] = local;
    }
  }
  __syncthreads();

  // Parallel shared-memory rank assignment (Humming indexed GEMM rows are independent).
  for (int r = tid; r < numel; r += 288) {
    const int le = s_row_exp[r];
    if (le >= 0) s_row_rank[r] = atomicAdd(&s_counts[le], 1);
  }
  __syncthreads();

  parallel_align_local<BM>(tid, num_local_experts, s_counts, s_starts, &s_total_mb, expert_ids, num_padded);
  __syncthreads();

  // Zero-fill any unused tail of expert_ids (no uninitialized ints).
  const int tot = s_total_mb;
  for (int i = tot + tid; i < max_mb; i += 288) expert_ids[i] = 0;

  // Fill sorted_ids with the padding marker, then scatter.
  for (int i = tid; i < max_pad; i += 288) sorted_ids[i] = numel;
  __syncthreads();
  for (int r = tid; r < numel; r += 288) {
    const int le = s_row_exp[r];
    if (le >= 0) sorted_ids[s_starts[le] + s_row_rank[r]] = r;
  }
}

template <int G, int BM>
__global__ void __launch_bounds__(128) select_align_tp_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ bias,
    const int32_t* __restrict__ expert_bounds,
    const bool* __restrict__ is_pad,
    int32_t* __restrict__ g_counts,    // kept for signature compatibility; unused
    int32_t* __restrict__ g_row_rank,  // kept for signature compatibility; unused
    int32_t* __restrict__ g_done,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_src2dst,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_padded,
    int T,
    int max_pad,
    int max_mb,
    int num_local_experts,
    int G_rt,
    float route_scale)
{
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int t = blockIdx.x * 4 + wid;

  const int e_start = expert_bounds[0];
  const int e_end = expert_bounds[1];

  __shared__ float s_bias[128];
  __shared__ int32_t s_counts[128];
  __shared__ int32_t s_starts[128];
  __shared__ int32_t s_total_mb;
  __shared__ int32_t s_ids[512];
  __shared__ int32_t s_rank[512];
  s_bias[tid] = __ldg(bias + tid);
  __syncthreads();

  if (t < T) {
    const bool pad = (is_pad != nullptr) && is_pad[t];
    const int e0 = lane, e1 = lane + 32, e2 = lane + 64, e3 = lane + 96;
    const int64_t sg = (int64_t)T * 128;
    const int64_t base = (int64_t)t * 128;
    float l0, l1, l2, l3;
    if constexpr (G == 3) {
      l0 = partials[base + e0] + partials[sg + base + e0] + partials[2 * sg + base + e0];
      l1 = partials[base + e1] + partials[sg + base + e1] + partials[2 * sg + base + e1];
      l2 = partials[base + e2] + partials[sg + base + e2] + partials[2 * sg + base + e2];
      l3 = partials[base + e3] + partials[sg + base + e3] + partials[2 * sg + base + e3];
    } else if constexpr (G == 1) {
      l0 = partials[base + e0];
      l1 = partials[base + e1];
      l2 = partials[base + e2];
      l3 = partials[base + e3];
    } else {
      l0 = 0.0f; l1 = 0.0f; l2 = 0.0f; l3 = 0.0f;
      for (int i = 0; i < G_rt; ++i) {
        const int64_t off = (int64_t)i * sg + base;
        l0 += partials[off + e0];
        l1 += partials[off + e1];
        l2 += partials[off + e2];
        l3 += partials[off + e3];
      }
    }
    float s0 = __fdiv_rn(1.0f, 1.0f + expf(-l0)) + s_bias[e0];
    float s1 = __fdiv_rn(1.0f, 1.0f + expf(-l1)) + s_bias[e1];
    float s2 = __fdiv_rn(1.0f, 1.0f + expf(-l2)) + s_bias[e2];
    float s3 = __fdiv_rn(1.0f, 1.0f + expf(-l3)) + s_bias[e3];
    float my_l; int my_id;
    select_and_softmax(s0, s1, s2, s3, l0, l1, l2, l3, e0, e1, e2, e3, my_l, my_id);
    if (lane < 8) {
      const float w = weight_softmax_8(my_l, route_scale);
      const int row = t * 8 + lane;
      const int local = local_expert_id(my_id, e_start, e_end, pad);
      out_ids[row] = local;
      out_weights[row] = w;
      out_src2dst[row] = (local >= 0) ? row : -1;
    }
  }
  __syncthreads();
  __threadfence();

  __shared__ bool is_last;
  if (tid == 0) {
    int done = atomicAdd(g_done, 1) + 1;
    is_last = (done == (int)gridDim.x);
    if (is_last) g_done[0] = 0;
  }
  __syncthreads();
  if (!is_last) return;

  const int numel = T * kTopK;

  // Load all local ids into shared, zero counts, deterministic row-order scan.
  for (int i = tid; i < numel; i += 128) s_ids[i] = __ldcg(out_ids + i);
  __syncthreads();
  s_counts[tid] = 0;
  __syncthreads();

  for (int r = tid; r < numel; r += 128) {
    const int le = s_ids[r];
    if (le >= 0) s_rank[r] = atomicAdd(&s_counts[le], 1);
  }
  __syncthreads();

  parallel_align_local<BM>(tid, num_local_experts, s_counts, s_starts, &s_total_mb, expert_ids, num_padded);
  __syncthreads();

  // Zero-fill any unused tail of expert_ids (no uninitialized ints).
  const int tot = s_total_mb;
  for (int i = tot + tid; i < max_mb; i += 128) expert_ids[i] = 0;

  // Fill sorted_ids with the padding marker, then scatter.
  for (int i = tid; i < max_pad; i += 128) sorted_ids[i] = numel;
  __syncthreads();
  for (int r = tid; r < numel; r += 128) {
    const int le = s_ids[r];
    if (le >= 0) sorted_ids[s_starts[le] + s_rank[r]] = r;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
route_align_tp_cuda(
    const torch::Tensor& x,
    const torch::Tensor& gate_weight,
    const torch::Tensor& bias,
    const torch::Tensor& expert_bounds,
    const std::optional<torch::Tensor>& is_padding,
    torch::Tensor& g_logits,
    torch::Tensor& g_counter,
    double route_scale,
    int64_t block_size,
    int64_t num_local_experts)
{
  TORCH_CHECK(x.is_cuda() && gate_weight.is_cuda() && bias.is_cuda() && expert_bounds.is_cuda(),
              "route_align_tp_cuda: tensors must be on CUDA");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
              "route_align_tp_cuda: x must be contiguous bf16 [T, 2304]");
  const int64_t T = x.size(0);
  TORCH_CHECK(x.size(1) == 2304, "route_align_tp_cuda: x must have 2304 cols (x.size(1) == 2304)");
  TORCH_CHECK(T >= 1 && T <= 8, "route_align_tp_cuda: 1 <= T <= 8");
  TORCH_CHECK(gate_weight.dim() == 2 && gate_weight.is_contiguous() &&
                  gate_weight.scalar_type() == torch::kBFloat16 &&
                  gate_weight.size(0) == 128 && gate_weight.size(1) == 2304,
              "route_align_tp_cuda: gate_weight must be contiguous bf16 [128, 2304]");
  TORCH_CHECK(bias.dim() == 1 && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32 &&
                  bias.size(0) == 128,
              "route_align_tp_cuda: bias must be contiguous fp32 [128]");
  TORCH_CHECK(expert_bounds.dim() == 1 && expert_bounds.is_contiguous() &&
                  expert_bounds.scalar_type() == torch::kInt32 && expert_bounds.size(0) == 2,
              "route_align_tp_cuda: expert_bounds must be contiguous int32 [e_start, e_end) with size 2");
  TORCH_CHECK(block_size == 8 || block_size == 16,
              "route_align_tp_cuda: block_size must be 8 or 16");
  TORCH_CHECK(num_local_experts >= 1 && num_local_experts <= 128,
              "route_align_tp_cuda: 1 <= num_local_experts <= 128");
  if (is_padding.has_value() && is_padding->defined()) {
    TORCH_CHECK(is_padding->dim() == 1 && is_padding->is_contiguous() &&
                    is_padding->scalar_type() == torch::kBool && is_padding->size(0) == T,
                "route_align_tp_cuda: is_padding must be contiguous bool [T] or nullopt");
  }
  TORCH_CHECK(g_logits.defined() && g_logits.dim() == 1 && g_logits.scalar_type() == torch::kFloat32 &&
                  g_logits.numel() >= T * 128,
              "route_align_tp_cuda: g_logits must be fp32 scratch of at least T * 128 elems");
  TORCH_CHECK(g_counter.defined() && g_counter.dim() == 1 && g_counter.scalar_type() == torch::kInt32 &&
                  g_counter.numel() >= 1,
              "route_align_tp_cuda: g_counter must be int32 scratch of at least 1 elem");

  const auto bm = (block_size == 16) ? 16 : 8;
  const int64_t numel = T * 8;
  const int64_t max_pad = calc_max_pad_bm(numel, bm, num_local_experts);
  const int64_t max_mb = (max_pad + bm - 1) / bm;

  auto oi = x.options().dtype(torch::kInt32);
  auto ids = torch::empty({T, 8}, oi);
  auto weights = torch::empty({numel}, x.options().dtype(torch::kFloat32));
  auto src2dst = torch::empty({numel}, oi);
  auto sorted_ids = torch::empty({max_pad}, oi);
  auto expert_ids = torch::empty({max_mb}, oi);
  auto num_padded = torch::empty({1}, oi);

  const c10::cuda::CUDAGuard device_guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const bool* pad_p = is_padding.has_value() && is_padding->defined()
                          ? is_padding->data_ptr<bool>()
                          : nullptr;

  const bool tiled8 = (T <= 5);
  #define ROUTE_CALL(MT, BM_V)                                                                    \
    route_align_tp_kernel<MT, BM_V><<<128, 288, 0, st>>>(                                          \
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)gate_weight.data_ptr(),          \
        bias.data_ptr<float>(), expert_bounds.data_ptr<int32_t>(), pad_p,                          \
        g_logits.data_ptr<float>(), g_counter.data_ptr<int32_t>(),                                 \
        ids.data_ptr<int32_t>(), weights.data_ptr<float>(), src2dst.data_ptr<int32_t>(),           \
        sorted_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),                            \
        num_padded.data_ptr<int32_t>(),                                                            \
        (int)T, (int)max_pad, (int)max_mb, (int)num_local_experts, (float)route_scale)
  if (bm == 16) {
    if (tiled8) { ROUTE_CALL(5, 16); } else { ROUTE_CALL(8, 16); }
  } else {
    if (tiled8) { ROUTE_CALL(5, 8); } else { ROUTE_CALL(8, 8); }
  }
  #undef ROUTE_CALL

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {ids, weights, src2dst, sorted_ids, expert_ids, num_padded};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
select_align_tp_cuda(
    const torch::Tensor& partials,
    const torch::Tensor& bias,
    const torch::Tensor& expert_bounds,
    const std::optional<torch::Tensor>& is_padding,
    torch::Tensor& g_counts,
    torch::Tensor& g_row_rank,
    torch::Tensor& g_done,
    double route_scale,
    int64_t block_size,
    int64_t num_local_experts)
{
  TORCH_CHECK(partials.is_cuda() && bias.is_cuda() && expert_bounds.is_cuda(),
              "select_align_tp_cuda: tensors must be on CUDA");
  TORCH_CHECK(partials.dim() == 3 && partials.is_contiguous() &&
                  partials.scalar_type() == torch::kFloat32 && partials.size(2) == 128,
              "select_align_tp_cuda: partials must be contiguous fp32 [G, T, 128]");
  const int64_t G = partials.size(0);
  const int64_t T = partials.size(1);
  TORCH_CHECK(T >= 1 && T <= 64, "select_align_tp_cuda: 1 <= T <= 64");
  TORCH_CHECK(G >= 1, "select_align_tp_cuda: partials must have G >= 1 groups");
  TORCH_CHECK(bias.dim() == 1 && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32 &&
                  bias.size(0) == 128,
              "select_align_tp_cuda: bias must be contiguous fp32 [128]");
  TORCH_CHECK(expert_bounds.dim() == 1 && expert_bounds.is_contiguous() &&
                  expert_bounds.scalar_type() == torch::kInt32 && expert_bounds.size(0) == 2,
              "select_align_tp_cuda: expert_bounds must be contiguous int32 [e_start, e_end) with size 2");
  TORCH_CHECK(block_size == 8 || block_size == 16,
              "select_align_tp_cuda: block_size must be 8 or 16");
  TORCH_CHECK(num_local_experts >= 1 && num_local_experts <= 128,
              "select_align_tp_cuda: 1 <= num_local_experts <= 128");
  if (is_padding.has_value() && is_padding->defined()) {
    TORCH_CHECK(is_padding->dim() == 1 && is_padding->is_contiguous() &&
                    is_padding->scalar_type() == torch::kBool && is_padding->size(0) == T,
                "select_align_tp_cuda: is_padding must be contiguous bool [T] or nullopt");
  }
  TORCH_CHECK(g_counts.defined() && g_counts.dim() == 1 && g_counts.scalar_type() == torch::kInt32 &&
                  g_counts.numel() >= 128,
              "select_align_tp_cuda: g_counts must be int32 scratch of at least 128 elems");
  TORCH_CHECK(g_row_rank.defined() && g_row_rank.dim() == 1 &&
                  g_row_rank.scalar_type() == torch::kInt32 && g_row_rank.numel() >= T * 8,
              "select_align_tp_cuda: g_row_rank must be int32 scratch of at least T * 8 elems");
  TORCH_CHECK(g_done.defined() && g_done.dim() == 1 && g_done.scalar_type() == torch::kInt32 &&
                  g_done.numel() >= 1,
              "select_align_tp_cuda: g_done must be int32 scratch of at least 1 elem");

  const auto bm = (block_size == 16) ? 16 : 8;
  const int64_t numel = T * 8;
  const int64_t max_pad = calc_max_pad_bm(numel, bm, num_local_experts);
  const int64_t max_mb = (max_pad + bm - 1) / bm;

  auto oi = partials.options().dtype(torch::kInt32);
  auto ids = torch::empty({T, 8}, oi);
  auto weights = torch::empty({numel}, partials.options().dtype(torch::kFloat32));
  auto src2dst = torch::empty({numel}, oi);
  auto sorted_ids = torch::empty({max_pad}, oi);
  auto expert_ids = torch::empty({max_mb}, oi);
  auto num_padded = torch::empty({1}, oi);

  const c10::cuda::CUDAGuard device_guard(partials.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const bool* pad_p = is_padding.has_value() && is_padding->defined()
                          ? is_padding->data_ptr<bool>()
                          : nullptr;

  const int n_ctas = (T + 3) / 4;
  if (n_ctas > 0) {
    #define SELECT_CALL(GV, BM_V)                                                                  \
      select_align_tp_kernel<GV, BM_V><<<n_ctas, 128, 0, st>>>(                                    \
          partials.data_ptr<float>(), bias.data_ptr<float>(),                                     \
          expert_bounds.data_ptr<int32_t>(), pad_p,                                                \
          g_counts.data_ptr<int32_t>(), g_row_rank.data_ptr<int32_t>(),                            \
          g_done.data_ptr<int32_t>(),                                                              \
          ids.data_ptr<int32_t>(), weights.data_ptr<float>(), src2dst.data_ptr<int32_t>(),         \
          sorted_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),                          \
          num_padded.data_ptr<int32_t>(),                                                          \
          (int)T, (int)max_pad, (int)max_mb, (int)num_local_experts, (int)G, (float)route_scale)
    if (bm == 16) {
      if (G == 3) { SELECT_CALL(3, 16); } else if (G == 1) { SELECT_CALL(1, 16); } else { SELECT_CALL(0, 16); }
    } else {
      if (G == 3) { SELECT_CALL(3, 8); } else if (G == 1) { SELECT_CALL(1, 8); } else { SELECT_CALL(0, 8); }
    }
    #undef SELECT_CALL
  }

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {ids, weights, src2dst, sorted_ids, expert_ids, num_padded};
}

}  // namespace inkling2_sm86
