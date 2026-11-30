// SPDX-License-Identifier: Apache-2.0
// DFlash2 two-pass ordered-BF16 radix top-k kernels (sm_86).
//
// Exact, single-load, two-pass ordered-BF16 radix top-k over the last dim of a
// 2D contiguous bf16 [M, N] logits tensor (1 <= k <= 64):
//   - Stage 1 (radix_topk_part_kernel): grid (chunks, M), 256 threads, each
//     chunk of 4096 cols computes the top-min(k, n) entries per row (descending
//     by (key, -idx)) into per-chunk scratch.
//   - Stage 2 (radix_topk_merge_kernel): grid (M), 256 threads, merges the
//     chunk partials into the final top-k of the row.
//
// Order-preserving uint16 key for BF16 (monotonic in the numeric value), with
// NaN mapped below -inf, -0.0 == +0.0, tie-break on lower global column index
// (matching torch.topk(..., largest=True, sorted=True)).

#include "ops_sm86.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

namespace inkling2_sm86 {
namespace {

constexpr int kChunkCols = 4096;  // columns per Stage-1 CTA (256 threads x 16 elems)

// Order-preserving uint16 key for a raw bf16 bit pattern (see brief).
__device__ __forceinline__ uint16_t bf16_ord(uint16_t b) {
    if ((b & 0x7FFFu) > 0x7F80u) return 0x0000u;  // NaN below -inf
    if (b == 0x8000u) return 0x8000u;             // -0.0 == +0.0
    return (b & 0x8000u) ? static_cast<uint16_t>(~b)
                         : static_cast<uint16_t>(b | 0x8000u);
}

// 256-thread block exclusive prefix sum of a 0/1 flag (ascending tid slots).
// `total_out` receives the total popcount. Must be called by all 256 threads.
__device__ __forceinline__ int block_excl_scan_bit(int bit, int* s_warp, int& total_out) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    unsigned mask = __ballot_sync(0xffffffffu, bit != 0);
    int prefix_in_warp = __popc(mask & ((1u << lane) - 1u));
    if (lane == 31) s_warp[wid] = __popc(mask);
    __syncthreads();
    int warp_off = 0;
    int tot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wid) warp_off += s_warp[w];
        tot += s_warp[w];
    }
    total_out = tot;
    __syncthreads();
    return warp_off + prefix_in_warp;
}

// ---------------------------------------------------------------------------
// Stage 1: per-chunk top-k (ascending global-idx order for equal keys)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) radix_topk_part_kernel(
    const uint16_t* __restrict__ logits,  // [M, N] raw bf16
    uint16_t* __restrict__ part_raw,      // [M, chunks, k]
    uint16_t* __restrict__ part_key,      // [M, chunks, k]
    int32_t* __restrict__ part_idx,       // [M, chunks, k]
    int64_t N,
    int k)
{
    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int chunks = gridDim.x;
    const int tid = threadIdx.x;
    const int64_t c0 = (int64_t)chunk * kChunkCols;
    const int64_t rem_cols = N - c0;
    const int n = rem_cols < (int64_t)kChunkCols ? (int)rem_cols : kChunkCols;
    const int k_eff = min(k, n);

    uint16_t raw[16];
    uint16_t key[16];
    const uint16_t* row_ptr = logits + (int64_t)row * N + c0;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        int j = tid + u * 256;
        raw[u] = 0;
        key[u] = 0;
        if (j < n) {
            raw[u] = row_ptr[j];
            key[u] = bf16_ord(raw[u]);
        }
    }

    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ uint32_t s_hi_cut, s_above_hi, s_cut, s_cnt, s_need_eq;
    __shared__ uint16_t s_cand_raw[64];
    __shared__ uint16_t s_cand_key[64];
    __shared__ int s_cand_idx[64];

    // Pass 1: high-byte histogram.
    s_hist[tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        int j = tid + u * 256;
        if (j < n) atomicAdd(&s_hist[key[u] >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int hi = 0;
        for (int h = 255; h >= 0; --h) {
            if (acc + (int)s_hist[h] >= k_eff) {
                hi = h;
                break;
            }
            acc += (int)s_hist[h];
        }
        s_hi_cut = (uint32_t)hi;
        s_above_hi = (uint32_t)acc;
    }
    __syncthreads();
    const int hi_cut = (int)s_hi_cut;

    // Pass 2: low-byte histogram within the hi_cut bucket.
    s_hist[tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        int j = tid + u * 256;
        if (j < n && (key[u] >> 8) == (uint16_t)hi_cut) {
            atomicAdd(&s_hist[key[u] & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = (int)s_above_hi;
        int lo = 0;
        for (int l = 255; l >= 0; --l) {
            if (acc + (int)s_hist[l] >= k_eff) {
                lo = l;
                break;
            }
            acc += (int)s_hist[l];
        }
        s_cut = ((uint32_t)hi_cut << 8) | (uint32_t)lo;
        s_cnt = 0u;
        s_need_eq = (uint32_t)(k_eff - acc);
    }
    __syncthreads();
    const uint32_t cut = s_cut;

    // Collect key > cut (unsorted; exact order recovered by the rank-sort).
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        int j = tid + u * 256;
        if (j < n && key[u] > cut) {
            int slot = (int)atomicAdd(&s_cnt, 1u);
            s_cand_raw[slot] = raw[u];
            s_cand_key[slot] = key[u];
            s_cand_idx[slot] = (int)(c0 + j);
        }
    }
    __syncthreads();

    // Collect s_need_eq entries with key == cut, in exact ascending j order
    // (u is the outer loop, threads are ascending tid: ascending global idx).
    uint32_t rem = s_need_eq;
    uint32_t base_slot = s_cnt;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        if (rem == 0u) break;
        int j = tid + u * 256;
        int eq = (j < n && key[u] == (uint16_t)cut) ? 1 : 0;
        int tot_eq = 0;
        int pos = block_excl_scan_bit(eq, s_warp, tot_eq);
        if (eq && pos < (int)rem) {
            s_cand_raw[base_slot + pos] = raw[u];
            s_cand_key[base_slot + pos] = key[u];
            s_cand_idx[base_slot + pos] = (int)(c0 + j);
        }
        uint32_t take = rem < (uint32_t)tot_eq ? rem : (uint32_t)tot_eq;
        base_slot += take;
        rem -= take;
        __syncthreads();
    }
    __syncthreads();

    // Rank-sort descending by (key, -idx); write partials (dummies for the tail).
    const int64_t out_off = ((int64_t)row * chunks + chunk) * (int64_t)k;
    if (tid < k_eff) {
        int my_key = s_cand_key[tid];
        int my_idx = s_cand_idx[tid];
        int rank = 0;
        for (int p = 0; p < k_eff; ++p) {
            int pk = s_cand_key[p];
            int pi = s_cand_idx[p];
            if (pk > my_key || (pk == my_key && pi < my_idx)) ++rank;
        }
        part_raw[out_off + rank] = s_cand_raw[tid];
        part_key[out_off + rank] = s_cand_key[tid];
        part_idx[out_off + rank] = s_cand_idx[tid];
    } else if (tid < k) {
        part_raw[out_off + tid] = 0;
        part_key[out_off + tid] = 0;
        part_idx[out_off + tid] = -1;
    }
}

// ---------------------------------------------------------------------------
// Stage 2: merge per-chunk partials
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) radix_topk_merge_kernel(
    const uint16_t* __restrict__ part_raw,   // [M, chunks, k]
    const uint16_t* __restrict__ part_key,   // [M, chunks, k]
    const int32_t* __restrict__ part_idx,    // [M, chunks, k]
    int chunks,
    int k,
    uint16_t* __restrict__ out_vals,         // [M, k] raw bf16
    int64_t* __restrict__ out_ids)           // [M, k]
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int total = chunks * k;
    const int64_t base = (int64_t)row * total;

    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ uint32_t s_hi_cut, s_above_hi, s_cut, s_cnt, s_need_eq;
    __shared__ uint16_t s_cand_raw[64];
    __shared__ uint16_t s_cand_key[64];
    __shared__ int s_cand_idx[64];

    // Pass 1: high-byte histogram over valid entries.
    s_hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (part_idx[base + i] >= 0) atomicAdd(&s_hist[part_key[base + i] >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int hi = 0;
        for (int h = 255; h >= 0; --h) {
            if (acc + (int)s_hist[h] >= k) {
                hi = h;
                break;
            }
            acc += (int)s_hist[h];
        }
        s_hi_cut = (uint32_t)hi;
        s_above_hi = (uint32_t)acc;
    }
    __syncthreads();
    const int hi_cut = (int)s_hi_cut;

    // Pass 2: low-byte histogram within the hi_cut bucket.
    s_hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (part_idx[base + i] >= 0 && (part_key[base + i] >> 8) == (uint16_t)hi_cut) {
            atomicAdd(&s_hist[part_key[base + i] & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = (int)s_above_hi;
        int lo = 0;
        for (int l = 255; l >= 0; --l) {
            if (acc + (int)s_hist[l] >= k) {
                lo = l;
                break;
            }
            acc += (int)s_hist[l];
        }
        s_cut = ((uint32_t)hi_cut << 8) | (uint32_t)lo;
        s_cnt = 0u;
        s_need_eq = (uint32_t)(k - acc);
    }
    __syncthreads();
    const uint32_t cut = s_cut;

    // Collect key > cut.
    for (int i = tid; i < total; i += 256) {
        if (part_idx[base + i] >= 0 && part_key[base + i] > cut) {
            int slot = (int)atomicAdd(&s_cnt, 1u);
            s_cand_raw[slot] = part_raw[base + i];
            s_cand_key[slot] = part_key[base + i];
            s_cand_idx[slot] = part_idx[base + i];
        }
    }
    __syncthreads();

    // Collect s_need_eq entries with key == cut in exact ascending i order
    // (which guarantees exact ascending global idx, given Stage 1's sort).
    uint32_t rem = s_need_eq;
    uint32_t base_slot = s_cnt;
    for (int base2 = 0; base2 < total && rem > 0u; base2 += 256) {
        int i = base2 + tid;
        int eq = (i < total && part_idx[base + i] >= 0 && part_key[base + i] == cut) ? 1 : 0;
        int tot_eq = 0;
        int pos = block_excl_scan_bit(eq, s_warp, tot_eq);
        if (eq && pos < (int)rem) {
            s_cand_raw[base_slot + pos] = part_raw[base + i];
            s_cand_key[base_slot + pos] = part_key[base + i];
            s_cand_idx[base_slot + pos] = part_idx[base + i];
        }
        uint32_t take = rem < (uint32_t)tot_eq ? rem : (uint32_t)tot_eq;
        base_slot += take;
        rem -= take;
        __syncthreads();
    }
    __syncthreads();

    // Rank-sort descending by (key, -idx) and write outputs.
    if (tid < k) {
        int my_key = s_cand_key[tid];
        int my_idx = s_cand_idx[tid];
        int rank = 0;
        for (int p = 0; p < k; ++p) {
            int pk = s_cand_key[p];
            int pi = s_cand_idx[p];
            if (pk > my_key || (pk == my_key && pi < my_idx)) ++rank;
        }
        out_vals[(int64_t)row * k + rank] = s_cand_raw[tid];
        out_ids[(int64_t)row * k + rank] = (int64_t)my_idx;
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> radix_topk_bf16_cuda(const torch::Tensor& logits, int64_t k) {
    TORCH_CHECK(logits.is_cuda(), "radix_topk_bf16: logits must be CUDA");
    TORCH_CHECK(logits.dim() == 2, "radix_topk_bf16: logits must be 2D");
    TORCH_CHECK(logits.is_contiguous(), "radix_topk_bf16: logits must be contiguous");
    TORCH_CHECK(logits.scalar_type() == torch::kBFloat16, "radix_topk_bf16: logits must be bfloat16");
    TORCH_CHECK(k >= 1 && k <= 64, "radix_topk_bf16: k must be in [1, 64]");
    TORCH_CHECK(logits.size(1) >= k, "radix_topk_bf16: last dim must be >= k");

    const int64_t M = logits.size(0);
    const int64_t N = logits.size(1);
    auto out_vals = torch::empty({M, k}, logits.options());
    auto out_ids = torch::empty({M, k}, logits.options().dtype(torch::kInt64));
    if (M == 0) {
        return {out_vals, out_ids};
    }

    const c10::cuda::CUDAGuard device_guard(logits.device());
    auto st = at::cuda::getCurrentCUDAStream();

    const int64_t chunks = (N + kChunkCols - 1) / kChunkCols;
    auto scratch_i16 = torch::TensorOptions().dtype(torch::kInt16).device(logits.device());
    auto scratch_i32 = torch::TensorOptions().dtype(torch::kInt32).device(logits.device());
    auto part_raw = torch::empty({M, chunks, k}, scratch_i16);
    auto part_key = torch::empty({M, chunks, k}, scratch_i16);
    auto part_idx = torch::empty({M, chunks, k}, scratch_i32);

    dim3 grid((unsigned int)chunks, (unsigned int)M);
    radix_topk_part_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(logits.data_ptr()),
        reinterpret_cast<uint16_t*>(part_raw.data_ptr<int16_t>()),
        reinterpret_cast<uint16_t*>(part_key.data_ptr<int16_t>()),
        part_idx.data_ptr<int32_t>(),
        N,
        (int)k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    radix_topk_merge_kernel<<<dim3((unsigned int)M), 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(part_raw.data_ptr<int16_t>()),
        reinterpret_cast<const uint16_t*>(part_key.data_ptr<int16_t>()),
        part_idx.data_ptr<int32_t>(),
        (int)chunks,
        (int)k,
        reinterpret_cast<uint16_t*>(out_vals.data_ptr()),
        out_ids.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_vals, out_ids};
}

}  // namespace inkling2_sm86
