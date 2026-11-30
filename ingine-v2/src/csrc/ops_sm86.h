// SPDX-License-Identifier: Apache-2.0
// Shared declarations for the fused sm_86 (Ampere) CUDA ops of ingine-opt.
#pragma once

#include <torch/extension.h>

#include <algorithm>
#include <optional>
#include <tuple>

namespace inkling2_sm86 {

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
    const std::optional<torch::Tensor>& steer_bias = std::nullopt,
    const std::optional<torch::Tensor>& steer_gain = std::nullopt,
    const std::optional<torch::Tensor>& steer_flag = std::nullopt);

torch::Tensor attn_res_cuda(
    const torch::Tensor& stack,
    const torch::Tensor& last,
    const std::optional<torch::Tensor>& addend,
    const torch::Tensor& queries,
    const std::optional<torch::Tensor>& norm_weight,
    double norm_eps,
    bool normalize_values,
    double eps);

torch::Tensor pair_rms_norm_cuda(
    const torch::Tensor& dest,
    const torch::Tensor& message,
    double eps);

torch::Tensor blend_rms_norm_cuda(
    const torch::Tensor& dest,
    const torch::Tensor& message,
    const torch::Tensor& gain_forget,
    const torch::Tensor& norm_weight,
    double norm_eps);

torch::Tensor up_blend_rms_cuda(
    const torch::Tensor& hidden,
    const torch::Tensor& up_weight,
    const std::optional<torch::Tensor>& up_scale,
    const torch::Tensor& dest,
    const torch::Tensor& message,
    const torch::Tensor& norm_weight,
    double norm_eps);


// Max-pad upper bound for the moe_align_block_size-equivalent output: shared with the
// CUDA and Meta impls; intentionally uses only integer arguments (never calls
// .item() on expert_bounds) so torch.compile fake-tensor tracing sees exact shapes.
inline int64_t calc_max_pad_bm(int64_t numel, int64_t bm, int64_t num_local_experts) {
  int64_t max_pad = numel + num_local_experts * (bm - 1);
  if (numel < num_local_experts) {
    max_pad = std::min(numel * bm, max_pad);
  }
  return max_pad;
}

// TP2 MoE router: sigmoid(logit)+bias over all 128 global experts for the local
// token batch (1 <= T <= 8), top-8 select, exact log-softmax over the selected
// raw logits x route_scale, and block-bm alignment of the local-expert rows.
// Output tuple (ids, weights, src2dst, sorted_ids, expert_ids, num_padded):
//   ids: [T, 8] int32, local ids (global - e_start) or -1 (padding / non-local)
//   weights: [T * 8] fp32, exact log-softmax over the 8 selected raw logits x route_scale
//   src2dst: [T * 8] int32, row or -1
//   sorted_ids: [max_pad] int32, padded with numel
//   expert_ids: [cdiv(max_pad, bm)] int32, local ids or 0 for the unused tail
//   num_padded: [1] int32, total active blocks * bm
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
    int64_t num_local_experts);

// TP2 MoE select + align (1 <= T <= 64, partials [G, T, 128], G in {1, 3} with
// a generic K-group loop fallback). Shares the selection math, local-expert
// mapping and deterministic-scan alignment with route_align_tp_cuda.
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
    int64_t num_local_experts);

// DFlash2 two-pass ordered-BF16 radix top-k: exact top-k (values, indices) per
// row of a contiguous bf16 [M, N] logits tensor (N >= k >= 1, k <= 64), with
// tie-break on the lower global column index (matches torch.topk largest=True,
// sorted=True). Returns (values [M, k] bf16, ids [M, k] int64).
std::tuple<torch::Tensor, torch::Tensor>
radix_topk_bf16_cuda(const torch::Tensor& logits, int64_t k);

// Load-time MXFP8 -> NVFP4 expert conversion on GPU (for Inkling-2-Mini L20-L23).
// mx_w: uint8/fp8_e4m3fn [E, R, K], mx_scale: uint8 [E, R, K/32] (E8M0).
// Returns (nv_w: uint8 [E, R, K/2], nv_scale: fp8_e4m3fn [E, R, K/16], global_scale: f32 [E]).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mxfp8_to_nvfp4_cuda(const torch::Tensor& mx_w, const torch::Tensor& mx_scale);

// CUDA-graph-safe in-place residual steering: if (*active_flag != 0),
// y[t, c] = fmaf(y[t, c], 1 + gain[c], bias[c]).
void apply_steering_cuda(
    torch::Tensor& y,
    const torch::Tensor& bias,
    const torch::Tensor& gain,
    const torch::Tensor& active_flag);

}  // namespace inkling2_sm86
