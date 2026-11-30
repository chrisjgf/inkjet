// SPDX-License-Identifier: Apache-2.0
// Shared declarations for the fused sm_86 (Ampere) CUDA ops of ingine-opt.
#pragma once

#include <torch/extension.h>
#include <optional>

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
    double eps);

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

}  // namespace inkling2_sm86
