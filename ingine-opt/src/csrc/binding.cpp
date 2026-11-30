// SPDX-License-Identifier: Apache-2.0
// Torch library bindings for the fused sm_86 (Ampere) kernels of ingine-opt.
//
// Registers the five inkling2_sm86 ops (conv_mix, attn_res, pair_rms_norm,
// blend_rms_norm, up_blend_rms) under torch.ops.inkling2_sm86. The Meta
// impls propagate exact output shapes/dtypes so torch.compile and CUDA
// graph tracing see zero graph breaks. Importing the extension (empty
// pybind module) runs the static TORCH_LIBRARY initializers.

#include "ops_sm86.h"

#include <torch/library.h>

TORCH_LIBRARY(inkling2_sm86, m) {
  m.def(
      "conv_mix(Tensor x, Tensor conv_weight, Tensor(a!) cache, "
      "Tensor positions, Tensor block_table, Tensor seq_idx, "
      "Tensor slot_mapping, Tensor query_start, "
      "int stream_offset, int stream_width, Tensor(b!) conv_out, "
      "Tensor? residual, Tensor? addend, Tensor stack, Tensor? last, "
      "Tensor queries, Tensor? norm_weight, float norm_eps, float eps) -> Tensor");
  m.def(
      "attn_res(Tensor stack, Tensor last, Tensor? addend, Tensor queries, "
      "Tensor? norm_weight, float norm_eps, bool normalize_values, float eps) -> Tensor");
  m.def(
      "pair_rms_norm(Tensor dest, Tensor message, float eps) -> Tensor");
  m.def(
      "blend_rms_norm(Tensor dest, Tensor message, Tensor gain_forget, "
      "Tensor norm_weight, float norm_eps) -> Tensor");
  m.def(
      "up_blend_rms(Tensor hidden, Tensor up_weight, Tensor? up_scale, "
      "Tensor dest, Tensor message, Tensor norm_weight, float norm_eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(inkling2_sm86, CUDA, m) {
  m.impl("conv_mix", &inkling2_sm86::conv_mix_cuda);
  m.impl("attn_res", &inkling2_sm86::attn_res_cuda);
  m.impl("pair_rms_norm", &inkling2_sm86::pair_rms_norm_cuda);
  m.impl("blend_rms_norm", &inkling2_sm86::blend_rms_norm_cuda);
  m.impl("up_blend_rms", &inkling2_sm86::up_blend_rms_cuda);
}

TORCH_LIBRARY_IMPL(inkling2_sm86, Meta, m) {
  m.impl(
      "conv_mix",
      [](const torch::Tensor& x,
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
         double eps) -> torch::Tensor {
        auto out_dtype =
            norm_weight.has_value() ? conv_out.scalar_type() : torch::kFloat32;
        return torch::empty(
            {queries.size(0), conv_out.size(0), conv_out.size(1)},
            torch::TensorOptions().dtype(out_dtype).device(conv_out.device()));
      });
  m.impl(
      "attn_res",
      [](const torch::Tensor& stack,
         const torch::Tensor& last,
         const std::optional<torch::Tensor>& addend,
         const torch::Tensor& queries,
         const std::optional<torch::Tensor>& norm_weight,
         double norm_eps,
         bool normalize_values,
         double eps) -> torch::Tensor {
        auto out_dtype =
            norm_weight.has_value() ? last.scalar_type() : torch::kFloat32;
        return torch::empty(
            {queries.size(0), last.size(0), last.size(1)},
            torch::TensorOptions().dtype(out_dtype).device(last.device()));
      });
  m.impl(
      "pair_rms_norm",
      [](const torch::Tensor& dest,
         const torch::Tensor& message,
         double eps) -> torch::Tensor {
        return torch::empty(
            {message.size(0), message.size(1), 2 * message.size(2)},
            torch::TensorOptions().dtype(torch::kBFloat16).device(message.device()));
      });
  m.impl(
      "blend_rms_norm",
      [](const torch::Tensor& dest,
         const torch::Tensor& message,
         const torch::Tensor& gain_forget,
         const torch::Tensor& norm_weight,
         double norm_eps) -> torch::Tensor {
        return torch::empty(
            {message.size(0), message.size(1), message.size(2)},
            torch::TensorOptions().dtype(torch::kBFloat16).device(message.device()));
      });
  m.impl(
      "up_blend_rms",
      [](const torch::Tensor& hidden,
         const torch::Tensor& up_weight,
         const std::optional<torch::Tensor>& up_scale,
         const torch::Tensor& dest,
         const torch::Tensor& message,
         const torch::Tensor& norm_weight,
         double norm_eps) -> torch::Tensor {
        return torch::empty(
            {message.size(0), message.size(1), message.size(2)},
            torch::TensorOptions().dtype(torch::kBFloat16).device(message.device()));
      });
}

// Importing the extension registers the ops; no python bindings are needed.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
