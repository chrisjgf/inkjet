// SPDX-License-Identifier: Apache-2.0
// Torch library bindings for the fused sm_86 (Ampere) kernels of ingine-opt.
//
// Registers the eight inkling2_sm86 ops (conv_mix, attn_res, pair_rms_norm,
// blend_rms_norm, up_blend_rms, route_align_tp, select_align_tp, radix_topk_bf16) under
// torch.ops.inkling2_sm86. The Meta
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
      "Tensor queries, Tensor? norm_weight, float norm_eps, float eps, "
      "Tensor? steer_bias=None, Tensor? steer_gain=None, Tensor? steer_flag=None) -> Tensor");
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
  m.def(
      "route_align_tp(Tensor x, Tensor gate_weight, Tensor bias, Tensor expert_bounds, "
      "Tensor? is_padding, Tensor(a!) g_logits, Tensor(b!) g_counter, "
      "float route_scale, int block_size, int num_local_experts) "
      "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def(
      "select_align_tp(Tensor partials, Tensor bias, Tensor expert_bounds, "
      "Tensor? is_padding, Tensor(a!) g_counts, Tensor(b!) g_row_rank, Tensor(c!) g_done, "
      "float route_scale, int block_size, int num_local_experts) "
      "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("radix_topk_bf16(Tensor logits, int k) -> (Tensor, Tensor)");
  m.def("mxfp8_to_nvfp4(Tensor mx_w, Tensor mx_scale) -> (Tensor, Tensor, Tensor)");
  m.def("apply_steering_(Tensor(a!) y, Tensor bias, Tensor gain, Tensor active_flag) -> ()");
}

TORCH_LIBRARY_IMPL(inkling2_sm86, CUDA, m) {
  m.impl("conv_mix", &inkling2_sm86::conv_mix_cuda);
  m.impl("attn_res", &inkling2_sm86::attn_res_cuda);
  m.impl("pair_rms_norm", &inkling2_sm86::pair_rms_norm_cuda);
  m.impl("blend_rms_norm", &inkling2_sm86::blend_rms_norm_cuda);
  m.impl("up_blend_rms", &inkling2_sm86::up_blend_rms_cuda);
  m.impl("route_align_tp", &inkling2_sm86::route_align_tp_cuda);
  m.impl("select_align_tp", &inkling2_sm86::select_align_tp_cuda);
  m.impl("radix_topk_bf16", &inkling2_sm86::radix_topk_bf16_cuda);
  m.impl("mxfp8_to_nvfp4", &inkling2_sm86::mxfp8_to_nvfp4_cuda);
  m.impl("apply_steering_", &inkling2_sm86::apply_steering_cuda);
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
         double eps,
         const std::optional<torch::Tensor>& steer_bias,
         const std::optional<torch::Tensor>& steer_gain,
         const std::optional<torch::Tensor>& steer_flag) -> torch::Tensor {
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
      "route_align_tp",
      [](const torch::Tensor& x,
         const torch::Tensor& gate_weight,
         const torch::Tensor& bias,
         const torch::Tensor& expert_bounds,
         const std::optional<torch::Tensor>& is_padding,
         torch::Tensor& g_logits,
         torch::Tensor& g_counter,
         double route_scale,
         int64_t block_size,
         int64_t num_local_experts)
      -> std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
                    torch::Tensor, torch::Tensor, torch::Tensor> {
        const auto bm = (block_size == 16) ? 16 : 8;
        const int64_t T = x.size(0);
        const int64_t numel = T * 8;
        const auto dev = x.device();
        const int64_t max_pad = inkling2_sm86::calc_max_pad_bm(numel, bm, num_local_experts);
        const int64_t max_mb = (max_pad + bm - 1) / bm;
        auto oi = torch::TensorOptions().dtype(torch::kInt32).device(dev);
        auto ids = torch::empty({T, 8}, oi);
        auto weights = torch::empty(
            {numel}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        auto src2dst = torch::empty({numel}, oi);
        auto sorted_ids = torch::empty({max_pad}, oi);
        auto expert_ids = torch::empty({max_mb}, oi);
        auto num_padded = torch::empty({1}, oi);
        return {ids, weights, src2dst, sorted_ids, expert_ids, num_padded};
      });
  m.impl(
      "select_align_tp",
      [](const torch::Tensor& partials,
         const torch::Tensor& bias,
         const torch::Tensor& expert_bounds,
         const std::optional<torch::Tensor>& is_padding,
         torch::Tensor& g_counts,
         torch::Tensor& g_row_rank,
         torch::Tensor& g_done,
         double route_scale,
         int64_t block_size,
         int64_t num_local_experts)
      -> std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
                    torch::Tensor, torch::Tensor, torch::Tensor> {
        const auto bm = (block_size == 16) ? 16 : 8;
        const int64_t T = partials.size(1);
        const int64_t numel = T * 8;
        const auto dev = partials.device();
        const int64_t max_pad = inkling2_sm86::calc_max_pad_bm(numel, bm, num_local_experts);
        const int64_t max_mb = (max_pad + bm - 1) / bm;
        auto oi = torch::TensorOptions().dtype(torch::kInt32).device(dev);
        auto ids = torch::empty({T, 8}, oi);
        auto weights = torch::empty(
            {numel}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        auto src2dst = torch::empty({numel}, oi);
        auto sorted_ids = torch::empty({max_pad}, oi);
        auto expert_ids = torch::empty({max_mb}, oi);
        auto num_padded = torch::empty({1}, oi);
        return {ids, weights, src2dst, sorted_ids, expert_ids, num_padded};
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
  m.impl(
      "radix_topk_bf16",
      [](const torch::Tensor& logits, int64_t k)
      -> std::tuple<torch::Tensor, torch::Tensor> {
        return {
            torch::empty({logits.size(0), k}, logits.options()),
            torch::empty({logits.size(0), k},
                         logits.options().dtype(torch::kInt64))};
      });
  m.impl(
      "mxfp8_to_nvfp4",
      [](const torch::Tensor& mx_w, const torch::Tensor& mx_scale)
      -> std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> {
        const int64_t E = mx_w.size(0);
        const int64_t R = mx_w.size(1);
        const int64_t K = mx_w.size(2);
        auto dev = mx_w.device();
        return {
            torch::empty({E, R, K / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(dev)),
            torch::empty({E, R, K / 16}, torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(dev)),
            torch::empty({E}, torch::TensorOptions().dtype(torch::kFloat32).device(dev))};
      });
  m.impl(
      "apply_steering_",
      [](torch::Tensor& y,
         const torch::Tensor& bias,
         const torch::Tensor& gain,
         const torch::Tensor& active_flag) {});
}

// Importing the extension registers the ops; no python bindings are needed.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
