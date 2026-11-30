# Inkling-2-Mini `sm_86` Optimisation Specification (`ingine-opt`)

Target hardware: `titan` (2× NVIDIA RTX A6000, Ampere `sm_86`, TP2, NVLink NV4, CUDA 12.9/13.0, PyTorch 2.14+cu130, vLLM nightly `0.34.0rc1.dev1149+g3146a9df4`).
Base directory: `/path/to/inkjet/ingine-opt/`
Reference vLLM files: `vllm-src/` (exact snapshot of titan's `vllm-venv-df2-opt`).
Reference `ingine-batch` files: `ref-ingine-batch/`.

## Part 1 (`#1`): Target Dense W8A16 INT8 (`src/target_gemv_q8.py`)

Installed into `vllm/models/inkling2/nvidia/ops/target_gemv_q8.py`.

### Env flags
- `INKLING2_TARGET_QUANT`: `"int8"` | `"off"` (default `"off"`) — enables INT8 low-M GEMV for target `qkvr` and `wo_ud`
- `INKLING2_TARGET_QUANT_LM_HEAD`: `"1"` | `"0"` (default `"0"`) — enables INT8 low-M GEMV for target `lm_head` (`[100512, 2304] -> fp32`)
- `INKLING2_TARGET_QUANT_CTRL`: `"1"` | `"0"` (default `"0"`) — enables INT8 low-M GEMV for loop `controller_down` (`[S, 64, 4608]`) and `controller_gain_forget` (`[S, 4608, 64]`)
- `INKLING2_TARGET_QUANT_MAX_M`: int (default `32`, clamped to `<= 64`) — above this `M`, falls back to BF16/cuBLAS (prefill stays 100% BF16)
- `INKLING2_TARGET_QUANT_EVICT`: `"1"` | `"0"` (default `"1"`) — use `eviction_policy="evict_first"` on weight `tl.load`s

### Public Python API & Custom Ops
- `target_quant_enabled() -> bool`
- `target_quant_lm_head_enabled() -> bool`
- `target_quant_ctrl_enabled() -> bool`
- `target_quant_max_m() -> int`
- `quantize_rows_int8(weight: torch.Tensor, chunk: int = 8192) -> tuple[torch.Tensor, torch.Tensor]`
  - Supports 2D `[N, K]` -> `(q: int8 [N, K], scale: fp32 [N])` and 3D `[B, N, K]` -> `(q: int8 [B, N, K], scale: fp32 [B, N])`.
  - Symmetric per-row: `scale = row.abs().amax(-1).clamp_min(1e-30) / 127.0`, `q = (row / scale[..., None]).round_().clamp_(-127, 127).to(torch.int8)`.
- `gemv_q8_2d(x, q, scale, bias=None, out_dtype=None) -> torch.Tensor`
- `bmm_q8_3d(x, q, scale, out_dtype=None) -> torch.Tensor`
- `qkv_bmm_q8(x_q, x_k, x_v, q, scale, k_start: int, v_start: int) -> torch.Tensor`
- Registered via `direct_register_custom_op`:
  - `torch.ops.vllm.inkling2_target_linear_q8(x, w_bf16, q, scale, bias, out_fp32: bool) -> torch.Tensor`
    - Works for both 2D (`x [..., K], w [N, K]`) and 3D (`x [B, M, K], w [B, N, K]`).
    - When `0 < M <= target_quant_max_m()` and `x.is_cuda` and `x.dtype == torch.bfloat16`: runs INT8 Triton kernel; else falls back to BF16 (`F.linear` / `torch.bmm`).
  - `torch.ops.vllm.inkling2_target_qkv_bmm_q8(x_q, x_k, x_v, w_bf16, q, scale, k_start: int, v_start: int) -> torch.Tensor`
    - When `0 < M <= target_quant_max_m()` and `x_q.is_cuda` and `x_q.dtype == torch.bfloat16`: runs `qkv_bmm_q8`; else falls back to 3-way `F.linear` + `torch.cat`.

### Target TP2 Shapes on Inkling-2-Mini (A6000 `sm_86`, 84 SMs)
- `qkvr`: `N=4304, K=2304` (local: `x_q=x_k=x_v`; full/loop: split at `k_start=3280` or `3276`, `v_start=k_start+512`; verify exact `split_sizes`: `12*128=1536, 12*16=192, 1536, 12, 512, 512` -> `q_side=3276`, `k_end=3788`, `N=4304` with pad 4!)
- `wo_ud`: `N=2304, K=1536`
- `lm_head`: `N=100512, K=2304`, `out_dtype=torch.float32`
- `controller_down`: `B in {1, 3}, N=64, K=4608`
- `controller_gain_forget`: `B in {1, 3}, N=4608, K=64`, `out_dtype=torch.float32`

---

## Part 2 (`#2`): Fused `sm_86` CUDA C++ Extension (`inkling2_sm86_ops`)

Compiled for `-gencode arch=compute_86,code=sm_86` with CUDA 12.9+ and PyTorch C++ extensions, registering `TORCH_LIBRARY(inkling2_sm86, m)`.

### Env flags
- `INKLING2_SM86_CUDA_FUSE`: `"1"` | `"0"` (default `"0"`) — uses `torch.ops.inkling2_sm86.conv_mix` and `torch.ops.inkling2_sm86.attn_res`
- `INKLING2_SM86_CUDA_BLEND`: `"1"` | `"0"` (default `"0"`) — uses `torch.ops.inkling2_sm86.pair_rms_norm`, `torch.ops.inkling2_sm86.up_blend_rms`, and `torch.ops.inkling2_sm86.blend_rms_norm`

### C++ Function Signatures (shared between `.cu` files and `binding.cpp`)

Header `src/csrc/ops_sm86.h`:
```cpp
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

} // namespace inkling2_sm86
```

### `TORCH_LIBRARY` Schemas (for `torch.compile` + CUDA Graphs)
```cpp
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
```
All 5 ops MUST also have `Meta` implementations in `binding.cpp` returning the exact output shape & dtype so `torch.compile` traces cleanly with zero graph breaks.
