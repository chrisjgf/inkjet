# Brief for pi-4: C++ Bindings, Build Script, and Unit + Microbench Test Suite

## Goal
Create the PyTorch C++ extension bindings, build script, and comprehensive test + microbenchmark suite for both Part 1 (`target_gemv_q8.py`) and Part 2 (`inkling2_sm86_ops`) per `/path/to/inkjet/ingine-opt/SPEC.md`:
1. `/path/to/inkjet/ingine-opt/src/csrc/binding.cpp`
2. `/path/to/inkjet/ingine-opt/src/csrc/build.py`
3. `/path/to/inkjet/ingine-opt/tests/test_kernels.py`

## Context files to read first
1. `/path/to/inkjet/ingine-opt/SPEC.md`
2. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/sconv.py` (for reference `short_conv` invocation)
3. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/attn_res.py` (for reference `attn_res` invocation)
4. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/loop.py` (for reference `pair_rms_norm` / `blend_rms_norm`)
5. `/path/to/inkjet/df2-opt/microbench_q8.py` (microbench style)

## Detailed Requirements

### 1. `src/csrc/binding.cpp`
- Includes `"ops_sm86.h"` and `<torch/library.h>`.
- Implements `TORCH_LIBRARY(inkling2_sm86, m)` with the EXACT 5 schemas from `SPEC.md`:
  - `conv_mix`
  - `attn_res`
  - `pair_rms_norm`
  - `blend_rms_norm`
  - `up_blend_rms`
- Implements `TORCH_LIBRARY_IMPL(inkling2_sm86, CUDA, m)` mapping to `inkling2_sm86::*_cuda`.
- Implements `TORCH_LIBRARY_IMPL(inkling2_sm86, Meta, m)` returning empty meta tensors with exact output shape & dtype (for `torch.compile` + CUDA graph tracing!).
  - `conv_mix_meta`: shape `(queries.size(0), conv_out.size(0), conv_out.size(1))`, dtype `norm_weight.has_value() ? conv_out.scalar_type() : torch::kFloat32`.
  - `attn_res_meta`: shape `(queries.size(0), last.size(0), last.size(1))`, dtype `norm_weight.has_value() ? last.scalar_type() : torch::kFloat32`.
  - `pair_rms_norm_meta`: shape `(message.size(0), message.size(1), 2 * message.size(2))`, dtype `torch::kBFloat16`.
  - `blend_rms_norm_meta`: shape `(message.size(0), message.size(1), message.size(2))`, dtype `torch::kBFloat16`.
  - `up_blend_rms_meta`: shape `(message.size(0), message.size(1), message.size(2))`, dtype `torch::kBFloat16`.
- Also adds a `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}` so Python `import inkling2_sm86_ops` loads the shared library and registers `torch.ops.inkling2_sm86`.

### 2. `src/csrc/build.py`
- Clean standalone build script using `torch.utils.cpp_extension.load` or `setuptools` (`CUDAExtension` + `BuildExtension`) that compiles `binding.cpp`, `conv_mix_sm86.cu`, and `loop_blend_sm86.cu` into `inkling2_sm86_ops*.so` in `build/` (and copies/installs to a specified `--out-dir` if passed).
- Flags:
  - `cxx`: `["-O3", "-std=c++17"]`
  - `nvcc`: `["-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86", "--use_fast_math" -> NO! DO NOT use --use_fast_math because we need exact rounding/rsqrt! Use "-Xptxas=-v", "--expt-relaxed-constexpr"]`
- Prints compiler path, flags, and resulting `.so` path.

### 3. `tests/test_kernels.py`
A thorough pytest/runnable script (`python3 tests/test_kernels.py [--bench]`) that runs inside titan's `vllm-venv-df2-opt` (where `torch`, `vllm`, `triton`, and compiled `inkling2_sm86_ops` live):
- **Tests for Part 1 (`target_gemv_q8.py`)**:
  - `quantize_rows_int8` on 2D and 3D weights (check dtype, shape, max reconstruction error).
  - `gemv_q8_2d` on all Inkling-2-Mini TP2 shapes: `qkvr (4304, 2304)`, `wo_ud (2304, 1536)`, `lm_head (100512, 2304, fp32)` for `M in [1, 4, 8, 16, 32]`: verify against dequantized BF16 reference (`F.linear(x, q.to(bf16) * scale[:, None])` max diff `< 0.05` and cosine sim `> 0.9999`) AND against original BF16 weight (`cosine sim > 0.9995`).
  - `qkv_bmm_q8` on `qkvr (4304, 2304)` with `k_start=3276, v_start=3788` (note `3276` is NOT a multiple of 32! Crucial boundary-straddling test!) for `M in [1, 7, 8, 16, 32]`.
  - `bmm_q8_3d` on `controller_down (3, 64, 4608)` and `controller_gain_forget (3, 4608, 64, fp32)` for `M in [1, 8, 16, 32]`.
  - Custom op `torch.ops.vllm.inkling2_target_linear_q8` and `inkling2_target_qkv_bmm_q8` including `M > max_m` BF16 fallback AND `torch.cuda.CUDAGraph` capture + replay!
- **Tests for Part 2 (`torch.ops.inkling2_sm86.*`)**:
  - `conv_mix` vs vLLM's exact `short_conv` + `attn_res` Triton ops (testing `T in [1, 4, 8, 16, 32]`, `N_STACK in [1, 2, 3, 4, 5]`, `Q in [1, 3]`, with/without `residual`, `addend`, `last`, `norm_weight`, both `bf16` and `fp32` `norm_weight`, mixed intra-batch + pre-cached taps, multi-request `seq_idx` + `query_start`, padding rows with `slot_mapping == -1`, verifying BOTH `out` AND mutated `conv_out` AND mutated `cache` match within tight tolerance!).
  - `attn_res` vs vLLM's `attn_res` Triton op (`Q in [1, 3, 4]`, `N_STACK in [1, 2, 4]`, `normalize_values in [True, False]`, with/without `addend` and `norm_weight`).
  - `pair_rms_norm`, `blend_rms_norm`, and `up_blend_rms` (both BF16 and INT8 `up_weight`) vs vLLM's `pair_rms_norm` + `bmm` + `blend_rms_norm`, including broadcast `dest.expand(3, -1, -1)` and `norm_weight.expand(3, -1)`!
  - CUDA graph capture + replay test for ALL 5 `inkling2_sm86` ops!
- **Microbenchmarks (`--bench`)**:
  - Measures latency (µs) and effective GB/s of every new kernel vs the current vLLM Triton/cuBLAS baseline at `M in [1, 8, 32]` (and computes projected per-step savings in ms across 48 visits!).

## Constraints
- Only create the 3 files listed in Goal. Do not touch `vllm-src/` or `ref-ingine-batch/`.
- Verify Python syntax with `python3 -m py_compile` on `build.py` and `test_kernels.py`.
