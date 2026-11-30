# Brief for pi-1: `sm_86` CUDA MoE Router/Align Kernels + `conv_mix` Conv-Tail Null-Block Skip (`src/csrc/*`)

## Goal
Extend the C++20/CUDA extension under `/path/to/inkjet/ingine-v2/src/csrc/` by:
1. Creating `src/csrc/moe_route_sm86.cu` implementing `route_align_tp_cuda` and `select_align_tp_cuda` (adapted from `ref-sm80/csrc/inkling_sm80_cuda.cu` lines 1262–1569 and 2045–2125, generalized to TP2/TP1 via `expert_bounds = [e_start, e_end)` and `num_local_experts`).
2. Updating `src/csrc/conv_mix_sm86.cu` so when env var `INKLING2_CONV_TAIL=1`, cache writes skip vLLM's null block 0 (`slot < cache_N`), while keeping default `INKLING2_CONV_TAIL` unset/`0` behavior 100% unchanged for synthetic unit tests.
3. Updating `src/csrc/ops_sm86.h`, `src/csrc/binding.cpp` (with `TORCH_LIBRARY`, `CUDA`, and `Meta` impls), and `src/csrc/build.py` (adding `moe_route_sm86.cu` to `SOURCES`).

## Context Files to Read First
1. `/path/to/inkjet/ingine-v2/SPEC.md`
2. `/path/to/inkjet/ingine-v2/src/csrc/ops_sm86.h`
3. `/path/to/inkjet/ingine-v2/src/csrc/binding.cpp`
4. `/path/to/inkjet/ingine-v2/src/csrc/build.py`
5. `/path/to/inkjet/ingine-v2/src/csrc/conv_mix_sm86.cu`
6. `/path/to/inkjet/ingine-v2/ref-sm80/csrc/inkling_sm80_cuda.cu` (lines 1262–1569 and 2040–2125)
7. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/ops/moe.py` (lines 1–120 for exact `_select_experts` and `_local_experts` math)

## Exact Signatures & Requirements

### 1. `src/csrc/ops_sm86.h` & `src/csrc/binding.cpp`
Add inside `namespace inkling2_sm86`:
```cpp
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
```

In `TORCH_LIBRARY(inkling2_sm86, m)`:
```cpp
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
```

Upper-bound padded formula (must be identical in `CUDA` and `Meta` impls, using ONLY integer args `T`, `block_size`, `num_local_experts`, NEVER calling `.item()` on `expert_bounds`):
```cpp
static inline int64_t calc_max_pad_bm(int64_t numel, int64_t bm, int64_t num_local_experts) {
  int64_t max_pad = numel + num_local_experts * (bm - 1);
  if (numel < num_local_experts) {
    max_pad = std::min(numel * bm, max_pad);
  }
  return max_pad;
}
```
Outputs `(ids, weights, src2dst, sorted_ids, expert_ids, num_padded)`:
- `ids`: `{T, 8}` `torch::kInt32` on `x.device()` (or `partials.device()`)
- `weights`: `{T * 8}` `torch::kFloat32`
- `src2dst`: `{T * 8}` `torch::kInt32`
- `sorted_ids`: `{max_pad}` `torch::kInt32`
- `expert_ids`: `{(max_pad + bm - 1) / bm}` `torch::kInt32`
- `num_padded`: `{1}` `torch::kInt32`

### 2. `src/csrc/moe_route_sm86.cu`
- **CRITICAL TP2 REQUIREMENT**: Always instantiate `c10::cuda::CUDAGuard device_guard(x.device());` (or `partials.device()`) and launch on `at::cuda::getCurrentCUDAStream()`.
- Validate inputs with `TORCH_CHECK`:
  - `x`: 2D CUDA contiguous `kBFloat16`, `x.size(1) == 2304`, `1 <= T <= 8`.
  - `gate_weight`: 2D CUDA contiguous `kBFloat16`, `{128, 2304}`.
  - `bias`: 1D CUDA contiguous `kFloat32`, `{128}`.
  - `expert_bounds`: 1D CUDA contiguous `kInt32`, `{2}` (`[e_start, e_end)` where `e_end - e_start == num_local_experts`, `1 <= num_local_experts <= 128`).
  - `block_size`: `8` or `16`.
- **`route_align_tp_cuda` (`1 <= T <= 8`)**:
  - Single launch `<<<128, 288, 0, stream>>>` (`288` threads = `9` warps × `8` bf16 cols = `2304` exact, templated on `MAX_T` in `{5, 8}` and `BM` in `{8, 16}`).
  - Each CTA `expert = blockIdx.x` (`0..127`) loads `gate_weight[expert]` via `uint4`, dots against `x[0..T-1]`, reduces across the 9 warps, writes `g_logits[t * 128 + expert]`, executes `__threadfence();`, and increments `g_counter[0]` on `tid == 0`.
  - Only the last CTA (`done == 128`, resets `g_counter[0] = 0`) proceeds to selection & alignment:
    - Reads `e_start = expert_bounds[0]`, `e_end = expert_bounds[1]` (note: `num_local = e_end - e_start <= 128`).
    - For `wid < T` (`9` warps >= `8` max tokens!): selects top-8 over ALL 128 global experts using `sigmoid(l) + bias[e]` with tie-break `e_a < e_b` (`is_better_sel`), computes exact log-softmax over the 8 selected raw logits `my_l` times `route_scale` (identical to `sm80_route_align_1k_v6_kernel` lines 1538–1547!).
    - Maps to local expert: `int local = (!pad && my_id >= e_start && my_id < e_end) ? (my_id - e_start) : -1;`
    - Writes `out_ids[row] = local`, `out_weights[row] = w`, `out_src2dst[row] = (local >= 0) ? row : -1`, and `s_row_exp[row] = local`.
    - **DETERMINISTIC STABLE RANK SCAN**: Instead of cross-warp `atomicAdd` on `s_counts`, after `__syncthreads()`, have `tid == 0` do a fast shared-memory loop over `r = 0 .. T * 8 - 1` (`<= 64` iterations in shared memory!):
      ```cpp
      if (tid == 0) {
        for (int r = 0; r < T * 8; ++r) {
          int le = s_row_exp[r];
          if (le >= 0) s_row_rank[r] = s_counts[le]++;
        }
      }
      __syncthreads();
      ```
      This guarantees 100% deterministic, row-order-preserving `sorted_ids` identical to `moe_align_block_size`!
    - Then run `parallel_align_local<BM>(tid, num_local, s_counts, s_starts, &s_total_mb, expert_ids, num_padded)`:
      - Only `tid < num_local` has `c = s_counts[tid]`, `nmb = (c + BM - 1) / BM` (`0` for `tid >= num_local`).
      - Prefix sum across `tid < 128` (4 warps), write `expert_ids[mb0 + b] = tid` (`0 .. num_local - 1`), and on `tid == 127` write `*s_total_mb = mb0 + nmb` and `num_padded[0] = (mb0 + nmb) * BM` (note: also zero-fill any unused tail of `expert_ids[tot .. max_mb - 1]` so no uninitialized ints remain!).
      - Fill `sorted_ids[0 .. max_pad - 1]` with `T * 8` (`numel`), `__syncthreads()`, then scatter `if (le >= 0) sorted_ids[s_starts[le] + s_row_rank[r]] = r;`!
- **`select_align_tp_cuda` (`1 <= T <= 64`, `partials` shape `[G, T, 128]` with `G in {1, 3}`)**:
  - Launch `<<<(T + 3) / 4, 128, 0, stream>>>`, templated on `G in {1, 3}` and `BM in {8, 16}` (plus generic loop fallback if `G` is ever neither `1` nor `3`!).
  - Each warp handles one token `t = blockIdx.x * 4 + wid`: sums `partials[0..G-1, t, e]`, selects top-8 globally over `0..127`, computes `w`, maps `local = (!pad && my_id >= e_start && my_id < e_end) ? (my_id - e_start) : -1`, writes `out_ids`, `out_weights`, `out_src2dst`, and if `local >= 0`, `g_row_rank[row] = atomicAdd(&g_counts[local], 1)` (or even better: write `out_ids[row] = local` to global memory, `__threadfence()`, and in the last CTA `is_last`, if `T * 8 <= 512`, scan `r = 0 .. T * 8 - 1` or use `atomicAdd` + reset `g_counts[tid] = 0` — wait: scanning 512 ints in 1 thread or doing warp-ordered scan in shared memory in the last CTA avoids needing `g_counts`/`g_row_rank` cross-CTA races AND makes `sorted_ids` 100% deterministic for ALL `T <= 64`! Think: in the last CTA (`done == gridDim.x`), all `out_ids[0 .. T*8 - 1]` are already written and `__threadfence()`d! Loading `out_ids[0 .. T*8 - 1]` with 128 threads into `__shared__ int32_t s_ids[512]`, zeroing `s_counts[128]`, scanning `0 .. T*8 - 1` in shared memory to compute `s_rank[512]` and `s_counts[128]`, running `parallel_align_local<BM>`, and scattering `sorted_ids` is `< 1.5 µs` AND 100% deterministic AND doesn't even touch `g_counts`/`g_row_rank` except keeping them in signature!). YES — do that clean shared-memory deterministic scan in `is_last`!

### 3. `src/csrc/conv_mix_sm86.cu` (`INKLING2_CONV_TAIL` null-block skip)
- Add a helper in `conv_mix_cuda`:
  ```cpp
  static bool conv_tail_enabled() {
    const char* v = std::getenv("INKLING2_CONV_TAIL");
    return v != nullptr && (v[0] == '1' && v[1] == '\0');
  }
  ```
  (Do NOT cache in a `static const bool` so tests can toggle `os.environ["INKLING2_CONV_TAIL"]` at runtime in Python! Calling `std::getenv` once per host launch is ~30 nanoseconds, and during CUDA graph replay host code doesn't even run — wait: if graphs are captured while `INKLING2_CONV_TAIL=1` at server startup, passing `bool skip_block0 = conv_tail_enabled()` as a kernel parameter bakes the right boolean into the captured graph AND lets unit tests toggle `os.environ["INKLING2_CONV_TAIL"]` freely!).
- In BOTH `conv_mix_fast_kernel` and `conv_mix_generic_kernel`:
  - Add kernel parameter `bool skip_block0`.
  - Keep `const bool valid = (slot >= 0);` for tap reads (`if (valid && src_pos >= 0)` stays unchanged!).
  - Change the cache store condition from `if (valid)` to:
    `const bool store_cache = valid && (!skip_block0 || slot >= cache_N);`
    and use `store_cache` for writing `cur` into `cache_ptr`!

### 4. `src/csrc/build.py`
- Update `SOURCES` to include `CSRC / "moe_route_sm86.cu"` alongside `binding.cpp`, `conv_mix_sm86.cu`, `loop_blend_sm86.cu`.
- Keep `-std=c++20`, `-O3`, `-gencode=arch=compute_86,code=sm_86`, `-Xptxas=-v`, `--expt-relaxed-constexpr`, and NO `--use_fast_math`.

## Constraints & Verification
- ONLY edit files inside `/path/to/inkjet/ingine-v2/src/csrc/`. Do NOT touch any other directory.
- Run `python3 -m py_compile /path/to/inkjet/ingine-v2/src/csrc/build.py` to verify Python syntax, and carefully inspect all C++/CUDA types, brace matching, shared memory sizes (`< 32 KB`), and `TORCH_LIBRARY` schemas.
