# Brief for pi-2: Fused `sm_86` CUDA `conv_mix` & `attn_res` (`src/csrc/conv_mix_sm86.cu`)

## Goal
Implement `/path/to/inkjet/ingine-opt/src/csrc/ops_sm86.h` and `/path/to/inkjet/ingine-opt/src/csrc/conv_mix_sm86.cu` per `/path/to/inkjet/ingine-opt/SPEC.md` (Part 2).

## Context files to read first
1. `/path/to/inkjet/ingine-opt/SPEC.md`
2. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/conv_mix.py`
3. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/sconv.py` (lines 1-465 — exact short_conv math, cache indexing, intra-batch vs cached taps, rounding!)
4. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/attn_res.py` (exact attn_res math, softmax, normalize_values, RMSNorm, non-FTZ rsqrt!)
5. `/path/to/inkjet/ingine-opt/ref-ingine-batch/native/src/kernels/dense/mix.cu` and `reduce.cuh` (for inspiration on 1-CTA-per-token register-resident multi-query reduction on `D=2304`)

## Exact Math Contract (100% lossless vs Triton reference)
### 1. `conv_mix_cuda`
Replaces `short_conv(...)` + `attn_res(...)` in `conv_mix.py` lines 95-119 in **ONE single CUDA kernel launch**!

Given `T = conv_out.size(0)`, `D = conv_out.size(1)`:
- **Short conv step (per token `t in 0..T-1`, channel `c in 0..D-1`):**
  - `slot = slot_mapping[t]` (int64), `valid = (slot >= 0)`.
  - `pos = positions[t]` (int64), `req = seq_idx[t]` (int32), `qstart = query_start[t]` (int32).
  - `cur = x[t, c]` (bf16).
  - Cache layout: `cache` is bf16 `[num_blocks, H, N, C_head]` with strides `(stride_c_blk, stride_c_h, stride_c_n, 1)` where `D == H * stream_width`.
    Channel `c` maps to `head = c / stream_width`, `col = stream_offset + (c % stream_width)`, so intra-block offset is `cache_col = head * stride_c_h + col`.
  - If `valid`: write `cache[(slot / N) * stride_c_blk + (slot % N) * stride_c_n + cache_col] = cur`.
    - **SAFETY**: Because intra-batch taps (`row = t - lag >= qstart`) read from `x[row, c]` and cached taps (`row < qstart`) read from positions written in *earlier* forward passes (`src = pos - lag < pos_at_qstart`), there is ZERO race between CTAs writing `cache` and reading `cache`!
  - Compute 4-tap static conv (`W = 4`, `scale = 0.44721359549995793f` = `5**-0.5`):
    ```
    acc = 0.0f
    for k = 0..3:
      lag = 3 - k
      src = pos - lag
      row = t - lag
      if valid && src >= 0:
        if row >= qstart:
          xt = float(x[row, c])            // bf16 -> fp32
        else:
          lblk = min(src / N, max_blocks - 1)
          blk = block_table[req * stride_bt + lblk]
          xt = float(cache[int64(blk) * stride_c_blk + (src % N) * stride_c_n + cache_col])
      else:
        xt = 0.0f
      w = float(__nv_bfloat16(conv_weight[c * 4 + k]))  // note: conv_weight may be bf16 or fp32; sconv.py casts w to cache dtype (bf16) then fp32!
      acc += xt * w
    y_f = (acc + float(cur)) * scale
    y_bf16 = __float2bfloat16_rn(y_f)
    ```
  - Residual / addend update (exact order from `sconv.py:379-384`):
    - If `addend` is present:
      - `racc = float(addend[t, c])`
      - If `residual` is present: `racc = float(residual[t, c]) + racc`
      - `y_bf16 = __float2bfloat16_rn(racc + float(y_bf16))`
  - Store `conv_out[t, c] = y_bf16`!

- **AttnRes step (immediately in the SAME CTA, keeping `y_bf16` in registers!):**
  - Sources `s[0 .. N_STACK]` (total `NS = N_STACK + 1`, where `N_STACK = stack.size(0)`):
    - For `n < N_STACK`: `s[n] = float(stack[n * stride_s + t * D + c])` (note: `stack` is bf16, `stride_s = stack.stride(0)` may be `> T * D`, `stack.stride(1) == D`, `stack.stride(2) == 1`).
    - For `n == N_STACK`:
      - If `last` is NOT present: `s[N_STACK] = float(y_bf16)` (ALREADY IN REGISTERS!).
      - If `last` IS present: `s[N_STACK] = float(last[t, c]) + float(y_bf16)`.
  - Notice `normalize_values` is ALWAYS `true` in `conv_mix`!
  - For all `Q = queries.size(0)` queries (`queries` is fp32 `[Q, D]` contiguous):
    - Pass 1 (shared `sum_sq[n]` across all `Q` queries, plus `dot[q][n] = sum_c queries[q, c] * s[n, c]`):
      - `inv_rms[n] = rsqrt_approx(fmaf(sum_sq[n], 1.0f / D, eps))` where `rsqrt_approx` uses PTX `rsqrt.approx.f32` (non-FTZ, matching `norm.py:18`).
      - `logit[q][n] = dot[q][n] * inv_rms[n]`.
    - Per query `q`:
      - `m = max_n logit[q][n]`
      - `p[n] = expf(logit[q][n] - m)`
      - `inv_sum = 1.0f / sum_n p[n]`
      - `w[n] = p[n] * inv_rms[n] * inv_sum` (since `normalize_values == true`)
      - `mix[c] = sum_n w[n] * s[n, c]`
      - If `norm_weight` is present (`norm_weight` may be bf16 or fp32 `[Q, D]` contiguous):
        - `out_rstd = rsqrt_approx(sum_sq(mix) / D + norm_eps)`
        - `out[q, t, c] = __float2bfloat16_rn(mix[c] * out_rstd * float(norm_weight[q, c]))` (output dtype = `conv_out.dtype` = bf16)
      - Else (`norm_weight` is nullopt):
        - `out[q, t, c] = mix[c]` (output dtype = fp32!)

### 2. `attn_res_cuda`
Standalone AttnRes over `stack [N_STACK, T, D]`, `last [T, D]`, optional `addend [T, D]`, `queries [Q, D]` (fp32), optional `norm_weight [Q, D]` (bf16 or fp32), `norm_eps`, `bool normalize_values`, `eps`.
- Same exact math as `attn_res.py`, with `Q` handled in ONE CTA per token so `stack` and `sum_sq` are loaded/computed once across all `Q` queries (e.g. `Q=4` in `loop.py` line 231!).
- Remember: when `normalize_values == false`, do NOT multiply `p[n]` by `inv_rms[n]`.

## Performance Design for Ampere `sm_86` (RTX A6000)
- **Fast path for Inkling-2-Mini (`D == 2304`)**:
  - `2304 / 8 = 288` threads (9 warps) or `192` threads (6 warps, 12 channels/thread). Let's check: with **288 threads (9 warps)**, each thread owns **8 consecutive channels** (`2 × float4` or `1 × uint4` = 16 bytes of bf16!).
  - **CRITICAL:** `stream_width` on TP2 Inkling-2-Mini is `2304 / 4 = 576` (which is divisible by 8!). So all 8 channels owned by a thread lie in the SAME `head` and contiguous in `cache` — meaning cache reads/writes are **single 16-byte `uint4` coalesced loads/stores**!! (Guard that fast path with `(stream_width % 8 == 0) && (stream_offset % 8 == 0)` and fall back to per-element indexing otherwise).
  - Keep `s[n]` in registers as `nv_bfloat162` (4 regs per source for 8 channels! For `N_STACK <= 6`, that's only 24–28 regs!) OR `float` (if `last` + `y` is fp32, keep the final source `s_last` in 8 `float` regs, and `stack[0..N_STACK-1]` in `nv_bfloat162` regs!). That means **ZERO second read of `stack` or `conv_out` from memory**!
  - Template-specialize on `NS` (`1..7`, i.e. `N_STACK in 0..6`) and `Q` (`1, 3, 4`) for `D == 2304`, plus a clean generic fallback kernel for any other `D`, `N_STACK`, or `Q`.
  - Use warp-shuffle reductions (`__shfl_xor_sync`) + 1 shared-memory barrier over the 9 warps (`smem[9 * NV]`).
  - Zero Hopper/Blackwell PTX! Must compile cleanly with `nvcc -gencode arch=compute_86,code=sm_86 -std=c++17` (PyTorch extensions default to C++17).
  - Use `c10::cuda::getCurrentCUDAStream()` so it runs on the active PyTorch/CUDA-graph stream! Zero host syncs, zero dynamic device allocations inside kernels!
  - Handle `T == 0` gracefully (return empty tensor without launching).
  - Support both `bf16` and `fp32` for `conv_weight` and `norm_weight` (check `.scalar_type()` at launch time).

## Files to create
1. `/path/to/inkjet/ingine-opt/src/csrc/ops_sm86.h` (exact header from `SPEC.md`)
2. `/path/to/inkjet/ingine-opt/src/csrc/conv_mix_sm86.cu`

Do not modify any files in `vllm-src/` or `ref-ingine-batch/`.
