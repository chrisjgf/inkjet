# Brief for pi-3: Fused `sm_86` CUDA Loop Message Controller Kernels (`src/csrc/loop_blend_sm86.cu`)

## Goal
Implement `/path/to/inkjet/ingine-opt/src/csrc/loop_blend_sm86.cu` implementing `pair_rms_norm_cuda`, `blend_rms_norm_cuda`, and `up_blend_rms_cuda` per `/path/to/inkjet/ingine-opt/SPEC.md` (Part 2).

## Context files to read first
1. `/path/to/inkjet/ingine-opt/SPEC.md`
2. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/loop.py` (exact reference math for `pair_rms_norm` and `blend_rms_norm`)
3. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/loop.py` (lines 113-135: how `Inkling2LoopDecoderLayer.blend` calls them, including broadcast `stride(0) == 0` on `dest` and `norm_weight`!)
4. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/norm.py` (lines 14-24: non-FTZ `rsqrt.approx.f32`)

## Exact Math & Performance Contract (`sm_86` Ampere, 84 SMs, C++17)

Use `#include "ops_sm86.h"` (which pi-2 is also creating with the exact declarations in `SPEC.md` — include it, do not overwrite it if it exists, or only write `loop_blend_sm86.cu`!).
Use `c10::cuda::getCurrentCUDAStream()`. Zero host syncs, zero Hopper/Blackwell PTX (`sm_86` only!). Handle `T == 0` gracefully.

### 1. `pair_rms_norm_cuda(dest, message, eps)`
- Inputs:
  - `dest`: fp32 `[S, T, D]` (`dest.stride(0)` may be `0` for broadcast across `S`; `dest.stride(1) == D`, `dest.stride(2) == 1`)
  - `message`: fp32 `[S, T, D]` contiguous
  - `eps`: double (typically `1e-6`)
- Output: `out`: bf16 `[S, T, 2 * D]` contiguous:
  - `dest_rstd = rsqrt_approx(sum(dest^2) / D + eps)`
  - `msg_rstd = rsqrt_approx(sum(message^2) / D + eps)`
  - `out[s, t, 0..D-1] = bf16(dest[s, t, c] * dest_rstd)`
  - `out[s, t, D..2D-1] = bf16(message[s, t, c] * msg_rstd)`
- Design: 1 CTA per `(s, t)` (`grid = (T, S)`), `288` threads (9 warps, 8 channels = `2 x float4` per thread for `D == 2304`, generic loop fallback for other `D`). Both `sum_sq(dest)` and `sum_sq(message)` reduced in a SINGLE barrier, inputs stay in registers, vectorized `float4` loads and `uint4` (`8 x bf16`) stores!

### 2. `blend_rms_norm_cuda(dest, message, gain_forget, norm_weight, norm_eps)`
- Inputs:
  - `dest`: fp32 `[S, T, D]` (`stride(0)` may be `0`)
  - `message`: fp32 `[S, T, D]` contiguous
  - `gain_forget`: fp32 `[S, T, 2 * D]` contiguous (`[0..D-1]` = gain, `[D..2D-1]` = forget)
  - `norm_weight`: fp32 or bf16 `[S, D]` (`stride(0)` may be `0`, `stride(1) == 1`)
  - `norm_eps`: double
- Output: `out`: bf16 `[S, T, D]` contiguous:
  - `x[c] = (1.0f - tanhf(forget[c])) * dest[c] + tanhf(gain[c]) * message[c]` (use `__fmul_rn` / `__fadd_rn` or standard fp32 matching `enable_fp_fusion=False` in `loop.py`!)
  - `rstd = rsqrt_approx(sum(x^2) / D + norm_eps)`
  - `out[s, t, c] = bf16(x[c] * rstd * float(norm_weight[s, c]))`
- Design: 1 CTA per `(s, t)`, `288` threads (9 warps, 8 channels/thread for `D == 2304`, generic fallback otherwise), vectorized `float4` loads, keep `x` in registers, single block reduction, vectorized `uint4` bf16 store.

### 3. `up_blend_rms_cuda(hidden, up_weight, up_scale, dest, message, norm_weight, norm_eps)`
Fuses `gain_forget = bmm(hidden, up_weight^T)` + `blend_rms_norm` without materializing the `[S, T, 4608]` fp32 `gain_forget` tensor!
- Inputs:
  - `hidden`: bf16 `[S, T, R]` contiguous (fast path `R == 64`, `D == 2304`)
  - `up_weight`: `[S, 2 * D, R]` contiguous:
    - When `up_scale` is `std::nullopt`: `up_weight` is **bf16** (100% lossless path!)
    - When `up_scale` is provided (`fp32 [S, 2 * D]` contiguous): `up_weight` is **int8** (W8A16 path!)
  - `dest`: fp32 `[S, T, D]` (`stride(0)` may be `0`)
  - `message`: fp32 `[S, T, D]` contiguous
  - `norm_weight`: fp32 or bf16 `[S, D]` (`stride(0)` may be `0`)
  - `norm_eps`: double
- Output: `out`: bf16 `[S, T, D]` contiguous.
- **2-kernel stateless CUDA-graph-safe design** (fast for ALL `T = 1..64` and `S = 1, 3` on 84 SMs!):
  - **Kernel 1 (`up_blend_part_kernel`)**:
    - Tile over `D`: `TILE_C = 64` channels per CTA -> `N_TILES = cdiv(D, 64)` (`36` tiles for `D=2304`).
    - `grid = (N_TILES, S)` -> `36` CTAs for `S=1`, `108` CTAs for `S=3` (saturates all 84 SMs even at `T=1`!).
    - Handle tokens in chunks of `TB` (e.g. `TB = 16` or all `T <= 32` in shared memory: `32 * 64 * 2 B = 4 KB` smem!).
    - Load `hidden[s, t0..t1, 0..63]` into shared memory ONCE!
    - Each CTA owns 64 output channels `c0..c0+63` (e.g., 128 or 256 threads: e.g. 256 threads = 8 warps, 4 threads per channel or 1 warp per 8 channels).
    - **Crucial bandwidth win**: Each thread loads its assigned rows of `gain_w = up_weight[s, c, 0..63]` and `forget_w = up_weight[s, D + c, 0..63]` **EXACTLY ONCE** into registers (16 bytes × 8 for bf16 = 128 B/row, or 16 bytes × 4 for int8 = 64 B/row; use `ld.global.nc` / `__ldg`), and computes the dot products against ALL `T` tokens in shared memory!
    - For each token `t`, computes:
      `x = (1.0f - tanhf(forget)) * dest[s, t, c] + tanhf(gain) * message[s, t, c]`
      Writes `x` to `blend_buf[s, t, c]` (fp32 `[S, T, D]` — half the size of `gain_forget`, stays hot in A6000's 6 MB L2!), and reduces partial `sum(x^2)` across the tile's 64 channels into `part_ss[s, tile, t]` (fp32 `[S, N_TILES, T]`).
  - **Kernel 2 (`rms_norm_finish_kernel`)**:
    - `grid = (T, S)`, `288` threads (9 warps, 8 channels/thread for `D=2304`, generic fallback otherwise).
    - Sums `part_ss[s, 0..N_TILES-1, t]` in deterministic tile order (only 36 floats!) -> `rstd = rsqrt_approx(sum_sq / D + norm_eps)`.
    - Reads `blend_buf[s, t, c]` (hot in L2!) and `norm_weight[s, c]`, writes `out[s, t, c] = bf16(x * rstd * w)`.
  - For `T > 32` or `R != 64`: clean fallback (e.g. loop chunks of `T` in Kernel 1, or compute `bmm` + `blend_rms_norm_cuda`).
  - Support both `bf16` and `fp32` for `norm_weight`.

## Constraints
- Only create `/path/to/inkjet/ingine-opt/src/csrc/loop_blend_sm86.cu`.
- Do not modify any files in `vllm-src/` or `ref-ingine-batch/`.
- Keep everything clean, warning-free, C++17, `sm_86`-compatible.
