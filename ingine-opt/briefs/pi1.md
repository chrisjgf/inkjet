# Brief for pi-1: Target Dense W8A16 INT8 Kernels (`src/target_gemv_q8.py`)

## Goal
Implement `/path/to/inkjet/ingine-opt/src/target_gemv_q8.py` according to `/path/to/inkjet/ingine-opt/SPEC.md` (Part 1).

## Context files to read first
1. `/path/to/inkjet/ingine-opt/SPEC.md`
2. `/path/to/inkjet/ingine-opt/vllm-src/dflash2_gemv_q8.py` (working sm_86 Triton INT8 GEMV pattern)
3. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/ops/ll_gemm_sm120.py` (exact `_qkv_bmm_kernel` and `_ll_gemm_kernel` split-K patterns)
4. `/path/to/inkjet/ingine-opt/vllm-src/inkling2/nvidia/attention.py` (how `qkvr` and `wo_ud` are called)

## Detailed Requirements
1. **Env flags**: `target_quant_enabled()`, `target_quant_lm_head_enabled()`, `target_quant_ctrl_enabled()`, `target_quant_max_m()`, and `evict_first` helper (`INKLING2_TARGET_QUANT_EVICT`, default `"1"`).
2. **`quantize_rows_int8(weight, chunk=8192)`**:
   - Handles both 2D `[N, K]` and 3D `[B, N, K]` bf16 weights.
   - Symmetric per-row INT8: `scale = row.abs().amax(-1).clamp_min(1e-30) / 127.0`, `q = (row / scale[..., None]).round_().clamp_(-127, 127).to(torch.int8)`.
   - Returns `(q.contiguous(), scale.contiguous())` on same device.
3. **`_gemv_q8_2d_kernel` & `gemv_q8_2d`**:
   - Supports `x: bf16 [..., K]`, `q: int8 [N, K]`, `scale: fp32 [N]`, optional `bias: bf16 [N]`, optional `out_dtype` (`bf16` or `fp32`).
   - Uses `eviction_policy="evict_first"` on weight `tl.load` when `EVICT_FIRST: tl.constexpr` is True (note: verify Triton supports passing `eviction_policy="evict_first"` in `tl.load` — yes, standard Triton arg).
   - Tuned `sm_86` configs for Inkling-2-Mini TP2 target shapes (`lm_head` 100512×2304, `qkvr` 4304×2304, `wo_ud` 2304×1536) for `M <= 16`, `17..32`, `33..64`.
   - Use `cols.to(tl.int64)` when indexing `W` so large `N * K` (e.g. `100512 * 2304`) never overflows int32!
4. **`_bmm_q8_3d_kernel` & `bmm_q8_3d`**:
   - Supports 3D `x: bf16 [B, M, K]`, `q: int8 [B, N, K]`, `scale: fp32 [B, N]`, optional `out_dtype`.
   - Handles both `controller_down` (`B in {1,3}, N=64, K=4608` — note `N=64` is narrow, so use Split-K across K to saturate 84 SMs!) and `controller_gain_forget` (`B in {1,3}, N=4608, K=64` — `K=64` is tiny so `BK=64`, no split-K!).
   - For Split-K, use a deterministic reduction (either 2-step partials sum or atomic counter reset to 0 like `_ll_gemm_kernel`, making sure it is CUDA-graph safe!). A simple two-launch partials reduction or fixed split-K partials sum is even cleaner and avoids any counter race risk across graphs — pick whichever is cleanest and 100% CUDA-graph safe.
5. **`_qkv_bmm_q8_kernel` & `qkv_bmm_q8`**:
   - Exact INT8 counterpart of `ll_gemm_sm120.qkv_bmm`:
     - `x_q, x_k, x_v: bf16 [M, K]`, `q: int8 [N, K]`, `scale: fp32 [N]`, `k_start: int`, `v_start: int`.
     - Columns `[0, k_start)` use `x_q`, `[k_start, v_start)` use `x_k`, `[v_start, N)` use `x_v`.
     - Handles boundary-straddling tiles cleanly (check `b_lo == b_hi` fast path so non-boundary tiles only load ONE `x` and do ONE `tl.dot`, avoiding doubling `x` loads/dots on the 98% of tiles that don't cross a boundary!).
     - Applies `scale[cols]` once after the K loop.
     - Uses `eviction_policy="evict_first"` on weight loads.
6. **PyTorch Custom Ops (`direct_register_custom_op`)**:
   - `inkling2_target_linear_q8(x, w_bf16, q, scale, bias, out_fp32: bool) -> torch.Tensor`
   - `inkling2_target_qkv_bmm_q8(x_q, x_k, x_v, w_bf16, q, scale, k_start: int, v_start: int) -> torch.Tensor`
   - Both must have accurate `fake_impl` returning the right shape, dtype (`torch.float32 if out_fp32 else x.dtype`), and device.
   - Guard `direct_register_custom_op` import cleanly or assume `vllm.utils.torch_utils.direct_register_custom_op` (just like `dflash2_gemv_q8.py`).

## Constraints
- Only create `/path/to/inkjet/ingine-opt/src/target_gemv_q8.py`. Do not edit anything in `vllm-src/` or `ref-ingine-batch/`.
- Verify syntax with `python3 -m py_compile /path/to/inkjet/ingine-opt/src/target_gemv_q8.py`.
- Keep the code clean, well-typed, and zero-overhead on the hot path.
