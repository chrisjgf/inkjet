# Inkling 2 Mini DFlash2 on titan (2× RTX A6000, sm_86): Ceilings & Lever Analysis (2026-11-25)

## Hardware & Current Live Baseline
- **Hardware:** `titan` (`x01`), 2× NVIDIA RTX A6000 (49,140 MiB each, Ampere `sm_86`, 280 W cap, ECC off, NVLink NV4), 128 GiB RAM, driver `580.178.04`.
- **Measured bandwidth / compute:** Card 0 ~591 GB/s (measured earlier with ECC on; ~650–680 GB/s with ECC off), Card 1 ~683 GB/s; TP2 runs in lockstep. Dense GEMM 117–125 TFLOPS/card.
- **Current live baseline (`titan-inkling-df2.service`):** vLLM nightly (`0.34.0rc1.dev1149+g3146a9df4`) in `vllm-venv-df2` (5 `sm_86` patches + 3 DFlash2 patches), official NVFP4 checkpoint (`thinkingmachines/Inkling-2-Mini`), `incoai/Inkling-2-Mini-DFlash2` (`k=7`, `block_size=8`), TP2, 262K ctx, `--max-num-batched-tokens 8192`, `TITAN_LL_GEMM=1`.
  - Prior measured baseline (2026-11-24, card sampling `T=1.0, top_p=1.0, top_k=0`):
    - `sets.py`: **203.6 code / 152.8 prose** tok/s (greedy: 256.9 / 178.0)
    - `bench.py`: **168.7 c1 / 376.8 c4 agg**, prefill **8.79K (4K) / 8.53K (32K)**, TTFT **48.5 ms**
    - VRAM: ~40.4 GiB/card at load, ~42.8 GiB/card at 125K (cap: 46 GiB/card)

## Per-Step Byte Budget for the DFlash2 Drafter (TP2, per GPU)
Each decode step runs:
1. **Target verify (`M = 8` tokens for `k=7`)**: ~2.25 GB/GPU weight reads + 98 NVLink all-reduces + attention over KV.
2. **DFlash2 draft pass (`8` query tokens + `7` candidate-head rows)**:
   - **Draft LM head** (`ParallelLMHead`, shared with target `lm_head`): `[100,512 × 2,304]` bf16 per GPU = **463 MB/GPU** (at `M=7`).
     - At ~650 GB/s: ~**0.71 ms** bf16 → with INT8 weight-only (`231.5 MB/GPU`): ~**0.36 ms** (**~0.35 ms saved/step**; more if bf16 GEMM at `M=7` is below peak bandwidth).
   - **5 DFlash2 decoder layers** (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, `fc`):
     - `qkv_proj`: `2304 × (32+16)*128/2 = 2304 × 3072` = 7.08M params/layer → 14.2 MB bf16
     - `o_proj`: `2048 × 2304` = 4.72M params/layer → 9.4 MB bf16
     - `gate_up_proj`: `2304 × 6912` = 15.93M params/layer → 31.9 MB bf16
     - `down_proj`: `3456 × 2304` = 7.96M params/layer → 15.9 MB bf16
     - 5 layers total per GPU: ~**357 MB bf16** (+ `fc`: `9216 × 2304` = 42.5 MB replicated) → **~400 MB/GPU** bf16 → **~200 MB/GPU** INT8 (**~0.30 ms saved/step**).
   - **Candidate selector codebooks** (`2 × 201,024 × 256` bf16): sparse lookups of `16` candidates only (negligible bandwidth).
   - **Total DFlash2 INT8 savings:** ~430 MB/GPU saved per step → **~0.65–1.2 ms/step** out of a ~19–23 ms step (**+3–7% decode tok/s ceiling**), 100% lossless (target verifies every token with unchanged bf16 weights).

## Adaptive Verification (`enable_adaptive_verification=true`) Ceiling Analysis
- Under card sampling (`T=1.0`), prose acceptance is much lower than code acceptance (~2.5–3.2 vs ~4.0–4.5 accepted tokens/step out of `k=7`).
- Fixed `k=7` always verifies `M=8` target tokens even when step 3–7 survival probability is near zero, paying extra target verify compute/activation/KV cost (especially at `c4` or longer contexts, and on `sm_86` where `M=8` Marlin/bf16 verify has non-zero marginal cost over `M=3..5`).
- vLLM nightly already implements `OnlineAcceptanceEstimator` (online IRLS logistic calibration on DFlash2's selector scores) + `AdaptiveVerificationManager` (profiles verify cost curve at startup and trims verification budget per step to maximize `expected_accepted / (draft_ms + verify_ms)`).
- Expected impact: modest on c1 if verify time `M=3..8` is mostly flat (weight-read bound), potentially larger on **c4 aggregate** and **sampled prose**, or neutral/negative if adaptive overhead > verify savings. Must measure directly with bracketing controls!
