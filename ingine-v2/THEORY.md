# Inkling-2-Mini `sm_86` Hill-Climb Round 2 (`ingine-v2`, 2026-11-27): Ceilings & Measured Bottlenecks

## 1. Hardware & Live Baseline (`ingine-opt` Winner, 2026-11-26/27)

- **Hardware:** `titan` (`x01`), 2× NVIDIA RTX A6000 (`sm_86`, GA102, 84 SMs, 100 KB max dynamic smem/SM, 6 MB L2/card, 49,140 MiB/card, ECC Disabled on both cards, 280 W power cap, NVLink NV4).
- **Effective HBM bandwidth:** ~650–683 GB/s per card (~1.33 TB/s aggregate TP2).
- **Current live baseline (`exp-combo-all` in `vllm-venv-ingine-opt`, deployed via `titan-inkling-df2.service`):**
  - Config: `DFLASH2_DRAFT_QUANT=int8`, `DFLASH2_DRAFT_QUANT_LAYERS=1`, `ADAPTIVE=1`, `INKLING2_VARLEN_CG=1`, `INKLING2_TARGET_QUANT=int8`, `INKLING2_TARGET_QUANT_LM_HEAD=1`, `INKLING2_SM86_CUDA_FUSE=1`, `INKLING2_SM86_CUDA_BLEND=1`, TP2, 262K ctx, `--max-num-batched-tokens 8192`, `--gpu-memory-utilization 0.90`.
  - Live metrics (measured 2026-11-26 & verified post-boot 2026-11-27):
    - Raw `c1` step latency (`7000 / median_c1_drafted_tok_s`): **11.14 ms/step**
    - `step.py` (fixed greedy): **219.4 tok/s**
    - `sets.py` (`T=1.0`, `seed=42`, `n=18+18`): **243.8 code / 193.5 prose** tok/s
    - `bench.py`: **209.7 `c1` / 444.7 `c4` agg** tok/s, prefill **8.42K (4K) / 8.61K (32K)**, TTFT **34.4 ms**
    - 125K needle (`--long 160000`, 125,006 prompt tokens): **3/3**, **6.54–6.61K** prefill (18.9 s TTFT), **213.2–245.4 tok/s** decode
    - KV cache pool: **386,722 tokens** (`1.48×` 262K ctx), **43.8 GiB/card** peak.

---

## 2. Measured Per-Step Time Anatomy at `11.14 ms/step` (`c1`, `M ≈ 5..8`)

Combining our `titan` CUDA-graph microbenchmarks (2026-11-26 & 2026-11-27) with profiler traces:

| Stage / Component | Visits / Step | Measured Latency (`c1`) | Share | Notes |
|---|---:|---:|---:|---|
| **Humming NVFP4 `w13 + w2`** | 44 | ~5.80–6.85 ms | ~54% | Cold-L2 CG @ `T=5..8`: stock `(8,256,128) ctas=1` = `156.3 µs` (`T=5`) to `215.5 µs` (`T=8`) |
| **Humming MXFP8 `w13 + w2` (layers 20–23)** | 4 | ~1.07–1.47 ms | ~11% | Cold-L2 CG @ `T=5..8`: `267.6 µs` (`T=5`) to `368.1 µs` (`T=8`) |
| **MoE router + `select_experts` + `moe_align` + `_swiglu`** | 48 | **0.92 ms** | ~8% | Directly measured under CG on `titan` (`17.01 µs` select+align + `2.14 µs` swiglu × 48 = `0.919 ms`) |
| **Target dense W8A16 (`qkvr`, `wo_ud`, `lm_head`)** | 48 + 1 | **1.63 ms** | ~14% | Already at ~502–690 GB/s (`target_gemv_q8.py`) |
| **Fused `sm_86` `conv_mix` + `attn_res` + `loop_blend`** | 96 + 24 | **~0.85 ms** | ~8% | Already fused in C++20/CUDA (`inkling2_sm86_ops.so`) |
| **TP2 NVLink custom all-reduces** | 98 | **~0.75 ms** | ~7% | NVLink NV4 |
| **Target attention + prologue** | 48 | **~1.15 ms** | ~10% | Grows with context (`125K+`) due to non-coalesced `K` loads |
| **DFlash2 5-layer draft + candidate walk** | 1 (5 layers) | **~1.95 ms** | ~17% | Includes eager Python/Triton walk+cache, 2× TP2 all-gather, unfused `forward_native` SiLU+mul |
| *(Overlap / adaptive `M < 8` averaging)* | — | *(net **11.14 ms**)* | 100% | Adaptive verify averages `M ≈ 4.8–6.2` across `bench.py` prompts |

---

## 3. Theoretical Ceilings & Target Levers for `ingine-v2`

1. **Humming MoE `sm_86` Tile Overrides + Fused `SiTU` Epilogue (`V2-1: INKLING2_HUMMING_TUNE=1`, `INKLING2_HUMMING_SITU=1`):**
   - Measured directly on `titan` `cuda:1` under Cold-L2 CUDA graphs (`2026-11-27T08:40Z`):
     - NVFP4 `T=5` (`v=20`): `w13` `102.2 → 91.0 µs` (**1.12×**), `w2` `54.1 → 48.4 µs` (**1.12×**) with `[8, 128, 64] s4c4`; at `T=8`: `140.2 → 132.7 µs` + `75.3 → 69.7 µs` with `[8, 128, 64] s3c4`. Across 44 visits: **−0.58 to −0.74 ms/step**.
     - MXFP8 `T=5..8`: `[8, 128, 128] / [8, 64, 128] s3c4` saves `~24 µs/visit × 4` = **−0.10 ms/step**.
     - Fused `SiTU` epilogue (`inkling_situ_f32` in `gmem_writer.cuh`, exact diff against `humming_kernels-0.1.20`): deletes 48 `_swiglu_kernel` launches (`−0.103 ms`) + halves `w13` HBM writes & deletes `_swiglu` HBM reads (**−0.15 to −0.25 ms/step**).
2. **Fused TP2 `sm_86` CUDA MoE Router + Top-8 + Block Alignment (`V2-2: INKLING2_SM86_CUDA_ROUTE=1`):**
   - Replaces `k_group_partials` + `_select_kernel` + `moe_align_block_size` (`17.01 µs/visit = 0.816 ms/step` under CG) with single-launch `route_align_tp_cuda` (`<<<128, 288>>>`, deterministic shared-memory rank scan, supporting arbitrary `expert_bounds = [e_start, e_end)` for TP2 `E_local=64` and TP1 `E_local=128`) for `T <= 8`, and `select_align_tp_cuda` (`<<<cdiv(T, 4), 128>>>`) for `8 < T <= 64`.
   - Projected saving: **−0.45 to −0.60 ms/step**, 100% lossless & deterministic.
3. **DFlash2 Draft Fast-Path + FlashInfer Sampler (`V2-3: INKLING2_DFLASH2_OPT=1`, `FI_SAMPLER=1`):**
   - Restore compiled `torch.ops._C.silu_and_mul` on `sm_86` across all 5 draft MLPs (verified working on `titan`), add `eviction_policy="evict_first"` to `dflash2_gemv_q8.py` (preventing the 100 MB INT8 draft `lm_head` from evicting L2 before target verify), pack `(values, ids)` into a single TP2 `all_gather` in `compute_candidates` (1 collective instead of 2), fuse `post_softcap` into `_dflash2_score_edges_kernel`, and fuse eager `_selector_walk_kernel` + `_cache_draft_logits_kernel` into one Triton launch.
   - Projected saving: **−0.25 to −0.50 ms/step**, 100% lossless.
4. **Coalesced `K` Attention + Local Interior-Split Prefill + FlashInfer FAR / Triton NEAR Hybrid (`V2-4: INKLING2_ATTN_SM86=1`):**
   - Bit-exact coalesced `K` load (`tl.dot(q, tl.trans(k))` + `evict_first` on far keys + post-softmax `V` load), unmasked interior loop on local SWA-1024 prefill (`num_stages=3` to stay safely within `sm_86`'s 100 KB smem limit!), and FlashInfer HND FAR + Triton NEAR hybrid on the 8 full-attention visits.
   - Projected gain: **+20–40% 125K decode**, **+25–45% 4K/32K/125K prefill (~10.5–12.5K tok/s)**.
5. **Tail-Only Short-Conv State Cache (`V2-5: INKLING2_CONV_TAIL=1`):**
   - `InklingConvTailManager(DFlashSlidingWindowManager)` + null-block (`slot < cache_N`) write skip in `conv_mix_sm86.cu` and `ops/sconv.py` when `INKLING2_CONV_TAIL=1`.
   - Projected gain: **~2.5–3.5× KV cache tokens (`386.7K → ~1.0M–1.4M tokens`, `~4×` full 262K contexts concurrently)**, 100% lossless with prefix caching intact, also unlocking `--max-num-batched-tokens 12288` (`MAX_BATCH=12288`).

### Combined Practical Ceiling (`V2-1 .. V2-5`)
- **Raw `c1` step latency:** `11.14 ms` → **~9.4–9.9 ms/step** (**+12–18% step rate** on top of `ingine-opt`, or **~3.8–4.0×** original Strata baseline).
- **Decode (`T=1.0` card sampling):** `c1` general **~230–245 tok/s**, `sets.py` code **~268–285 tok/s** / prose **~210–225 tok/s**, `c4` agg **~485–530 tok/s**.
- **Prefill (4K / 32K / 125K):** `8.4K / 8.6K / 6.6K` → **~10.5–12.5K / ~10.5–12.5K / ~8.5–10.0K tok/s**.
- **KV Capacity:** `386.7K` → **~1.0M–1.4M tokens** under the 46 GiB/card cap.
