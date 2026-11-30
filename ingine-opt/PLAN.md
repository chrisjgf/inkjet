# Inkling-2-Mini `sm_86` Optimisation Log on titan (`ingine-opt`, 2026-11-26)

**Goal:** Port the two highest-ROI Ampere-portable techniques inspired by `satellitedown/ingine-batch` into titan's live vLLM TP2 + DFlash2 (`k=7` + INT8 draft + adaptive verification) stack, without touching `vllm-venv-df2-opt` or `df2-opt/`:
1. **`#1` Target Dense W8A16 INT8 (`src/target_gemv_q8.py`):** Per-row symmetric INT8 weight-only Triton GEMV/BMM for low-`M` (`M <= 32`, exact BF16 fallback for prefill) on target `qkvr` (`[4304, 2304]`, both shared and 3-way split `qkv_bmm_q8`), `wo_ud` (`[2304, 1536]`), and `lm_head` (`[100512, 2304] -> fp32`), with `L2::evict_first` streaming hints.
2. **`#2` Fused `sm_86` CUDA Extension (`inkling2_sm86_ops.so`):** Pure C++20/CUDA `sm_86` ops replacing vLLM's Ampere Triton fallbacks with zero register spills (`-Xptxas=-v: 0 bytes spill`):
   - `conv_mix_sm86.cu`: single-launch fused `short_conv` + multi-query `attn_res` + optional RMSNorm (288 threads / 9 warps, register-resident `conv_out` & `stack`, 16-byte coalesced cache loads/stores), plus standalone `attn_res`.
   - `loop_blend_sm86.cu`: vectorized `pair_rms_norm`, `blend_rms_norm`, and fused 2-kernel `up_blend_rms` (`T <= 16`) eliminating `[S, T, 4608]` fp32 intermediate round-trips.

**Hardware & constraints:** `titan` (`x01`), 2× NVIDIA RTX A6000 (`sm_86`, 49,140 MiB each, 280 W cap, ECC off, NVLink NV4), TP2, 262K ctx, memory cap 46 GiB/card. Isolated venv `~/dev/llm/inkling-2-mini/vllm-venv-ingine-opt` (`vllm-venv-df2-opt` untouched for instant rollback).

---

## Unit Tests & Microbenchmarks (RTX A6000 `sm_86`, 25/25 PASS incl. CUDA Graph capture/replay)

| Kernel / Shape | Reference (`bf16` / Triton) | Optimized (`q8` / `sm_86` CUDA) | Speedup | Notes |
|---|---:|---:|---:|---|
| `qkvr` (`4304×2304`, `M=1/8/32`) | 33.2 / 33.5 / 34.3 µs | **18.0 / 18.4 / 19.8 µs** | **1.85× / 1.82× / 1.74×** | `32×128` (`64×128` at `M=32`), 502–551 GB/s |
| `qkv_bmm_q8` (3-way split, `M=1/8/32`) | 42.7 / 52.8 / 56.5 µs | **22.1 / 22.4 / 37.6 µs** | **1.93× / 2.36× / 1.50×** | fast-path single-segment tiles, `BN=64` at `M=32` |
| `wo_ud` (`2304×1536`, `M=1/8/32`) | 16.8 / 15.4 / 15.2 µs | **9.1 / 9.1 / 11.1 µs** | **1.85× / 1.69× / 1.36×** | tuned `BK=128` (was 19.5 µs at `BK=256`) |
| `lm_head` (`100512×2304`, fp32, `M=1/8/32`) | 659 / 669 / 686 µs | **333 / 339 / 371 µs** | **1.98× / 1.97× / 1.85×** | +330 µs saved/step |
| `bmm_q8_3d` (`controller_down`, `3×64×4608`) | 22.2 / 28.1 µs | 30.9 / 42.3 µs | 0.72× / 0.67× | **SKIPPED** (2-launch split-K overhead > BF16) |
| `conv_mix` (`D=2304`, `T=1/32`) | 50.9 / 51.3 µs | **15.1 / 15.0 µs** | **3.38× / 3.41×** | 100% lossless (eager; under CG saves ~0.23 ms/step) |
| `attn_res` (`D=2304`, `T=1/8/32`) | 17.0 / 17.5 / 17.7 µs | **6.2 / 6.3 / 6.8 µs** | **2.74× / 2.78× / 2.59×** | 100% lossless, multi-query 1 CTA/token |
| `pair_rms` / `blend_rms` (`T=1/8/32`) | 12.6 / 13.2 µs | **4.2 / 4.3 µs** | **~3.0×** | 100% lossless |
| `up_blend` (`D=2304`, `T=1/8/32`) | 25.3 / 25.2 / 25.6 µs | **7.3 / 11.7** / 26.9 µs | **3.45× / 2.16×** / 0.95× | capped at `T <= 16` |

---

## Bracketed 7-Arm A/B Experiment Ledger (2026-11-26, port 8011, T=1.0 card sampling unless noted)

| Arm | Flags (on `vllm-venv-ingine-opt`) | Raw `c1` Step (ms) | `step.py` (greedy) | `sets.py` Code (s42) | `sets.py` Prose (s42) | `bench.py` c1 | `bench.py` c4 agg | Prefill 4K / 32K | TTFT (ms) | KV Tokens | VRAM/card | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `ctl-1` | baseline (all off) | 12.35 | 208.97 | 237.00 | 176.61 | 190.62 | 441.72 | 2.35K* / 8.53K | 36.1 | 394,001 | 43.8 GiB | CONTROL |
| `exp-fuse` | `#2` (`CUDA_FUSE=1 CUDA_BLEND=1`) | 12.17 (-0.23) | 204.84 | 233.84 | 177.75 | 204.83 | 421.71 | 8.40K / 8.60K | 36.9 | **394,940** | 43.8 GiB | ACCEPT (lossless, -0.23 ms/step, +939 KV) |
| `exp-q8-attn` | `#1a` (`TARGET_QUANT=int8`) | 11.72 (-0.68) | 208.14 | 243.94 | 189.78 | 206.56 | 432.51 | 8.30K / 8.49K | 34.7 | 389,070 | 43.8 GiB | ACCEPT (-0.68 ms/step) |
| `exp-q8-attn-head` | `#1b` (`+ LM_HEAD=1`) | 11.32 (-1.08) | 218.81 | **254.19** | 193.50 | **212.93** | 393.03 | 8.33K / 8.51K | 34.8 | 385,782 | 43.8 GiB | ACCEPT (-1.08 ms/step) |
| `exp-combo-attn` | `#1a + #2` | 11.42 (-0.98) | 217.04 | 242.77 | 189.94 | 210.50 | **446.51** | 8.39K / 8.61K | **34.2** | 390,009 | 43.8 GiB | ACCEPT (-0.98 ms/step) |
| **`exp-combo-all`** | **`#1b + #2`** | **11.14 (-1.26, +11.3%)** | **219.40 (+5.1%)** | **243.75 (+3.1%)** | **193.54 (+8.9%)** | **209.67 (+12.3%)** | **444.74 (+5.0%)** | **8.42K / 8.61K** | **34.4** | **386,722** | **43.8 GiB** | **WINNER (deployed)** |
| `ctl-2` | baseline (all off) | 12.45 | 208.38 | 235.70 | 178.73 | 182.88 | 405.81 | 8.36K / 8.49K | 36.6 | 394,001 | 43.8 GiB | CONTROL |

\* `ctl-1` first-run 4K prefill paid one-time Triton JIT compile for `_k_group_tma_kernel` / `_attn_prologue_kernel`; warm 4K prefill is 8.36K (`ctl-2`).  
Note: Raw `c1` step time is measured directly from vLLM's `SpecDecoding metrics` `Drafted throughput` (`7000 / median_c1_drafted_tok_s`), which removes sampling/acceptance variance and shows exact additivity: `#2` = `-0.18..0.30 ms`, `#1a` = `-0.68 ms`, `#1b` = `-0.40 ms`, total = **`-1.26 ms/step` (+11.3% raw step rate; +19.3% `c4` drafted step rate: 807 → 962 tok/s)**.

---

## Qualification Gates (`exp-combo-all`, 2026-11-26)

- **Smoke (`sets.py --smoke`):** PASS (`canberra=ok, 391=ok, zebra-4417-quartz=ok`).
- **Tool calling (`get_weather`):** PASS (`finish_reason=tool_calls`, `{"city":"London"}`).
- **Long context (`bench.py --long 160000`, 125,006 prompt tokens):**
  - Pass 1: **3/3** retrieval, **18.9 s** TTFT, **6,606.0 tok/s** prefill, **245.35 tok/s** decode (vs 195.47 baseline, **+25.5%**).
  - Pass 2: **3/3** retrieval, **19.1 s** TTFT, **6,540.3 tok/s** prefill, **213.18 tok/s** decode.
- **Full 5-suite Bonsai Quality Eval (`inkling-ingine-combo-all`, card sampling `T=1.0, top_p=1.0`, c8, 14.5 min total, 0 errors, 5 truncated):**
  - **GSM8K (200):** **96.0%** (baseline 95.5%, floor 92.5%) — **PASS**
  - **MMLU-Pro (140):** **70.7%** (baseline 72.1% 2-run mean, floor 70.6%) — **PASS**
  - **IFEval strict (200):** **91.0%** / loose 92.5% (baseline 89.5%, floor 84.0%) — **PASS**
  - **HumanEval (164):** **97.0%** (baseline 96.3%, floor 94.6%) — **PASS**
  - **MATH-500 (60):** **98.3%** (baseline 98.3%, floor 95.3%) — **PASS**
- **Memory & KV:** 43.8 GiB/card peak (5.3 GiB free, under 46 GiB cap), 386,722 KV tokens (1.48× 262K ctx).

## Rollback
Instant rollback to pre-`ingine-opt` (`df2-opt` BF16 target + Triton, `vllm-venv-df2-opt` untouched):
```bash
cp ~/dev/llm/inkling-2-mini/df2-opt/titan-inkling-df2.service ~/.config/systemd/user/titan-inkling-df2.service && systemctl --user daemon-reload && systemctl --user reset-failed titan-inkling-df2 && systemctl --user restart titan-inkling-df2
```

_Last updated: 2026-11-26._
