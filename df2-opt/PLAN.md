# Inkling 2 Mini DFlash2 Optimisation Log on titan (2026-11-25)

**Goal:** Implement and A/B test the two follow-ups inspired by MiaAI-Lab's TensorFold DFlash2 patch (`0018`) on titan's live vLLM TP2 + DFlash2 (`k=7`) setup:
1. **INT8 weight-only Triton GEMV** (`dflash2_gemv_q8.py`) on the DFlash2 draft LM head (keeping the shared target `lm_head` untouched in bf16), and separately on the 5 DFlash2 draft layers + `fc`.
2. **Calibrated adaptive verification** (`enable_adaptive_verification=true`, vLLM nightly's `OnlineAcceptanceEstimator` + `AdaptiveVerificationManager`, already wired into `DFlash2Speculator`).

**Hardware & constraints:** titan (`x01`), 2× NVIDIA RTX A6000 (`sm_86`, 49,140 MiB each, 280 W cap, NVLink NV4), TP2, 262K ctx, lossless target verification only, memory cap 46 GiB/card. All edits isolated in copied venv `~/dev/llm/inkling-2-mini/vllm-venv-df2-opt` (`vllm-venv-df2` and `maya/serve-df2.sh` untouched for rollback).

## Microbenchmark (RTX A6000 `sm_86`, TP2 shard shapes)

| Projection | Shape `(N, K)` | `M` | `bf16` (µs) | `INT8 Triton` (µs) | BW (GB/s) | Tile `(BN, BK, W, S)` | Speedup / Save |
|---|---|---:|---:|---:|---:|---|---|
| `lm_head_tp2` | `100512 × 2304` | 7 | 664.3 | 335.6 | 690 | `(32, 256, 4, 2)` | **1.98× (+328.7 µs)** |
| `lm_head_tp2` | `100512 × 2304` | 28 | 674.9 | 348.0 | 665 | `(64, 128, 4, 3)` | **1.94× (+326.9 µs)** |
| `qkv_tp2` (×5) | `3072 × 2304` | 8 | 25.5 | 15.4 | 459 | `(32, 256, 4, 3)` | 1.65× (+10.1 µs/layer) |
| `o_tp2` (×5) | `2304 × 2048` | 8 | 19.1 | 8.5 | 554 | `(32, 256, 4, 3)` | 2.24× (+10.6 µs/layer) |
| `gate_up_tp2` (×5) | `6912 × 2304` | 8 | 53.3 | 26.9 | 593 | `(32, 128, 4, 3)` | 1.98× (+26.4 µs/layer) |
| `down_tp2` (×5) | `2304 × 3456` | 8 | 30.1 | 16.1 | 495 | `(32, 256, 4, 3)` | 1.87× (+14.0 µs/layer) |
| `fc_repl` | `2304 × 9216` | 8 | 70.6 | 34.3 | 619 | `(32, 256, 4, 3)` | 2.06× (+36.3 µs) |

Total theoretical draft compute savings: **~670 µs/step** (~329 µs from LM head + ~342 µs from 5 layers + `fc`).

## Experiment Ledger (2026-11-25, port 8011, T=1.0 card sampling unless noted)

| Arm | Flags (on `vllm-venv-df2-opt`) | `step.py` (fixed greedy) | `sets.py` Code (n=18, s42) | `sets.py` Prose (n=18, s42) | `bench.py` c1 | `bench.py` c4 agg | Prefill 4K / 32K | TTFT (ms) | Greedy 8 | VRAM/card (start→end) | Startup | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|---|
| `ctl-1` | baseline (all off) | 185.20 | 211.47 | 155.94 | 176.78 | 376.71 | 8.33K / 8.48K | 36.6 | ref | 40.3 → 42.8 GiB | 140s* | CONTROL |
| `exp-adaptive` (1st) | `ADAPTIVE=1` (unpatched) | — | — | — | — | — | — | — | — | — | — | FAIL (`InklingSconvBackend` declared `UNIFORM_BATCH`) |
| `exp-q8-head` | `DFLASH2_DRAFT_QUANT=int8` | 189.06 (+2.1%) | 223.76 (+5.8%) | 158.85 (+1.9%) | 182.85 (+3.4%) | 368.29 | 8.20K / 8.47K | 36.5 | 8/8 | 40.3 → 42.8 GiB | 47s | ACCEPT |
| `exp-q8-all` | `+ DFLASH2_DRAFT_QUANT_LAYERS=1` | 196.10 (+5.9%) | 220.24 (+4.1%) | 156.53 (+0.4%) | 172.31 | 364.74 | 8.28K / 8.45K | 35.9 | 8/8 | 40.3 → 42.8 GiB | 46s | ACCEPT (strongest `step.py`) |
| `exp-adaptive` (2nd) | `ADAPTIVE=1 INKLING2_VARLEN_CG=1` | 192.41 (+3.9%) | 211.72 (+0.1%) | 168.64 (+8.1%) | 172.81 | 412.08 (+9.4%) | 8.30K / 8.49K | 38.0 | 2/8† | 43.7 → 43.8 GiB | 73s | ACCEPT (+8.1% prose, +9.4% c4) |
| **`exp-combo`** | **`q8-all + ADAPTIVE=1 + VARLEN_CG=1`** | **203.27 (+9.8–11.0%)** | **216.09 (+2.2–3.1%)** | **181.71 (+16.5–17.5%)** | **185.74 / 187.67 (+5.1–6.6%)** | **421.57 / 444.19 (+12–18%)** | **8.31–8.79K / 8.50–8.52K** | **36.0 / 45.4** | **2/8†** | **43.7 → 43.8 GiB** | **70s** | **WINNER (deployed)** |
| `ctl-2` | baseline (all off) | 183.07 | 209.53 | 154.64 | 176.01 | 375.53 | 8.35K / 8.44K | 36.5 | 8/8 | 40.3 → 42.8 GiB | 39s | CONTROL |

\* `ctl-1` first run paid one-time Inductor recompile after copying `vllm-venv-df2-opt`; warm baseline startup is 39 s (`ctl-2`).  
† Under adaptive verification, `M` varies per step (`1..8`), matching the exact same `M`-dependent bf16 GEMM reduction-order drift previously documented for no-spec (`M=1`) vs `M=8` (`2/8` identical; remaining 6 identical for 204–613 chars before single-word tie-break flips, with identical code/SQL answers).

## Stability & Qualification Gates (`exp-combo`)
- **Smoke (`sets.py --smoke`):** PASS (`canberra=ok, 391=ok, zebra-4417-quartz=ok`).
- **Tool calling (`get_weather`):** PASS (`{"city":"London"}`).
- **Long context (`bench.py --long 160000`, 125,006 prompt tokens):**
  - Pass 1: **3/3** retrieval, 19.7 s TTFT, 6,349.8 tok/s prefill, 195.47 tok/s decode.
  - Pass 2: **3/3** retrieval, 19.7 s TTFT, 6,354.2 tok/s prefill, 130.73 tok/s decode.
- **KV cache & memory:** 400,575 KV cache tokens (up slightly from 397,288 baseline), 43.8 GiB/card peak of 49.1 GiB (5.3 GiB free headroom, well under 46 GiB cap).
- **Not re-run:** Full 5-suite Bonsai quality eval (target model weights and rejection-sampling verification are mathematically unchanged).

## Patches (in `patches/`)
1. `patches/dflash2_gemv_q8.py` — `sm_86`-tuned INT8/FP8 weight-only Triton GEMV + `torch.ops.vllm.dflash2_linear_q8` custom op.
2. `patches/qwen3_dflash2_q8.diff` — opt-in (`DFLASH2_DRAFT_QUANT=int8`, `DFLASH2_DRAFT_QUANT_LAYERS=1`) quantization of a separate draft LM head copy and the 5 DFlash2 draft layers + `fc` (target `lm_head` untouched).
3. `patches/sconv_varlen_cg.diff` & `patches/attention_varlen_cg.diff` — opt-in (`INKLING2_VARLEN_CG=1`) `AttentionCGSupport.ALWAYS` on `InklingSconvMetadataBuilder` and `Inkling2AttentionMetadataBuilder`, unlocking vLLM's built-in `enable_adaptive_verification=true` on Ampere (`sm_86`).

_Last updated: 2026-11-25._
