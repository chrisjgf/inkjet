# Inkling-2-Mini `sm_86` Optimisation (`ingine-opt`): Ceilings & Lever Analysis

## Hardware & Current Live Baseline (`df2-opt` Winner)
- **Hardware:** `titan` (`x01`), 2× NVIDIA RTX A6000 (49,140 MiB each, Ampere `sm_86`, 84 SMs, 280 W cap, ECC off, NVLink NV4).
- **Effective HBM bandwidth:** ~650–680 GB/s per card (TP2 lockstep, ~650 GB/s effective floor on Card 0).
- **Current live baseline (`exp-combo` in `vllm-venv-df2-opt`, 2026-11-25):**
  - Config: `DFLASH2_DRAFT_QUANT=int8`, `DFLASH2_DRAFT_QUANT_LAYERS=1`, `ADAPTIVE=1`, `INKLING2_VARLEN_CG=1`, `TITAN_LL_GEMM=1`, TP2, 262K ctx, DFlash2 `k=7` + adaptive verification.
  - Measured throughput:
    - `step.py` (fixed greedy): **203.3 tok/s**
    - `sets.py` (`T=1.0`, `seed=42`): **216.1 code / 181.7 prose** tok/s
    - `bench.py`: **185.7–187.7 c1 / 421.6–444.2 c4 agg** tok/s, prefill **8.3–8.8K (4K) / 8.5K (32K)**, TTFT **36–45 ms**
    - VRAM: **43.8 GiB/card** (headroom: ~5.3 GiB/card before 49.1 GiB, ~2.2 GiB below 46 GiB soft cap).
  - Implied step latency: with average ~3.5–4.2 accepted tokens/step, total step wall time is **~18–21 ms/step** (of which the already-quantized DFlash2 draft pass is ~2.0–2.5 ms and the target verify pass is ~16–18.5 ms).

---

## Lever `#1`: Target Dense W8A16 INT8 (`src/target_gemv_q8.py`)

With DFlash2 draft projections already in INT8, the remaining BF16 bandwidth-bound dense projections during low-`M` target verify (`M = 1..8` at `c1`, `M = 4..32` at `c4`) are:

| Target Projection | TP2 Shape `(N, K)` | Visits / Step (Looped Inkling-2-Mini) | BF16 Read / Visit (MB/GPU) | BF16 Total / Step (MB/GPU) | INT8 Saved / Step (MB/GPU) | Ideal Time Saved @ 650 GB/s |
|---|---|---:|---:|---:|---:|---:|
| `qkvr` | `4,304 × 2,304` | ~48 visits | 19.83 MB | ~952 MB | **~476 MB** | **~0.73 ms** |
| `wo_ud` | `2,304 × 1,536` | ~48 visits | 7.08 MB | ~340 MB | **~170 MB** | **~0.26 ms** |
| `lm_head` (`out=fp32`) | `100,512 × 2,304` | 1 visit | 463.16 MB | **463 MB** | **~232 MB** | **~0.36 ms** |
| `controller_down` (`B∈{1,3}`) | `S × 64 × 4,608` | looped core visits (passes 1..P-1) | 0.59–1.77 MB | ~40–60 MB | **~20–30 MB** | **~0.04–0.05 ms** |
| `controller_gain_forget` (`B∈{1,3}`) | `S × 4,608 × 64` | looped core visits (passes 1..P-1) | 0.59–1.77 MB | ~40–60 MB | **~20–30 MB** | **~0.04–0.05 ms** |
| **Total `#1` (all dense)** | — | — | — | **~1,855 MB/GPU** | **~925 MB/GPU** | **~1.43 ms/step** |

Notes on `#1`:
- **Actual speedup can exceed the pure-bandwidth ceiling** at `M=1..8` if cuBLAS / BF16 `ll_gemm_sm120` achieves <650 GB/s on narrow shapes (`wo_ud`, split `qkvr`, `controller_*`), just as DFlash2 `lm_head` measured **329 µs saved** (`664 → 336 µs`, 1.98×, 690 GB/s) and `o_tp2` measured **2.24×**. Realistic `#1` gain: **~1.5–2.2 ms/step** (**+8–13% decode tok/s** on `c1` and `c4` when `M <= 32`).
- **VRAM cost:** Storing INT8 shadow weights alongside BF16 weights (for exact BF16 prefill above `MAX_M=32`) costs ~**0.93 GB/GPU** total (~0.65 GB for `qkvr`+`wo_ud` across unique layers, ~0.23 GB for `lm_head`, ~0.04 GB for controllers — Note: looped core layers share weights across passes, so unique-layer weight storage is smaller than per-visit reads!). Fits comfortably within the ~2.2 GiB headroom below the 46 GiB cap, and can be toggled independently (`INKLING2_TARGET_QUANT`, `_LM_HEAD`, `_CTRL`).
- **Quality gate:** Unlike DFlash2 draft INT8 (which is 100% lossless because the target verifies in BF16), `#1` quantizes target dense projections for `M <= MAX_M`. Must verify greedy/sampled quality, smoke, and long-context needle retrieval, and ablate `qkvr+wo_ud` vs `lm_head` vs `ctrl` separately.

---

## Lever `#2`: Fused `sm_86` CUDA Ops (`inkling2_sm86_ops`)

On Hopper/Blackwell (`sm_90`/`sm_100`), vLLM runs native fused CUDA kernels for `conv_mix` (`short_conv` + `attn_res` + RMSNorm) and MNNVL allreduce. On Ampere (`sm_86`), vLLM currently falls back to **separate Triton kernels** per sublayer:
1. **`conv_mix` (`INKLING2_SM86_CUDA_FUSE=1`):**
   - Baseline runs `short_conv` (Triton) → writes `conv_out` to HBM → `attn_res` (Triton, 2-pass row kernel) reading `stack`, `last`, `conv_out` back from HBM, running ~2× per layer visit (~96 calls/step).
   - Standalone `attn_res` also runs for cross-pass loop messages (`bank[:1], bank[1]`, 4 queries) on every looped visit.
   - Fusing `short_conv` + `attn_res` + RMSNorm into one `sm_86` CUDA kernel eliminates **~96 kernel launches/step** (reducing CUDA launch/replay overhead and HBM round-trips of `conv_out`), and replaces multi-pass Triton `attn_res` with warp-shuffled shared-memory CUDA reductions.
   - Expected saving: **~0.5–1.2 ms/step** (larger at `c1` where small-`T` Triton launch/tail overhead dominates, and at `c4` where HBM traffic of `conv_out` × 96 visits grows linearly with `T`).
2. **`loop_blend` (`INKLING2_SM86_CUDA_BLEND=1`):**
   - Baseline `Inkling2LoopDecoderLayer.blend()` runs 4 separate kernels per stream group (`attn/k/v` and `mlp`, 2 calls per looped visit):
     1. `pair_rms_norm` (Triton)
     2. `down` GEMM (`[S, M, 4608] @ [S, 64, 4608]^T`)
     3. `up` GEMM (`[S, M, 64] @ [S, 4608, 64]^T -> fp32 [S, M, 4608]`)
     4. `blend_rms_norm` (Triton, reading back `fp32 [S, M, 4608]`)
   - Fusing `up` + `tanh` blend + RMSNorm into `up_blend_rms` eliminates the `fp32 [S, M, 4608]` HBM round-trip completely and cuts 2 kernel launches to 1 (and optionally reads `up` in INT8 when `INKLING2_TARGET_QUANT_CTRL=1`), while `pair_rms_norm` CUDA replaces Triton with warp-level reductions.
   - Expected saving: **~0.3–0.8 ms/step** across looped passes.
- **Total `#2` expected saving:** **~0.8–2.0 ms/step** (**+4–11% decode tok/s**), **100% BF16/FP32 math-equivalent** (zero quantization loss, zero extra VRAM).

---

## Combined Ceiling Summary (`#1` + `#2`)

| Scenario | Step Saving (ms) | Projected `step.py` (baseline 203.3) | Projected `sets.py` Code / Prose (baseline 216.1 / 181.7) | Projected `bench.py` c4 agg (baseline 422–444) |
|---|---:|---:|---:|---:|
| `#2` alone (`CUDA_FUSE + CUDA_BLEND`, lossless) | 0.8–2.0 ms | ~212–227 tok/s (+4–12%) | ~225–240 / 190–202 tok/s | ~445–490 tok/s |
| `#1` alone (`TARGET_QUANT` dense + `lm_head` + `ctrl`) | 1.5–2.2 ms | ~220–231 tok/s (+8–14%) | ~233–245 / 196–207 tok/s | ~460–510 tok/s |
| **`#1` + `#2` combined** | **2.3–4.2 ms** | **~230–258 tok/s (+13–27%)** | **~245–275 / 206–230 tok/s** | **~490–560 tok/s** |

*Bracketed A/B protocol:* Run `ctl-1` (all new flags off) → individual levers (`exp-fuse`, `exp-blend`, `exp-q8-attn`, `exp-q8-head`, `exp-q8-ctrl`, `exp-combo`) → `ctl-2` in isolated `vllm-venv-ingine-opt` on port `8011`, leaving live `vllm-venv-df2-opt` untouched.
