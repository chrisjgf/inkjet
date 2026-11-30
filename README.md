# Inkjet — Inkling-2-Mini on Ampere (`sm_86`)

Optimization work, custom Ampere (`sm_86`) CUDA/Triton kernels, benchmarks, and serving setup for [**Thinking Machines Inkling-2-Mini**](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.2B total / 3.4B active, 24 layers with middle 12 looped 3× = 48 layer visits/token, 128 routed experts top-8 in NVFP4/MXFP8, dense projections + LM head in BF16) on **2× NVIDIA RTX A6000 (`sm_86`, 48 GB each, TP2 over NVLink, ECC off, 280 W cap)**.

---

## Current Live Numbers (`2026-11-30`)

Live stack: `ingine-v2` (`int8_g128` target dense + LM head, `DFlash2 k=7`, `InklingConvTailManager`, native `sm_86` FA2 vision, GPU thinking-budget cap `bf82fee`, stray-call rescue `feb482f`).

| Metric | Current Live Value | Notes |
|---|---|---|
| Single-stream decode (`c1`) | **209.4 tok/s** general · **254.4** code · **201.3** prose | `231.5 tok/s` (`10.68 ms/step`) greedy; `227.2` general / `265.8` code w/ opt-in L20–23 FP4 |
| Concurrent decode (`c4` / `c8`) | **440.7 tok/s** (`c4`) · **700–819 tok/s** (`c8`) | `470.5 tok/s` (`c4`) w/ opt-in L20–23 FP4; ideal for 3-way parallel `pi-council` |
| Prefill (`4K` / `32K`) | **9.56K / 9.39K tok/s** | FlashInfer HND FAR + Triton NEAR hybrid; 125K needle prefill `7.71K tok/s` (3/3 recall) |
| Context & KV Pool | **512K ctx** · **1.345M KV tokens** (`2.57×` 512K) | `InklingConvTailManager` tail-only short-conv cache |
| Bonsai 5-suite (`T=1.0`, `c8`) | GSM8K **96.5%** · MMLU-Pro **72.1%** · IFEval **91.5%** · HumanEval **97.6%** · MATH-500 **98.3%** | Zero errors; `int8_g128` beats BF16 on MMLU-Pro (`72.14%` vs `71.43%`) |
| Unseen held-out reasoning (64 items) | **79.7%** overall (**85%** GPQA, **92.9%** MMLU-Pro, **0/64** loop-outs) | Up from `68.8%` baseline via `bf82fee` GPU thinking-budget cap + transition phrase |
| 3-way local Council (`pi-council`, $0) | LiveCodeBench v6 Hard **93.3%** (`14/15`, +40 pts) · GPQA-20 **85%** · AIME Hard **73.3%** | Beats `Oracle@3` (`11/15`) on LiveCodeBench via differential edge tests + Synthesizer |

---

## Speed Progression Summary

| Stage / Folder | Stack Highlights | `c1` general (`bench.py`) | `sets.py` Code / Prose (`T=1.0`) | `step.py` (greedy) | `c4` agg | Prefill (4K / 32K) | Context / KV Pool |
|---|---|---:|---:|---:|---:|---:|---|
| 2026-11-20 `RESULTS.md` | `llama.cpp` PR `#32694` (`IQ4_NL`) / `#32695` (`UD-Q4_K_XL`), 1× RTX 3090 | 51–53 | — | — | — | 0.9–1.2K | 64K |
| 2026-11-22 `RESULTS.md` | Strata 0.2.19 (`strata-inkling` SQ-20), 2 single-card replicas | ~60 | — | — | 175 | 1.2K / 1.1K | 64K (128K OOM) |
| 2026-11-23 `hillclimb/` | vLLM nightly TP2, 5 `sm_86` patches, `TITAN_LL_GEMM=1`, DSpark `k=7` | 145 | 184.8 / 130.4 | — | 317 | 8.8K / 8.5K | 262K |
| 2026-11-24 `maya/` | `maya-ik2` (2 single-card resident DSpark `w=7` replicas) | 108 | 160.3 / 105.3 | — | 209 | 2.6K / 3.0K | 262K |
| 2026-11-24 `maya/` (`df2`) | vLLM TP2 + `incoai/Inkling-2-Mini-DFlash2` (`k=7`) | 169 | 203.6 / 152.8 | 184.1 | 377 | 8.8K / 8.5K | 262K (~397K KV) |
| 2026-11-25 `df2-opt/` | `+` INT8 Triton GEMV on DFlash2 draft LM head & 5 layers + `INKLING2_VARLEN_CG=1` adaptive verify | 187 | 216–236 / 178–182 | 203–209 | 422–444 | 8.4K / 8.5K | 262K (~401K KV) |
| 2026-11-26 `ingine-opt/` | `+` fused `sm_86` CUDA `conv_mix`/`attn_res`/`loop_blend` + target dense W8A16 (`M<=32`) | 209.7 | 243.8 / 193.5 | 219.4 | 444.7 | 8.42K / 8.61K | 262K (~387K KV) |
| 2026-11-27 `ingine-v2/` (INT8 target) | `+` fused CUDA TP2 MoE route+align, `sm_86` Humming tiles + fused `SiTU` epilogue, coalesced-K + FlashInfer HND FAR prefill, DFlash2 opt, `InklingConvTailManager` | 213–219 | 280.6 / 207.8 | 233.9 | 472.2 | 9.47K / 9.43K | 512K (1.20M KV) |
| 2026-11-27 `ingine-v2/` (BF16 lossless + vision) | Pure BF16 target (`INKLING2_TARGET_QUANT=off`, `LM_HEAD=0`), `+` native `sm_86` FA2 vision (`VISION=1`), `+` two-pass BF16 radix top-k (`INKLING2_DFLASH2_RADIX_TOPK=1`) | 203.3 | 238.5 / 184.6 | 204.9 | 446.4 | 9.36K / 9.42K | 512K (1.38M KV = 2.63×) |
| **2026-11-28 `ingine-v2/` (live, `int8_g128` + steering + ES forge)** | **`+` Group-128 INT8 dense (`INKLING2_TARGET_QUANT=int8_g128`, `LM_HEAD=int8_g128`, 4× lower outlier error), `+` fused zero-restart steering (`INKLING2_STEERING=1`), `+` Squidling `.safetensors` overlay loader (`INKLING2_ES_WEIGHTS`), `+` opt-in L20–23 NVFP4 (`EXPERTS_FP4=0` default)** | **209.4** *(227.2 w/ FP4)* | **254.4 / 201.3** *(265.8 / 206.0 w/ FP4)* | **231.5** *(+12.9%)* | **440.7** *(470.5 w/ FP4)* | **9.56K / 9.39K** | **512K (1.34M KV = 2.57×)** |

5-suite Bonsai quality (`T=1.0, top_p=1.0`, `c8`, 0 errors): `int8_g128` (`EXPERTS_FP4=0`) hit MMLU-Pro **72.14%** and IFEval **91.5%** strict (**93.0%** loose), and full combo hit GSM8K **96.5%**, HumanEval **97.56%**, MATH-500 **98.33%**. Always serve with model-card sampling (`temperature=1.0, top_p=1.0`, no `top_k`/`min_p`); greedy decoding triggers repetition loops on some prompts.

---

## Intelligence & Agentic Benchmarks

### 1. Single-Model Stack Upgrades (2026-11-28 → 2026-11-30)

| Benchmark / Suite | Baseline Inkling-2-Mini | After Inkjet Upgrades | What Changed |
|---|---:|---:|---|
| Held-out Reasoning (64 unseen items) | 68.8% (empty loop-outs) | **79.7%** (**0/64** loop-outs, `-18%` tok) | `bf82fee` GPU thinking-budget cap (`20K` cap, `3K` reserve) + transition phrase |
| Held-out GPQA / MMLU-Pro (`high`) | 75.0% / 85.7% | **85.0%** (`17/20`) / **92.9%** (`13/14`) | Preserves deep `high` planning without runaway loops |
| SimpleQA (25 items, tool-assisted) | 4.0% (`71.6%` abstention) | **84.0%** (`21/25`, **0** hallucinations) | SSRF-hardened read-only `pi-web` lookup broker in `sandboxed-agent` |
| No-tools stray tool-call replies | Silently dropped (`content=""`) / unfenced | **100% rescued** (7/7 streaming & non-streaming) | `feb482f` port of TensorFold patch `0050` (`INKLING2_STRAY_CALL_RESCUE=1`) |

### 2. Local 3-Way Parallel Council (`pi-council`, $0 on `titan`)

Because `ingine-v2` runs `c3–c8` at **440–819 agg tok/s** with shared prefix caching (~1.5–2× single-worker wall time), running 3 diverse parallel workers + objective verification + 1 Synthesizer pass is now `pi`'s default on high-effort coding, UI/web builds, and hard reasoning:

| Benchmark | Single Inkling (`high`) | `Oracle@3` (best of 3) | **3-Way `pi-council` (`Synth3`)** | Gain vs Single |
|---|---:|---:|---:|---:|
| **LiveCodeBench v6 Hard** (15) | 53.3% (`8/15`) | 73.3% (`11/15`) | **93.3%** (`14/15`) | **+40.0 pts** (beats Oracle by +3) |
| **Held-Out GPQA-20** (20) | 75.0% (`15/20`) | 85.0% (`17/20`) | **85.0%** (`17/20`) | **+10.0 pts** (ties 5-worker at 40% less compute) |
| **AIME Hard `#11–15`** (15) | 66.7% (`10/15`) | 66.7% (`10/15`) | **73.3%** (`11/15`, `Synth5`) | **+6.6 pts** |

### 3. Head-to-Head vs Claude Opus 4.8 (`high`, identical prompts)

| Date & Challenge | Claude Opus 4.8 (`high`) | `pi` (`inkling-2-mini` + `pi-council`, $0) | Result |
|---|---:|---:|---|
| **2026-11-29 · Strata Path Lab** (weighted A*/Dijkstra/Greedy UI) | 2m 37s · 24.9 KB · 0 errors · balanced 72/28 desktop | 4m 00s council · 48.9 KB · 0 errors · stronger Swiss aesthetic & mobile, but flipped `300px 1fr` desktop CSS | **Claude Opus 4.8** (desktop layout bug cost `pi`) |
| **2026-11-30 · MVCC KV Store** (`mvcc_kv.py`, 15 core + 5 adversarial tests) | 2m 57s · **19/20** (15/15 core, `7.3 ms` 5k-op) | **1m 56s** · **19/20** (15/15 core, `11.1 ms` 5k-op) | **Tie on correctness** (`pi` **53% faster**, $0) |
| **2026-11-30 · Harmonic Bench** (Web Audio 2-op FM synth + live oscilloscope UI) | 5m 12s · 34.8 KB · 0 errors · crisp split scope+FFT, fits 900px, sliders above fold on mobile | **4m 27s** council · 60.3 KB · 0 errors · studio-grade phosphor scope, SVG waveform icons, scope+keys above fold on mobile | **`pi` (`pi-council`)** (faster, stronger hardware craft & mobile UX) |

---

## Repository Layout

- `ingine-v2/` — **Current live stack.** Round 2 `sm_86` C++20/CUDA extension (`src/csrc/`), Triton/FlashInfer attention & `InklingConvTailManager` (`src/attention_sm86_opt.py`), `sm_86` Humming tiles & fused `SiTU` epilogue (`src/moe_sm86_opt.py`, `src/humming_include/`), DFlash2 fast-path + two-pass BF16 radix top-k (`src/dflash2_opt.py`, `src/csrc/dflash2_topk_sm86.cu`), native `sm_86` FA2 vision patch, stray tool-call rescue (`src/inkling_stray_rescue.py`), idempotent patcher (`patches/apply_patches.py`), tests (`tests/test_v2_kernels.py`, `tests/test_inkling_stray_rescue.py`), `serve.sh`, `titan-inkling-df2.service`, `best-config.json`, `PLAN.md`, `SPEC.md`, `THEORY.md`.
- `council/` — Standalone zero-dependency Node 22+ 3-way parallel Council CLI (`council.mjs` + `README.md`) for `code` (differential/worktree tests + Synthesizer), `ui` (3 art directions + headless Chromium desktop/mobile audit + native vision judge + surgical polish), and `reason`.
- `ingine-opt/` — Round 1 stack (fused `conv_mix`/`attn_res`/`loop_blend` CUDA extension + target dense W8A16 INT8 experiment, later disabled on target weights after outlier audit showed 27–43× row crests). Kept intact for rollback.
- `df2-opt/` — DFlash2 INT8 draft GEMV (`patches/dflash2_gemv_q8.py`) + adaptive verification CUDA graph patches (`sconv_varlen_cg.diff`, `attention_varlen_cg.diff`). Kept intact for rollback.
- `maya/` — `maya-ik2` evaluation, initial vLLM TP2 + DFlash2 bring-up, Bonsai quality scores, and `RESULTS.md`.
- `hillclimb/` — Initial Ampere (`sm_86`) vLLM bring-up patches (`titan/patches/`), `bench.py`, `ceiling.py`, `PLAN.md`, `THEORY.md`.
- Root (`fetch.sh`, `build.sh`, `Dockerfile.build`, `serve.sh`, `quality.sh`, `RESULTS.md`) — Initial `llama.cpp` GGUF and Strata 0.2.19 evaluations.

### Applying & Testing `ingine-v2`

```bash
# Build the sm_86 CUDA extension (requires nvcc 12.9+ and C++20 for PyTorch 2.14+cu130)
python3 ingine-v2/src/csrc/build.py

# Apply all Round 1 + Round 2 patches idempotently into an isolated vLLM venv
python3 ingine-v2/patches/apply_patches.py --site-packages /path/to/venv/lib/python3.12/site-packages

# Run unit tests & kernel microbenchmarks
pytest ingine-v2/tests/test_v2_kernels.py
```

---

## Sources & Upstream Watchlist

All external repos, checkpoints, PRs, engines, and posts used to build and optimize this stack — grouped so we can re-check them later for newer kernels, upstreamed fixes, faster engines, or better drafters.

### 1. Core Model, Drafter & Serving Stack

| Source | Link | Version / Revision Used | What We Used | What to Re-Check Later |
|---|---|---|---|---|
| **Thinking Machines — Inkling-2-Mini** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | rev `b85c3cf` | Official NVFP4/MXFP8 + BF16 target checkpoint, vision tower, built-in `DSpark` (`mtp.safetensors`), model-card sampling recipe (`T=1.0, top_p=1.0`). | Updated checkpoint revisions, improved official speculators, or Inkling-2.x follow-ups. |
| **Inco AI — DFlash2 Drafter** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | `block_size=8`, `target_layer_ids=[5,23,41,48]` | 5-layer SWA `DFlash2` speculative drafter (`+10–17%` decode over DSpark, `+47K` KV pool). | Higher-acceptance DFlash2 checkpoints, larger block sizes, quantized drafters, or DFlash3. |
| **vLLM** | https://github.com/vllm-project/vllm | nightly `0.34.0rc1.dev1149+g3146a9df4` (and `vllm/vllm-openai:inkling-2-mini`) | Native `vllm/models/inkling2/`, `DFlash2Speculator`, `AdaptiveVerificationManager`, `DFlashSlidingWindowManager`, SM12x Triton `ll_gemm_sm120` / `qkv_bmm`. | Native upstream Ampere (`sm_80`/`sm_86`) support, native FA2 vision fallback, upstream `InklingConvTailManager`, and DFlash2 optimizations so our patch set can shrink or be retired. |
| **Humming (`humming_kernels`)** | Bundled with vLLM nightly (`humming_kernels`) | `0.1.20` | NVFP4/MXFP8 MoE GEMM JIT compiler; extended via custom `gmem_writer.cuh` (`inkling_situ_f32` epilogue) and `sm_86` tile buckets. | Newer `humming_kernels` releases with improved `sm_86` tile heuristics or official custom-epilogue hooks. |
| **FlashInfer** | https://github.com/flashinfer-ai/flashinfer | `0.7.4` | `BatchPrefillWithPagedKVCacheWrapper` (`kv_layout="HND"`) for full-layer prefill FAR-attention hybrid (`seqlen >= 8192`). (Tested and rejected `VLLM_USE_FLASHINFER_SAMPLER=1` on `sm_86`.) | Lower-overhead paged prefill wrappers and faster `sm_86` sampling/top-k kernels. |

### 2. Community Optimization Repos & Posts Directly Adapted

| Source / Author | Links | Revision / Tag Inspected | What We Adapted or Learned | What to Re-Check Later |
|---|---|---|---|---|
| **MLTQ (`Squidling`)** | https://github.com/MLTQ/Squidling <br> https://x.com/puhcko/status/2126202671065616502 | `4e979ba` (2026-11-28) | Ported `squidling-es` / `ingine-bench` / `ingine-validate` to Ampere `sm_86` (`ingine-v2/patches/squidling_sm86.patch`, runs in 2.0s / 139.5 tok/s on 1× A6000) as an offline `FP-Solve` + EGGROLL ES + `affect_lab` forge; added TP2 `.safetensors` overlay loader (`es_overlay.py`, `INKLING2_ES_WEIGHTS`), zero-restart register-fused residual steering (`steering_sm86.py` + `conv_mix_sm86.cu` + `steer_ctl.py`), and opt-in L20–23 MXFP8→NVFP4 kernel (`mxfp8_to_nvfp4_sm86.cu`, kept default off after Bonsai MMLU-Pro/IFEval ablation). | Upstream `LoopDelta-TQ` KV compression (if we ever want 512K on 1× 3090 or faster 256K–512K decode), newer `fp_solve` / RSI harnesses, or multi-GPU improvements. |
| **snailbrainx (`inkling-2-mini-sm80`)** | https://github.com/snailbrainx/inkling-2-mini-sm80 | tag `v3` (`bb08511`) | Primary inspiration for `ingine-v2`: Ampere fused MoE route+align, `sm_86` Humming tile sweeps + fused `SiTU` epilogue (`gmem_writer.cuh`), coalesced-K + FlashInfer HND FAR / Triton NEAR hybrid attention (re-tuned for `sm_86`'s 100 KB dynamic smem cap), and tail-only short-conv KV cache (`InklingConvTailManager`, ~3× KV capacity). | `v4+` releases: new Ampere CUDA fusions, DFlash2 support, vision, or rebases onto newer vLLM builds. |
| **satellitedown (`ingine-batch`)** | https://github.com/satellitedown/ingine-batch | `21e218c` | Architectural inspiration for `ingine-opt` (Round 1): fusing `short_conv + attn_res + RMSNorm` (`conv_mix_sm86.cu`) and `loop_blend` (`loop_blend_sm86.cu`), and exploring target dense low-M quant (`target_gemv_q8.py`). Note: `ingine-batch` itself is single-GPU Blackwell `sm_120a`-only. | Whether `ingine-batch` adds Ampere (`sm_86`), multi-GPU TP2, DFlash2, or new kernel/batching techniques worth porting. |
| **Tech2Wild (`@Tech2Wild` / `tonyd2wild`)** | https://github.com/tonyd2wild/Inkling-2-Mini-W4A16-RTX3090 <br> https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark <br> https://huggingface.co/Tech2wild/Inkling-2-Mini-W4A16 <br> https://x.com/Tech2Wild/status/2125288561117208688 <br> https://x.com/Tech2Wild/status/2125286062373151221 | 2026-11-24 (`overlay/dflash2/patches/`) | Ported the 3 vLLM DFlash2 glue diffs (`eagle3_utils.py`, `dflash2_speculator.py`, `qwen3_dflash2.py`) that enabled `incoai/Inkling-2-Mini-DFlash2` on 2× `sm_86` TP2. Kept official NVFP4 instead of RTN+MSE W4A16. | Newer 2× RTX 3090 (`sm_86`) vLLM/DFlash2 patches, group-wise quant experiments, or updated benchmarks. |
| **MiaAI-Lab (`TensorFold`) & `professorpalmer`** | https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-5090-TensorFold <br> https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold <br> https://github.com/professorpalmer/kintsugi-method | Patch `0018`, radix top-k, & v3.5 Patch `0050` (`c039d7dc`, 2026-11-30) | Inspired `df2-opt` (INT8 Triton GEMV on DFlash2 draft LM head & 5 layers + `INKLING2_VARLEN_CG=1`), `ingine-v2`'s ordered-BF16 radix top-k CUDA kernel (`dflash2_topk_sm86.cu`, `1.36×` at `M=7`), and our vLLM port of Patch `0050` Stray-Call Rescue (`inkling_stray_rescue.py`, `feb482f`). | New TensorFold patches for DFlash2, sampling, fused epilogues, `kintsugi-method` quantization repair, or Inkling-2-Mini kernels portable to `sm_86`. |
| **filipe (`@filicroval` / `sxuff`)** | https://github.com/sxuff/inkling-2-mini-spark <br> https://x.com/filicroval/status/2124544459027435762 | 2026-11-22 | Pure-Triton INT8 weight-only GEMV (`gemv_q8.py`) pattern for draft projections, plus `--safetensors-load-strategy eager` for faster warm startups. | Updates to Triton GEMV tiles, draft quantization, or vLLM overlay patches. |
| **shanedertrain (`inkling-cmp-engine`)** | https://github.com/shanedertrain/inkling-cmp-engine | Referenced via `snailbrainx` v3 (2026-11-25) | Standalone Rust/CUDA Ampere engine whose 516K KV footprint prompted the tail-only short-conv KV cache optimization. | New Rust/CUDA Ampere optimizations, multi-GPU support, or DFlash2 integration. |

### 3. Alternative Engines & GGUF Stacks Evaluated

| Engine / Source | Links | Version / Revision Tested | Measured Result / Status | What to Re-Check Later |
|---|---|---|---|---|
| **maya-ik2 (`alesha-pro`)** | https://github.com/alesha-pro/maya-inkling-mini | `27daec5` (v1.1.70) | 2× single-card resident DSpark replicas hit 160.3 code / 105.3 prose (`c1` 107.6, `c4` 209.2, prefill ~2.6–3.0K). 2-GPU TP/EP used slow non-resident path (~62–65 tok/s) and refused `--draft` on >1 GPU. | Multi-GPU resident TP2, DFlash2 support, and `inkling2_loop` GGUF layout support. |
| **Strata (`Niko1221/Strata`)** | https://github.com/Niko1221/Strata <br> https://huggingface.co/strata-engine/Inkling-2-Mini-Strata | v0.2.19 (`strata-inkling` 0.1.65, SQ-20) | 60 tok/s `c1` (2 replicas), 1.2K prefill, 64K ctx cap (128K OOM), dual-GPU EP crashed (`ep_dual_gpu.cu`). | Fixed dual-GPU TP/EP, higher Ampere throughput, 256K–512K KV support, and DFlash2. |
| **llama.cpp + GGUFs (`ggml-org` & `unsloth`)** | https://github.com/ggml-org/llama.cpp/pull/32694 (`inkling2_loop`) <br> https://github.com/ggml-org/llama.cpp/pull/32695 (`inkling2`) <br> https://github.com/ggml-org/llama.cpp/pull/32669 (`.scale`) <br> https://github.com/ggml-org/llama.cpp/pull/32218 (DSpark) <br> https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF <br> https://huggingface.co/unsloth/Inkling-2-Mini-GGUF | PR `#32694` (`d7cb78c`), PR `#32695` (`6196d98`) + `#32669` (`7544bf2`); `ggml-org@db61c5b`, `unsloth@a98a345` | 50.8–52.8 tok/s decode and 0.9–1.2K prefill on 1× RTX 3090 (no speculative decoding yet). | Mainline merge of `inkling2_loop` + DSpark/DFlash2 + multi-GPU scaling. |
| **NInfer (`iamwavecut/ninfer-all` & `mfranzon`)** | https://github.com/iamwavecut/ninfer-all <br> https://github.com/mfranzon/rtx-6000-inference-engine <br> https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3 <br> https://x.com/mfranz_on/status/2125327086638501916 | Release `2026-11-24.6` (research eval, not deployed) | Single-card A6000 ~105 plain / ~125 essay DSpark; multi-GPU is EP-only, no DFlash2. | True TP2 over NVLink or DFlash2 support. |

---

## Future Ideas to Revisit

- **Offline `FP-Solve` / `squidling-es` skill overlays:** Now that `squidling-es` runs natively on `sm_86` (`titan:~/dev/llm/inkling-2-mini/squidling-sm86/`) and `ingine-v2` loads Squidling overlays via `INKLING2_ES_WEIGHTS`, we can run zero-backprop `SKILL.md` distillation or `affect_lab` steering discovery on a single A6000 and serve the result on TP2 vLLM with zero inference overhead.
- **`LoopDelta-TQ` KV compression:** Worth revisiting if we want 256K–512K single-card Inkling on dev-host's RTX 3090 or lower KV HBM bandwidth at 256K–512K decode.
- **Upstream vLLM rebase:** Periodically check `vllm-project/vllm` and `snailbrainx/inkling-2-mini-sm80` to drop custom patches once Ampere support, `InklingConvTailManager`, and FA2 vision land upstream.
- **Multi-row verify CUDA graph expansion / lazy unembedding head:** Remaining step latency (`~10.68 ms/step`) is dominated by NVFP4/MXFP8 Humming MoE matmuls, 98 NVLink all-reduces, DFlash2 drafting, and the 280 W GPU power cap.
