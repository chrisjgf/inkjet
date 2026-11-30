# Inkling 2 Mini serving hill-climb on titan (2026-11-23)

the operator 2026-11-23: "go ahead" with the hill-climb after the quality run tied Flash-Next. Skill: inference-optimisation
(upstream fda968e). Never try Inkling 2 Small. Always both A6000s. Flash-Next (titan-hybrid) offline while this runs;
restore at the end.

Targets: c1 decode, c4/c8 aggregate, prefill at 4K/32K, TTFT; stable at >= 64K context (wanted 128K+); lossless only
(official NVFP4/MXFP8 checkpoint = what Strata SQ-20 repacks; any lossy trade labelled).

Baseline (Strata 0.2.19, 2 replicas, `speed2.py` wall-clock method, 2026-11-22): c1 decode 60 tok/s at 2.5K,
50 at 20K, 37 at 62K; prefill 1,168 / 1,103 / 941; aggregate 62 / 123 / 175 / 265 tok/s at c1/2/4/8.
Metric note: Strata hides reasoning tokens, so `bench.py` (first visible token) overstates its decode. Cross-engine
comparisons use `speed2.py`; vLLM-vs-vLLM A/Bs use `bench.py` medians with controls either side.

## Log

### 02:00-02:35 UTC: getting vLLM to run on Ampere
- Docker on titan has no NVIDIA runtime (no sudo), so vLLM runs from a venv: `~/dev/llm/inkling-2-mini/vllm-venv`,
  wheel `vllm-0.34.0rc1.dev1149+g3146a9df4` (nightly of 2026-11-23, torch 2.14 cu130). PyPI 0.34.0 lacks Inkling 2.
- Weights: `thinkingmachines/Inkling-2-Mini` rev b85c3cf (NVFP4 experts; all other layers bf16; DSpark in mtp.safetensors).
- The official path is Hopper/Blackwell only. Patches in the venv (originals saved in `hc/*.orig`):
  1. `models/inkling2/quant_config.py` min capability 90 -> 80 (Ampere then takes the Hopper path: Triton attention,
     Humming NVFP4 experts).
  2. Triton `language/extra/cuda/gdc.py`: `griddepcontrol.wait/launch_dependents` -> no-op `mov` (PTX needs sm_90);
     `backends/nvidia/driver.py:295` `launch_pdl = False`. Safe: without PDL, stream order already serialises kernels.
  3. `nvidia/ops/conv_mix.py:92`: precompiled `inkling2_conv_mix` has no sm_86 image; use the SM12x Triton fallback
     (`short_conv` + `attn_res`) below sm_90.
  4. `--limit-mm-per-prompt {"image":0}` (ViT calls FA3, Hopper-only); `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer JIT
     needs nvcc >= 12.8; system nvcc is 12.0).
- Smoke after patches: Canberra / $0.05 / 72 clips correct, reasoning parsed, tool call correct.

### v01-nospec (control): TP2, no speculation, 128K max len, CUDA graphs FULL+PIECEWISE (defaults)
KV pool 652,969 tokens (4.98 x 128K). bench.py (temperature 1.0, effort none, median of 6):
| run | c1 | c8 agg | prefill 4K | prefill 32K | TTFT short | 78K needle |
|---|---|---|---|---|---|---|
| v01 (cold, first after start) | 104.6 | 440 | 1,152* | 7,610 | 1,394 ms* | 3/3, prefill 6.4K, decode 85 |
| v01-r2 (warm) | 103.7 | 438 | 7,727 | 7,559 | 45 ms | 3/3, prefill 6.3K, decode 85 |
*first-request Triton compiles; warm TTFT is 25-45 ms. c1 samples within +-0.5%.
speed2.py (same method as the Strata baseline): decode 100 / 95 / 83 tok/s at 3K / 25K / 79K (Strata 60 / 50 / 37);
prefill 7.8K / 7.4K / 6.2K (Strata 1.2K / 1.1K / 0.9K). Already +65-125% decode, 6-7x prefill, +65% c8.

### Experiments (controls either side; bench.py medians of 6, 3 passes after a warm-up pass; seeds fixed, so
### per-prompt c1 samples repeat across restarts and pair exactly while outputs are unchanged)
| # | change (from current best) | c1 | c8 | prefill 4K / 32K | verdict |
|---|---|---|---|---|---|
| v02 | DSpark 7, probabilistic (recipe) | 123-130 (+20-25%) | 461-466 (+6%) | 7.3-7.7K / 7.5K | ACCEPT. Mean acceptance 2.0-2.4. 78K decode 179 vs 85 |
| v03/v04 | DSpark 3 / 5 tokens | - | - | - | IMPOSSIBLE: checkpoint block size fixes 7 |
| v03 | draft_sample_method greedy | 119 | 371-419 | same | REJECT (-4% c1, -10% c8) |
| v05 | DP2 replicas (TP1 x 2) instead of TP2 | 81-95 | 304-359 | 5.0K / 5.2K | REJECT (everything worse) |
| v06 | --max-num-batched-tokens 8192 (spec forced 2048) | same | same | 8.2-8.4K / 8.1K (+6-9%) | ACCEPT. KV pool -2% |
| v07 | --max-num-batched-tokens 16384 | - | - | - | FAIL at start: 128K needs 32 GiB KV > 25.9 free |
| v08 | VLLM_USE_BREAKABLE_CUDAGRAPH=0 | same | same | same | REJECT (TTFT +20 ms) |
| v09 | Inkling's SM12x Triton low-M GEMM + qkv_bmm on sm86 (patch 5, `TITAN_LL_GEMM=1`) | 135-143 (+10%) | same | same | ACCEPT. Pure no-spec decode 103.4 -> 111.2 (+7.5%, +-0.2%) |
| w2/w4 | low-M GEMM tiles: 2x / 4x waves of programs | 111.5 / 110.2 | | | REJECT (noise) vs 111.2 |

Patch 5: `nvidia/ops/ll_gemm_sm120.py` gates `use_sm12x_bf16_ll_gemm` and `use_qkv_bmm` also pass below sm_90 when
`TITAN_LL_GEMM=1` (plain Triton bf16 `tl.dot`, fp32 accumulate). Not bit-exact vs cuBLAS: temperature-0 outputs
match on short answers (17*23, primes) and drift after 94-552 chars on long ones (accumulation order). Same precision.

Profiles (torch profiler, c1 no spec, 128 steps): step 9.0 ms -> 8.3 ms with patch 5. Per step now: low-M GEMMs +
qkv 3.5 ms (attention projections + LM head, bf16), Humming NVFP4 experts 1.8 ms (68-78% of bandwidth), 98 custom
all-reduces 0.8 ms, ~1,200 small Triton kernels ~2.4 ms (attn_res 0.52, moe_align 0.43, sconv 0.34, rel_attention
0.26, k_group 0.21, prologue 0.20, blend_rms 0.19, select 0.15, ...). Bandwidth floor ~3.5 ms (THEORY.md, corrected:
attention + LM head are bf16, not MXFP8: ~2.05 GB per card per token).

### Qualification: v10-best-256k = DSpark 7 prob + mnbt 8192 + TITAN_LL_GEMM=1, TP2, max len 262,144
- Starts; KV extended to 21,232 blocks (23.3 GiB per card). 
- Speed (3 passes): c1 135-139, c8 454-485, prefill 7.9-8.2K / 8.1K, TTFT 45-54 ms.
- Needles: 125K 3/3 (prefill 6.1K tok/s, 20.5 s; decode 206), 254K 3/3 (4.6K tok/s, 55 s; decode 150).
- Soak: 2 x 195K concurrent + 2-4 short: all 3/3, no errors; 4 x 101K concurrent + 4 short: all 3/3.
  Short chats starve behind long prefills (128 tokens took 41-77 s). RAM 117 GB free; GPUs 81-83 C.
- Quality (5 suites, card sampling, c8): running -> logs/quality-vllm-titan-20261123.log
