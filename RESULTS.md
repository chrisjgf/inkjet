# Inkling 2 Mini on dev-host (RTX 3090): results, 2026-11-20/21

Model: Thinking Machines Inkling 2 Mini (26.2B total / 3.4B active, middle 12 layers looped 3x), two
community 4-bit GGUFs on two unmerged llama.cpp PRs. Checklist with the full history:
`/home/user/todo/2026-11-20-inkling-2-mini-tasks.md`.

| Build | GGUF | llama.cpp |
|---|---|---|
| ggml | ggml-org/Inkling-2-Mini-GGUF@db61c5b `IQ4_NL` | PR #32694 @ d7cb78c |
| unsloth | unsloth/Inkling-2-Mini-GGUF@a98a345 `UD-Q4_K_XL` | PR #32695 @ 6196d98 + #32669 @ 7544bf2 (merged locally) |

`./fetch.sh` downloads and verifies, `./build.sh <pr>` builds, `./serve.sh ggml|unsloth 65536 4 -ub 256` serves
at 127.0.0.1:18040 (20.4 GB), and `./quality.sh ggml|unsloth [suites]` runs the Bonsai harness
(`../bonsai-2-27b/bench`, targets `inkling-*-card`).

## Speed (llama-bench, -ub 256, tok/s)

| Build | pp512 | pp4096 | tg128 | tg at 16K / 32K depth |
|---|---|---|---|---|
| ggml IQ4_NL | 1181 | 914 | 52.8 | 48.2 / 45.1 |
| unsloth UD-Q4_K_XL | 1001 | 802 | 50.8 | - |

Qwen3.8-27B on the same card with its DFlash drafter: about 110-124 tok/s decode.

## Quality (Bonsai harness, same items as the qwen / titan baselines)

Score, with mean seconds per answer at concurrency 4 underneath.

| Suite | Qwen3.8-27B (vLLM, 3090) | Flash-Next (titan hybrid) | Inkling ggml, card sampling | Inkling unsloth, card sampling | Inkling ggml, greedy |
|---|---|---|---|---|---|
| GSM8K (200) | 93.5 / 4 s | 95.5 / 7 s | **96.5** / 25 s | 96.0 / 27 s | 96.0 / 21 s |
| MMLU-Pro (140) | 68.6 / 13 s | **73.6** / 19 s | 70.7 / 123 s | 70.7 / 121 s | 66.4 / 97 s |
| IFEval strict (200) | 84.0 / 6 s | 87.0 / 7 s | 91.0 / 88 s | **91.5** / 82 s | 71.5 / 98 s |
| HumanEval (164) | 95.1 / 3 s | **97.6** / 5 s | 96.3 / 66 s | 94.5 / 57 s | 92.7 / 63 s |
| MATH-500 (60, thinking) | 96.7 / 19 s | **98.3** / 27 s | (= greedy run) | **98.3** / 50 s | **98.3** / 39 s |
| Answers that hit 8K, empty | - | - | 32 | 27 | 81 |

Not like-for-like: Qwen and Flash-Next ran GSM8K, MMLU-Pro, IFEval and HumanEval with reasoning
switched off and greedy decoding. Inkling cannot switch reasoning off (`reasoning_effort: none`
still reasons, as the model card warns), so it gets an 8192-token floor (`min_max_tokens`) and
spends 2-8x the tokens. The MATH-500 column is like-for-like (thinking on for every model).

## Findings

- **Use the model-card sampling** (Unsloth guide: temperature 1.0, top_p 1.0, top_k 0, min_p 0).
  Greedy decoding sends the reasoning into loops: one IFEval item repeated `"The Rise of the
  American Empire" by?` until the limit. Four greedy-truncated IFEval items all finished in about
  1-2K tokens with card sampling. IFEval went 71.5 -> 91.0 and the empty answers 81 -> 32.
- **MMLU-Pro still truncates 18/140 with either build** (12 of the same items in both runs and in
  the greedy run; spread over engineering, law, CS, maths and others). The reasoning text is not
  kept by the harness, so loop versus long deliberation is unconfirmed there.
- **The two GGUFs are equivalent** within noise: same MMLU-Pro and MATH-500, +/-0.5 to 2 points
  elsewhere. ggml-org's is about 4-18% faster and runs on the maintainer-reviewed PR, so it is the
  one to keep if anything is.
- **Accuracy is at or near Qwen3.8-27B; speed is not.** Every answer carries reasoning, so a
  short answer takes 20-120 s on the 3090 against Qwen's 3-19 s, and decode is half of Qwen's
  (no speculative decoding for Inkling in llama.cpp yet; DSpark is PR #32218).
- Tool calls parse (finish=tool_calls) in the smoke test, so pi can drive it; not tried in pi.

## Verdict

Interesting, not adopted. On the 3090 it matches Qwen3.8-27B on these suites (and beats it on IFEval) but answers
3-20x slower because it always reasons, and Flash-Next on titan stays ahead on MMLU-Pro and
HumanEval. Revisit when the llama.cpp PRs merge and DSpark lands, or for a Q8_0 run on titan (one
A6000, needs the hybrid stopped).

## Strata 0.2.19 on titan (2026-11-22)

Strata's own `strata-inkling` 0.1.65 engine with its lossless SQ-20 pack (`strata-engine/Inkling-2-Mini-Strata`, 19.35 GB,
SHA256 OK), run standalone from titan `~/dev/llm/inkling-2-mini/` (Control 0.1.65, private XDG dirs; the installed
Strata 0.2.13 was not touched). Served by `serve-inkling.sh`: one replica per A6000 (`"gpu": [0, 1], "replicas": 2`),
64K context, 4 slots per card, DSpark drafting. Checklist: `/home/user/todo/2026-11-22-inkling-strata-titan-tasks.md`.

Strata forces thinking off (`reasoning_effort: none`) and drops any reasoning text the model still writes. The model
does still reason briefly: "Canberra" cost 61 completion tokens, and harder items 400-1,100.

### Quality (same harness and items, target `inkling-strata-card`, card sampling, concurrency 4)

| Suite | Inkling Strata (titan) | Flash-Next (titan) | Qwen3.8-27B (3090) | Inkling llama.cpp (3090) |
|---|---|---|---|---|
| GSM8K (200) | **96.0** / 9 s | 95.5 / 7 s | 93.5 / 4 s | 96.5 / 25 s |
| MMLU-Pro (140) | 70.0 / 25 s | **73.6** / 19 s | 68.6 / 13 s | 70.7 / 123 s |
| IFEval strict (200) | **90.0** / 25 s | 87.0 / 7 s | 84.0 / 6 s | 91.0 / 88 s |
| HumanEval (164) | **98.2** / 20 s | 97.6 / 5 s | 95.1 / 3 s | 96.3 / 66 s |
| MATH-500 (60) | 98.3 / 20 s | 98.3 / 27 s | 96.7 / 19 s | 98.3 / 50 s |
| Truncated answers | 6 | - | - | 27-32 |

Mean completion tokens: 391 / 1,100 / 1,087 / 870 / 893. The differences from Flash-Next are inside sampling error
(MMLU-Pro 140 items: about +/-3.9 points; IFEval 200: about +/-2.2), so the honest reading is parity: a 26B model at
20 GB matches the 177B Flash-Next Q4 on these suites, ahead on instruction following, behind on MMLU-Pro knowledge.

### Speed (one request runs on one card)

| Measure | Inkling Strata | Flash-Next (Strata 0.2.11 figures, 2026-11-05; hybrid not re-measured) |
|---|---|---|
| Prefill, 2.5K / 20K / 62K | 1,168 / 1,103 / 941 tok/s | ~1.3K / 3.0K / 4.0K tok/s |
| Decode, same prompts | 60 / 50 / 37 tok/s | 106-177 tok/s |
| Engine bench (2K prompt, 256 out, 1 card) | 1,289 prefill / 69.1 decode | - |
| Total output, 1 / 2 / 4 / 8 concurrent (2 replicas) | 62 / 123 / 175 / 265 tok/s | - |

### Problems found

- `--gpus 2` expert parallelism: self-check passes, then every generation crashes (core dump; `CUDA error 1 (invalid
  argument)` at `ep_dual_gpu.cu:1744`). Strata's own numbers show EP slower per request than one card anyway.
- Long context: 256K x 4 slots runs out of memory at load; 128K x 4 slots hung on a 124K-token prompt (engine OOM,
  Control kept reporting "reading the prompt"). 64K x 4 is stable.
- `strata-inkling --export-tokenizer` writes no tokenizer for the SQ packs; build the serve tokenizer with
  Control's `tools/inkling_tokenizer.py` from the hosted `tokenizer.json`.
- Temperature 1.0 requests repeated exactly (same text and token counts), so sampling settings look ignored.
- `bench-speed.py` mis-measures Strata Inkling: "first token" is the first visible token after hidden reasoning. Use
  `speed2.py` (prefill from a 1-token request, decode = completion tokens over the remaining time).

### Verdict

Parity with Flash-Next on quality, not a clear win; slower per request on titan (60 vs 106+ tok/s decode, a third of
the prefill). Flash-Next restored as titan's engine. Untested alternative: vLLM's `vllm/vllm-openai:inkling-2-mini` image
with tensor parallel over both A6000s (a 2x 3090 report claims 191 tok/s single-stream against Strata's 64).

## vLLM TP2 on titan, hill-climbed (2026-11-23)

the operator said "go ahead" with the hill-climb (skill `inference-optimisation`). Full log: `hillclimb/PLAN.md`
(+ THEORY.md, `hillclimb/titan/` scripts, patches and ledger). Flash-Next offline 02:22-03:56 UTC.

Setup: vLLM nightly `0.34.0rc1.dev1149+g3146a9df4` in a venv (titan's docker has no NVIDIA runtime), official
checkpoint `thinkingmachines/Inkling-2-Mini` rev b85c3cf (NVFP4 experts, bf16 elsewhere, DSpark drafter). The Inkling
path is Hopper/Blackwell only; five small patches make it run on sm_86 (capability gate, Triton PDL no-ops, conv_mix
Triton fallback, opt-in SM12x low-M GEMM), plus text-only and no FlashInfer sampler. Best config, TP2 over both
A6000s: DSpark 7 probabilistic, `--max-num-batched-tokens 8192`, `TITAN_LL_GEMM=1`, 256K context
(titan `~/dev/llm/inkling-2-mini/hc/serve-best.sh`, port 8011).

| | Strata SQ-20, 2 replicas | vLLM TP2 best | Flash-Next hybrid |
|---|---|---|---|
| c1 decode (speed2, 3K / 25K / 79K) | 60 / 50 / 37 | 100 / 95 / 83 without spec | - |
| c1 decode (bench.py panel, DSpark) | - | 135-143 | ~150 (2026-11-18 hill-climb, own harness) |
| c8 aggregate | 265 | 454-485 | ~200 at c3 (3 lanes max) |
| Prefill 4K / 32K | 1.2K / 1.1K | 8.2K / 8.1K | ~3.4K |
| TTFT short | (hidden reasoning) | 45 ms | - |
| Context | 64K (128K hung) | 256K; needles 125K / 254K 3/3 | 512K |

Quality (Bonsai harness, card sampling, concurrency 8; 18 minutes for all five vs ~1.5 h on Strata):

| Suite | vLLM best | Strata | Flash-Next |
|---|---|---|---|
| GSM8K | 96.0 | 96.0 | 95.5 |
| MMLU-Pro | 68.6 | 70.0 | 73.6 |
| IFEval strict | 91.0 | 90.0 | 87.0 |
| HumanEval | 95.7 (x2; 97.0 with `TITAN_LL_GEMM=0`) | 98.2 | 97.6 |
| MATH-500 | 98.3 | 98.3 | 98.3 |

The HumanEval gap is 2-4 problems of 164, inside sampling noise (+-1.3), but both runs with the low-M GEMM scored
below the one without; it is not bit-exact vs cuBLAS (greedy long outputs drift after ~100-550 chars). `TITAN_LL_GEMM=0`
costs 7.5% decode.

Soak: 2 x 195K and 4 x 101K concurrent requests all exact. Known issue: short chats wait 40-77 s behind long prefills.
Rejected: DP2 replicas (worse everywhere), greedy drafting, 16K chunks (no KV room at 128K+), non-breakable graphs,
GEMM tile waves. Plateau: ~1,200 small kernels per step; next gains need kernel fusion.

Verdict: on titan, vLLM TP2 makes Inkling 2 Mini about level with Flash-Next per request (2.3x Strata per request,
6-7x prefill, 256K stable) at the same quality as Flash-Next. Not made the default: Flash-Next stays until the operator says.

_Last updated: 2026-11-23._
