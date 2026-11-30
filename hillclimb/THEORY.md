# Inkling 2 Mini on titan: ceilings (2026-11-23)

Hardware (measured 2026-11-18, `titan-hybrid/hillclimb/THEORY.md`): 2x RTX A6000 48 GB, NVLink (NV4),
260 W cap. Device copy bandwidth: card 0 591 GB/s (ECC on), card 1 683 GB/s. Dense GEMM 117-125 TFLOPS per card.
TP2 runs in lockstep, so card 0's bandwidth sets the pace.

Model (config.json, rev b85c3cf): hidden 2304, 24 layers = prelude 0-5, loop core 6-17 run 3 passes, coda 18-23,
so 48 layer visits per token. 128 experts top-8, expert intermediate 1152; 24 q / 8 kv heads, head_dim 128;
vocab 201,024. Checkpoint: mixed NVFP4 (experts) + MXFP8, 20.2 GB, plus DSpark speculator (mtp.safetensors 0.64 GB).

## Bytes read per decoded token (c1, no speculation)
| Part | Params per visit | Visits | Format (B/param) | GB |
|---|---|---|---|---|
| Routed experts (8 x 3 x 2304 x 1152) | 63.7M | 48 | NVFP4 ~0.56 | 1.72 |
| Attention q/k/v/o (bf16 in the checkpoint, not MXFP8) | ~19M | 48 | bf16 2 | 1.82 |
| LM head 201,024 x 2304 (bf16) | 463M | 1 | bf16 2 | 0.93 |
| KV at 4K context (8 kv x 128 x 2 x 2 B x 48 visits; 20/24 layers SWA 1024) | | | bf16 | ~0.05 |
| **Total** | | | | **~4.5 (2.25 per card at TP2)** |

Estimate: weight bytes from the config shapes, not from profiling; conv, router and norm weights are ignored (small).

## Decode ceiling, c1
- One card (Strata replica): 3.2 GB / 591-683 GB/s = 4.7-5.4 ms -> **185-210 tok/s**. Strata measured 60 (30%).
- TP2: each card reads half, 1.6 GB / 591 GB/s = 2.7 ms -> 370 tok/s bandwidth-only. TP adds two all-reduces per
  layer visit = 96 per token; at ~10-15 us each over NVLink that is 1.0-1.4 ms -> **practical ~245-270 tok/s**.
- DSpark speculation divides the target's bytes by the accepted length (acceptance unknown on Ampere until measured).

## Prefill ceiling
2 x 3.5B active = 7 GFLOP per token, plus attention (4 full layers x 3 passes for the core). NVFP4 on Ampere has no
FP4 tensor cores: Marlin dequantises to bf16 GEMMs. TP2 at 50% of 2 x 120 TFLOPS = 120 TFLOPS -> **~17K tok/s**
at short context. Strata measured ~1.1K on one card.

## KV
Full-attention layers: 4 of 24; the core's layers each get 3 caches (one per pass). The recipe says a GB200 (186 GB)
holds ~1.8 x 1M tokens, i.e. ~50-90 KB/token. With ~70 GB free across the pair after weights, ~0.8-1.3M tokens of
KV in total: 64K x 4 users is safe, 256K x 2 plausible. To confirm from vLLM's startup log.

**Correction (vLLM backend table, 2026-11-23 02:25):** only routed experts are quantised; attention projections, embeddings
and LM head are bf16. Revised: one card 4.5 GB/token -> 130-150 tok/s c1 ceiling (Strata 60 = 40-46%). TP2: ~2.25 GB
per card -> 3.8 ms at 591 GB/s + ~0.5-0.8 ms of 98 all-reduces -> **practical c1 ceiling ~220-230 tok/s without
speculation**. Measured 111 (no spec) = ~50%; with DSpark 135-143.
