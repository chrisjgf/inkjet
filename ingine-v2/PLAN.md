# Inkling-2-Mini `sm_86` Hill-Climb Round 2 Log (`ingine-v2`, 2026-11-27)

**Goal:** Push `titan`'s live Inkling-2-Mini TP2 stack (`ingine-opt` winner: `11.14 ms/step`, `209.7 c1`, `444.7 c4`, `243.8 code / 193.5 prose`, `8.4K/8.6K prefill`, `386.7K KV`) further toward its `sm_86` hardware ceiling using isolated `vllm-venv-ingine-v2` on port `8011`, bracketed A/B controls (`ctl-1` ... `ctl-3`), 125K needle retrieval, and 5-suite Bonsai qualification.

## Outcome: **WINNER DEPLOYED (`exp-combo-v2`)**

- **Live unit:** `titan:~/.config/systemd/user/titan-inkling-df2.service` (installed from `ingine-v2/titan-inkling-df2.service`, running `vllm-venv-ingine-v2` via `ingine-v2/serve.sh`).
- **Rollback:** `vllm-venv-ingine-opt`, `ingine-opt/`, `vllm-venv-df2-opt`, and `df2-opt/` remain untouched on `titan`.
- **Headline gains (`exp-combo-v2` vs last commit `76f43e5` / vs same-day ECC-off controls `ctl-1/2/3`):**
  - Raw `c1` step time: **`10.41 ms/step`** (min `10.23 ms`; repro arm `b12k`: `10.42 ms`, min `10.11 ms`) vs `11.14 ms` (`+7.0%`) / `10.96 ms` controls (`+5.3%`, `-0.55 ms/step`)
  - `step.py` (fixed greedy): **`233.92 tok/s`** vs `219.40` (`+6.6%`) / `229.34` controls (`+2.0%`)
  - `sets.py` (`T=1.0, seed=42, n=18+18`): **`280.6` Code / `207.8` Prose** vs `243.8 / 193.5` (`+15.1% / +7.4%`) / `252.6 / 195.7` controls (`+11.1% / +6.2%`)
  - `bench.py`: **`213.0 c1`** (`216.1–219.4` in qual) / **`472.2 c4 agg`** (`+6.2%` vs `444.7`, `+7.1%` vs controls) / **`32.6 ms` TTFT** / **`9,474` 4K** (`+12.5%`) / **`9,433` 32K** (`+9.5%`)
  - `125K` needle (`--long 160000`, 2 passes): **`3/3` on both**, warm **`7,713.9 tok/s`** prefill (`16.2 s` TTFT, **`+17.4%`** vs `6,573 tok/s` / `19.0 s`), decode up to **`248.45 tok/s`** at 125K ctx
  - **KV Cache Pool:** **`1,197,421 tokens` (`4.57×` 262K ctx)** vs `386,722` (`1.48×`) — **`3.10×` capacity** at **lower peak VRAM (`42.5 GiB/card` vs `43.8 GiB/card`)**
  - **5-Suite Bonsai Quality (`T=1.0`, `c8`, `0` errors):** GSM8K **`96.5%`** (`>= 92.5%`), MMLU-Pro **`71.43%`** (`>= 70.6%`), IFEval strict **`91.5%`** / loose `92.5%` (`>= 84.0%`), HumanEval **`96.34%`** (`>= 94.6%`), MATH-500 **`98.33%`** (`>= 95.3%`) — **5/5 PASS**.

## Bracketed A/B Ledger (2026-11-27, `titan`, port `8011`, `vllm-venv-ingine-v2`)

| Arm | Flags added over `ingine-opt` | Med Step (ms) | Min Step (ms) | `step.py` | Code | Prose | `c1` | `c4` | TTFT (ms) | P4K | P32K | KV Pool | VRAM | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctl-1` | none (live `ingine-opt`) | 10.87 | 10.60 | 229.49 | 243.7 | 195.7 | 206.2 | 406.3 | 33.4 | 3,562 | 8,658 | 386,722 | 42.8G | control |
| `exp-route` | `CUDA_ROUTE=1` | **10.58** | **10.35** | 229.48 | 273.9 | 205.3 | 206.9 | 375.0 | 33.1 | 8,969 | 8,628 | 386,722 | 42.8G | **keep** |
| `exp-humming-tune` | `HUMMING_TUNE=1` | 10.85 | 10.74 | 223.91 | 268.1 | 195.0 | 216.2 | 441.3 | 32.8 | 9,223 | 8,884 | 386,957 | 42.8G | **keep** |
| `exp-humming-both` | `HUMMING_TUNE=1 HUMMING_SITU=1` | 10.89 | 10.66 | 224.52 | 259.2 | 199.0 | 213.1 | **476.7** | 32.7 | 9,395 | 9,051 | 382,730 | 42.5G | **keep** |
| `exp-df2-opt` | `DFLASH2_OPT=1` | 11.03 | 10.69 | 227.69 | 273.5 | 190.1 | 204.4 | 445.9 | 34.0 | 8,963 | 8,618 | 386,957 | 42.8G | **keep** |
| `exp-fi-sampler` | `FI_SAMPLER=1` | 11.06 | 10.78 | 229.90 | 256.6 | 192.2 | 208.2 | 420.2 | 33.4 | 8,917 | 8,617 | 386,487 | 42.8G | **reject** (+40s boot, slower step) |
| `exp-attn` | `ATTN_SM86=1` | 11.07 | 10.65 | 224.04 | 255.6 | 199.9 | **219.2** | 299.5* | 33.5 | 9,053 | 8,901 | 383,434 | 42.7G | **keep** |
| `exp-conv-tail` | `CONV_TAIL=1` | 10.89 | 10.77 | 230.62 | 269.2 | 198.2 | 203.0 | 450.4 | 33.4 | 9,009 | 8,731 | **1,218,130** | 42.8G | **keep** (3.15× KV) |
| **`exp-combo-v2`** | **all 6 kept flags (`MAX_BATCH=8192`)** | **10.41** | **10.23** | **233.92** | **280.6** | **207.8** | **213.0** | **472.2** | **32.6** | **9,474** | **9,433** | **1,197,421** | **42.5G** | **WINNER** |
| `exp-combo-v2-b12k` | `exp-combo-v2` + `MAX_BATCH=12288` | **10.42** | **10.11** | 231.83 | 260.1 | **208.9** | **225.0** | 455.2 | **32.3** | 9,457 | **9,569** | 991,586 | **41.5G** | repro confirmed; keep `b8k` for +206K KV |
| `ctl-2` | none | 10.97 | 10.59 | 230.26 | 252.6 | 196.5 | 211.7 | 457.5 | 34.2 | 9,070 | 8,660 | 386,722 | 42.8G | control |
| `ctl-3` | none | 11.04 | 10.64 | 228.28 | 273.6 | 190.0 | 204.4 | 458.9 | 33.2 | 9,020 | 8,620 | 386,722 | 42.8G | control |

*\*`exp-attn` alone had `c4_per_stream` sum `478.8 tok/s` (`[108.0, 122.2, 111.1, 137.6]`) with one long unseeded stream skewing wall-clock `c4_aggregate`.*

## Chronological Log & Bugs Caught

- **2026-11-27 08:33Z:** Woke `titan` via `unlock.sh 600 --power-on`; verified both RTX A6000s (`49,140 MiB`, ECC Disabled on both, `280 W` cap).
- **2026-11-27 08:35Z–08:40Z:** Cloned `vllm-venv-ingine-opt` → `vllm-venv-ingine-v2`; ran cold-L2 Humming tile sweep & CUDA-graph baseline profiling (`select_experts + moe_align` = `17.01 µs/visit` = `0.816 ms/step`).
- **2026-11-27 08:51Z–09:35Z:** Implemented `ingine-v2` (offloading `src/csrc/*` and `src/moe_sm86_opt.py` + `gmem_writer.cuh` to `pi` on `titan`), compiled `inkling2_sm86_ops.so` with `0` register spills across every kernel, and verified all 25 Round 1 tests + all Round 2 kernel tests & microbenchmarks:
  - Fixed serial `tid == 0` rank scan in `moe_route_sm86.cu` → parallel shared-memory `atomicAdd`, flipping `select_align_tp` (`T=32`) from `19.28 µs` (`0.88×`) to **`9.76 µs` (`1.85×`)**, and `route_align_tp` (`T=8`) to **`8.83 µs` (`1.77×`)**.
  - Exported `CUDA_HOME=$TC` (`nvcc 12.9`) so FlashInfer 0.7.4 JIT compiles cleanly (`--compress-mode=size` fails on system CUDA 12.0 `nvcc`).
  - Enforced `num_stages <= 3` (`2` for `BN=64`) on all `BLOCK_M=128` Triton attention kernels to stay inside `sm_86`'s `101,376 B` smem cap, and gated FlashInfer FAR hybrid at `seqlen >= 8192` to avoid D2H block-table sync stalls on short 4K prefills (`1.46×` faster at 16K ctx).
- **2026-11-27 09:36Z–11:58Z:** Ran 10-arm bracketed A/B queue; caught & fixed local-class pickling error on `InklingConvTailManager` (bound module-level name + `__getattr__` lazy unpickler for `EngineCore`), then completed `exp-conv-tail`, `exp-combo-v2`, `ctl-3`, and `exp-combo-v2-b12k`.
- **2026-11-27 14:16Z–14:36Z:** Ran full Step 6 qualification on `exp-combo-v2` (`qual-v2` on `:8011`): smoke PASS, tool-calling PASS (`get_weather` → `{'city': 'London'}`), 3-turn 13.2K `CONV_TAIL` prefix-cache/replay PASS, 2× 125K needle `3/3` PASS (`16.2 s` warm TTFT / `7,714 tok/s`), and 5/5 Bonsai quality suites PASS with `0` errors.
- **2026-11-27 14:37Z:** Deployed `ingine-v2/titan-inkling-df2.service` to `titan` and verified live health on `:8000` and dev-host tunnel `:18008`.
- **2026-11-27 19:56Z (Post-deploy quality audit → lossless BF16 target):** After noticing slightly excessive/off-track thinking in long `pi` sessions, audited every patch across `hillclimb`/`df2-opt`/`ingine-opt`/`ingine-v2`:
  - Cleared all lossless kernels: stress-tested 8 untested `ATTN_SM86` edge cases on `titan` (`past >= 65K`, odd `q_len`, `past < E`, mixed multi-req) → **8/8 PASS** (`max_diff <= 7.9e-5`), and live-tested `CONV_TAIL` 12.7K chunked multi-turn prefix-cache hit vs cold prefill → **24/24 exact token match**.
  - Identified Round 1's per-row symmetric INT8 (`INKLING2_TARGET_QUANT=int8` + `LM_HEAD=1`) as the only lossy target change: real safetensors weights have 27–43× row outliers (`wk_dv` 9.72% worst-row rel L2 / 43.1× crest, `wo_ud` 6.97% / 30.7×, `wr_du` 2.08% whole-matrix / 6.12% max row, `unembed` 30.4×), applied 97× per decoded token with a BF16-prefill vs INT8-decode split.
  - Switched live `titan-inkling-df2.service` to `INKLING2_TARGET_QUANT=off` + `INKLING2_TARGET_QUANT_LM_HEAD=0` (keeping all lossless `ingine-v2` + `CUDA_FUSE`/`CUDA_BLEND` kernels). Freed ~0.55 GiB/GPU of INT8 shadow buffers → **1,395,667 KV tokens (`2.66×` 512K ctx)**; live probe `253 tok/s` math / `305 tok/s` code; the operator confirmed noticeably sharper reasoning in `pi`. Keep pure BF16 unless/until `target_gemv_q8` is upgraded to group-wise quantization (`group_size=128`).

---

## Round 3 Additions (`MLTQ/Squidling` Audit & `sm_86` Integration, 2026-11-28)

Evaluated `MLTQ/Squidling` (`4e979ba`) and implemented 4 additions (all opt-in, compiled cleanly with `0` spills on `sm_86`, all 4 new test suites + all 7 existing `ingine-v2` test suites PASS):

1. **Group-128 INT8 target dense (`INKLING2_TARGET_QUANT=int8_g128`, `LM_HEAD=int8_g128`):**
   - Real-weight audit on `model-00001-of-00001.safetensors` showed `int8_g128` cuts max outlier row L2 error by ~4× over per-row INT8 (`wk_dv` `9.72% → 2.24%`, `wo_ud` `6.97% → 1.76%`, `unembed` `6.76% → 1.93%`) AND beats Squidling's per-row FP8 E4M3 by **3.6× mean L2 error** (`0.67%` vs `2.64%`).
   - Microbench (`M=8`): `qkvr` `31.9 → 17.3 µs` (`1.84×`), `wo_ud` `13.2 → 6.3 µs` (`2.11×`), `lm_head` `668.0 → 348.2 µs` (`1.92×`).
2. **Load-time L20–23 MXFP8 → NVFP4 (`INKLING2_EXPERTS_FP4=1`, `mxfp8_to_nvfp4_sm86.cu`):**
   - Microbench on real L20 HummingExperts: `1.68×` at `T=5` (`414 → 247 µs`), `1.76×` at `T=8` (`446 → 254 µs`), `+49K` KV tokens (`-0.95 GiB/card`).
   - **Bonsai ablation result (kept default `0`):** Enabling `EXPERTS_FP4=1` dropped IFEval strict `91.5% → 87.5%` and MMLU-Pro `72.14% → 70.00%`; disabling it (`qual-v3-g128`) restored **MMLU-Pro `72.14%`** and **IFEval `91.5%` strict / `93.0%` loose**. Keep `INKLING2_EXPERTS_FP4=0` in production (available opt-in).
3. **Zero-restart CUDA-graph-safe residual steering (`INKLING2_STEERING=1`, `steering_sm86.py`, `conv_mix_sm86.cu`, `steer_ctl.py`):**
   - Fused in registers inside `conv_mix_sm86.cu` (`4.22 µs` plain vs `4.25 µs` off vs `4.54 µs` active; bit-exact when inactive) with atomic `/dev/shm/inkling2_steering.json` hot-swap across TP2 workers.
   - Verified live on TP2 vLLM with `concise.safetensors` generated by `sm_86` `affect_lab.py` (`256 → 166` tokens, `17*23=391` + exact JSON preserved, bit-exact restore on `clear`).
4. **`sm_86` port of `MLTQ/Squidling` (`patches/squidling_sm86.patch`, built at `titan:~/dev/llm/inkling-2-mini/squidling-sm86/`) + vLLM `.safetensors` overlay loader (`es_overlay.py`, `INKLING2_ES_WEIGHTS`):**
   - `ingine-bench` ran on 1× A6000 in 2.0s load / `139.5 tok/s` code; `squidling-es` + `affect_lab.py` discovered `concise.safetensors` in `2.86s` (`100%` peak LOPO, `v40(L16p2)ch2294 |d|=4.16`); real 121-tensor `squidling-es` overlay loaded cleanly on TP2 vLLM (`exp-v3-combo`) with 0% inference overhead.

### Round 3 TP2 A/B & Bonsai Qualification (2026-11-28, `titan`, `CTX=524288`, `VISION=1`)

| Arm | Flags vs `ctl-v3-bf16` | Raw Step | `step.py` | Code / Prose | `c1` | `c4` agg | 4K / 32K Prefill | KV Pool | Bonsai MMLU-Pro / IFEval | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ctl-v3-bf16` | Live pure BF16 (`ingine-v2`) | 11.63 ms | 204.94 | 238.5 / 184.6 | 203.3 | 446.4 | 9.36K / 9.42K | 1,376,772 (2.63×) | 71.43% / 91.5% | control |
| **`exp-v3-g128`** | **`int8_g128` (`qkvr/wo_ud/lm_head`) + `STEERING=1`** | **10.68 ms (−0.95 ms)** | **231.45 (+12.9%)** | **254.4 / 201.3 (+6.7/+9.0%)** | **209.4** | 440.7 | **9.56K** / 9.39K | 1,344,994 (2.57×) | **72.14% / 91.5% (loose 93.0%)** | **WINNER (deployed)** |
| `exp-v3-fp4` | `EXPERTS_FP4=1` (BF16 dense) | 11.29 ms (−0.34 ms) | 211.87 (+3.4%) | 241.1 / 189.3 | 200.6 | 433.8 | 9.65K / 9.41K | 1,425,728 (2.72×) | — | keep opt-in (`0` default) |
| `exp-v3-combo` | `int8_g128` + `EXPERTS_FP4=1` + `STEERING=1` + 121-tensor `ES_WEIGHTS` | 10.41 ms (−1.22 ms) | 234.97 (+14.7%) | 265.8 / 206.0 | 227.2 | 470.5 | 9.62K / 9.43K | 1,393,950 (2.66×) | 70.00% / 87.5% *(GSM8K 96.5%, HE 97.56%, MATH 98.33%)* | FP4 hurts MMLU-Pro/IFEval |
