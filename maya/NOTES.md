# ik2-titan Notes

## Stage 0 — layout and scripts (2026-11-24T19:32Z)
- Created `C/{titan,quality,titan-out}` and copied `PF/titan/*` to `C/titan/`, `PF/dev-host/quality.py` and `quality-targets.json` to `C/`.
- Created `$M/{logs,runs,run,configs,benchcfg,models,toolchain}` on titan and rsynced `C/titan/` to `$M/`.
- Syntax check: `PY_OK` (no `BAD`).
- Memory cap check: `3221225472` (3 GiB cgroup cap honoured).
- Dry trap check: `rc=7`, `2026-11-24T19:32:42Z DRY_RESTORE (hybrid untouched)`.
- Baseline hybrid check (`127.0.0.1:18008/v1/models`): `"value": "loaded"` (`qwen3.8-flash-next-unsloth-ud-q4_k_xl`).

## Stage 1 — CUDA 12.8+ toolchain (2026-11-24T19:34Z)
- Route A (micromamba + conda-forge) succeeded: `cuda-version=12.9`, `cuda-nvcc 12.9.86`, `cuda-cudart-dev 12.9.79`, `libcublas-dev 12.9.2.10`.
- `nvcc --version | tail -n 1`: `Build cuda_12.9.r12.9/compiler.36037853_0`
- Smoke compile `-arch=sm_86`: `NVCC_OK`
- `toolchain.env`: `TC=/home/user/dev/llm/inkling-2-mini/maya/toolchain/cuda`, `CUDA_LIBS=/home/user/dev/llm/inkling-2-mini/maya/toolchain/cuda/targets/x86_64-linux/lib`.

## Stage 2 — checkout, build, weights, tokenizer (2026-11-24T19:34Z–20:03Z)
- Checkout: `27daec5e608aa59dab45184e82a1f0611ea7c1aa docs: update Inkling 2 Mini README and guide with DSpark speeds and community PRs` (no source patches needed).
- Venv: `$M/venv` (Python 3.12.3, 30 packages installed).
- CMake configure: GNU 13.3.0 host compiler, NVIDIA 12.9.86 CUDA compiler, `-- Maya: CUDA enabled, arch 86`, `CMAKE_CONFIGURE_RC=0`.
- Build (`-j 1` under `capped.sh`): `[7/7] Linking CXX executable maya-ik2`, `CMAKE_BUILD_RC=0`, binary 8,127,256 bytes.
- Weights: `unsloth/Inkling-2-Mini-GGUF` rev `8078d149286eec7193795413b9e0643da6d11fa1`, `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17,629,760,736 bytes), sha256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`.
- Symlinked `$M/models/mtp.safetensors -> ~/dev/llm/inkling-2-mini/hf/Inkling-2-Mini/mtp.safetensors`.
- Tokenizer: `vocab 200058, merges 424413, pre inkling2`, `round trip: 16 strings, 0 failed`, `TOKENIZER_RC=0`.
- Proof: `CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=86`, `ldd_not_found=0`.

## Stage 3 — bench configs and dry prep (2026-11-24T20:03Z)
- Attempted `cp -n hc/logs/serve-best.log $M/logs/hc-serve-best-prev.log`: no earlier `hc/logs/serve-best.log` existed, so nothing was copied.

## Stage 4 — Window 1 attempt 1 (2026-11-24T20:04Z–20:06Z) — GGUF architecture mismatch found
- `WINDOW_OPEN w1` at `2026-11-24T20:04:34Z` (hybrid idle 12677 s, MemAvailable 119 GiB); `CMD_EXIT 0` at `20:05:17Z`; `HYBRID_RESTORED (try 1, ~50 s)` at `20:06:02Z`.
- Post-window hybrid check (`127.0.0.1:18008/v1/models` at `20:07:47Z`): `"value": "loaded"`.
- Every launch failed immediately with: `maya-ik2: no key inkling2.block_count`.
- Root cause: On 2026-11-23 (`19bf97a66719` / `8078d149286e`), `unsloth/Inkling-2-Mini-GGUF` replaced its root `Inkling-2-Mini-UD-Q4_K_XL.gguf` with the mainline llama.cpp `inkling2_loop` architecture (`block_count=24`, `loop.count=3`, 744 tensors, sha256 `e6427665...`) and moved the `inkling2`-architecture copy (`block_count=48`, `num_loops=3`, 734 tensors, sha256 `e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15`) to `Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`.
- `maya-ik2` at pinned commit `27daec5` hardcodes prefix `inkling2.` (`src/ik2/ik2_main.cu:4567`).
- Resolution (deviation from Stage 2 step 5): Replace titan's `$M/models/Inkling-2-Mini-UD-Q4_K_XL.gguf` with the exact `inkling2`-layout copy (same quant `UD-Q4_K_XL`, sha256 `e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15`, bit-for-bit identical to `unsloth/Inkling-2-Mini-GGUF@8078d149` `Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` and `@a98a345`), synced read-only from dev-host `models/Inkling-2-Mini-UD-Q4_K_XL.gguf` via `capped.sh`, and re-export the tokenizer.

## Stage 4 — Window 1 attempt 2 (started 2026-11-24T20:09Z)
- `WINDOW_OPEN w1` at `2026-11-24T20:09:39Z` (hybrid idle 202 s, MemAvailable 119 GiB).
- Bug found in `w1-arms.sh`/`lib.sh` at `20:33Z`: `front_start 18050` started `front.py` as a background job of `w1-arms.sh`, so bare `wait` on line 32 blocked forever waiting for `front.py` to exit after `m02-*-dspark-both` finished (~20:19Z).
- Fix: added `disown` in `lib.sh:front_start` and explicit `wait "$p1" "$p2"` in `w1-arms.sh`; rsynced to titan; stopped `front` to release `wait` (starting `speed2 18051`) and immediately relaunched detached `front.py` on 18050 before `bench m02-front`.

### Window 1 results (2026-11-24T20:09:39Z – 20:45:44Z)
- `WINDOW_OPEN w1`: `2026-11-24T20:09:39Z` | `CMD_EXIT 0`: `2026-11-24T20:44:59Z` | `HYBRID_RESTORED (try 1, ~50 s)`: `2026-11-24T20:45:44Z`
- Post-window hybrid check (`127.0.0.1:18008/v1/models` at `20:48:36Z`): `"value": "loaded"`.
- `m01-g0-plain`: SMOKE PASS; `SETS m01-g0-plain: code 110.56 prose 109.42 tok/s`; `m01-g0-plain-both: code 111.91 prose 111.41`; speed2 3K 106.6 / 25K 94.5 / 79K 76.0 (prefill 2234 / 2401 / 2183); 22,326 MiB/card.
- `m01-g1-plain`: SMOKE PASS; `SETS m01-g1-plain: code 113.12 prose 112.51 tok/s`; `m01-g1-plain-both: code 111.52 prose 111.52`; 22,326 MiB/card.
- `m02-g0-dspark`: SMOKE PASS; `SETS m02-g0-dspark: code 153.76 prose 102.0 tok/s`; `m02-g0-dspark-both: code 152.2 prose 103.56`; speed2 3K 159.1 / 25K 185.4 / 79K 94.6 (prefill 2263 / 2509 / 2241); 23,516 MiB/card.
- `m02-g1-dspark`: SMOKE PASS; `SETS m02-g1-dspark: code 159.2 prose 102.62 tok/s`; `m02-g1-dspark-both: code 153.01 prose 103.97`; 23,516 MiB/card.
- `m02-front`: AC1 models 18050/18051/18052 loaded; SMOKE PASS; bench c1 median 108.42 `[174.83, 107.65, 99.61, 109.19, 135.44, 107.14]`, c4 aggregate 199.32, prefill 4K 2631.7 / 32K 3068.4.
- `m03-tp` (`IK2_TP=1`, nodraft): SMOKE PASS; `SETS m03-tp: code 62.0 prose 61.66 tok/s`; speed2 58.0 / 48.0 / 34.4 (prefill 2544 / 2713 / 2425); GPU0 15,852 / GPU1 9,128 MiB.
- `m04-ep` (`IK2_EP=1`, nodraft): SMOKE PASS; `SETS m04-ep: code 64.6 prose 64.04 tok/s`; speed2 60.6 / 51.8 / 39.2 (prefill 2941 / 3071 / 2699); GPU0 23,350 / GPU1 16,626 MiB.
- `m05-tp-dspark`: IMPOSSIBLE (`maya-ik2: --draft: one GPU only so far`).
- `m06-ep-dspark`: IMPOSSIBLE (`maya-ik2: --draft: one GPU only so far`).
- Winner arm: **two single-card resident replicas with DSpark behind `front.py`** (`m02` 153.76/159.2 code vs `m01` 110.56/113.12, `m04-ep` 64.6, `m03-tp` 62.0).
- Note: `server.py` hides engine startup stdout lines (`resident`) from the log files; will check `/props` and `/v1/status` during Window 2.

## Stage 5 — Window 2: engine settings (2026-11-24T20:49:23Z – 21:20:30Z)
- `WINDOW_OPEN w2`: `2026-11-24T20:49:23Z` | `CMD_EXIT 0`: `2026-11-24T21:20:30Z` (restoring hybrid).

### Lane 0 (Card 0 — drafter controller) decision-rule arithmetic
- Controls: `k00-ctl-a` (code 156.12, prose 105.10, 79K 71.0) and `k00-ctl-a2` (code 154.47, prose 103.87, 79K 65.9).
- Control gap (code): `|156.12 - 154.47| / 155.295 = 1.062%`; 2x gap = `2.125% < 3.0%` -> **Noise band = 3.0%**.
- Code accept threshold (`max * 1.03`): `156.12 * 1.03 = 160.80 tok/s`.
- Prose floor (`min * 0.97`): `103.87 * 0.97 = 100.75 tok/s`.
- Depth-only 79K threshold (`max * 1.05`): `71.0 * 1.05 = 74.55 tok/s` (with code >= `154.47 * 0.97 = 149.84`).
- Verdicts:
  - `k01-width4` (`IK2_DRAFT_WIDTH=4`): 152.56 / 103.99 -> **NEUTRAL**
  - `k02-width6` (`IK2_DRAFT_WIDTH=6`): 157.88 / 103.68 -> **NEUTRAL**
  - `k03-width7` (`IK2_DRAFT_WIDTH=7`): **166.86** (+6.88%) / **103.81** -> **ACCEPT**
  - `k04-width8` (`IK2_DRAFT_WIDTH=8`): 162.85 (+4.31%) / 104.31 -> **ACCEPT (superseded by width=7)**
  - `k05-adapt0` (`IK2_DRAFT_ADAPT=0`): 158.97 / 79.52 (-23.4% prose) -> **REJECT**
  - `k06-adapt0-width3` (`IK2_DRAFT_ADAPT=0 IK2_DRAFT_WIDTH=3`): 142.56 / 87.70 -> **REJECT**
  - `k07-probe4` (`IK2_DRAFT_PROBE=4`): 160.61 / 99.47 (< 100.75) -> **REJECT**
  - `k08-probe16` (`IK2_DRAFT_PROBE=16`): 160.34 / 106.19 -> **NEUTRAL** (+2.70%, just under 3%)
  - `k09-decay070` (`IK2_DRAFT_DECAY=0.7`): 153.31 / 102.86 -> **NEUTRAL**
  - `k10-decay095` (`IK2_DRAFT_DECAY=0.95`): 160.57 / 102.91 -> **NEUTRAL** (+2.85%, just under 3%)
  - `k11-draftctx-all` (`IK2_DRAFT_CTX=`): **162.38** (+4.01%) / **103.77**, 79K **143.8** (+102.5%) -> **ACCEPT**

### Lane 1 (Card 1 — cache format & kernels) decision-rule arithmetic
- Controls: `k20-ctl-b` (code 156.81, prose 105.09, 79K 66.3) and `k20-ctl-b2` (code 155.06, prose 104.97, 79K 63.9).
- Control gap (code): `|156.81 - 155.06| / 155.935 = 1.122%`; 2x gap = `2.245% < 3.0%` -> **Noise band = 3.0%**.
- Code accept threshold (`max * 1.03`): `156.81 * 1.03 = 161.51 tok/s`.
- Prose floor (`min * 0.97`): `104.97 * 0.97 = 101.82 tok/s`.
- Verdicts:
  - `k21-kv-f16` (`IK2_KV=f16`): **157.25** / **104.39**, 79K **95.8** -> **ACCEPT (preferred exact KV cache; within band on code/prose, +44.5% 79K)**
  - `k22-cand0` (`IK2_CAND=0`): 152.13 / 99.18 (< 101.82) -> **REJECT**
  - `k23-expert-mma0` (`IK2_EXPERT_MMA=0`): 165.47 (+5.52%) / 100.73 (< 101.82 prose floor) -> **REJECT**
  - `k24-split4` (`IK2_EXPERT_MMA_SPLIT=4`): 159.76 / 102.81 -> **NEUTRAL**
  - `k25-split6` (`IK2_EXPERT_MMA_SPLIT=6`): 160.72 / 103.02 -> **NEUTRAL**
  - `k26-down2` (`IK2_EXPERT_MMA_SPLIT_DOWN=2`): 162.50 (+3.63%) / 104.38 -> **ACCEPT (superseded by down6: 162.56)**
  - `k27-down6` (`IK2_EXPERT_MMA_SPLIT_DOWN=6`): **162.56** (+3.67%) / **103.87** -> **ACCEPT**
  - `k28-down8` (`IK2_EXPERT_MMA_SPLIT_DOWN=8`): 158.98 / 103.66 -> **NEUTRAL**
  - `k29-attn-mma0` (`IK2_ATTN_MMA=0`): 157.77 / 101.57 (< 101.82 prose floor), 79K 105.5 -> **REJECT**
  - `k30-attn-mma2` (`IK2_ATTN_MMA=2`): **162.67** (+3.74%) / **103.30**, 79K **70.2** (+5.9%) -> **ACCEPT**
  - `k31-gate-default` (`IK2_GATE_BF16= IK2_GATE_TILE=`): 151.32 / 103.20 -> **REJECT**
  - `k32-q8-unroll-off` (`IK2_Q8_UNROLL=`): 154.49 / 103.79 -> **NEUTRAL**
  - `k33-graph0` (`IK2_GRAPH=0`): 151.06 / 97.42 -> **REJECT**
  - `k34-chunk4096` (`--chunk 4096`): 158.15 / 104.43, 79K 66.7 (prefill +15% to 2842/2537) -> **NEUTRAL**

### Combined candidate SET for confirmation (`k90`/`k91`)
`SET="IK2_DRAFT_WIDTH=7 IK2_DRAFT_CTX= IK2_KV=f16 IK2_EXPERT_MMA_SPLIT_DOWN=6 IK2_ATTN_MMA=2"`

- W2 restore: `2026-11-24T21:21:20Z HYBRID_RESTORED (try 1, ~55 s)`; dev-host `:18008` loaded at `21:25:22Z`.
- Started combined window `w34` (`hold.sh w34 21600`) at `21:25:23Z` for Stage 5 confirmation (`k90`/`k91`), Stage 6 comparison + needle, and Stage 7 quality.

### Stage 5 swapped-card confirmation (inside w34, 2026-11-24T21:26Z–21:39Z)
- `/metrics` on `k90-combined` confirmed `"resident": 1`, `"kv": "f16"`, `"ctx": 262144`, `"gpus": 1`, `"maya_version": "1.1.70"`.
- `k90`/`k91` (5-setting combo `IK2_DRAFT_WIDTH=7 IK2_DRAFT_CTX= IK2_KV=f16 IK2_EXPERT_MMA_SPLIT_DOWN=6 IK2_ATTN_MMA=2`, 28,684 MiB/card vs 23,516 MiB ctl):
  - GPU0: `k90-combined` 149.56 code / 103.28 prose vs `k90-ctl` 160.42 code / 105.27 prose
  - GPU1: `k91-combined` 158.24 code / 103.86 prose vs `k91-ctl` 155.13 code / 103.47 prose
  - Verdict: **REJECT** (lost on GPU0).
- `k92`/`k93` (best single accepted setting `IK2_DRAFT_WIDTH=7`):
  - GPU0: `k92-width7` **157.55** code / 104.28 prose vs `k92-ctl` 155.34 code / 104.69 prose
  - GPU1: `k93-width7` **156.28** code / **104.67** prose vs `k93-ctl` 156.10 code / 103.44 prose
  - Verdict: **ACCEPT** (beat control on code on both cards; mean prose 104.48 > 104.07, GPU0 diff -0.39% within noise).
- `k94`/`k95` (`IK2_DRAFT_WIDTH=7 IK2_KV=f16 IK2_DRAFT_CTX=`):
  - GPU0: `k94-w7f16ctx` 159.58 code / 104.50 prose vs `k94-ctl` 162.22 code / 104.59 prose
  - GPU1: `k95-w7f16ctx` 155.78 code / 104.63 prose vs `k95-ctl` 154.74 code / 104.48 prose
  - Verdict: **REJECT** (lost on GPU0).
- **Maya winner config**: two single-card resident replicas with DSpark behind `front.py`, `SET="IK2_DRAFT_WIDTH=7"` (`serve-maya-best.sh`).

## Stage 5b — vLLM TP2 + DFlash2 (addendum-1.md, started 2026-11-24T21:34Z)
- Downloaded `incoai/Inkling-2-Mini-DFlash2` (989,975,616 bytes `model.safetensors`, `block_size=8`, `target_layer_ids=[5,23,41,48]`, `selector_softcap_mode="after_correction"`) to `~/dev/llm/inkling-2-mini/hf/Inkling-2-Mini-DFlash2`.
- Copied `vllm-venv` -> `vllm-venv-df2` (8.9 GB, 1.1 TB free), fixed `vllm-venv-df2/bin/vllm` shebang, verified all 5 sm_86 patches (`TITAN_LL_GEMM` etc.) intact.
- Applied 3 diffs from `tonyd2wild/Inkling-2-Mini-W4A16-RTX3090/overlay/dflash2/patches/` to `vllm-venv-df2/lib/python3.12/site-packages`:
  1. `v1_worker_gpu_spec_decode_eagle_eagle3_utils.py.diff`
  2. `v1_worker_gpu_spec_decode_dflash2_speculator.py.diff`
  3. `model_executor_models_qwen3_dflash2.py.diff`
  (`model_executor_models_qwen3_dflash.py.diff` skipped unless sm_86 kernels fail.)

### Stage 5b results (inside w34, 2026-11-24T21:40Z–21:54Z)
- Initial launch failed on FlashInfer JIT `topk` (`nvcc 12.0` unknown option `--compress-mode=size`); fixed by sourcing `$M/toolchain.env` (`CUDA_HOME=$TC`, `PATH=$TC/bin:$PATH` -> nvcc 12.9) in `serve-df2.sh`. No `--kernel-config` overrides or `qwen3_dflash.py` fallback were needed (nightly wheel has native sm_86 ops).
- `df2-k7` (`num_speculative_tokens: 7`, `LL=1`, 40,340 MiB/card, startup ~140s incl. first JIT):
  - `SMOKE df2-k7 PASS: canberra=ok, 391=ok, zebra-4417-quartz=ok`
  - `SETS df2-k7-greedy: code 256.89 prose 177.95 tok/s (n=12+12, T=0.0, seed=0)`
  - `SETS df2-k7-card: code 205.17 prose 156.44 tok/s (n=12+12, T=1.0, seed=0)`
  - `speed2` (3K/25K/79K): prefill 7843.5 / 8638.2 / 7304.2 tok/s; decode 318.2 / 299.6 / 278.5 tok/s
  - `bench.py`: c1 median 172.05 `[251.61, 172.84, 154.6, 171.26, 246.61, 142.85]`, c4 aggregate 357.07, prefill 4K 8665.5 / 32K 8448.8
- `df2-k8` (`num_speculative_tokens: 8`, `LL=1`, 39,854 MiB/card, startup ~50s):
  - `SMOKE df2-k8 PASS`
  - `SETS df2-k8-greedy: code 248.13 prose 169.49 tok/s (n=12+12, T=0.0, seed=0)`
  - `SETS df2-k8-card: code 209.06 prose 146.96 tok/s (n=12+12, T=1.0, seed=0)`
  - `speed2` (3K/25K/79K): prefill 8363.0 / 8623.0 / 7275.7; decode 279.1 / 328.9 / 294.6
  - `bench.py`: c1 median 170.35, c4 aggregate 349.56, prefill 4K 8610.8 / 32K 8446.4
- Greedy 8-prompt exactness (`check-greedy-exact.py`, temp=0, max_tokens=256):
  - `df2-k7` vs `df2-k8` (both `LL=1`): **8/8 identical**.
  - `df2-k7` vs `no-spec` (`LL=1`): **2/8 exact** (remaining 6 identical for first 144–615 chars before M=1 vs M=8 bf16 batch-invariance drift).
  - `df2-k7` vs `no-spec` (`LL=0`, cuBLAS): **1/8 exact** (same M=1 vs M=8 bf16 reduction-order drift on TP2 NVFP4; will also check `df2-k7` vs `dspark-k7` both at M=8 in Stage 6).
- **Stage 5b winner**: `df2-k7` (beats `df2-k8` on greedy code/prose, card prose, bench c1/c4; beats `maya-ik2` winner by +31% code and +50% prose at card sampling).

## Stage 6 — Same-harness 3-way comparison and needle (inside w34, 2026-11-24T21:55Z–22:20Z)
- `cmp-df2` (vLLM TP2 + DFlash2 `k=7`, port 8011):
  - `SMOKE cmp-df2 PASS`
  - `SETS cmp-df2: code 203.56 prose 152.81 tok/s (n=18+18, T=1.0, seed=0)`
  - `bench.py` measured passes (2-4): c1 median `171.11 / 168.44 / 168.71` (med **168.71**), c4 `363.62 / 376.82 / 384.75` (med **376.82**), prefill 4K `8727.1 / 8907.5 / 8789.8` (med **8789.8**), 32K `8579.6 / 8532.3 / 8507.3` (med **8532.3**)
  - Needle `--long 155150`: pass 3 `prompt_tokens=121188, prefill=6436.7, decode=229.01, retrieval=3/3`; pass 4 `prompt_tokens=121188, prefill=6430.0, decode=236.68, retrieval=3/3`
  - `speed2` (3 runs, 3K/25K/79K decode medians): 318.1 / 276.6 / 280.1; prefill medians: 8980.7 / 8638.5 / 7290.9
  - VRAM: 40,362 MiB/card start -> 42,838 MiB/card at 121K -> 42,840 MiB/card end
- `cmp-vllm` (vLLM TP2 + DSpark baseline `HC/serve-best.sh`, port 8011):
  - `SMOKE cmp-vllm PASS`
  - `GREEDY_EXACT 8/8` (`dspark-k7` vs `df2-k7`, both M=8 verify)
  - `SETS cmp-vllm: code 184.8 prose 130.38 tok/s (n=18+18, T=1.0, seed=0)`
  - `SETS cmp-vllm-greedy: code 193.87 prose 122.36 tok/s (n=12+12, T=0.0, seed=0)`
  - `bench.py` measured passes (2-4): c1 median `145.09 / 146.04 / 140.58` (med **145.09**), c4 `317.36 / 320.39 / 306.47` (med **317.36**), prefill 4K `8862.3 / 8901.7 / 8685.2` (med **8862.3**), 32K `8528.8 / 8514.9 / 8513.1` (med **8514.9**)
  - Needle `--long 155150`: `prompt_tokens=121188, prefill=6412.3, decode=255.87, retrieval=3/3`
  - `speed2` (3 runs, 3K/25K/79K decode medians): 297.7 / 257.9 / 268.5; prefill medians: 8980.8 / 8653.1 / 7301.1
  - VRAM: 40,352 MiB/card start -> 42,832 MiB/card end
- `cmp-maya` (`serve-maya-best.sh`, 2x single-card resident DSpark replicas `IK2_DRAFT_WIDTH=7` behind `front.py`, port 18050):
  - `SMOKE cmp-maya PASS`
  - `SETS cmp-maya: code 160.26 prose 105.29 tok/s (n=18+18, T=1.0, seed=0)`
  - `bench.py` measured passes (2-4): c1 median `108.25 / 105.19 / 107.56` (med **107.56**), c4 `209.19 / 204.73 / 212.04` (med **209.19**), prefill 4K `2634.8 / 2637.1 / 2639.1` (med **2637.1**), 32K `2971.3 / 2959.2 / 2991.5` (med **2971.3**)
  - Needle `--long 155150`: pass 3 `prompt_tokens=121190, prefill=2451.5, decode=100.21, retrieval=3/3`; pass 4 `prompt_tokens=121190, prefill=2428.2, decode=100.53, retrieval=3/3`
  - VRAM: 23,566 / 23,542 MiB start -> 23,630 / 23,622 MiB at 121K & end
- **Stage 6 Verdict**:
  - `maya-ik2` vs `vLLM TP2 + DSpark`: **NO WIN** (`160.26 < 184.80` code, `105.29 < 130.38` prose).
  - `vLLM TP2 + DFlash2 (k=7)` vs `vLLM TP2 + DSpark`: **WIN** (`203.56 > 184.80` code [+10.2%], `152.81 > 130.38` prose [+17.2%]); overall winner for Stage 7.

## Stage 7 — 5-suite quality on overall winner (`vLLM TP2 + DFlash2`, `df2-k7`) (2026-11-24T22:21Z–22:38Z)
- Target: `inkling-df2-card` (card sampling: `temperature=1.0, top_p=1.0`, no `top_k`/`min_p`, `min_max_tokens=8192`, concurrency 8 via SSH tunnel `18043 -> titan:8011`).
- `SMOKE quality-df2 PASS: canberra=ok, 391=ok, zebra-4417-quartz=ok`
- Results (16 min total, 0 errors, 6 truncated out of 764 items; **5/5 PASS** vs Flash-Next minus 3 floors):
  - `gsm8k`: `{"n": 200, "truncated": 0, "errors": 0, "mean_completion_tokens": 390, "accuracy": 0.955}` -> **95.5%** (floor 92.5, Flash-Next 95.5) **PASS**
  - `mmlu_pro`: `{"n": 140, "truncated": 2, "errors": 0, "mean_completion_tokens": 1061, "accuracy": 0.75}` -> **75.0%** (floor 70.6, Flash-Next 73.6) **PASS**
  - `ifeval`: `{"n": 200, "truncated": 2, "errors": 0, "mean_completion_tokens": 1091, "prompt_level_strict_acc": 0.895, "prompt_level_loose_acc": 0.905, "inst_level_strict_acc": 0.9194630872483222}` -> **89.5%** strict (floor 84.0, Flash-Next 87.0) **PASS**
  - `humaneval`: `{"n": 164, "truncated": 1, "errors": 0, "mean_completion_tokens": 834, "pass@1": 0.9634146341463414}` -> **96.3%** (floor 94.6, Flash-Next 97.6) **PASS**
  - `math500`: `{"n": 60, "truncated": 1, "errors": 0, "mean_completion_tokens": 1167, "accuracy": 0.9833333333333333}` -> **98.3%** (floor 95.3, Flash-Next 98.3) **PASS**
- No reruns required. Closing tunnel and `w34` to restore `titan-hybrid`.

## Stage 8 — Deliverables and final state (2026-11-24T22:39Z–22:45Z)
- `w34` closed: `2026-11-24T22:38:55Z CMD_EXIT 0`, `2026-11-24T22:39:45Z HYBRID_RESTORED (try 1, ~55 s)`.
- Final state verified (`22:42:14Z`): `titan-hybrid` `active`, loaded on titan `:8000` and dev-host `:18008`, only `sfnx` on GPUs (`48172 MiB` × 2), no `*.pid` in `maya/run/`, no `hc/srv.pid`, `MemAvailable: 46029376 kB`, `titan-hybrid` drop-ins untouched (`50-huihui-v2.conf`..`80-m9a.conf`), `maya-inkling-mini` clean at `27daec5`.
- Pulled titan artifacts to `C/titan-out/`, generated `C/RESULTS.md` via `C/mktable.py`, and wrote `/home/user/todo/2026-11-24-ik2-titan/reports/round-1-agy-ik2-titan.md`.

## Round 2 — Review findings 1–7 (2026-11-24T23:27Z–23:40Z)
- Finding 1: Updated `titan/serve-df2.sh` with `FOREGROUND=1` supervised mode + header comment; added `titan/titan-inkling-df2.service` (not installed/started) and `titan/w5-fg.sh`; rsynced to titan (`bash -n` OK).
- Finding 6: Saved `hc/logs/serve-best.log` → `maya/logs/cmp-vllm.log` (`INFO 11-24 22:01:29`, `dspark` k=7 probabilistic verified); corrected `NOTES.md:28`.
- Window `w5` (`2026-11-24T23:28:00Z` `WINDOW_OPEN` → `23:35:34Z` `CMD_EXIT 0` → `23:36:25Z` `HYBRID_RESTORED (try 1, ~55 s)`):
  - `FG_READY=1 after ~50 s; main pid 1248068: /home/user/dev/llm/inkling-2-mini/vllm-venv-df2/bin/python3 -m vllm.entrypoints.cli.main serve /home/user/dev/llm/inkling-`
  - `SMOKE fg-test PASS: canberra=ok, 391=ok, zebra-4417-quartz=ok`
  - Finding 2 (`--long 160000`, 125K needle):
    - Pass 1: `prompt_tokens=125006, ttft_s=19.2, prefill=6522.0, decode=199.87, retrieval=3/3`
    - Pass 2: `prompt_tokens=125006, ttft_s=19.5, prefill=6408.3, decode=188.27, retrieval=3/3`
    - Memory: `42,836 MiB` per card (`runs/nvsmi-long-df2-125k.txt`).
  - Finding 7 (MMLU-Pro r2, `inkling-df2-card-r2`, concurrency 8): `{"n": 140, "truncated": 4, "errors": 0, "mean_completion_tokens": 1203, "accuracy": 0.6928571428571428}` (69.3%); 2-run mean = **72.1%** (+1.5 over 70.6 floor → **PASS**).
  - Clean foreground stop: `W5_DONE_SEEN`, `FG_EXIT rc=0 after 1 s`, `GPU_PIDS_AFTER_STOP [] 1 MiB 1 MiB` (no leftover workers).
- Post-window `:18008` check (`23:39:12Z`): `"value": "loaded"`; rsynced titan → `titan-out/`; updated `mktable.py` for findings 1–7 and regenerated `RESULTS.md`.

## Round 3 — Review findings 1–4 (2026-11-25T00:02Z)
- Copied `review-files/round-2/titan/rv2.out` → `titan-out/logs/rv2.out`.
- Applied `review-files/round-2/for-executor/apply-round3.py` to `mktable.py` and regenerated `RESULTS.md`:
  - `CHECK_OK: 12 replacements would apply to /path/to/inkjet/maya/mktable.py`
  - `APPLIED 12 replacements to /path/to/inkjet/maya/mktable.py`
  - `Wrote /path/to/inkjet/maya/RESULTS.md (37652 bytes)`
  - `MATCHES_EXPECTED` (`_Last updated: 2026-11-25._`)
- Final state verified (`2026-11-25T00:02:20Z`): `titan-hybrid` `active`, loaded on titan `:8000` and dev-host `:18008`, only `sfnx` (`48172 MiB` × 2), no pidfile, `MemAvailable: 46060648 kB`.
