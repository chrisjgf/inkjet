# Brief for pi-4: Idempotent `ingine-v2/patches/apply_patches.py` & Kernel Test/Microbench Suite (`tests/test_v2_kernels.py`)

## Goal
Create two files in `/path/to/inkjet/ingine-v2/`:
1. `patches/apply_patches.py` — clean, idempotent patcher (modeled directly on `/path/to/inkjet/ingine-opt/patches/apply_patches.py`) that installs all `ingine-opt` (`#1`, `#2`) AND `ingine-v2` (`V2-1..V2-5`) modules, `.so` extension, `humming_include/` header, and `.orig.ingine`-backed Python patches into `--site-packages`, with `--verify-only` and `--revert`.
2. `tests/test_v2_kernels.py` — comprehensive runnable test + CUDA-graph microbenchmark script (`python3 tests/test_v2_kernels.py [--bench]`) verifying correctness, bit/numerical equivalence, CUDA Graph capture/replay, and µs speedups for every new `ingine-v2` kernel and module on `titan` (`sm_86`).

## Context Files to Read First
1. `/path/to/inkjet/ingine-v2/SPEC.md`
2. `/path/to/inkjet/ingine-v2/briefs/pi1.md`
3. `/path/to/inkjet/ingine-v2/briefs/pi2.md`
4. `/path/to/inkjet/ingine-v2/briefs/pi3.md`
5. `/path/to/inkjet/ingine-opt/patches/apply_patches.py`
6. `/path/to/inkjet/ingine-v2/tests/test_kernels.py`
7. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/moe.py`
8. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/ops/moe_sm90.py`
9. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/ops/sconv.py`
10. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/attention.py`
11. `/path/to/inkjet/ingine-v2/vllm-src/dflash2_gemv_q8.py`
12. `/path/to/inkjet/ingine-v2/vllm-src/qwen3_dflash2.py`
13. `/path/to/inkjet/ingine-v2/vllm-ref/dflash2/speculator.py`

## Detailed Requirements

### 1. `patches/apply_patches.py`
- **CRITICAL**: On `titan`, `vllm-venv-ingine-v2` was cloned from `vllm-venv-ingine-opt`, so the 5 previously patched files (`attention.py`, `model.py`, `loop.py`, `ops/conv_mix.py`, `ops/attn_res.py`) ALREADY have `<file>.orig.ingine` backups in `site-packages`! Always back up `<file>` to `<file>.orig.ingine` ONLY `if not backup.exists():`, and ALWAYS read `base_text = backup.read_text()` from `<file>.orig.ingine`! That way patching works identically whether `--site-packages` is a fresh `df2-opt` venv OR a cloned `ingine-opt` venv!
- Artifacts to copy from `src/`:
  - `src/target_gemv_q8.py` -> `vllm/models/inkling2/nvidia/ops/target_gemv_q8.py`
  - `src/moe_sm86_opt.py` -> `vllm/models/inkling2/nvidia/ops/moe_sm86_opt.py`
  - `src/attention_sm86_opt.py` -> `vllm/models/inkling2/nvidia/ops/attention_sm86_opt.py`
  - `src/humming_include/` -> `vllm/models/inkling2/nvidia/ops/humming_include/` (`shutil.copytree(..., dirs_exist_ok=True)`)
  - `src/dflash2_opt.py` -> `vllm/model_executor/models/dflash2_opt.py`
  - `inkling2_sm86_ops*.so` -> `vllm/models/inkling2/nvidia/ops/`
- Files to patch cleanly from their `.orig.ingine` base (keep ALL 5 `ingine-opt` patches intact, plus add the `ingine-v2` opt-in hooks!):
  1. `vllm/models/inkling2/nvidia/attention.py`:
     - Keep all `ingine-opt` `target_gemv_q8` patches!
     - Call `maybe_install_conv_tail_manager()` at import/init time when `conv_tail_enabled()` (`from .ops.attention_sm86_opt import attn_sm86_enabled, maybe_install_conv_tail_manager, rel_attention_full_hybrid_sm86, rel_attention_sm86`). Call `maybe_install_conv_tail_manager()` both at module import AND inside `Inkling2Attention.__init__` (idempotent!) so even if `INKLING2_CONV_TAIL=1` is set before model load, `InklingConvState.get_kv_cache_config` and `KVCacheManager.allocate_slots` are patched!
     - In `Inkling2Attention._fa4_attention`: when `not use_sm100_kernels()` and `attn_sm86_enabled()`:
       - First, if `not self.is_local`, try `rel_attention_full_hybrid_sm86(q[:nt], kv_cache, key_cache, value_cache, out[:nt], lse[:, :nt], rel_logits, md=md, num_decodes=num_decodes, block_table=md.block_table[num_decodes:], cache_seqlens=md.seq_lens[num_decodes:], cu_seqlens_q=cu_seqlens_q, q_lens_cpu=md.query_lens_cpu[num_decodes:], seq_lens_cpu=md.seq_lens_cpu[num_decodes:], max_query_len=md.max_query_len, softmax_scale=self.scaling)`. If it returns `True`, do `out[nt:].zero_(); lse[:, nt:].zero_(); return`.
       - Otherwise call `rel_attention_sm86(...)` with the exact same arguments as `rel_attention(...)`!
  2. `vllm/models/inkling2/nvidia/ops/attention.py`:
     - Check how `rel_decode_attention` calls `rel_attention` in `vllm-src/inkling2/nvidia/ops/attention.py`! When `attn_sm86_enabled()`, route `rel_decode_attention`'s call(s) to `rel_attention_sm86` instead of `rel_attention` so decode & 125K needle decode ALSO get the bit-exact coalesced `K` load!
  3. `vllm/models/inkling2/nvidia/ops/sconv.py`:
     - In `_conv` (around `tl.store(dst, cur, mask=...)`): pass a constexpr or flag or check `INKLING2_CONV_TAIL=1` so when `INKLING2_CONV_TAIL == "1"`, `tl.store` masks out `slot < N` (`mask=tc_mask & (valid & (slot >= N))[:, None]`), keeping `attention_prologue`'s `K`/`V` short-convs from hammering null block 0 during prefill!
  4. `vllm/models/inkling2/nvidia/model.py`, `loop.py`, `ops/conv_mix.py`, `ops/attn_res.py`:
     - Identical to `ingine-opt/patches/apply_patches.py`!
  5. `vllm/models/inkling2/nvidia/moe.py` & `vllm/models/inkling2/nvidia/ops/moe_sm90.py`:
     - In `ops/moe_sm90.py`:
       - Import `build_sm86_humming_tuning, can_use_fused_situ, maybe_install_humming_situ_include, select_and_align_sm86` from `.moe_sm86_opt`.
       - In `HummingExperts.__init__`: call `maybe_install_humming_situ_include()` BEFORE `prepare_and_transform_humming_tensors` / `get_heuristics_config`, and pass `tuning` through `tuning = build_sm86_humming_tuning(name, nvfp4, tuning, weight.device)`.
       - In `HummingExperts._gemm`: accept optional `bias: torch.Tensor | None = None` and pass `bias=bias` to `humming_forward(...)`.
       - In `HummingExperts.__call__`: accept optional `pre_aligned: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None`. Reuse `pre_aligned[size]` when present so `moe_align_block_size` is skipped! And when `can_use_fused_situ(gate_cap, up_cap, weights, self.configs["w13"].shape_n)` is True, call `raw = self._gemm("w13", x, rows, alignments[block_m["w13"]], topk, valid_rows, bias=weights)` and slice `half_n = self.configs["w13"].shape_n // 2; activated = raw.view(-1)[: rows * half_n].view(rows, half_n)` instead of `swiglu(...)`!
     - In `moe.py`:
       - In `Inkling2MoE.forward` (around lines 385–395, the `if not (experts.sm100 or experts.sm120):` branch) and `Inkling2Experts.forward`:
         When `experts.humming is not None`: compute `valid_rows = -(-x.shape[0] * gate.topk * experts.num_experts // (experts.num_experts * experts.ep_size))`, check `bm_w13 = experts.humming._block_m("w13", valid_rows)` and `bm_w2 = experts.humming._block_m("w2", valid_rows)`. If `bm_w13 == bm_w2`: try `res = select_and_align_sm86(x, gate.weight, gate.bias, gate.topk, gate.route_scale, experts.expert_bounds, experts.num_experts, bm_w13, is_padding)`. If `res is not None`, unpack `(selected, pre_aligned) = res` and pass `pre_aligned` through `experts(..., pre_aligned=pre_aligned)` -> `self.humming(..., pre_aligned=pre_aligned)`! Otherwise fall back to existing `select_experts(...)`!
  6. `vllm/model_executor/models/dflash2_gemv_q8.py`, `vllm/model_executor/models/qwen3_dflash2.py`, and `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`:
     - In `dflash2_gemv_q8.py`: when `os.environ.get("INKLING2_DFLASH2_OPT", "0") == "1"`, pass `EVICT_FIRST=True` (`eviction_policy="evict_first"` on weight `tl.load`).
     - In `qwen3_dflash2.py`:
       - In `DFlash2Qwen3ForCausalLM.__init__`: only override `act_fn._forward_method = act_fn.forward_native` when `os.environ.get("INKLING2_DFLASH2_OPT", "0") != "1"`!
       - In `CandidateSelector.forward`: when `dflash2_opt_enabled()` and `candidate_ids.is_cuda`: call `dflash2_score_edges_softcap(..., float(self.post_softcap or 0.0))` and return directly without the extra `torch.tanh` launch!
       - In `DFlash2Qwen3ForCausalLM.compute_candidates`: when `dflash2_opt_enabled()`, delegate to `compute_candidates_opt(self, hidden_states)`!
     - In `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`:
       - In `CandidateSampler.sample`: when `os.environ.get("INKLING2_DFLASH2_OPT", "0") == "1"` and `draft_logits is not None`, delegate to `sample_and_cache_opt(self, ...)` from `vllm.model_executor.models.dflash2_opt`!
- Support `--verify-only`: copies `vllm-src/inkling2/nvidia` + `vllm-src/dflash2_gemv_q8.py` + `vllm-src/qwen3_dflash2.py` + `vllm-ref/dflash2/speculator.py` into a tempdir matching `site-packages/vllm/...`, applies all patches twice (checking idempotency), runs `py_compile` on every touched file, and runs `--revert` (checking byte-for-byte restoration!).

### 2. `tests/test_v2_kernels.py`
Write a self-contained test & `--bench` script (usable on `titan` inside `vllm-venv-ingine-v2/bin/python3`) covering:
1. **`route_align_tp` (`T in [1, 5, 7, 8]`, `BM in [8, 16]`)** vs `select_experts` + `moe_align_block_size`:
   - Test TP2 rank 0 (`expert_bounds=[0, 64]`, `num_local=64`), TP2 rank 1 (`[64, 128]`, `num_local=64`), and TP1 (`[0, 128]`, `num_local=128`), plus `is_padding` with True rows!
   - Assert exact match on `ids`, `src2dst`, `num_padded`, `expert_ids[:num_blocks]`, `sorted_ids[:num_padded]` (deterministic row order!), and `torch.allclose(weights, ref_weights, atol=1e-5, rtol=1e-5)`.
   - Test `torch.cuda.CUDAGraph` capture + 10× replay (verifying `g_counter` resets to `0` every replay!).
2. **`select_align_tp` (`T in [12, 24, 32, 64]`, `BM in [8, 16]`)** vs `k_group_partials` + `select_experts` + `moe_align_block_size` (including CUDA Graph capture + 10× replay, verifying `g_done` resets cleanly!).
3. **`conv_mix` with `INKLING2_CONV_TAIL=1` vs `0`**:
   - Verify `slot < cache_N` (block 0) is NOT written when `INKLING2_CONV_TAIL=1`, while `slot >= cache_N` IS written and outputs match bit-for-bit! Restore `INKLING2_CONV_TAIL=0` after test.
4. **Humming `sm_86` tuning + Fused `SiTU` epilogue**:
   - Build a small `HummingExperts` (`E=8`, `w13=(2304, 2304)`, `w2=(2304, 1152)`, both `nvfp4=True` and `nvfp4=False`) and verify `INKLING2_HUMMING_TUNE=1 INKLING2_HUMMING_SITU=1` matches stock `HummingExperts` (`max_diff` / cosine similarity `> 0.9999`) at `T in [1, 5, 8, 24]` + CUDA Graph replay!
5. **`attention_sm86_opt`**:
   - Verify `rel_attention_sm86` coalesced-K decode (`MODE_GATED` & `MODE_PARTIAL`) and local/global prefill (`MODE_OUT_LSE`, `T=256` and `T=2048` with `past=2048` so FlashInfer FAR + Triton NEAR hybrid runs!) match reference `ops.attention_sm90.rel_attention` (`max_diff < 2e-3`, cosine sim `> 0.9999`, zero `OutOfResources` on `sm_86`!).
6. **`dflash2_opt`**:
   - Verify `dflash2_score_edges_softcap` (`post_softcap=30.0` and `0.0`) matches `_score_edges_reference` + `torch.tanh`.
   - Verify `_selector_walk_and_cache_kernel` (`sample_and_cache_opt`) produces bit-identical `draft_tokens`, `realized_scores`, `cached_candidate_ids`, and `draft_logits.values` vs reference `CandidateSampler.sample` across 3 sequential steps (testing old-candidate `-inf` clearing!).
7. **`--bench` mode**: prints a clean markdown table of CUDA-graph µs latencies & per-step ms savings on `titan` `sm_86`.

## Constraints & Verification
- ONLY create/edit `/path/to/inkjet/ingine-v2/patches/apply_patches.py` and `/path/to/inkjet/ingine-v2/tests/test_v2_kernels.py`. Do NOT touch `src/` or `vllm-src/`.
- Run `python3 /path/to/inkjet/ingine-v2/patches/apply_patches.py --verify-only` (it has `allow_missing_artifacts=True` so it works even before `src/` finishes!) and `python3 -m py_compile /path/to/inkjet/ingine-v2/tests/test_v2_kernels.py` to verify everything passes!
