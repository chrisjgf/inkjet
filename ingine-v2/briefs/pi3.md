# Brief for pi-3: `sm_86` Attention + Conv-Tail Manager + DFlash2 Fast-Path (`src/attention_sm86_opt.py`, `src/dflash2_opt.py`)

## Goal
Create two clean, self-contained Python modules under `/path/to/inkjet/ingine-v2/src/`:
1. `src/attention_sm86_opt.py` (installed into `vllm/models/inkling2/nvidia/ops/attention_sm86_opt.py`):
   - `INKLING2_ATTN_SM86=1`: bit-exact coalesced `K` load `_rel_attention_kernel`, unmasked interior-split `_rel_attention_local_prefill_kernel` (**with `num_stages=3` so dynamic shared memory fits comfortably inside `sm_86`'s 100 KB limit!**), and FlashInfer HND FAR + Triton NEAR hybrid `rel_attention_full_hybrid_sm86` (**also with `num_stages=3` for `sm_86`!**).
   - `INKLING2_CONV_TAIL=1`: `InklingConvTailManager(DFlashSlidingWindowManager)` adapted to our exact `vllm-0.34.0rc1.dev1149` signatures in `vllm-ref/`.
2. `src/dflash2_opt.py` (installed into `vllm/model_executor/models/dflash2_opt.py`):
   - `INKLING2_DFLASH2_OPT=1`:
     - `eviction_policy="evict_first"` INT8 Triton GEMV for DFlash2 draft projections;
     - Single packed TP2 `tensor_model_parallel_all_gather` in `compute_candidates_opt`;
     - Fused `_dflash2_score_edges_softcap_kernel` (`post_softcap` applied in registers before `tl.store`);
     - Fused `_selector_walk_and_cache_kernel` combining `_selector_walk_kernel` + `_cache_draft_logits_kernel` into a single eager Triton launch in `CandidateSampler.sample`.

## Context Files to Read First
1. `/path/to/inkjet/ingine-v2/SPEC.md`
2. `/path/to/inkjet/ingine-v2/ref-sm80/patches/vllm/models/inkling2/nvidia/ops/attention_sm90.py`
3. `/path/to/inkjet/ingine-v2/ref-sm80/patches/vllm/models/inkling2/nvidia/attention.py` (lines 75–225 and 689–745)
4. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/ops/attention_sm90.py`
5. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/attention.py`
6. `/path/to/inkjet/ingine-v2/vllm-ref/single_type_kv_cache_manager.py` (lines 1260–1550)
7. `/path/to/inkjet/ingine-v2/vllm-ref/kv_cache_coordinator.py` (lines 60–120)
8. `/path/to/inkjet/ingine-v2/vllm-ref/kv_cache_manager.py` (lines 385–440)
9. `/path/to/inkjet/ingine-v2/vllm-src/inkling_nvidia/sconv_swa_attn.py` (lines 195–216)
10. `/path/to/inkjet/ingine-v2/vllm-src/dflash2_gemv_q8.py`
11. `/path/to/inkjet/ingine-v2/vllm-src/qwen3_dflash2.py` (lines 315–540 and 605–700)
12. `/path/to/inkjet/ingine-v2/vllm-ref/dflash2/speculator.py`

## Detailed Requirements

### 1. `src/attention_sm86_opt.py`
- **CRITICAL `sm_86` SHARED MEMORY RULE**: RTX A6000 (`sm_86`) has **101,376 bytes max dynamic shared memory per block** (unlike `sm_80` A100/170HX which has 164 KB). With `BLOCK_M=128, BLOCK_N=32, D=128`, `num_stages=5` exceeds 100 KB and crashes with `OutOfResources`!
  - Therefore, in `_rel_attention_local_prefill_kernel`, `_rel_attention_near_causal_kernel`, and `_rel_attention_near_kernel`, ALWAYS use **`num_stages=3`** (and `num_stages=2` when `BLOCK_N=64` with `BLOCK_M=128`, e.g. `num_stages=2 if _loc_bn64 else 3`) so shared memory stays `<= 80 KB` with zero `OutOfResources` errors!
  - Also replace `current_platform.is_device_capability_family(80)` checks with `not current_platform.has_device_capability(90)` (since in our vLLM version, `is_device_capability_family(80)` may check exact `80` rather than `86`! Checking `current_platform.is_cuda() and not current_platform.has_device_capability(90)` works reliably on `sm_86`!).
- **Functions to export in `src/attention_sm86_opt.py`**:
  1. `attn_sm86_enabled() -> bool`: `os.environ.get("INKLING2_ATTN_SM86", "0") == "1"`
  2. `conv_tail_enabled() -> bool`: `os.environ.get("INKLING2_CONV_TAIL", "0") == "1"`
  3. `rel_attention_sm86(...)`: exact drop-in signature of `ops.attention_sm90.rel_attention(...)`, using coalesced `K` load (`K + kv_ptrs[:, None] + offs_d[None, :]` + `tl.dot(q, tl.trans(k))`, `eviction_policy="evict_first"` on far keys, `V` loaded post-softmax) and `_rel_attention_local_prefill_kernel` (`num_stages=2 if _loc_bn64 else 3`).
  4. `rel_attention_full_hybrid_sm86(...) -> bool`: adapted from `ref-sm80/.../attention_sm90.py:rel_attention_full_hybrid` (with `INKLING2_ATTN_FI_HYBRID` default `"1"` when `attn_sm86_enabled()` is True, `"0"` disables just the FlashInfer hybrid while keeping coalesced `K` + local interior split). Remember `num_stages=3` on both `_rel_attention_near_causal_kernel` and `_rel_attention_near_kernel`! Wrap FlashInfer import/plan/run safely so any unexpected shape falls back (`return False`) cleanly before mutating `out`/`lse`.
  5. `maybe_install_conv_tail_manager() -> bool`:
     - Idempotent (`_CONV_TAIL_INSTALLED` module guard); does nothing and returns `False` unless `conv_tail_enabled()`.
     - Adapts `InklingConvTailManager(DFlashSlidingWindowManager)` to OUR exact `vllm-0.34.0rc1.dev1149` APIs verified in `vllm-ref/`:
       - `from vllm.utils.math_utils import cdiv`
       - `from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager`
       - `from vllm.v1.core.kv_cache_coordinator import replay_boundaries` (NOTE: in our vLLM, `replay_boundaries(request.num_prompt_tokens, num_hash_lookahead_tokens=co.block_pool.num_hash_lookahead_tokens)` takes ONLY 2 args — check `vllm-ref/kv_cache_coordinator.py:62-65`!)
       - In `InklingConvTailManager`:
         - `find_longest_cache_hit = classmethod(SlidingWindowManager.find_longest_cache_hit.__func__)`
         - `reachable_block_mask = classmethod(SlidingWindowManager.reachable_block_mask.__func__)`
         - `_need_blocks(sliding_window: int, block_size: int) -> int`: `cdiv(sliding_window - 1, block_size)` (matching `vllm-ref/single_type_kv_cache_manager.py:1264` & `1304` — NOTE: `cls._contiguous_blocks_for_hit` and `self.use_eagle` do NOT exist in our vLLM version! Check `vllm-ref/single_type_kv_cache_manager.py` carefully!).
         - In `_boundary_blocks(self, request_id: str, lo: int, hi: int) -> list[int]`:
           ```python
           align = self.cache_hit_alignment_tokens or self.block_size
           need = cdiv(self.manager_config.params.sliding_window - 1, self.block_size)
           out: set[int] = set()
           for boundary in self._boundaries.get(request_id, ()):
               end = (boundary // align * align) // self.block_size
               out.update(range(max(end - need, lo), min(end, hi)))
           return sorted(out)
           ```
         - In `max_admission_blocks`: `return n + 3 * cdiv(config.params.sliding_window - 1, block_size)`
         - In `_conv_tail_kv_cache_config(self: InklingConvState, vllm_config: VllmConfig) -> KVCacheLayerConfig`:
           Check how `num_speculative_tokens`, `max_in_flight_steps`, `num_lookahead_tokens` are obtained from `vllm_config`:
           `spec_cfg = vllm_config.speculative_config`
           `num_spec = spec_cfg.num_speculative_tokens if spec_cfg is not None else 0`
           `max_steps = getattr(vllm_config.scheduler_config, "max_num_partial_prefills", 1) if hasattr(vllm_config, "scheduler_config") else 1` (or `getattr(vllm_config, "max_concurrent_batches", 1)`)
           `num_lookahead = getattr(vllm_config, "num_lookahead_tokens", num_spec)` — check `DFlashSlidingWindowManager.Params` in `vllm-ref/single_type_kv_cache_manager.py:1363-1378` (`num_speculative_tokens`, `max_in_flight_steps=2` is safe & tiny: `2 * 2 = 4` blocks!, `num_lookahead_tokens=num_spec`).

### 2. `src/dflash2_opt.py`
- Export `dflash2_opt_enabled() -> bool`: `os.environ.get("INKLING2_DFLASH2_OPT", "0") == "1"`.
- **1. `_gemv_q8_evict_kernel` / `gemv_q8_evict(...)`**:
  - Same contract and `sm_86` tiles as `vllm-src/dflash2_gemv_q8.py:gemv_q8`, PLUS `eviction_policy="evict_first"` on weight `tl.load(W + ...)` so the 100 MB INT8 draft `lm_head` does not evict L2 before target verify!
- **2. `dflash2_score_edges_softcap` (`torch.ops.vllm.dflash2_score_edges_softcap`)**:
  - Registered via `direct_register_custom_op(op_name="dflash2_score_edges_softcap", ...)`.
  - Takes `(predecessor_table, successor_table, candidate_ids, unary_logits, hidden, anchor_token_ids, post_softcap: float)`.
  - Identical to `_dflash2_score_edges_kernel` in `vllm-src/qwen3_dflash2.py:316-371`, EXCEPT when `HAS_SOFTCAP: tl.constexpr` (`post_softcap > 0.0`), before `tl.store`, computes in registers:
    ```python
    val = unary[None, :].to(tl.float32) + edges.to(tl.float32)
    if HAS_SOFTCAP:
        # Exact match to torch.tanh(val / cap) * cap using inline PTX tanh.approx.f32 or tl.extra.cuda.libdevice.tanh
        q = val * inv_cap
        t = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [q], dtype=tl.float32, is_pure=True, pack=1)
        val = t * post_softcap
    ```
    Eliminates the separate `[num_reqs, 7, 64, 64]` `torch.tanh(scores / cap) * cap` kernel launch and HBM round-trip!
- **3. `compute_candidates_opt(model_self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`**:
  - Identical to `DFlash2Qwen3ForCausalLM.compute_candidates` (`vllm-src/qwen3_dflash2.py:666-698`), EXCEPT:
    - Uses `gemv_q8_evict` (via `dflash2_linear_q8` when `dflash2_opt_enabled()`).
    - When `lm_head.tp_size > 1` (`top_k <= 256` and `vocab_size < 2**30`): instead of TWO `tensor_model_parallel_all_gather` calls on `values` (`[M, K]` fp32/bf16) and `ids` (`[M, K]` int64), converts `vals_f32 = values.float()`, packs `packed = torch.cat([vals_f32.view(torch.int32), ids.to(torch.int32)], dim=-1)` (`[M, 2 * K]` `int32`), calls **ONE** `gathered = tensor_model_parallel_all_gather(packed, dim=-1)` (`[M, tp_size * 2 * K]` -> reshaped `[M, tp_size, 2, K]`), unpacks `all_vals = gathered[:, :, 0, :].reshape(m, -1).view(torch.float32)` and `all_ids = gathered[:, :, 1, :].reshape(m, -1).to(torch.int64)`, then `_topk(all_vals, k)` + `all_ids.gather(-1, selected)`! Verify shapes carefully: `tensor_model_parallel_all_gather(packed, dim=-1)` concatenates each rank's `[M, 2*K]` along `dim=-1` -> `[M, tp * 2 * K]`, so `.view(m, lm_head.tp_size, 2, k)` cleanly separates `[vals_rank0, ids_rank0]` and `[vals_rank1, ids_rank1]`!
- **4. `sample_and_cache_opt(sampler_self, candidate_ids, scores, num_reqs, sample_pos, idx_mapping, temperature, seeds, draft_tokens, draft_logits, use_fp64)`**:
  - Replaces the TWO eager Triton launches in `CandidateSampler.sample` (`vllm-ref/dflash2/speculator.py:131-195`) when `draft_logits is not None`:
  - Single Triton kernel `_selector_walk_and_cache_kernel[(num_reqs,)]` that walks `for step in range(num_steps)`:
    - Computes `gumbel_noised_argmax`, writes `realized_scores_ptr` (needed by `_maybe_predict_acceptance`!), writes `tokens_ptr`, AND in the same iteration (`row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)`) loads `old_token_ids` from `cached_candidate_ptr`, stores `-inf` at `logits_base + old_token_ids`, stores `scores` (`fp32`) at `logits_base + candidates`, and stores `candidates` (`int64`) into `cached_candidate_ptr`!
    - Wait: check if two steps in the SAME request walk operate on DIFFERENT rows of `draft_logits`! Look at `vllm-ref/dflash2/speculator.py:106-108`:
      `logits_base = draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1`!!
      Each `step` has its OWN slice `step * draft_logits_stride_1`!! There is ZERO cross-step hazard! Fusing them into `_selector_walk_and_cache_kernel` is 100% exact and eliminates 1 eager Triton launch + 1 HBM round-trip on every single decode step!

## Constraints & Verification
- ONLY create/edit `/path/to/inkjet/ingine-v2/src/attention_sm86_opt.py` and `/path/to/inkjet/ingine-v2/src/dflash2_opt.py`. Do NOT touch any other files.
- Run `python3 -m py_compile` on both files and double-check all imports, tensor shapes, strides, and `sm_86` `num_stages <= 3` bounds.
