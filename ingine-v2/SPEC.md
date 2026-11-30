# Inkling-2-Mini `sm_86` Round 2 Specification (`ingine-v2`)

Target hardware: `titan` (2× NVIDIA RTX A6000, Ampere `sm_86`, 84 SMs, 100 KB max dynamic smem/SM, TP2, NVLink NV4, CUDA 12.9, PyTorch 2.14+cu130, vLLM `0.34.0rc1.dev1149+g3146a9df4`).
Base directory: `/path/to/inkjet/ingine-v2/`
Isolated target venv on `titan`: `~/dev/llm/inkling-2-mini/vllm-venv-ingine-v2` (`vllm-venv-ingine-opt` untouched on `:8000` for instant rollback).

All `ingine-opt` flags (`INKLING2_TARGET_QUANT`, `INKLING2_TARGET_QUANT_LM_HEAD`, `INKLING2_SM86_CUDA_FUSE`, `INKLING2_SM86_CUDA_BLEND`, `DFLASH2_DRAFT_QUANT`, `DFLASH2_DRAFT_QUANT_LAYERS`, `ADAPTIVE`, `INKLING2_VARLEN_CG`) remain intact and retain their exact semantics.

---

## New Opt-In Environment Flags (all default `"0"` so baseline control matches `ingine-opt` identically)

1. `INKLING2_SM86_CUDA_ROUTE` (`"1"` | `"0"`, default `"0"`):
   - Enables fused C++20/CUDA `sm_86` MoE router + top-8 selection + `moe_align_block_size` (`route_align_tp` for `1 <= T <= 8`, `k_group_partials` + `select_align_tp` for `9 <= T <= 64`) in `ops/moe_sm90.py` (`HummingExperts` / `Inkling2MoE`).
2. `INKLING2_HUMMING_TUNE` (`"1"` | `"0"`, default `"0"`):
   - Overrides Humming's `get_heuristics_config` buckets in `ops/moe_sm90.py` with `titan` `sm_86`-swept tile configs (`num_sms=84`, `BM=8` `[8, 128, 64] s4c4/s3c4` for low-M NVFP4, `[8, 128, 128] / [8, 64, 128] s3c4` for low-M MXFP8, `BM=16` `[16, 128, 64] s3c4` for medium decode/verify, `BM=64/128` for prefill).
3. `INKLING2_HUMMING_SITU` (`"1"` | `"0"`, default `"0"`):
   - Prepends `humming_include/` to `humming.jit.compiler.Compiler.include_dirs` (with distinct `cuh_last_update_time` cache salt) and passes `bias=weights` (`gamma` per routed row) to `w13` `humming_forward`, fusing `inkling_situ_f32` (`gate_cap=4.0, up_cap=25.0`) into `w13`'s epilogue and skipping `_swiglu_kernel`.
4. `INKLING2_DFLASH2_OPT` (`"1"` | `"0"`, default `"0"`):
   - Enables native compiled `torch.ops._C.silu_and_mul` on `sm_86` in DFlash2's 5 MLPs;
   - Enables `eviction_policy="evict_first"` on `dflash2_gemv_q8.py` weight loads (draft `lm_head` + draft layers);
   - Packs `(values, ids)` into a single TP2 `tensor_model_parallel_all_gather` in `DFlash2Qwen3ForCausalLM.compute_candidates`;
   - Fuses `post_softcap` (`tanh(scores / cap) * cap`) into `_dflash2_score_edges_kernel`;
   - Fuses eager `_selector_walk_kernel` + `_cache_draft_logits_kernel` into a single Triton launch in `CandidateSampler.sample`.
5. `INKLING2_ATTN_SM86` (`"1"` | `"0"`, default `"0"`):
   - Replaces `_rel_attention_kernel` with bit-exact coalesced `K` loads (`tl.dot(q, tl.trans(k))` + `evict_first` on far keys + post-softmax `V` load), unmasked interior-block split `_rel_attention_local_prefill_kernel` (`num_stages=3` for `sm_86` 100 KB smem), and (unless `INKLING2_ATTN_FI_HYBRID == "0"`) FlashInfer HND FAR + Triton NEAR hybrid (`num_stages=3`) for global prefill layers.
6. `INKLING2_CONV_TAIL` (`"1"` | `"0"`, default `"0"`):
   - Installs `InklingConvTailManager(DFlashSlidingWindowManager)` on `InklingConvState` + `KVCacheManager.allocate_slots` boundary tracking, and skips writes to null block `0` (`slot < cache_N`) in `conv_mix_sm86.cu` and `ops/sconv.py`.

---

## C++20 / CUDA `TORCH_LIBRARY(inkling2_sm86, m)` Additions (`src/csrc/`)

Added alongside the existing 5 ops (`conv_mix`, `attn_res`, `pair_rms_norm`, `blend_rms_norm`, `up_blend_rms`):

```cpp
// Header declarations in src/csrc/ops_sm86.h:
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
route_align_tp_cuda(
    const torch::Tensor& x,              // [T, 2304] bf16, 1 <= T <= 8
    const torch::Tensor& gate_weight,    // [128, 2304] bf16
    const torch::Tensor& bias,           // [128] fp32
    const torch::Tensor& expert_bounds,  // [2] int32: [e_start, e_end), e_end - e_start <= 128
    const std::optional<torch::Tensor>& is_padding, // [T] bool or nullopt
    torch::Tensor& g_logits,             // [>= T * 128] fp32 scratch
    torch::Tensor& g_counter,            // [1] int32 zero-initialized counter (reset to 0 by last CTA)
    double route_scale,
    int64_t block_size);                 // 8 or 16

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
select_align_tp_cuda(
    const torch::Tensor& partials,       // [G, T, 128] fp32, G in {1, 3}, 1 <= T <= 64
    const torch::Tensor& bias,           // [128] fp32
    const torch::Tensor& expert_bounds,  // [2] int32: [e_start, e_end), e_end - e_start <= 128
    const std::optional<torch::Tensor>& is_padding, // [T] bool or nullopt
    torch::Tensor& g_counts,             // [>= 128] int32 zero-initialized scratch (reset to 0 by last CTA)
    torch::Tensor& g_row_rank,           // [>= T * 8] int32 scratch
    torch::Tensor& g_done,               // [1] int32 zero-initialized counter (reset to 0 by last CTA)
    double route_scale,
    int64_t block_size);                 // 8 or 16
```

`TORCH_LIBRARY(inkling2_sm86, m)` schemas:
```cpp
m.def(
    "route_align_tp(Tensor x, Tensor gate_weight, Tensor bias, Tensor expert_bounds, "
    "Tensor? is_padding, Tensor(a!) g_logits, Tensor(b!) g_counter, "
    "float route_scale, int block_size) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
m.def(
    "select_align_tp(Tensor partials, Tensor bias, Tensor expert_bounds, "
    "Tensor? is_padding, Tensor(a!) g_counts, Tensor(b!) g_row_rank, Tensor(c!) g_done, "
    "float route_scale, int block_size) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
```

Output tuple `(ids, weights, src2dst, sorted_ids, expert_ids, num_padded)`:
- `ids`: `[T, 8]` `int32` (`local_id = global_id - e_start` if `!pad && global_id >= e_start && global_id < e_end`, else `-1`)
- `weights`: `[T * 8]` `fp32` (exact log-softmax over all 8 globally selected logits × `route_scale`)
- `src2dst`: `[T * 8]` `int32` (`row` if `ids[row] >= 0`, else `-1`)
- `sorted_ids`: `[max_pad]` `int32` (padded with `numel = T * 8`, where `max_pad = min(numel * bm, numel + num_local * (bm - 1))` when `numel < num_local` else `numel + num_local * (bm - 1)`, matching `moe_align_block_size` upper bound)
- `expert_ids`: `[cdiv(max_pad, bm)]` `int32` (local expert id `0 .. num_local - 1` for each active `bm`-row block)
- `num_padded`: `[1]` `int32` (`total_blocks * bm`)

 Note for `Meta` impl: `expert_bounds` is on device during `torch.compile` fake-tensor tracing, so `num_local` CANNOT be read from `expert_bounds.item()`! Therefore, either pass `int num_local_experts` as an explicit `int64_t` scalar argument:
`route_align_tp(..., float route_scale, int block_size, int num_local_experts)`
`select_align_tp(..., float route_scale, int block_size, int num_local_experts)`
YES! Passing `int num_local_experts` (`self.num_experts`, e.g. `64` on TP2 or `128` on TP1) as an explicit `int` argument lets `Meta` compute exact static output shapes `(max_pad, max_mb)` without reading device tensor `expert_bounds`!
