# Brief for pi-2: Humming `sm_86` MoE Tile Tuning, Fused SiTU Header, & Router Dispatch (`src/humming_include/...`, `src/moe_sm86_opt.py`)

## Goal
Create two files under `/path/to/inkjet/ingine-v2/src/`:
1. `src/humming_include/humming/epilogue/gmem_writer.cuh` — exact copy of `vllm-ref/gmem_writer.cuh` (`humming_kernels-0.1.20`) with the bit-exact Inkling-2-Mini fused `SiTU` epilogue (`inkling_situ_f32`, `gate_cap=4.0, up_cap=25.0` × routing `gamma`).
2. `src/moe_sm86_opt.py` — installed as `vllm/models/inkling2/nvidia/ops/moe_sm86_opt.py`, providing opt-in helpers for:
   - `INKLING2_HUMMING_SITU=1`: Humming JIT include-dir & cache-key injection + fused SiTU gate checks;
   - `INKLING2_HUMMING_TUNE=1`: empirically measured `titan` RTX A6000 (`sm_86`, 84 SMs, 100 KB smem) Humming tile buckets for NVFP4 and MXFP8;
   - `INKLING2_SM86_CUDA_ROUTE=1`: TP2/TP1 wrapper around `torch.ops.inkling2_sm86.route_align_tp` (`T <= 8`) and `k_group_partials` + `torch.ops.inkling2_sm86.select_align_tp` (`9 <= T <= 64`).

## Context Files to Read First
1. `/path/to/inkjet/ingine-v2/SPEC.md`
2. `/path/to/inkjet/ingine-v2/THEORY.md`
3. `/path/to/inkjet/ingine-v2/vllm-ref/gmem_writer.cuh`
4. `/path/to/inkjet/ingine-v2/vllm-ref/compiler.py`
5. `/path/to/inkjet/ingine-v2/ref-sm80/site/humming_include/humming/epilogue/gmem_writer.cuh`
6. `/path/to/inkjet/ingine-v2/ref-sm80/site/sitecustomize.py` (lines 135–160)
7. `/path/to/inkjet/ingine-v2/ref-sm80/patches/vllm/models/inkling2/nvidia/ops/moe_sm90.py`
8. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/ops/moe_sm90.py`
9. `/path/to/inkjet/ingine-v2/vllm-src/inkling2/nvidia/moe.py`

## Detailed Requirements

### 1. `src/humming_include/humming/epilogue/gmem_writer.cuh`
- Copy `/path/to/inkjet/ingine-v2/ref-sm80/site/humming_include/humming/epilogue/gmem_writer.cuh` (already verified 100% diff-clean against `vllm-ref/gmem_writer.cuh`!).
- Double check `write_legacy`: when `!Ctx::kHasBias && !kUseStreamK && std::is_same<ElementC, BFloat16>::value && ctx.params.bias != nullptr`, it reads `gamma = reinterpret_cast<const float *>(ctx.params.bias)[gmem_row]`, applies `inkling_situ_f32` to the 4 `(gate, up)` bf16 pairs in `int4 val`, packs into `int2 out4` (4 bf16 outputs = half of 8!), and writes to `reinterpret_cast<int2 *>(gmem_ptr_raw)[out_offset]` where `out_offset = gmem_row * ((ProblemShape::N - PadShape::N) / 8) + (col_offset / 8) + gmem_col`.
- Note how `moe_sm90.py` reads `raw`: `raw` has shape `(rows, 2304)` bf16 (`rows * 2304` elements = `rows * 1152` `int2` slots if interpreted linearly, wait — look carefully at `out_offset`!!):
  - `ProblemShape::N - PadShape::N` for `w13` is `2304`.
  - `(ProblemShape::N - PadShape::N) / 8 = 2304 / 8 = 288` `int2`s per row = `1152` bf16 elements per row!!
  - Because `reinterpret_cast<int2 *>(gmem_ptr_raw)` has element size `8 bytes = 4 bf16s`, `gmem_row * 288` `int2`s = `gmem_row * 1152` `bf16`s!!
  - That means all `rows * 1152` activated bf16 outputs are written **contiguously** in the first half of `raw` (`raw.view(-1)[: rows * half_n].view(rows, half_n)` where `half_n = 1152`)! Verify this exact slice matches `ref-sm80/patches/vllm/models/inkling2/nvidia/ops/moe_sm90.py:508-509`!

### 2. `src/moe_sm86_opt.py`
Implement clean, self-contained functions:

1. **Env flag helpers** (read dynamically from `os.environ`):
   - `humming_tune_enabled() -> bool` (`INKLING2_HUMMING_TUNE == "1"`)
   - `humming_situ_enabled() -> bool` (`INKLING2_HUMMING_SITU == "1"`)
   - `cuda_route_enabled() -> bool` (`INKLING2_SM86_CUDA_ROUTE == "1"`)

2. **`maybe_install_humming_situ_include(patch_inc_dir: str | os.PathLike | None = None) -> bool`**:
   - If not `humming_situ_enabled()`, return `False`.
   - Default `patch_inc_dir` is `Path(__file__).resolve().parent / "humming_include"`. If `not (patch_inc_dir / "humming/epilogue/gmem_writer.cuh").is_file()`, return `False`.
   - Import `humming.jit.compiler as hjc`. Guard with `getattr(hjc.Compiler, "_ingine_situ_installed", False)` so it only wraps `include_dirs` and `cuh_last_update_time` ONCE.
   - Prepend `str(patch_inc_dir)` to `orig_include_dirs()`, and add all `**/*.cuh` mtimes under `patch_inc_dir` PLUS `"__inkling2_situ_epilogue_v2__": 1` to the JSON dict returned by `cuh_last_update_time()` so Humming compiles into a separate cache entry without colliding with non-SiTU cached cubins!

3. **`can_use_fused_situ(gate_cap: float, up_cap: float, weights: torch.Tensor, shape_n: int) -> bool`**:
   - Returns True iff `humming_situ_enabled()`, `maybe_install_humming_situ_include()` succeeded (or `_ingine_situ_installed` is True), `not current_platform.has_device_capability(90)`, `abs(gate_cap - 4.0) < 1e-6`, `abs(up_cap - 25.0) < 1e-6`, `weights.dtype == torch.float32`, `weights.is_contiguous()`, and `shape_n % 2 == 0`.

4. **`build_sm86_humming_tuning(name: str, nvfp4: bool, stock_tuning: list, device: torch.device) -> list`**:
   - Always ensure `kc["use_stream_k"] = False` on `stock_tuning` first.
   - If not `humming_tune_enabled()` or `current_platform.has_device_capability(90)`, return `stock_tuning`.
   - Construct `base_kc = dict(stock_tuning[-1][2])`, `base_kc["use_stream_k"] = False`, `base_kc["num_sms"] = int(torch.cuda.get_device_properties(device).multi_processor_count)` (84 on A6000).
   - Use our Cold-L2 `titan` RTX A6000 (`sm_86`, 100 KB smem) measured winners (allowing optional JSON env overrides `INKLING2_HUMMING_<W13|W2>_<S|B|M|P2K|P8K>`):
     - Note: keep `block_shape[0]` (`BM`) identical between `w13` and `w2` within each `valid_rows` bucket (`BM=8` for `valid_rows <= 64`, `BM=16` for `64 < valid_rows <= 1840`, `BM=32` for `1840 < valid_rows <= 4096`, `BM=64` for `4096 < valid_rows <= 24576`, `BM=128` for `> 24576`) so `HummingExperts.__call__` only needs ONE `moe_align` per visit!
     - **`nvfp4 == True` (`w13` and `w2`):**
       - `(0, 24)` (`T <= 6`, `c1` adaptive): `{"block_shape": [8, 128, 64], "warp_shape": [8, 64, 32], "num_stages": 4, "num_ctas_per_sm": 4}` (measured **1.12×** faster on both `w13` and `w2` on `titan`!)
       - `(24, 64)` (`T = 7..16`, `c1` full `M=8` & `c2`): `{"block_shape": [8, 128, 64], "warp_shape": [8, 64, 32], "num_stages": 3, "num_ctas_per_sm": 4}` (measured **1.06–1.08×** faster on both `w13` and `w2` on `titan`!)
       - `(64, 1840)` (`c4`/`c8` decode/verify): `{"block_shape": [16, 128, 64], "warp_shape": [16, 64, 32], "num_stages": 3, "num_ctas_per_sm": 4}`
       - `(1840, 4096)`: `{"block_shape": [32, 128, 64], "warp_shape": [32, 64, 32], "num_stages": 3, "num_ctas_per_sm": 2}`
       - `(4096, 24576)`: `{"block_shape": [64, 128, 64], "warp_shape": [64, 64, 32], "num_stages": 3, "num_ctas_per_sm": 2}`
       - `(24576, 1073741824)`: `{"block_shape": [128, 256, 64], "warp_shape": [64, 64, 64], "num_stages": 3 if name == "w13" else 2, "num_ctas_per_sm": 1}` (note: `stages <= 3` stays safely inside `sm_86`'s 100 KB shared memory!)
     - **`nvfp4 == False` (MXFP8 layers 20–23):**
       - `(0, 24)`: `w13`: `{"block_shape": [8, 128, 128], "warp_shape": [8, 64, 64], "num_stages": 3, "num_ctas_per_sm": 4}`; `w2`: `{"block_shape": [8, 128, 64], "warp_shape": [8, 64, 32], "num_stages": 3, "num_ctas_per_sm": 4}`
       - `(24, 64)`: `{"block_shape": [8, 64, 128], "warp_shape": [8, 32, 64], "num_stages": 3, "num_ctas_per_sm": 4}`
       - `(64, 1840)`: `{"block_shape": [16, 128, 64], "warp_shape": [16, 64, 32], "num_stages": 3, "num_ctas_per_sm": 4}`
       - `(1840, 4096)`: `{"block_shape": [32, 128, 64], "warp_shape": [32, 64, 32], "num_stages": 3, "num_ctas_per_sm": 2}`
       - `(4096, 24576)`: `{"block_shape": [64, 128, 64], "warp_shape": [64, 64, 32], "num_stages": 3, "num_ctas_per_sm": 2}`
       - `(24576, 1073741824)`: `{"block_shape": [128, 256, 64], "warp_shape": [64, 64, 64], "num_stages": 2, "num_ctas_per_sm": 1}`

5. **`select_and_align_sm86(...)`**:
   ```python
   def select_and_align_sm86(
       x: torch.Tensor,
       gate_weight: torch.Tensor,
       bias: torch.Tensor,
       topk: int,
       route_scale: float,
       expert_bounds: torch.Tensor,
       num_local_experts: int,
       block_m: int,
       is_padding: torch.Tensor | None = None,
   ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] | None:
   ```
   - Returns `None` if not `cuda_route_enabled()`, or `current_platform.has_device_capability(90)`, or `topk != 8`, or `block_m not in (8, 16)`, or `not (1 <= num_local_experts <= 128)`, or `x.ndim != 2` or `x.shape[1] != 2304` or `gate_weight.shape != (128, 2304)` or `bias.shape != (128,)` or `not (1 <= x.shape[0] <= 64)` or `x.dtype != torch.bfloat16` or `gate_weight.dtype != torch.bfloat16` or `bias.dtype != torch.float32`.
   - Ensure `_ensure_sm86_ops()` imports `vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops`.
   - Lazily allocate and cache per-`x.device` scratch buffers in a module dict `_ROUTE_SCRATCH[x.device]`:
     - `g_logits = torch.empty((8 * 128,), dtype=torch.float32, device=dev)`
     - `g_counter = torch.zeros((1,), dtype=torch.int32, device=dev)`
     - `g_counts = torch.zeros((128,), dtype=torch.int32, device=dev)`
     - `g_row_rank = torch.empty((64 * 8,), dtype=torch.int32, device=dev)`
     - `g_done = torch.zeros((1,), dtype=torch.int32, device=dev)`
   - Normalize `x = x if x.is_contiguous() else x.contiguous()` and `if is_padding is not None: is_padding = is_padding.to(torch.bool).contiguous()`.
   - If `1 <= tokens <= 8`: call `torch.ops.inkling2_sm86.route_align_tp(x, gate_weight, bias, expert_bounds, is_padding, g_logits, g_counter, float(route_scale), int(block_m), int(num_local_experts))` -> `(ids, weights, src2dst, sorted_ids, expert_ids, num_padded)`.
   - Else (`9 <= tokens <= 64`): call `partials = k_group_partials(x, gate_weight)` (imported from `.linear`), and if `partials.shape[0] in (1, 3)` (or supported by `select_align_tp`), call `torch.ops.inkling2_sm86.select_align_tp(partials, bias, expert_bounds, is_padding, g_counts, g_row_rank, g_done, float(route_scale), int(block_m), int(num_local_experts))`.
   - Return `((ids, weights, src2dst), {block_m: (sorted_ids, expert_ids, num_padded)})`.

## Constraints & Verification
- ONLY create/edit `/path/to/inkjet/ingine-v2/src/humming_include/humming/epilogue/gmem_writer.cuh` and `/path/to/inkjet/ingine-v2/src/moe_sm86_opt.py`. Do NOT touch any other files.
- Run `python3 -m py_compile /path/to/inkjet/ingine-v2/src/moe_sm86_opt.py` and `diff -u` against `vllm-ref/gmem_writer.cuh` to confirm exact accuracy.
