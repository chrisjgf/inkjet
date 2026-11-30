"""Opt-in sm_86 (Ampere) helpers for the Inkling2 MoE layers.

All three flags are opt-in (default off) and no-op when their env var is
not exactly ``"1"``:

- ``INKLING2_HUMMING_SITU=1`` — prepend this package's ``humming_include/``
  to ``humming.jit.compiler.Compiler.include_dirs()`` and salt
  ``cuh_last_update_time()`` with it, so the JIT compiles the fused SiTU
  epilogue header (``inkling_situ_f32``, gate_cap=4.0 / up_cap=25.0, times
  the routing gamma) into a separate cache entry; gates
  :func:`can_use_fused_situ`.
- ``INKLING2_HUMMING_TUNE=1`` — replace Humming's ``get_heuristics_config``
  tile buckets with measured ``titan`` (RTX A6000, sm_86, 84 SMs, 100 KB
  smem) buckets for the NVFP4 and MXFP8 layers.
- ``INKLING2_SM86_CUDA_ROUTE=1`` — route the MoE router through the compiled
  ``inkling2_sm86`` extension ops: ``route_align_tp`` (T <= 8) and
  ``k_group_partials`` + ``select_align_tp`` (9 <= T <= 64).
"""

import glob
import json
import os
from pathlib import Path

import torch
from vllm.platforms import current_platform

from .linear import k_group_partials

__all__ = [
    'humming_tune_enabled',
    'humming_situ_enabled',
    'cuda_route_enabled',
    'experts_fp4_enabled',
    'convert_mxfp8_experts_to_nvfp4',
    'maybe_install_humming_situ_include',
    'can_use_fused_situ',
    'build_sm86_humming_tuning',
    'select_and_align_sm86',
]

# Routing scale scratch/counter buffers, allocated lazily per device and
# reused across visits (the kernels reset the counters to 0 after use).
_ROUTE_SCRATCH: dict = {}


def humming_tune_enabled() -> bool:
    return os.environ.get('INKLING2_HUMMING_TUNE', '0') == '1'


def humming_situ_enabled() -> bool:
    return os.environ.get('INKLING2_HUMMING_SITU', '0') == '1'


def cuda_route_enabled() -> bool:
    return os.environ.get('INKLING2_SM86_CUDA_ROUTE', '0') == '1'


def experts_fp4_enabled() -> bool:
    raw = os.environ.get('INKLING2_EXPERTS_FP4', '0').strip().lower()
    return raw in ('1', 'true', 'yes', 'on', '4')


def convert_mxfp8_experts_to_nvfp4(
    weights: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Convert MXFP8 `(w13, w2)` expert tensors to native NVFP4 on GPU at load time.

    Each input entry is `(weight: fp8_e4m3fn [E, N, K], scale: uint8 [E, N, K//32], None)`.
    Returns `(nv_w: uint8 [E, N, K//2], nv_scale: fp8_e4m3fn [E, N, K//16], global_scale: f32 [E])`
    matching Inkling-2-Mini's native NVFP4 Humming contract (`amax / (6 * 448)`).
    """
    if not _ensure_sm86_ops():
        raise RuntimeError(
            'INKLING2_EXPERTS_FP4=1 requires compiled inkling2_sm86_ops extension'
        )
    out: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for name, (w, s, _) in weights.items():
        w_u8 = w.contiguous().view(torch.uint8)
        s_u8 = s.contiguous().view(torch.uint8)
        nv_w, nv_scale, global_scale = torch.ops.inkling2_sm86.mxfp8_to_nvfp4(w_u8, s_u8)
        out[name] = (nv_w, nv_scale, global_scale)
    return out


def maybe_install_humming_situ_include(patch_inc_dir=None) -> bool:
    """Prepend ``humming_include/`` to Humming's JIT include dirs.

    Returns True when the fused SiTU epilogue header is installed (or was
    already installed by an earlier call), False otherwise. Wraps
    ``Compiler.include_dirs`` and ``Compiler.cuh_last_update_time`` at most
    once; the cache salt guarantees the fused header produces a distinct
    cache key from the stock header.
    """
    if not humming_situ_enabled():
        return False
    if patch_inc_dir is None:
        patch_inc_dir = Path(__file__).resolve().parent / 'humming_include'
    else:
        patch_inc_dir = Path(patch_inc_dir)
    if not (patch_inc_dir / 'humming/epilogue/gmem_writer.cuh').is_file():
        return False
    try:
        import humming.jit.compiler as hjc
    except Exception:
        return False
    comp = hjc.Compiler
    if getattr(comp, '_ingine_situ_installed', False):
        return True

    orig_inc = comp.include_dirs
    orig_mt = comp.cuh_last_update_time

    @staticmethod
    def _patched_inc():
        return [str(patch_inc_dir)] + list(orig_inc())

    @staticmethod
    def _patched_mt():
        data = json.loads(orig_mt())
        for fn in sorted(glob.glob(f'{patch_inc_dir}/**/*.cuh', recursive=True)):
            data[fn] = os.stat(fn).st_mtime
        data['__inkling2_situ_epilogue_v2__'] = 1
        return json.dumps(data, ensure_ascii=False)

    try:
        comp.include_dirs = _patched_inc
        comp.cuh_last_update_time = _patched_mt
        comp._ingine_situ_installed = True
        return True
    except Exception:
        return False


def can_use_fused_situ(
    gate_cap: float,
    up_cap: float,
    weights: torch.Tensor,
    shape_n: int,
) -> bool:
    """True when the w13 fused-SiTU epilogue path is available."""
    if not humming_situ_enabled():
        return False
    installed = False
    try:
        installed = maybe_install_humming_situ_include()
    except Exception:
        installed = False
    if not installed:
        try:
            import humming.jit.compiler as hjc

            installed = bool(getattr(hjc.Compiler, '_ingine_situ_installed', False))
        except Exception:
            installed = False
    if not installed:
        return False
    if current_platform.has_device_capability(90):
        return False
    if abs(gate_cap - 4.0) >= 1e-6 or abs(up_cap - 25.0) >= 1e-6:
        return False
    if weights.dtype != torch.float32:
        return False
    if not weights.is_contiguous():
        return False
    if shape_n % 2 != 0:
        return False
    return True


# (lower, upper, override key) buckets; the override is the
# INKLING2_HUMMING_<W13|W2>_<key> env var. ``S`` covers both low-M buckets
# (BM=8 for valid_rows <= 64); ``B`` covers the decode/verify bucket
# (BM=16); ``M`` covers the 32-row bucket; ``P2K``/``P8K`` the prefill
# buckets (BM=64/128) — block_shape[0] (BM) stays identical between w13 and
# w2 within each valid_rows bucket so HummingExperts.__call__ only needs
# one moe_align per visit.
_BUCKETS = (
    (0, 24, 'S'),
    (24, 64, 'S'),
    (64, 1840, 'B'),
    (1840, 4096, 'M'),
    (4096, 24576, 'P2K'),
    (24576, 1073741824, 'P8K'),
)


def _env_override(name: str, key: str):
    raw = os.environ.get(f'INKLING2_HUMMING_{name.upper()}_{key}')
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def build_sm86_humming_tuning(name, nvfp4, stock_tuning, device):
    """Return `stock_tuning` with sm_86 (titan RTX A6000) tile buckets.

    ``stock_tuning`` is a list of ``(lower, upper, kernel_config)`` triples
    as produced by ``get_heuristics_config``. Every entry is stamped with
    ``use_stream_k=False`` first (stream-K reduces bf16 output with atomics,
    which is nondeterministic); when ``INKLING2_HUMMING_TUNE=1`` and the
    device is not Hopper+, the buckets are rebuilt from the measured
    titan tile configs (per-bucket ``INKLING2_HUMMING_<W13|W2>_<S|B|M|P2K|P8K>``
    JSON overrides are merged in).
    """
    for _, _, kc in stock_tuning:
        kc['use_stream_k'] = False
    if not humming_tune_enabled() or current_platform.has_device_capability(90):
        return stock_tuning

    base_kc = dict(stock_tuning[-1][2])
    base_kc['use_stream_k'] = False
    base_kc['num_sms'] = int(torch.cuda.get_device_properties(device).multi_processor_count)

    w13 = name == 'w13'
    # Cold-L2 titan measurements (2026-11-27), kept BM identical between
    # w13/w2 per valid_rows bucket (BM=8 <= 64, BM=16 <= 1840, BM=32 <= 4096,
    # BM=64 <= 24576, BM=128 beyond) so a single moe_align serves both GEMMs.
    defaults = {
        0: {
            'block_shape': [8, 128, 64],
            'warp_shape': [8, 64, 32],
            'num_stages': 4,
            'num_ctas_per_sm': 4,
        },
        24: {
            'block_shape': [8, 128, 64],
            'warp_shape': [8, 64, 32],
            'num_stages': 3,
            'num_ctas_per_sm': 4,
        },
        64: {
            'block_shape': [16, 128, 64],
            'warp_shape': [16, 64, 32],
            'num_stages': 3,
            'num_ctas_per_sm': 4,
        },
        1840: {
            'block_shape': [32, 128, 64],
            'warp_shape': [32, 64, 32],
            'num_stages': 3,
            'num_ctas_per_sm': 2,
        },
        4096: {
            'block_shape': [64, 128, 64],
            'warp_shape': [64, 64, 32],
            'num_stages': 3,
            'num_ctas_per_sm': 2,
        },
        24576: {
            'block_shape': [128, 256, 64],
            'warp_shape': [64, 64, 64],
            'num_stages': 3 if w13 else 2,
            'num_ctas_per_sm': 1,
        },
    }
    if not nvfp4:
        defaults = {
            0: {
                'block_shape': [8, 128, 128] if w13 else [8, 128, 64],
                'warp_shape': [8, 64, 64] if w13 else [8, 64, 32],
                'num_stages': 3,
                'num_ctas_per_sm': 4,
            },
            24: {
                'block_shape': [8, 64, 128],
                'warp_shape': [8, 32, 64],
                'num_stages': 3,
                'num_ctas_per_sm': 4,
            },
            64: {
                'block_shape': [16, 128, 64],
                'warp_shape': [16, 64, 32],
                'num_stages': 3,
                'num_ctas_per_sm': 4,
            },
            1840: {
                'block_shape': [32, 128, 64],
                'warp_shape': [32, 64, 32],
                'num_stages': 3,
                'num_ctas_per_sm': 2,
            },
            4096: {
                'block_shape': [64, 128, 64],
                'warp_shape': [64, 64, 32],
                'num_stages': 3,
                'num_ctas_per_sm': 2,
            },
            24576: {
                'block_shape': [128, 256, 64],
                'warp_shape': [64, 64, 64],
                'num_stages': 2,
                'num_ctas_per_sm': 1,
            },
        }

    tuning = []
    for lower, upper, key in _BUCKETS:
        default = defaults[lower]
        override = _env_override(name, key)
        kernel_config = {**base_kc, **default, **(override or {})}
        tuning.append((lower, upper, kernel_config))
    return tuning


def _route_scratch(device) -> dict:
    entry = _ROUTE_SCRATCH.get(device)
    if entry is None:
        entry = {
            'g_logits': torch.empty((8 * 128,), dtype=torch.float32, device=device),
            'g_counter': torch.zeros((1,), dtype=torch.int32, device=device),
            'g_counts': torch.zeros((128,), dtype=torch.int32, device=device),
            'g_row_rank': torch.empty((64 * 8,), dtype=torch.int32, device=device),
            'g_done': torch.zeros((1,), dtype=torch.int32, device=device),
        }
        _ROUTE_SCRATCH[device] = entry
    return entry


def _ensure_sm86_ops() -> bool:
    try:
        import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401

        return True
    except Exception:
        return False


def select_and_align_sm86(
    x,
    gate_weight,
    bias,
    topk,
    route_scale,
    expert_bounds,
    num_local_experts,
    block_m,
    is_padding=None,
):
    """Fused TP2/TP1 MoE router + top-8 + block-m align for sm_86.

    Returns ``((ids, weights, src2dst), {block_m: (sorted_ids,
    expert_ids, num_padded)})`` or ``None`` when the extension/inputs are
    unsupported (caller falls back to ``select_experts`` +
    ``moe_align_block_size``).
    """
    if not cuda_route_enabled():
        return None
    if current_platform.has_device_capability(90):
        return None
    if topk != 8:
        return None
    if block_m not in (8, 16):
        return None
    if not (1 <= num_local_experts <= 128):
        return None
    if x.ndim != 2 or x.shape[1] != 2304:
        return None
    if gate_weight.shape != (128, 2304):
        return None
    if bias.shape != (128,):
        return None
    tokens = x.shape[0]
    if not (1 <= tokens <= 64):
        return None
    if x.dtype != torch.bfloat16:
        return None
    if gate_weight.dtype != torch.bfloat16:
        return None
    if bias.dtype != torch.float32:
        return None
    if not _ensure_sm86_ops():
        return None

    x = x if x.is_contiguous() else x.contiguous()
    if is_padding is not None:
        is_padding = is_padding.to(torch.bool).contiguous()

    sc = _route_scratch(x.device)
    if tokens <= 8:
        ids, weights, src2dst, sorted_ids, expert_ids, num_padded = (
            torch.ops.inkling2_sm86.route_align_tp(
                x,
                gate_weight,
                bias,
                expert_bounds,
                is_padding,
                sc['g_logits'],
                sc['g_counter'],
                float(route_scale),
                int(block_m),
                int(num_local_experts),
            )
        )
    else:
        partials = k_group_partials(x, gate_weight)
        if partials.shape[0] not in (1, 3):
            return None
        ids, weights, src2dst, sorted_ids, expert_ids, num_padded = (
            torch.ops.inkling2_sm86.select_align_tp(
                partials,
                bias,
                expert_bounds,
                is_padding,
                sc['g_counts'],
                sc['g_row_rank'],
                sc['g_done'],
                float(route_scale),
                int(block_m),
                int(num_local_experts),
            )
        )
    return (ids, weights, src2dst), {block_m: (sorted_ids, expert_ids, num_padded)}
