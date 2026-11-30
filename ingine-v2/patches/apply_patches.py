#!/usr/bin/env python3
"""Clean, idempotent patcher for Inkling-2-Mini sm_86 optimizations (ingine-v2).

Installs all Round 1 (`ingine-opt`) and Round 2 (`ingine-v2`) modules, headers,
and the compiled `inkling2_sm86_ops*.so` extension into an isolated vLLM venv's
`site-packages/`, backs up each modified `.py` file to `<file>.orig.ingine` once,
and applies clean opt-in patches from the `.orig.ingine` base.

Every new Round 2 behavior defaults to OFF (`0`), so a patched `vllm-venv-ingine-v2`
with default Round 1 env vars runs identically to `vllm-venv-ingine-opt`.

Usage:
  python3 patches/apply_patches.py --site-packages /path/to/venv/lib/python3.12/site-packages
  python3 patches/apply_patches.py --verify-only
  python3 patches/apply_patches.py --site-packages /path/to/site-packages --revert
"""

from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

INGINE_V2_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = INGINE_V2_DIR / "src"
VLLM_SRC_DIR = INGINE_V2_DIR / "vllm-src"
VLLM_REF_DIR = INGINE_V2_DIR / "vllm-ref"
BACKUP_SUFFIX = ".orig.ingine"


def _replace_once(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"[{label}] expected anchor to match exactly once, got {count}"
        )
    return text.replace(old, new, 1)


# ---------------------------------------------------------------------------
# Per-file patch definitions (applied cleanly on top of .orig.ingine)
# ---------------------------------------------------------------------------


def patch_attention_py(src: str) -> str:
    out = _replace_once(
        src,
        "from .ops.attention_sm90 import MODE_OUT_LSE, rel_attention\n"
        "from .ops.linear import linear\n"
        "from .ops.ll_gemm_sm120 import qkv_bmm, use_qkv_bmm\n"
        "from .ops.sconv import attention_prologue, shift_rel_proj\n",
        "from .ops.attention_sm86_opt import (\n"
        "    attn_sm86_enabled,\n"
        "    maybe_install_conv_tail_manager,\n"
        "    rel_attention_full_hybrid_sm86,\n"
        "    rel_attention_sm86,\n"
        ")\n"
        "from .ops.attention_sm90 import MODE_OUT_LSE, rel_attention\n"
        "from .ops.linear import linear\n"
        "from .ops.ll_gemm_sm120 import qkv_bmm, use_qkv_bmm\n"
        "from .ops.sconv import attention_prologue, shift_rel_proj\n"
        "from .ops.target_gemv_q8 import (\n"
        "    quantize_target_int8,\n"
        "    target_quant_enabled,\n"
        "    target_quant_max_m,\n"
        ")\n"
        "\n"
        "maybe_install_conv_tail_manager()\n",
        label="attention.py:imports",
    )

    out = _replace_once(
        out,
        "    def process_weights_after_loading(self) -> None:\n"
        "        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)\n",
        "    def process_weights_after_loading(self) -> None:\n"
        "        maybe_install_conv_tail_manager()\n"
        "        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)\n"
        "        if target_quant_enabled():\n"
        "            q, s = quantize_target_int8(self.qkvr.weight)\n"
        '            self.register_buffer("qkvr_q_int8", q, persistent=False)\n'
        '            self.register_buffer("qkvr_q_scale", s, persistent=False)\n'
        "            q, s = quantize_target_int8(self.wo_ud.weight)\n"
        '            self.register_buffer("wo_ud_q_int8", q, persistent=False)\n'
        '            self.register_buffer("wo_ud_q_scale", s, persistent=False)\n',
        label="attention.py:process_weights_after_loading",
    )

    out = _replace_once(
        out,
        "        weight = self.qkvr.weight\n"
        "        if x_k is x_q and x_v is x_q:\n"
        "            projected = linear(x_q, weight)\n"
        "            add_linear_lora(self.qkvr, projected, x_q, range(6))\n"
        "            return list(projected.split(self.split_sizes, dim=-1)[:6])\n"
        "        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]\n"
        "        k_end = q_side + kv_size\n"
        "        if use_qkv_bmm(x_q, x_k, x_v, weight):\n",
        "        weight = self.qkvr.weight\n"
        '        use_q8 = hasattr(self, "qkvr_q_int8") and not hasattr(\n'
        '            self.qkvr, "lora_a_stacked"\n'
        "        )\n"
        "        if x_k is x_q and x_v is x_q:\n"
        "            if use_q8:\n"
        "                projected = torch.ops.vllm.inkling2_target_linear_q8(\n"
        "                    x_q, weight, self.qkvr_q_int8, self.qkvr_q_scale, None, False\n"
        "                )\n"
        "            else:\n"
        "                projected = linear(x_q, weight)\n"
        "            add_linear_lora(self.qkvr, projected, x_q, range(6))\n"
        "            return list(projected.split(self.split_sizes, dim=-1)[:6])\n"
        "        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]\n"
        "        k_end = q_side + kv_size\n"
        "        if use_q8 and 0 < x_q.shape[0] <= target_quant_max_m():\n"
        "            projected = torch.ops.vllm.inkling2_target_qkv_bmm_q8(\n"
        "                x_q,\n"
        "                x_k,\n"
        "                x_v,\n"
        "                weight,\n"
        "                self.qkvr_q_int8,\n"
        "                self.qkvr_q_scale,\n"
        "                q_side,\n"
        "                k_end,\n"
        "            )\n"
        "            splits = projected.split(self.split_sizes, dim=-1)\n"
        "            add_linear_lora(self.qkvr, projected, x_q, range(4))\n"
        "            add_linear_lora(self.qkvr, splits[4], x_k, [4])\n"
        "            add_linear_lora(self.qkvr, splits[5], x_v, [5])\n"
        "            return list(splits[:6])\n"
        "        if use_qkv_bmm(x_q, x_k, x_v, weight):\n",
        label="attention.py:_project",
    )

    out = _replace_once(
        out,
        "        out = linear(output, self.wo_ud.weight, out)\n"
        "        add_linear_lora(self.wo_ud, out, output)\n"
        "        return out\n",
        "        if (\n"
        "            out is None\n"
        '            and hasattr(self, "wo_ud_q_int8")\n'
        '            and not hasattr(self.wo_ud, "lora_a_stacked")\n'
        "        ):\n"
        "            out = torch.ops.vllm.inkling2_target_linear_q8(\n"
        "                output,\n"
        "                self.wo_ud.weight,\n"
        "                self.wo_ud_q_int8,\n"
        "                self.wo_ud_q_scale,\n"
        "                None,\n"
        "                False,\n"
        "            )\n"
        "        else:\n"
        "            out = linear(output, self.wo_ud.weight, out)\n"
        "        add_linear_lora(self.wo_ud, out, output)\n"
        "        return out\n",
        label="attention.py:forward:wo_ud",
    )

    out = _replace_once(
        out,
        "        if not use_sm100_kernels():\n"
        "            rel_attention(\n"
        "                q[:nt],\n"
        "                key_cache,\n"
        "                value_cache,\n"
        "                out,\n"
        "                lse,\n"
        "                rel_logits,\n"
        "                block_table=md.block_table[num_decodes:],\n"
        "                cache_seqlens=md.seq_lens[num_decodes:],\n"
        "                cu_seqlens_q=cu_seqlens_q,\n"
        "                max_query_len=md.max_query_len,\n"
        "                softmax_scale=self.scaling,\n"
        "                window=self.sliding_window if self.is_local else 0,\n"
        "                num_splits=1,\n"
        "                mode=MODE_OUT_LSE,\n"
        "            )\n"
        "            out[nt:].zero_()\n"
        "            lse[:, nt:].zero_()\n"
        "            return\n",
        "        if not use_sm100_kernels():\n"
        "            if attn_sm86_enabled():\n"
        "                if not self.is_local and rel_attention_full_hybrid_sm86(\n"
        "                    q[:nt],\n"
        "                    kv_cache,\n"
        "                    key_cache,\n"
        "                    value_cache,\n"
        "                    out[:nt],\n"
        "                    lse[:, :nt],\n"
        "                    rel_logits,\n"
        "                    md=md,\n"
        "                    num_decodes=num_decodes,\n"
        "                    block_table=md.block_table[num_decodes:],\n"
        "                    cache_seqlens=md.seq_lens[num_decodes:],\n"
        "                    cu_seqlens_q=cu_seqlens_q,\n"
        "                    q_lens_cpu=md.query_lens_cpu[num_decodes:],\n"
        "                    seq_lens_cpu=md.seq_lens_cpu[num_decodes:],\n"
        "                    max_query_len=md.max_query_len,\n"
        "                    softmax_scale=self.scaling,\n"
        "                ):\n"
        "                    out[nt:].zero_()\n"
        "                    lse[:, nt:].zero_()\n"
        "                    return\n"
        "                rel_attention_sm86(\n"
        "                    q[:nt],\n"
        "                    key_cache,\n"
        "                    value_cache,\n"
        "                    out,\n"
        "                    lse,\n"
        "                    rel_logits,\n"
        "                    block_table=md.block_table[num_decodes:],\n"
        "                    cache_seqlens=md.seq_lens[num_decodes:],\n"
        "                    cu_seqlens_q=cu_seqlens_q,\n"
        "                    max_query_len=md.max_query_len,\n"
        "                    softmax_scale=self.scaling,\n"
        "                    window=self.sliding_window if self.is_local else 0,\n"
        "                    num_splits=1,\n"
        "                    mode=MODE_OUT_LSE,\n"
        "                )\n"
        "                out[nt:].zero_()\n"
        "                lse[:, nt:].zero_()\n"
        "                return\n"
        "            rel_attention(\n"
        "                q[:nt],\n"
        "                key_cache,\n"
        "                value_cache,\n"
        "                out,\n"
        "                lse,\n"
        "                rel_logits,\n"
        "                block_table=md.block_table[num_decodes:],\n"
        "                cache_seqlens=md.seq_lens[num_decodes:],\n"
        "                cu_seqlens_q=cu_seqlens_q,\n"
        "                max_query_len=md.max_query_len,\n"
        "                softmax_scale=self.scaling,\n"
        "                window=self.sliding_window if self.is_local else 0,\n"
        "                num_splits=1,\n"
        "                mode=MODE_OUT_LSE,\n"
        "            )\n"
        "            out[nt:].zero_()\n"
        "            lse[:, nt:].zero_()\n"
        "            return\n",
        label="attention.py:_fa4_attention",
    )
    return out


def patch_ops_attention_py(src: str) -> str:
    out = _replace_once(
        src,
        "from . import use_sm100_kernels\n"
        "from .attention_sm90 import MODE_GATED, MODE_PARTIAL, rel_attention\n",
        "from . import use_sm100_kernels\n"
        "from .attention_sm86_opt import attn_sm86_enabled, rel_attention_sm86\n"
        "from .attention_sm90 import MODE_GATED, MODE_PARTIAL, rel_attention\n",
        label="ops/attention.py:imports",
    )
    out = _replace_once(
        out,
        "    else:\n"
        "        rel_attention(\n",
        "    else:\n"
        "        _rel_fn = rel_attention_sm86 if attn_sm86_enabled() else rel_attention\n"
        "        _rel_fn(\n",
        label="ops/attention.py:_decode_attention",
    )
    return out


def patch_ops_sconv_py(src: str) -> str:
    out = _replace_once(
        src,
        "import torch\n\n"
        "from vllm.models.inkling2.nvidia.ops.norm import qr_clip_rel_tokens, rsqrt\n",
        "import os\n\n"
        "import torch\n\n"
        "from vllm.models.inkling2.nvidia.ops.norm import qr_clip_rel_tokens, rsqrt\n",
        label="ops/sconv.py:os_import",
    )
    out = _replace_once(
        out,
        "    SKIP_IDLE_CACHE: tl.constexpr = False,\n"
        "    CACHE_FIRST: tl.constexpr = False,\n"
        "    tile_reads_cache=True,\n"
        "):\n",
        "    SKIP_IDLE_CACHE: tl.constexpr = False,\n"
        "    CACHE_FIRST: tl.constexpr = False,\n"
        "    tile_reads_cache=True,\n"
        "    SKIP_BLOCK0: tl.constexpr = False,\n"
        "):\n",
        label="ops/sconv.py:_conv_sig",
    )
    out = _replace_once(
        out,
        "    tl.store(dst, cur, mask=tc_mask & valid[:, None])\n",
        "    store_valid = (valid & (slot >= N)) if SKIP_BLOCK0 else valid\n"
        "    tl.store(dst, cur, mask=tc_mask & store_valid[:, None])\n",
        label="ops/sconv.py:_conv_store",
    )
    out = _replace_once(
        out,
        "    BT: tl.constexpr,\n"
        "    BLOCK_C: tl.constexpr,\n"
        "    SKIP_IDLE_CACHE: tl.constexpr,\n"
        "):\n",
        "    BT: tl.constexpr,\n"
        "    BLOCK_C: tl.constexpr,\n"
        "    SKIP_IDLE_CACHE: tl.constexpr,\n"
        "    SKIP_BLOCK0: tl.constexpr,\n"
        "):\n",
        label="ops/sconv.py:_sconv_kernel_sig",
    )
    out = _replace_once(
        out,
        "        SKIP_IDLE_CACHE=SKIP_IDLE_CACHE,\n"
        "        CACHE_FIRST=not SKIP_IDLE_CACHE,\n"
        "        tile_reads_cache=tile_reads_cache,\n"
        "    ).to(out_ptr.dtype.element_ty)\n",
        "        SKIP_IDLE_CACHE=SKIP_IDLE_CACHE,\n"
        "        CACHE_FIRST=not SKIP_IDLE_CACHE,\n"
        "        tile_reads_cache=tile_reads_cache,\n"
        "        SKIP_BLOCK0=SKIP_BLOCK0,\n"
        "    ).to(out_ptr.dtype.element_ty)\n",
        label="ops/sconv.py:_sconv_kernel_call",
    )
    out = _replace_once(
        out,
        "        BT=block_t,\n"
        "        BLOCK_C=block_c,\n"
        "        SKIP_IDLE_CACHE=prefill,\n"
        "        num_warps=4,\n",
        "        BT=block_t,\n"
        "        BLOCK_C=block_c,\n"
        "        SKIP_IDLE_CACHE=prefill,\n"
        '        SKIP_BLOCK0=os.environ.get("INKLING2_CONV_TAIL", "0") == "1",\n'
        "        num_warps=4,\n",
        label="ops/sconv.py:short_conv_launch",
    )
    out = _replace_once(
        out,
        "    QR_TOKENS: tl.constexpr,\n"
        "    FUSE_QR: tl.constexpr,\n"
        "):\n",
        "    QR_TOKENS: tl.constexpr,\n"
        "    FUSE_QR: tl.constexpr,\n"
        "    SKIP_BLOCK0: tl.constexpr = False,\n"
        "):\n",
        label="ops/sconv.py:_attn_prologue_sig",
    )
    out = _replace_once(
        out,
        "            DYNAMIC,\n"
        "            BT,\n"
        "        )\n",
        "            DYNAMIC,\n"
        "            BT,\n"
        "            SKIP_BLOCK0,\n"
        "        )\n",
        label="ops/sconv.py:_attn_prologue_call_kv",
    )
    out = _replace_once(
        out,
        "    DYNAMIC: tl.constexpr,\n"
        "    BT: tl.constexpr,\n"
        "):\n",
        "    DYNAMIC: tl.constexpr,\n"
        "    BT: tl.constexpr,\n"
        "    SKIP_BLOCK0: tl.constexpr = False,\n"
        "):\n",
        label="ops/sconv.py:_kv_conv_tile_sig",
    )
    out = _replace_once(
        out,
        "        dyn_ptr if DYNAMIC else None,\n"
        "        stride_dyn,\n"
        "        D,\n"
        "    )\n",
        "        dyn_ptr if DYNAMIC else None,\n"
        "        stride_dyn,\n"
        "        D,\n"
        "        SKIP_BLOCK0=SKIP_BLOCK0,\n"
        "    )\n",
        label="ops/sconv.py:_kv_conv_tile_call",
    )
    out = _replace_once(
        out,
        "        QR_TOKENS=triton.cdiv(block_t, num_heads),\n"
        "        FUSE_QR=not qr_tokens,\n"
        "        num_warps=4,\n",
        "        QR_TOKENS=triton.cdiv(block_t, num_heads),\n"
        "        FUSE_QR=not qr_tokens,\n"
        '        SKIP_BLOCK0=os.environ.get("INKLING2_CONV_TAIL", "0") == "1",\n'
        "        num_warps=4,\n",
        label="ops/sconv.py:attention_prologue_launch",
    )
    return out


def patch_model_py(src: str) -> str:
    out = _replace_once(
        src,
        "from .ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm\n"
        "from .ops.norm import rms_norm\n"
        "from .ops.seq_parallel import SeqParallel\n",
        "from .ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm\n"
        "from .ops.norm import rms_norm\n"
        "from .ops.seq_parallel import SeqParallel\n"
        "from .ops.es_overlay import apply_es_overlay\n"
        "from .ops.target_gemv_q8 import (\n"
        "    quantize_target_int8,\n"
        "    target_quant_lm_head_enabled,\n"
        "    target_quant_lm_head_mode,\n"
        ")\n",
        label="model.py:imports",
    )

    out = _replace_once(
        out,
        "        if (\n"
        "            self.head_dtype == torch.float32\n"
        "            and isinstance(\n"
        "                lm_head.quant_method,\n"
        "                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),\n"
        "            )\n"
        "            and use_sm12x_bf16_ll_gemm(hidden_states, lm_head.weight, embedding_bias)\n"
        "        ):\n"
        "            return sm12x_bf16_ll_gemm(\n"
        "                hidden_states, lm_head.weight, embedding_bias, out_dtype=torch.float32\n"
        "            )\n",
        "        is_unquant = isinstance(\n"
        "            lm_head.quant_method,\n"
        "            (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),\n"
        "        )\n"
        "        if (\n"
        "            self.head_dtype == torch.float32\n"
        "            and is_unquant\n"
        "            and target_quant_lm_head_enabled()\n"
        '            and hasattr(lm_head, "_target_q_int8")\n'
        "        ):\n"
        "            return torch.ops.vllm.inkling2_target_linear_q8(\n"
        "                hidden_states,\n"
        "                lm_head.weight,\n"
        "                lm_head._target_q_int8,\n"
        "                lm_head._target_q_scale,\n"
        "                embedding_bias,\n"
        "                True,\n"
        "            )\n"
        "        if (\n"
        "            self.head_dtype == torch.float32\n"
        "            and is_unquant\n"
        "            and use_sm12x_bf16_ll_gemm(hidden_states, lm_head.weight, embedding_bias)\n"
        "        ):\n"
        "            return sm12x_bf16_ll_gemm(\n"
        "                hidden_states, lm_head.weight, embedding_bias, out_dtype=torch.float32\n"
        "            )\n",
        label="model.py:_apply_head",
    )

    out = _replace_once(
        out,
        "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
        "        return self.logits_processor(self.lm_head, hidden_states)\n",
        "    def process_weights_after_loading(self) -> None:\n"
        "        if target_quant_lm_head_enabled() and not hasattr(\n"
        '            self.lm_head, "_target_q_int8"\n'
        "        ):\n"
        "            q, s = quantize_target_int8(\n"
        "                self.lm_head.weight, mode=target_quant_lm_head_mode()\n"
        "            )\n"
        '            self.lm_head.register_buffer("_target_q_int8", q, persistent=False)\n'
        '            self.lm_head.register_buffer("_target_q_scale", s, persistent=False)\n'
        "\n"
        "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
        "        return self.logits_processor(self.lm_head, hidden_states)\n",
        label="model.py:process_weights_after_loading",
    )

    out = _replace_once(
        out,
        '        if missing := params.keys() - loaded:\n'
        '            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")\n'
        "        return loaded\n",
        '        if missing := params.keys() - loaded:\n'
        '            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")\n'
        "        apply_es_overlay(self)\n"
        "        return loaded\n",
        label="model.py:apply_es_overlay",
    )
    return out


def patch_loop_py(src: str) -> str:
    out = _replace_once(
        src,
        "from collections.abc import Sequence\n\nimport torch\n",
        "from collections.abc import Sequence\nimport os\n\nimport torch\n",
        label="loop.py:os_import",
    )

    out = _replace_once(
        out,
        "from .ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm\n"
        "from .ops.loop import blend_rms_norm, pair_rms_norm\n"
        "from .sconv import conv_metadata\n",
        "from .ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm\n"
        "from .ops.loop import blend_rms_norm, pair_rms_norm\n"
        "from .ops.steering_sm86 import LiveSteeringState, steering_enabled\n"
        "from .ops.target_gemv_q8 import (\n"
        "    quantize_rows_int8,\n"
        "    target_quant_ctrl_enabled,\n"
        "    target_quant_max_m,\n"
        ")\n"
        "from .sconv import conv_metadata\n"
        "\n"
        "_SM86_OPS_LOADED = False\n"
        "\n"
        "\n"
        "def _ensure_sm86_ops() -> None:\n"
        "    global _SM86_OPS_LOADED\n"
        "    if not _SM86_OPS_LOADED:\n"
        "        import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401\n"
        "\n"
        "        _SM86_OPS_LOADED = True\n",
        label="loop.py:imports_and_helper",
    )

    out = _replace_once(
        out,
        "    def process_weights_after_loading(self) -> None:\n"
        "        # The controllers' weights must still alias the stacked ones.\n"
        "        for i, controller in enumerate(self.controllers.values()):\n"
        "            down, gain_forget = self.controller_down, self.controller_gain_forget\n"
        "            assert controller.down_weight.data_ptr() == down[i].data_ptr()\n"
        "            assert controller.gain_weight.data_ptr() == gain_forget[i].data_ptr()\n"
        "\n"
        "    def blend(\n"
        "        self,\n"
        "        streams: slice,\n"
        "        dest: torch.Tensor,\n"
        "        message: torch.Tensor,\n"
        "        norm_weight: torch.Tensor,\n"
        "        norm_eps: float,\n"
        "    ) -> torch.Tensor:\n"
        '        """The `streams` controllers on fp32 `(S, T, D)` `dest` (may\n'
        "        broadcast over streams) and `message`, each output RMS-normalized\n"
        '        with its row of `norm_weight` `(S, D)`: bf16 `(S, T, D)`."""\n'
        "        pair = pair_rms_norm(dest, message)\n"
        "        down = self.controller_down[streams]\n"
        "        up = self.controller_gain_forget[streams]\n"
        "        if use_sm12x_bf16_ll_gemm(pair, down):\n"
        "            hidden = sm12x_bf16_ll_gemm(pair, down)\n"
        "            gain_forget = sm12x_bf16_ll_gemm(hidden, up, out_dtype=torch.float32)\n"
        "        else:\n"
        "            hidden = torch.bmm(pair, down.transpose(1, 2))\n"
        "            gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)\n"
        "        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)\n",
        "    def process_weights_after_loading(self) -> None:\n"
        "        # The controllers' weights must still alias the stacked ones.\n"
        "        for i, controller in enumerate(self.controllers.values()):\n"
        "            down, gain_forget = self.controller_down, self.controller_gain_forget\n"
        "            assert controller.down_weight.data_ptr() == down[i].data_ptr()\n"
        "            assert controller.gain_weight.data_ptr() == gain_forget[i].data_ptr()\n"
        "        if target_quant_ctrl_enabled():\n"
        "            q_down, s_down = quantize_rows_int8(self.controller_down)\n"
        '            self.register_buffer("controller_down_q_int8", q_down, persistent=False)\n'
        '            self.register_buffer("controller_down_q_scale", s_down, persistent=False)\n'
        "            q_gf, s_gf = quantize_rows_int8(self.controller_gain_forget)\n"
        '            self.register_buffer("controller_gf_q_int8", q_gf, persistent=False)\n'
        '            self.register_buffer("controller_gf_q_scale", s_gf, persistent=False)\n'
        "\n"
        "    def blend(\n"
        "        self,\n"
        "        streams: slice,\n"
        "        dest: torch.Tensor,\n"
        "        message: torch.Tensor,\n"
        "        norm_weight: torch.Tensor,\n"
        "        norm_eps: float,\n"
        "    ) -> torch.Tensor:\n"
        '        """The `streams` controllers on fp32 `(S, T, D)` `dest` (may\n'
        "        broadcast over streams) and `message`, each output RMS-normalized\n"
        '        with its row of `norm_weight` `(S, D)`: bf16 `(S, T, D)`."""\n'
        "        cuda_blend = (\n"
        '            os.environ.get("INKLING2_SM86_CUDA_BLEND", "0") == "1"\n'
        "            and message.is_cuda\n"
        "        )\n"
        "        if cuda_blend:\n"
        "            _ensure_sm86_ops()\n"
        "            pair = torch.ops.inkling2_sm86.pair_rms_norm(dest, message, 1e-6)\n"
        "        else:\n"
        "            pair = pair_rms_norm(dest, message)\n"
        "        down = self.controller_down[streams]\n"
        "        up = self.controller_gain_forget[streams]\n"
        '        use_q8_ctrl = hasattr(self, "controller_down_q_int8")\n'
        "        if use_q8_ctrl:\n"
        "            hidden = torch.ops.vllm.inkling2_target_linear_q8(\n"
        "                pair,\n"
        "                down,\n"
        "                self.controller_down_q_int8[streams],\n"
        "                self.controller_down_q_scale[streams],\n"
        "                None,\n"
        "                False,\n"
        "            )\n"
        "        elif use_sm12x_bf16_ll_gemm(pair, down):\n"
        "            hidden = sm12x_bf16_ll_gemm(pair, down)\n"
        "        else:\n"
        "            hidden = torch.bmm(pair, down.transpose(1, 2))\n"
        "        if cuda_blend and 0 < hidden.shape[1] <= 16 and hidden.shape[2] == 64:\n"
        "            if use_q8_ctrl and hidden.shape[1] <= target_quant_max_m():\n"
        "                up_w = self.controller_gf_q_int8[streams]\n"
        "                up_s = self.controller_gf_q_scale[streams]\n"
        "            else:\n"
        "                up_w = up\n"
        "                up_s = None\n"
        "            return torch.ops.inkling2_sm86.up_blend_rms(\n"
        "                hidden, up_w, up_s, dest, message, norm_weight, norm_eps\n"
        "            )\n"
        "        if use_q8_ctrl:\n"
        "            gain_forget = torch.ops.vllm.inkling2_target_linear_q8(\n"
        "                hidden,\n"
        "                up,\n"
        "                self.controller_gf_q_int8[streams],\n"
        "                self.controller_gf_q_scale[streams],\n"
        "                None,\n"
        "                True,\n"
        "            )\n"
        "        elif use_sm12x_bf16_ll_gemm(hidden, up):\n"
        "            gain_forget = sm12x_bf16_ll_gemm(hidden, up, out_dtype=torch.float32)\n"
        "        else:\n"
        "            gain_forget = torch.bmm(\n"
        "                hidden, up.transpose(1, 2), out_dtype=torch.float32\n"
        "            )\n"
        "        if cuda_blend:\n"
        "            return torch.ops.inkling2_sm86.blend_rms_norm(\n"
        "                dest, message, gain_forget, norm_weight, norm_eps\n"
        "            )\n"
        "        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)\n",
        label="loop.py:process_weights_and_blend",
    )

    out = _replace_once(
        out,
        "        self.message_queries.copy_(stacked * self.hidden_size**-0.5)\n",
        "        self.message_queries.copy_(stacked * self.hidden_size**-0.5)\n"
        "        self._steering_state = None\n"
        "        if steering_enabled():\n"
        "            num_visits = (\n"
        "                self.loop_core.start\n"
        "                + len(self.loop_core) * self.config.num_loop_passes\n"
        "                + (len(self.layers) - self.loop_core.stop)\n"
        "            )\n"
        "            self._steering_state = LiveSteeringState(\n"
        "                num_visits, self.hidden_size, self.message_queries.device\n"
        "            )\n"
        "            self._steering_state.start_watcher()\n",
        label="loop.py:init_steering",
    )

    out = _replace_once(
        out,
        "        positions: torch.Tensor,\n"
        "        tau: torch.Tensor | None,\n"
        "        plan: list[tuple[bool, bool]],\n"
        "    ) -> tuple[int, torch.Tensor]:\n",
        "        positions: torch.Tensor,\n"
        "        tau: torch.Tensor | None,\n"
        "        plan: list[tuple[bool, bool]],\n"
        "        visit: int = 0,\n"
        "    ) -> tuple[int, torch.Tensor]:\n",
        label="loop.py:_run_layer_sig",
    )

    out = _replace_once(
        out,
        "            outputs = layer.mlp_sconv.conv_mix(\n"
        "                layer.mlp(mlp_in[0], pass_idx=pass_idx),\n"
        "                *mix_args,\n"
        "                addend=attn_out,\n"
        "                residual=residual,\n"
        "                owner=owner,\n"
        "            )\n",
        "            steer = (\n"
        "                self._steering_state.visit_args(visit)\n"
        '                if getattr(self, "_steering_state", None) is not None\n'
        "                else None\n"
        "            )\n"
        "            outputs = layer.mlp_sconv.conv_mix(\n"
        "                layer.mlp(mlp_in[0], pass_idx=pass_idx),\n"
        "                *mix_args,\n"
        "                addend=attn_out,\n"
        "                residual=residual,\n"
        "                owner=owner,\n"
        "                steer=steer,\n"
        "            )\n",
        label="loop.py:mlp_conv_mix_steer",
    )

    out = _replace_once(
        out,
        "                positions,\n"
        "                tau,\n"
        "                plan,\n"
        "            )\n",
        "                positions,\n"
        "                tau,\n"
        "                plan,\n"
        "                visit=visit,\n"
        "            )\n",
        label="loop.py:forward_pass_visit",
    )
    return out


def patch_sconv_py(src: str) -> str:
    out = _replace_once(
        src,
        "        prefix_align: int = 0,\n"
        "        owner: InklingConvState | None = None,\n"
        "    ) -> torch.Tensor:\n",
        "        prefix_align: int = 0,\n"
        "        owner: InklingConvState | None = None,\n"
        "        steer: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,\n"
        "    ) -> torch.Tensor:\n",
        label="sconv.py:conv_mix_sig",
    )
    out = _replace_once(
        out,
        "            halo=halo,\n"
        "            prefix_align=prefix_align,\n"
        "        )\n",
        "            halo=halo,\n"
        "            prefix_align=prefix_align,\n"
        "            steer=steer,\n"
        "        )\n",
        label="sconv.py:conv_mix_call",
    )
    return out


def patch_conv_mix_py(src: str) -> str:
    out = _replace_once(
        src,
        "import torch\n\nfrom vllm.platforms import current_platform\n",
        "import os\n\nimport torch\n\nfrom vllm.platforms import current_platform\n",
        label="conv_mix.py:os_import",
    )

    out = _replace_once(
        out,
        "from .seq_parallel import SeqParallel\n\n\ndef conv_mix(\n",
        "from .seq_parallel import SeqParallel\n"
        "\n"
        "_SM86_OPS_LOADED = False\n"
        "\n"
        "\n"
        "def _ensure_sm86_ops() -> None:\n"
        "    global _SM86_OPS_LOADED\n"
        "    if not _SM86_OPS_LOADED:\n"
        "        import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401\n"
        "\n"
        "        _SM86_OPS_LOADED = True\n"
        "\n"
        "\n"
        "def conv_mix(\n",
        label="conv_mix.py:helper",
    )

    out = _replace_once(
        out,
        "    halo: int = 0,\n"
        "    prefix_align: int = 0,\n"
        ") -> torch.Tensor:\n",
        "    halo: int = 0,\n"
        "    prefix_align: int = 0,\n"
        "    steer: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,\n"
        ") -> torch.Tensor:\n",
        label="conv_mix.py:sig_steer",
    )

    out = _replace_once(
        out,
        "        if current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90):  # titan: Ampere uses the SM12x Triton path\n"
        "            # Native conv/mix kernels require Hopper or SM10x. Keep the\n",
        "        if current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90):  # titan: Ampere uses the SM12x Triton path\n"
        "            if (\n"
        "                not current_platform.has_device_capability(90)\n"
        '                and os.environ.get("INKLING2_SM86_CUDA_FUSE", "0") == "1"\n'
        "            ):\n"
        "                _ensure_sm86_ops()\n"
        "                steer_bias, steer_gain, steer_flag = (\n"
        "                    steer if steer is not None else (None, None, None)\n"
        "                )\n"
        "                return torch.ops.inkling2_sm86.conv_mix(\n"
        "                    x,\n"
        "                    conv_weight,\n"
        "                    cache,\n"
        "                    positions,\n"
        "                    block_table,\n"
        "                    seq_idx,\n"
        "                    slot_mapping,\n"
        "                    query_start,\n"
        "                    stream_offset,\n"
        "                    stream_width,\n"
        "                    conv_out,\n"
        "                    residual,\n"
        "                    addend,\n"
        "                    stack,\n"
        "                    last,\n"
        "                    queries,\n"
        "                    norm_weight,\n"
        "                    norm_eps,\n"
        "                    eps,\n"
        "                    steer_bias,\n"
        "                    steer_gain,\n"
        "                    steer_flag,\n"
        "                )\n"
        "            # Native conv/mix kernels require Hopper or SM10x. Keep the\n",
        label="conv_mix.py:dispatch",
    )
    return out


def patch_attn_res_py(src: str) -> str:
    out = _replace_once(
        src,
        "import torch\n\nfrom vllm.models.inkling2.nvidia.ops.norm import rsqrt\n",
        "import os\n\nimport torch\n\nfrom vllm.models.inkling2.nvidia.ops.norm import rsqrt\n",
        label="attn_res.py:os_import",
    )

    out = _replace_once(
        out,
        "from vllm.triton_utils import tl, tldevice, triton\n\n\n@triton.jit\n",
        "from vllm.triton_utils import tl, tldevice, triton\n"
        "\n"
        "_SM86_OPS_LOADED = False\n"
        "\n"
        "\n"
        "def _ensure_sm86_ops() -> None:\n"
        "    global _SM86_OPS_LOADED\n"
        "    if not _SM86_OPS_LOADED:\n"
        "        import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401\n"
        "\n"
        "        _SM86_OPS_LOADED = True\n"
        "\n"
        "\n"
        "@triton.jit\n",
        label="attn_res.py:helper",
    )

    out = _replace_once(
        out,
        '    `(Q, T, D)` in `last.dtype`, or the fp32 mixes without `norm_weight`.\n'
        '    """\n'
        "    num_tokens, d = last.shape\n",
        '    `(Q, T, D)` in `last.dtype`, or the fp32 mixes without `norm_weight`.\n'
        '    """\n'
        '    if os.environ.get("INKLING2_SM86_CUDA_FUSE", "0") == "1" and last.is_cuda:\n'
        "        _ensure_sm86_ops()\n"
        "        return torch.ops.inkling2_sm86.attn_res(\n"
        "            stack,\n"
        "            last,\n"
        "            addend,\n"
        "            queries,\n"
        "            norm_weight,\n"
        "            norm_eps,\n"
        "            normalize_values,\n"
        "            eps,\n"
        "        )\n"
        "    num_tokens, d = last.shape\n",
        label="attn_res.py:dispatch",
    )
    return out


def patch_ops_moe_sm90_py(src: str) -> str:
    out = _replace_once(
        src,
        "from .activation import _situ\n"
        "from .linear import k_group_partials\n"
        "from .moe import _load_bias, _local_experts, _select_experts\n",
        "from .activation import _situ\n"
        "from .linear import k_group_partials\n"
        "from .moe import _load_bias, _local_experts, _select_experts\n"
        "from .moe_sm86_opt import (\n"
        "    build_sm86_humming_tuning,\n"
        "    can_use_fused_situ,\n"
        "    maybe_install_humming_situ_include,\n"
        ")\n",
        label="ops/moe_sm90.py:imports",
    )
    out = _replace_once(
        out,
        "        self.configs = {}\n",
        "        maybe_install_humming_situ_include()\n"
        "        self.configs = {}\n",
        label="ops/moe_sm90.py:init_situ",
    )
    out = _replace_once(
        out,
        "            # Stream-K adds the K slices into the output with bf16 atomics,\n"
        "            # whose order (and so the result) changes from run to run.\n"
        "            for _, _, kernel_config in tuning:\n"
        '                kernel_config["use_stream_k"] = False\n',
        "            tuning = build_sm86_humming_tuning(\n"
        "                name, nvfp4, tuning, weight.device\n"
        "            )\n",
        label="ops/moe_sm90.py:tuning",
    )
    out = _replace_once(
        out,
        "    def _gemm(\n"
        "        self,\n"
        "        name: str,\n"
        "        inputs: torch.Tensor,\n"
        "        rows: int,\n"
        "        alignment: tuple[torch.Tensor, torch.Tensor, torch.Tensor],\n"
        "        top_k: int,\n"
        "        valid_rows: int,\n"
        "    ) -> torch.Tensor:\n"
        "        from vllm.utils.humming import humming_forward\n"
        "\n"
        "        config = self.configs[name]\n"
        "        tensors = self.tensors[name]\n"
        "        out = torch.empty(\n"
        "            (rows, config.shape_n), dtype=torch.bfloat16, device=inputs.device\n"
        "        )\n"
        "        sorted_ids, expert_ids, num_tokens_padded = alignment\n"
        "        return humming_forward(\n"
        "            config,\n"
        "            inputs=inputs,\n"
        '            weight=tensors["weight"],\n'
        '            weight_scale=tensors.get("weight_scale"),\n'
        '            weight_scale_2=tensors.get("weight_scale_2"),\n'
        "            outputs=out,\n"
        "            locks=self.locks,\n"
        "            sorted_ids=sorted_ids,\n"
        "            expert_ids=expert_ids,\n"
        "            num_tokens_padded=num_tokens_padded,\n"
        "            top_k=top_k,\n"
        "            valid_shape_m=valid_rows,\n"
        "            compute_config=self.compute_config,\n"
        "            tuning_config=self.tuning_strs[name],\n"
        "        )\n",
        "    def _gemm(\n"
        "        self,\n"
        "        name: str,\n"
        "        inputs: torch.Tensor,\n"
        "        rows: int,\n"
        "        alignment: tuple[torch.Tensor, torch.Tensor, torch.Tensor],\n"
        "        top_k: int,\n"
        "        valid_rows: int,\n"
        "        bias: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:\n"
        "        from vllm.utils.humming import humming_forward\n"
        "\n"
        "        config = self.configs[name]\n"
        "        tensors = self.tensors[name]\n"
        "        out = torch.empty(\n"
        "            (rows, config.shape_n), dtype=torch.bfloat16, device=inputs.device\n"
        "        )\n"
        "        sorted_ids, expert_ids, num_tokens_padded = alignment\n"
        "        return humming_forward(\n"
        "            config,\n"
        "            inputs=inputs,\n"
        '            weight=tensors["weight"],\n'
        '            weight_scale=tensors.get("weight_scale"),\n'
        '            weight_scale_2=tensors.get("weight_scale_2"),\n'
        "            bias=bias,\n"
        "            outputs=out,\n"
        "            locks=self.locks,\n"
        "            sorted_ids=sorted_ids,\n"
        "            expert_ids=expert_ids,\n"
        "            num_tokens_padded=num_tokens_padded,\n"
        "            top_k=top_k,\n"
        "            valid_shape_m=valid_rows,\n"
        "            compute_config=self.compute_config,\n"
        "            tuning_config=self.tuning_strs[name],\n"
        "        )\n",
        label="ops/moe_sm90.py:_gemm",
    )
    out = _replace_once(
        out,
        "    def __call__(\n"
        "        self,\n"
        "        x: torch.Tensor,\n"
        "        ids: torch.Tensor,\n"
        "        weights: torch.Tensor,\n"
        "        src2dst: torch.Tensor,\n"
        "        num_global_experts: int,\n"
        "        gate_cap: float,\n"
        "        up_cap: float,\n"
        "    ) -> torch.Tensor:\n"
        '        """bf16 `[T * topk, H]` down-projection rows of the local slots of\n'
        '        `ids` (`select_experts`); the other rows are left unset."""\n'
        "        tokens, topk = ids.shape\n"
        "        rows = tokens * topk\n"
        "        # Expected local rows, which pick the kernel configs.\n"
        "        valid_rows = -(-rows * self.num_experts // num_global_experts)\n"
        '        block_m = {name: self._block_m(name, valid_rows) for name in ("w13", "w2")}\n'
        "        alignments = {\n"
        "            size: moe_align_block_size(\n"
        "                ids, size, self.num_experts, ignore_invalid_experts=True\n"
        "            )[:3]\n"
        "            for size in set(block_m.values())\n"
        "        }\n"
        "        gate_up = self._gemm(\n"
        '            "w13", x, rows, alignments[block_m["w13"]], topk, valid_rows\n'
        "        )\n"
        "        activated = swiglu(gate_up, weights, src2dst, gate_cap, up_cap)\n"
        "        del gate_up\n"
        "        return self._gemm(\n"
        '            "w2", activated, rows, alignments[block_m["w2"]], 1, valid_rows\n'
        "        )\n",
        "    def __call__(\n"
        "        self,\n"
        "        x: torch.Tensor,\n"
        "        ids: torch.Tensor,\n"
        "        weights: torch.Tensor,\n"
        "        src2dst: torch.Tensor,\n"
        "        num_global_experts: int,\n"
        "        gate_cap: float,\n"
        "        up_cap: float,\n"
        "        pre_aligned: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]\n"
        "        | None = None,\n"
        "    ) -> torch.Tensor:\n"
        '        """bf16 `[T * topk, H]` down-projection rows of the local slots of\n'
        '        `ids` (`select_experts`); the other rows are left unset."""\n'
        "        tokens, topk = ids.shape\n"
        "        rows = tokens * topk\n"
        "        # Expected local rows, which pick the kernel configs.\n"
        "        valid_rows = -(-rows * self.num_experts // num_global_experts)\n"
        '        block_m = {name: self._block_m(name, valid_rows) for name in ("w13", "w2")}\n'
        "        alignments = {}\n"
        "        for size in set(block_m.values()):\n"
        "            if pre_aligned is not None and size in pre_aligned:\n"
        "                alignments[size] = pre_aligned[size]\n"
        "            else:\n"
        "                alignments[size] = moe_align_block_size(\n"
        "                    ids, size, self.num_experts, ignore_invalid_experts=True\n"
        "                )[:3]\n"
        '        w13_n = self.configs["w13"].shape_n\n'
        "        if can_use_fused_situ(gate_cap, up_cap, weights, w13_n):\n"
        "            raw = self._gemm(\n"
        '                "w13",\n'
        "                x,\n"
        "                rows,\n"
        '                alignments[block_m["w13"]],\n'
        "                topk,\n"
        "                valid_rows,\n"
        "                bias=weights,\n"
        "            )\n"
        "            half_n = w13_n // 2\n"
        "            activated = raw.view(-1)[: rows * half_n].view(rows, half_n)\n"
        "        else:\n"
        "            gate_up = self._gemm(\n"
        '                "w13", x, rows, alignments[block_m["w13"]], topk, valid_rows\n'
        "            )\n"
        "            activated = swiglu(gate_up, weights, src2dst, gate_cap, up_cap)\n"
        "            del gate_up\n"
        "        return self._gemm(\n"
        '            "w2", activated, rows, alignments[block_m["w2"]], 1, valid_rows\n'
        "        )\n",
        label="ops/moe_sm90.py:__call__",
    )
    return out


def patch_moe_py(src: str) -> str:
    out = _replace_once(
        src,
        "from .ops.moe_sm90 import HummingExperts, select_experts\n",
        "from .ops.moe_sm86_opt import (\n"
        "    convert_mxfp8_experts_to_nvfp4,\n"
        "    experts_fp4_enabled,\n"
        "    select_and_align_sm86,\n"
        ")\n"
        "from .ops.moe_sm90 import HummingExperts, select_experts\n",
        label="moe.py:imports",
    )
    out = _replace_once(
        out,
        "        self.humming = (\n"
        "            HummingNVFP4Experts(weights, self.shapes)\n"
        "            if self.humming_nvfp4\n"
        "            else HummingExperts(weights, self.shapes, self.nvfp4)\n"
        "        )\n",
        "        use_nvfp4 = self.nvfp4\n"
        "        if (\n"
        "            not use_nvfp4\n"
        "            and not self.humming_nvfp4\n"
        "            and experts_fp4_enabled()\n"
        "        ):\n"
        "            weights = convert_mxfp8_experts_to_nvfp4(weights)\n"
        "            use_nvfp4 = True\n"
        "        self.humming = (\n"
        "            HummingNVFP4Experts(weights, self.shapes)\n"
        "            if self.humming_nvfp4\n"
        "            else HummingExperts(weights, self.shapes, use_nvfp4)\n"
        "        )\n",
        label="moe.py:experts_fp4_convert",
    )
    out = _replace_once(
        out,
        "    def forward(\n"
        "        self,\n"
        "        x: torch.Tensor,\n"
        "        routing,\n"
        "        quantized,\n"
        "        plan,\n"
        "        reduce: bool = True,\n"
        "        push: SeqParallel | None = None,\n"
        "    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:\n",
        "    def forward(\n"
        "        self,\n"
        "        x: torch.Tensor,\n"
        "        routing,\n"
        "        quantized,\n"
        "        plan,\n"
        "        reduce: bool = True,\n"
        "        push: SeqParallel | None = None,\n"
        "        pre_aligned=None,\n"
        "    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:\n",
        label="moe.py:Inkling2Experts.forward_sig",
    )
    out = _replace_once(
        out,
        "            down = self.humming(\n"
        "                x,\n"
        "                ids,\n"
        "                gammas,\n"
        "                src2dst,\n"
        "                self.num_experts * self.ep_size,\n"
        "                self.gate_cap,\n"
        "                self.up_cap,\n"
        "            )\n",
        "            down = self.humming(\n"
        "                x,\n"
        "                ids,\n"
        "                gammas,\n"
        "                src2dst,\n"
        "                self.num_experts * self.ep_size,\n"
        "                self.gate_cap,\n"
        "                self.up_cap,\n"
        "                pre_aligned=pre_aligned,\n"
        "            )\n",
        label="moe.py:Inkling2Experts.forward_humming",
    )
    out = _replace_once(
        out,
        "        if not (experts.sm100 or experts.sm120):\n"
        "            selected = select_experts(\n"
        "                x,\n"
        "                gate.weight,\n"
        "                gate.bias,\n"
        "                gate.topk,\n"
        "                gate.route_scale,\n"
        "                experts.expert_bounds,\n"
        "                is_padding,\n"
        "            )\n"
        "            return experts(x, selected, None, None, reduce, push)\n",
        "        if not (experts.sm100 or experts.sm120):\n"
        "            pre_aligned = None\n"
        "            selected = None\n"
        "            if experts.humming is not None:\n"
        "                num_global = experts.num_experts * experts.ep_size\n"
        "                valid_rows = -(-x.shape[0] * gate.topk * experts.num_experts // num_global)\n"
        '                bm_w13 = experts.humming._block_m("w13", valid_rows)\n'
        '                bm_w2 = experts.humming._block_m("w2", valid_rows)\n'
        "                if bm_w13 == bm_w2:\n"
        "                    res = select_and_align_sm86(\n"
        "                        x,\n"
        "                        gate.weight,\n"
        "                        gate.bias,\n"
        "                        gate.topk,\n"
        "                        gate.route_scale,\n"
        "                        experts.expert_bounds,\n"
        "                        experts.num_experts,\n"
        "                        bm_w13,\n"
        "                        is_padding,\n"
        "                    )\n"
        "                    if res is not None:\n"
        "                        selected, pre_aligned = res\n"
        "            if selected is None:\n"
        "                selected = select_experts(\n"
        "                    x,\n"
        "                    gate.weight,\n"
        "                    gate.bias,\n"
        "                    gate.topk,\n"
        "                    gate.route_scale,\n"
        "                    experts.expert_bounds,\n"
        "                    is_padding,\n"
        "                )\n"
        "            return experts(\n"
        "                x, selected, None, None, reduce, push, pre_aligned=pre_aligned\n"
        "            )\n",
        label="moe.py:Inkling2MoE.forward",
    )
    return out


def patch_dflash2_gemv_q8_py(src: str) -> str:
    out = _replace_once(
        src,
        "    BN: tl.constexpr,\n"
        "    BK: tl.constexpr,\n"
        "    MP: tl.constexpr,\n"
        "):\n",
        "    BN: tl.constexpr,\n"
        "    BK: tl.constexpr,\n"
        "    MP: tl.constexpr,\n"
        "    EVICT_FIRST: tl.constexpr = False,\n"
        "):\n",
        label="dflash2_gemv_q8.py:_gemv_sig",
    )
    out = _replace_once(
        out,
        "        w = tl.load(\n"
        "            W + cols[None, :].to(tl.int64) * SW + ks[:, None],\n"
        "            (cols[None, :] < N) & (ks[:, None] < K),\n"
        "            other=0,\n"
        "        )\n",
        "        if EVICT_FIRST:\n"
        "            w = tl.load(\n"
        "                W + cols[None, :].to(tl.int64) * SW + ks[:, None],\n"
        "                (cols[None, :] < N) & (ks[:, None] < K),\n"
        "                other=0,\n"
        '                eviction_policy="evict_first",\n'
        "            )\n"
        "        else:\n"
        "            w = tl.load(\n"
        "                W + cols[None, :].to(tl.int64) * SW + ks[:, None],\n"
        "                (cols[None, :] < N) & (ks[:, None] < K),\n"
        "                other=0,\n"
        "            )\n",
        label="dflash2_gemv_q8.py:_gemv_load",
    )
    out = _replace_once(
        out,
        "            BN=bn,\n"
        "            BK=bk,\n"
        "            MP=mp,\n"
        "            num_warps=warps,\n",
        "            BN=bn,\n"
        "            BK=bk,\n"
        "            MP=mp,\n"
        '            EVICT_FIRST=os.environ.get("INKLING2_DFLASH2_OPT", "0") == "1",\n'
        "            num_warps=warps,\n",
        label="dflash2_gemv_q8.py:gemv_q8_launch",
    )
    return out


def patch_qwen3_dflash2_py(src: str) -> str:
    out = _replace_once(
        src,
        "import torch\nimport torch.nn.functional as F\n",
        "import os\n\nimport torch\nimport torch.nn.functional as F\n",
        label="qwen3_dflash2.py:os_import",
    )
    out = _replace_once(
        out,
        "from vllm.model_executor.models.dflash2_gemv_q8 import (\n",
        "from vllm.model_executor.models.dflash2_opt import (\n"
        "    compute_candidates_opt,\n"
        "    dflash2_opt_enabled,\n"
        ")\n"
        "from vllm.model_executor.models.dflash2_gemv_q8 import (\n",
        label="qwen3_dflash2.py:imports",
    )
    out = _replace_once(
        out,
        "        hidden = self.hidden_projection(hidden_states)\n"
        "        scores = _score_edges(\n"
        "            self.predecessor_codebook,\n"
        "            self.successor_codebook,\n"
        "            candidate_ids,\n"
        "            unary_logits,\n"
        "            hidden,\n"
        "            anchor_token_ids,\n"
        "            self.top_k,\n"
        "        )\n"
        "        if self.post_softcap is not None:\n"
        "            cap = self.post_softcap\n"
        "            scores = torch.tanh(scores / cap) * cap\n"
        "        return scores\n",
        "        hidden = self.hidden_projection(hidden_states)\n"
        "        if dflash2_opt_enabled() and candidate_ids.is_cuda:\n"
        "            return torch.ops.vllm.dflash2_score_edges_softcap(\n"
        "                self.predecessor_codebook,\n"
        "                self.successor_codebook,\n"
        "                candidate_ids,\n"
        "                unary_logits,\n"
        "                hidden,\n"
        "                anchor_token_ids,\n"
        "                float(self.post_softcap or 0.0),\n"
        "            )\n"
        "        scores = _score_edges(\n"
        "            self.predecessor_codebook,\n"
        "            self.successor_codebook,\n"
        "            candidate_ids,\n"
        "            unary_logits,\n"
        "            hidden,\n"
        "            anchor_token_ids,\n"
        "            self.top_k,\n"
        "        )\n"
        "        if self.post_softcap is not None:\n"
        "            cap = self.post_softcap\n"
        "            scores = torch.tanh(scores / cap) * cap\n"
        "        return scores\n",
        label="qwen3_dflash2.py:CandidateSelector.forward",
    )
    out = _replace_once(
        out,
        "        if current_platform.is_cuda() and not current_platform.has_device_capability(\n"
        "            90\n"
        "        ):\n",
        "        if (\n"
        "            current_platform.is_cuda()\n"
        "            and not current_platform.has_device_capability(90)\n"
        '            and os.environ.get("INKLING2_DFLASH2_OPT", "0") != "1"\n'
        "        ):\n",
        label="qwen3_dflash2.py:silu_and_mul_gate",
    )
    out = _replace_once(
        out,
        "    def compute_candidates(\n"
        "        self, hidden_states: torch.Tensor\n"
        "    ) -> tuple[torch.Tensor, torch.Tensor]:\n",
        "    def compute_candidates(\n"
        "        self, hidden_states: torch.Tensor\n"
        "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
        "        if dflash2_opt_enabled():\n"
        "            return compute_candidates_opt(self, hidden_states)\n",
        label="qwen3_dflash2.py:compute_candidates",
    )
    return out


def patch_dflash2_speculator_py(src: str) -> str:
    out = _replace_once(
        src,
        "from typing import Any\n\nimport torch\n",
        "import os\nfrom typing import Any\n\nimport torch\n",
        label="speculator.py:os_import",
    )
    out = _replace_once(
        out,
        "        candidate_ids = candidate_ids.contiguous()\n"
        "        sample_pos = sample_pos.contiguous()\n"
        "        idx_mapping = idx_mapping.contiguous()\n",
        "        if (\n"
        "            draft_logits is not None\n"
        '            and os.environ.get("INKLING2_DFLASH2_OPT", "0") == "1"\n'
        "        ):\n"
        "            from vllm.model_executor.models.dflash2_opt import (\n"
        "                sample_and_cache_opt,\n"
        "            )\n"
        "\n"
        "            sample_and_cache_opt(\n"
        "                self,\n"
        "                candidate_ids,\n"
        "                scores,\n"
        "                num_reqs,\n"
        "                sample_pos,\n"
        "                idx_mapping,\n"
        "                temperature,\n"
        "                seeds,\n"
        "                draft_tokens,\n"
        "                draft_logits,\n"
        "                use_fp64,\n"
        "            )\n"
        "            return\n"
        "        candidate_ids = candidate_ids.contiguous()\n"
        "        sample_pos = sample_pos.contiguous()\n"
        "        idx_mapping = idx_mapping.contiguous()\n",
        label="speculator.py:CandidateSampler.sample",
    )
    return out


def patch_vision_py(src: str) -> str:
    out = _replace_once(
        src,
        "import numpy as np\n",
        "import os\n\nimport numpy as np\n",
        label="vision.py:os_import",
    )
    out = _replace_once(
        out,
        "            version = 2 if current_platform.is_device_capability_family(120) else 3\n",
        "            version = (\n"
        "                2\n"
        "                if (\n"
        "                    current_platform.is_device_capability_family(120)\n"
        "                    or (\n"
        "                        not current_platform.has_device_capability(90)\n"
        '                        and os.environ.get("INKLING2_VISION_SM86", "0") == "1"\n'
        "                    )\n"
        "                )\n"
        "                else 3\n"
        "            )\n",
        label="vision.py:fa2_sm86",
    )
    return out


def patch_chat_protocol_py(src: str) -> str:
    """Opt-in server-side default thinking_token_budget for clients that omit it.

    Controlled by:
      - INKLING2_THINK_RESERVE (int, default 0): reserve at least N tokens for final
        output/tool calls when max_tokens > reserve + 512.
      - INKLING2_DEFAULT_THINK_BUDGET (int, default 0): upper cap on thinking tokens
        when the client does not specify thinking_token_budget explicitly.
    When both are 0 (default), behavior is identical to stock vLLM.
    """
    out = _replace_once(
        src,
        "import time\n",
        "import os\nimport time\n",
        label="chat_completion/protocol.py:import_os",
    )
    out = _replace_once(
        out,
        "            thinking_token_budget=self.thinking_token_budget,\n",
        "            thinking_token_budget=(\n"
        "                self.thinking_token_budget\n"
        "                if self.thinking_token_budget is not None\n"
        "                else (\n"
        "                    lambda _cap, _res, _mt: min(\n"
        "                        [\n"
        "                            *([_cap] if _cap > 0 else []),\n"
        "                            *(\n"
        "                                [_mt - _res]\n"
        "                                if (_res > 0 and _mt is not None and _mt > _res + 512)\n"
        "                                else []\n"
        "                            ),\n"
        "                        ]\n"
        "                        or [None]\n"
        "                    )\n"
        "                )(\n"
        '                    int(os.environ.get("INKLING2_DEFAULT_THINK_BUDGET", "0") or 0),\n'
        '                    int(os.environ.get("INKLING2_THINK_RESERVE", "0") or 0),\n'
        "                    max_tokens,\n"
        "                )\n"
        "            ),\n",
        label="chat_completion/protocol.py:default_thinking_budget",
    )
    return out


def patch_parser_inkling_py(src: str) -> str:
    """Wire Inkling stray-call rescue hooks for requests that declare no tools."""
    return _replace_once(
        src,
        "    @staticmethod\n"
        "    def _extract_args_value(parsed: dict) -> str | None:\n",
        "    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:\n"
        "        self._stray_prompt_token_ids = tuple(prompt_token_ids)\n"
        "        super().set_prompt_token_ids(prompt_token_ids)\n"
        "\n"
        "    def parse_no_tools_rescue(\n"
        "        self,\n"
        "        model_output: str,\n"
        "        request: ChatCompletionRequest | ResponsesRequest,\n"
        "    ):\n"
        "        from vllm.parser.inkling_stray_rescue import parse_full_no_tools\n"
        "\n"
        "        return parse_full_no_tools(\n"
        "            model_output,\n"
        "            request,\n"
        "            self.vocab,\n"
        "            getattr(self, \"_stray_prompt_token_ids\", None),\n"
        "        )\n"
        "\n"
        "    def parse_delta_no_tools_rescue(\n"
        "        self,\n"
        "        delta_text: str,\n"
        "        delta_token_ids: Sequence[int],\n"
        "        request: ChatCompletionRequest | ResponsesRequest,\n"
        "        prompt_token_ids: Sequence[int] | None = None,\n"
        "        *,\n"
        "        finished: bool,\n"
        "    ):\n"
        "        from vllm.parser.inkling_stray_rescue import parse_delta_no_tools\n"
        "\n"
        "        return parse_delta_no_tools(\n"
        "            self,\n"
        "            delta_text,\n"
        "            request,\n"
        "            prompt_token_ids=prompt_token_ids,\n"
        "            finished=finished,\n"
        "        )\n"
        "\n"
        "    @staticmethod\n"
        "    def _extract_args_value(parsed: dict) -> str | None:\n",
        label="parser/inkling.py:stray_call_rescue_hooks",
    )


def patch_parser_abstract_parser_py(src: str) -> str:
    """Delegate no-tools requests to Inkling stray-call rescue when enabled."""
    out = _replace_once(
        src,
        "    def parse(\n"
        "        self,\n"
        "        model_output: str,\n"
        "        request: ChatCompletionRequest | ResponsesRequest,\n"
        "        enable_auto_tools: bool = False,\n"
        "        model_output_token_ids: Sequence[int] = (),\n"
        "    ) -> tuple[str | None, str | None, list[FunctionCall] | None]:\n"
        "        self._initialize_history_tool_call_cnt(request)\n",
        "    def parse(\n"
        "        self,\n"
        "        model_output: str,\n"
        "        request: ChatCompletionRequest | ResponsesRequest,\n"
        "        enable_auto_tools: bool = False,\n"
        "        model_output_token_ids: Sequence[int] = (),\n"
        "    ) -> tuple[str | None, str | None, list[FunctionCall] | None]:\n"
        "        self._initialize_history_tool_call_cnt(request)\n"
        "        _engine = getattr(self._reasoning_parser, \"_parser_engine\", None)\n"
        "        if (\n"
        "            _engine is not None\n"
        "            and hasattr(_engine, \"parse_no_tools_rescue\")\n"
        "            and not getattr(request, \"tools\", None)\n"
        "        ):\n"
        "            _rescued = _engine.parse_no_tools_rescue(model_output, request)\n"
        "            if _rescued is not None:\n"
        "                return _rescued\n",
        label="parser/abstract_parser.py:parse_stray_rescue",
    )
    out = _replace_once(
        out,
        "    def parse_delta(\n"
        "        self,\n"
        "        delta_text: str,\n"
        "        delta_token_ids: list[int],\n"
        "        request: ChatCompletionRequest | ResponsesRequest,\n"
        "        prompt_token_ids: list[int] | None = None,\n"
        "        *,\n"
        "        finished: bool,\n"
        "    ) -> DeltaMessage | None:\n"
        "        self._initialize_history_tool_call_cnt(request)\n",
        "    def parse_delta(\n"
        "        self,\n"
        "        delta_text: str,\n"
        "        delta_token_ids: list[int],\n"
        "        request: ChatCompletionRequest | ResponsesRequest,\n"
        "        prompt_token_ids: list[int] | None = None,\n"
        "        *,\n"
        "        finished: bool,\n"
        "    ) -> DeltaMessage | None:\n"
        "        self._initialize_history_tool_call_cnt(request)\n"
        "        _engine = getattr(self._reasoning_parser, \"_parser_engine\", None)\n"
        "        if (\n"
        "            _engine is not None\n"
        "            and hasattr(_engine, \"parse_delta_no_tools_rescue\")\n"
        "            and not getattr(request, \"tools\", None)\n"
        "        ):\n"
        "            from vllm.parser.inkling_stray_rescue import PASSTHROUGH as _STRAY_PASSTHROUGH\n"
        "\n"
        "            _rescued = _engine.parse_delta_no_tools_rescue(\n"
        "                delta_text,\n"
        "                delta_token_ids,\n"
        "                request,\n"
        "                prompt_token_ids=prompt_token_ids,\n"
        "                finished=finished,\n"
        "            )\n"
        "            if _rescued is not _STRAY_PASSTHROUGH:\n"
        "                return _rescued\n",
        label="parser/abstract_parser.py:parse_delta_stray_rescue",
    )
    return out


# Relative to site-packages root (`vllm/...`)
SITE_PATCHES = (
    ("vllm/models/inkling2/nvidia/attention.py", patch_attention_py),
    ("vllm/models/inkling2/nvidia/ops/attention.py", patch_ops_attention_py),
    ("vllm/models/inkling2/nvidia/ops/sconv.py", patch_ops_sconv_py),
    ("vllm/models/inkling2/nvidia/model.py", patch_model_py),
    ("vllm/models/inkling2/nvidia/loop.py", patch_loop_py),
    ("vllm/models/inkling2/nvidia/sconv.py", patch_sconv_py),
    ("vllm/models/inkling2/nvidia/ops/conv_mix.py", patch_conv_mix_py),
    ("vllm/models/inkling2/nvidia/ops/attn_res.py", patch_attn_res_py),
    ("vllm/models/inkling2/nvidia/ops/moe_sm90.py", patch_ops_moe_sm90_py),
    ("vllm/models/inkling2/nvidia/moe.py", patch_moe_py),
    ("vllm/model_executor/models/dflash2_gemv_q8.py", patch_dflash2_gemv_q8_py),
    ("vllm/model_executor/models/qwen3_dflash2.py", patch_qwen3_dflash2_py),
    (
        "vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py",
        patch_dflash2_speculator_py,
    ),
    ("vllm/models/inkling2/nvidia/vision.py", patch_vision_py),
    ("vllm/entrypoints/openai/chat_completion/protocol.py", patch_chat_protocol_py),
    ("vllm/parser/inkling.py", patch_parser_inkling_py),
    ("vllm/parser/abstract_parser.py", patch_parser_abstract_parser_py),
)

COPIED_PY_MODULES = (
    ("target_gemv_q8.py", "vllm/models/inkling2/nvidia/ops/target_gemv_q8.py"),
    ("moe_sm86_opt.py", "vllm/models/inkling2/nvidia/ops/moe_sm86_opt.py"),
    (
        "attention_sm86_opt.py",
        "vllm/models/inkling2/nvidia/ops/attention_sm86_opt.py",
    ),
    ("es_overlay.py", "vllm/models/inkling2/nvidia/ops/es_overlay.py"),
    ("steering_sm86.py", "vllm/models/inkling2/nvidia/ops/steering_sm86.py"),
    ("dflash2_opt.py", "vllm/model_executor/models/dflash2_opt.py"),
    ("inkling_stray_rescue.py", "vllm/parser/inkling_stray_rescue.py"),
)


def _find_compiled_so(src_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    for search_dir in (
        src_dir,
        src_dir / "csrc",
        src_dir.parent / "build",
        src_dir.parent,
    ):
        if search_dir.is_dir():
            candidates.extend(sorted(search_dir.glob("inkling2_sm86_ops*.so")))
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def apply_to_site_packages(
    site_dir: Path,
    *,
    src_dir: Path = SRC_DIR,
    allow_missing_artifacts: bool = False,
) -> list[Path]:
    ops_dir = site_dir / "vllm" / "models" / "inkling2" / "nvidia" / "ops"
    if not ops_dir.is_dir():
        raise FileNotFoundError(f"Missing ops directory: {ops_dir}")

    installed_py: list[Path] = []

    # 1. Copy Python helper modules
    for src_name, dst_rel in COPIED_PY_MODULES:
        mod_src = src_dir / src_name
        mod_dst = site_dir / dst_rel
        mod_dst.parent.mkdir(parents=True, exist_ok=True)
        if mod_src.is_file():
            shutil.copy2(mod_src, mod_dst)
            installed_py.append(mod_dst)
            print(f"  [copy] {mod_src.name} -> {dst_rel}")
        elif allow_missing_artifacts:
            print(f"  [skip] {mod_src} not present (verify-only)")
        else:
            raise FileNotFoundError(f"Missing required module {mod_src}")

    # 2. Copy humming_include/ header tree
    hum_src = src_dir / "humming_include"
    hum_dst = ops_dir / "humming_include"
    if hum_src.is_dir():
        shutil.copytree(hum_src, hum_dst, dirs_exist_ok=True)
        print(f"  [copytree] {hum_src.name} -> vllm/models/inkling2/nvidia/ops/humming_include")
    elif not allow_missing_artifacts:
        raise FileNotFoundError(f"Missing {hum_src}")

    # 3. Copy compiled inkling2_sm86_ops*.so
    so_files = _find_compiled_so(src_dir)
    if so_files:
        for so in so_files:
            dst = ops_dir / so.name
            shutil.copy2(so, dst)
            print(f"  [copy] {so.name} -> vllm/models/inkling2/nvidia/ops/{so.name}")
    elif allow_missing_artifacts:
        print("  [skip] inkling2_sm86_ops*.so not present (verify-only)")
    else:
        raise FileNotFoundError(
            "No compiled inkling2_sm86_ops*.so found under build/ or src/; run src/csrc/build.py first!"
        )

    # 4. Backup once to <file>.orig.ingine and patch cleanly from backup
    for rel_path, patch_fn in SITE_PATCHES:
        target = site_dir / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing target file: {target}")
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.exists():
            shutil.copy2(target, backup)
            print(f"  [backup] {rel_path}{BACKUP_SUFFIX}")
        base_text = backup.read_text(encoding="utf-8")
        patched_text = patch_fn(base_text)
        target.write_text(patched_text, encoding="utf-8")
        installed_py.append(target)
        print(f"  [patch] {rel_path}")

    # 5. Syntax-check every touched .py file
    for py_file in installed_py:
        py_compile.compile(str(py_file), doraise=True)
    print(f"  [py_compile] OK ({len(installed_py)} files)")
    return installed_py


def revert_site_packages(site_dir: Path) -> None:
    ops_dir = site_dir / "vllm" / "models" / "inkling2" / "nvidia" / "ops"
    for rel_path, _ in SITE_PATCHES:
        target = site_dir / rel_path
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if backup.is_file():
            shutil.copy2(backup, target)
            backup.unlink()
            print(f"  [revert] restored {rel_path}")
    for _, dst_rel in COPIED_PY_MODULES:
        dst = site_dir / dst_rel
        if dst.is_file():
            dst.unlink()
            print(f"  [revert] removed {dst_rel}")
    hum_dst = ops_dir / "humming_include"
    if hum_dst.is_dir():
        shutil.rmtree(hum_dst)
        print("  [revert] removed vllm/models/inkling2/nvidia/ops/humming_include")
    for so in sorted(ops_dir.glob("inkling2_sm86_ops*.so")):
        so.unlink()
        print(f"  [revert] removed ops/{so.name}")


def verify_only(
    vllm_src_dir: Path = VLLM_SRC_DIR,
    vllm_ref_dir: Path = VLLM_REF_DIR,
    src_dir: Path = SRC_DIR,
) -> None:
    src_nvidia = vllm_src_dir / "inkling2" / "nvidia"
    if not src_nvidia.is_dir():
        raise FileNotFoundError(f"Missing snapshot directory: {src_nvidia}")

    with tempfile.TemporaryDirectory(prefix="ingine_v2_verify_") as tmp:
        tmp_site = Path(tmp)
        shutil.copytree(
            src_nvidia, tmp_site / "vllm" / "models" / "inkling2" / "nvidia"
        )
        models_dir = tmp_site / "vllm" / "model_executor" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vllm_src_dir / "dflash2_gemv_q8.py", models_dir / "dflash2_gemv_q8.py")
        shutil.copy2(vllm_src_dir / "qwen3_dflash2.py", models_dir / "qwen3_dflash2.py")
        spec_dir = tmp_site / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "dflash2"
        spec_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            vllm_ref_dir / "dflash2" / "speculator.py", spec_dir / "speculator.py"
        )
        proto_dir = tmp_site / "vllm" / "entrypoints" / "openai" / "chat_completion"
        proto_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            vllm_ref_dir / "chat_completion_protocol.py", proto_dir / "protocol.py"
        )
        parser_dir = tmp_site / "vllm" / "parser"
        parser_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            vllm_ref_dir / "parser_inkling.py", parser_dir / "inkling.py"
        )
        shutil.copy2(
            vllm_ref_dir / "parser_abstract_parser.py", parser_dir / "abstract_parser.py"
        )

        orig_snap = {
            rel: (tmp_site / rel).read_bytes() for rel, _ in SITE_PATCHES
        }

        print(f"Pass 1 (fresh apply) in {tmp_site}:")
        patched_1 = apply_to_site_packages(
            tmp_site, src_dir=src_dir, allow_missing_artifacts=True
        )
        snap_1 = {p.relative_to(tmp_site): p.read_bytes() for p in patched_1}

        print("Pass 2 (idempotency re-apply):")
        patched_2 = apply_to_site_packages(
            tmp_site, src_dir=src_dir, allow_missing_artifacts=True
        )
        snap_2 = {p.relative_to(tmp_site): p.read_bytes() for p in patched_2}
        if snap_1 != snap_2:
            raise RuntimeError("Idempotency check failed: pass 2 differed from pass 1")
        print("  [idempotency] PASS (byte-identical on second apply)")

        print("Pass 3 (revert check):")
        revert_site_packages(tmp_site)
        for rel_path, _ in SITE_PATCHES:
            if (tmp_site / rel_path).read_bytes() != orig_snap[rel_path]:
                raise RuntimeError(f"Revert check failed for {rel_path}")
        print("  [revert] PASS (byte-identical to unpatched snapshot)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply or verify ingine-v2 vLLM patches for Inkling-2-Mini."
    )
    parser.add_argument(
        "--site-packages",
        type=Path,
        help="Path to the isolated vLLM venv site-packages directory.",
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=SRC_DIR,
        help=f"Directory holding ingine-v2 src modules (default: {SRC_DIR}).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Apply patches twice + revert in a temporary copy of vllm-src/vllm-ref.",
    )
    parser.add_argument(
        "--revert",
        action="store_true",
        help="Restore .orig.ingine backups and remove installed ops from --site-packages.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        verify_only(VLLM_SRC_DIR, VLLM_REF_DIR, args.src_dir)
        return 0

    if args.site_packages is None:
        parser.error("--site-packages is required unless --verify-only is set")

    if args.revert:
        print(f"Reverting ingine-v2 patches in {args.site_packages}:")
        revert_site_packages(args.site_packages)
        return 0

    print(f"Applying ingine-v2 patches to {args.site_packages}:")
    apply_to_site_packages(
        args.site_packages, src_dir=args.src_dir, allow_missing_artifacts=False
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
