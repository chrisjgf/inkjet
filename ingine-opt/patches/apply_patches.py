#!/usr/bin/env python3
"""Clean, idempotent patcher for Inkling-2-Mini sm_86 optimizations (ingine-opt).

Installs `src/target_gemv_q8.py` and the compiled `inkling2_sm86_ops*.so` extension
into an isolated vLLM venv's `vllm/models/inkling2/nvidia/ops/` directory, backs up
each modified `.py` file to `<file>.orig.ingine` once, and applies clean opt-in
patches to:
  - vllm/models/inkling2/nvidia/attention.py
  - vllm/models/inkling2/nvidia/model.py
  - vllm/models/inkling2/nvidia/loop.py
  - vllm/models/inkling2/nvidia/ops/conv_mix.py
  - vllm/models/inkling2/nvidia/ops/attn_res.py

All new behavior is strictly opt-in via env vars (defaulting to off/0), so a
patched venv with default env vars runs identically to `vllm-venv-df2-opt`.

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

INGINE_OPT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = INGINE_OPT_DIR / "src"
VLLM_SRC_DIR = INGINE_OPT_DIR / "vllm-src"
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
        "from .ops.linear import linear\n"
        "from .ops.ll_gemm_sm120 import qkv_bmm, use_qkv_bmm\n"
        "from .ops.sconv import attention_prologue, shift_rel_proj\n",
        "from .ops.linear import linear\n"
        "from .ops.ll_gemm_sm120 import qkv_bmm, use_qkv_bmm\n"
        "from .ops.sconv import attention_prologue, shift_rel_proj\n"
        "from .ops.target_gemv_q8 import (\n"
        "    quantize_rows_int8,\n"
        "    target_quant_enabled,\n"
        "    target_quant_max_m,\n"
        ")\n",
        label="attention.py:imports",
    )

    out = _replace_once(
        out,
        "    def process_weights_after_loading(self) -> None:\n"
        "        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)\n",
        "    def process_weights_after_loading(self) -> None:\n"
        "        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)\n"
        "        if target_quant_enabled():\n"
        "            q, s = quantize_rows_int8(self.qkvr.weight)\n"
        '            self.register_buffer("qkvr_q_int8", q, persistent=False)\n'
        '            self.register_buffer("qkvr_q_scale", s, persistent=False)\n'
        "            q, s = quantize_rows_int8(self.wo_ud.weight)\n"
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
        "from .ops.target_gemv_q8 import (\n"
        "    quantize_rows_int8,\n"
        "    target_quant_lm_head_enabled,\n"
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
        "            q, s = quantize_rows_int8(self.lm_head.weight)\n"
        '            self.lm_head.register_buffer("_target_q_int8", q, persistent=False)\n'
        '            self.lm_head.register_buffer("_target_q_scale", s, persistent=False)\n'
        "\n"
        "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
        "        return self.logits_processor(self.lm_head, hidden_states)\n",
        label="model.py:process_weights_after_loading",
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
        "        if current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90):  # titan: Ampere uses the SM12x Triton path\n"
        "            # Native conv/mix kernels require Hopper or SM10x. Keep the\n",
        "        if current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90):  # titan: Ampere uses the SM12x Triton path\n"
        "            if (\n"
        "                not current_platform.has_device_capability(90)\n"
        '                and os.environ.get("INKLING2_SM86_CUDA_FUSE", "0") == "1"\n'
        "            ):\n"
        "                _ensure_sm86_ops()\n"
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


PATCHES = (
    ("attention.py", patch_attention_py),
    ("model.py", patch_model_py),
    ("loop.py", patch_loop_py),
    ("ops/conv_mix.py", patch_conv_mix_py),
    ("ops/attn_res.py", patch_attn_res_py),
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
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def apply_to_nvidia_dir(
    nvidia_dir: Path,
    *,
    src_dir: Path = SRC_DIR,
    allow_missing_artifacts: bool = False,
) -> list[Path]:
    if not nvidia_dir.is_dir():
        raise FileNotFoundError(f"Missing target directory: {nvidia_dir}")
    ops_dir = nvidia_dir / "ops"
    if not ops_dir.is_dir():
        raise FileNotFoundError(f"Missing ops directory: {ops_dir}")

    installed_py: list[Path] = []

    # 1. Copy target_gemv_q8.py
    q8_src = src_dir / "target_gemv_q8.py"
    q8_dst = ops_dir / "target_gemv_q8.py"
    if q8_src.is_file():
        shutil.copy2(q8_src, q8_dst)
        installed_py.append(q8_dst)
        print(f"  [copy] {q8_src} -> {q8_dst}")
    elif allow_missing_artifacts:
        print(f"  [skip] {q8_src} not present yet (verify-only)")
    else:
        raise FileNotFoundError(
            f"Missing {q8_src}; build/place src/target_gemv_q8.py before patching"
        )

    # 2. Copy compiled inkling2_sm86_ops*.so
    so_files = _find_compiled_so(src_dir)
    if so_files:
        for so in so_files:
            dst = ops_dir / so.name
            shutil.copy2(so, dst)
            print(f"  [copy] {so} -> {dst}")
    elif allow_missing_artifacts:
        print("  [skip] inkling2_sm86_ops*.so not present yet (verify-only)")
    else:
        print(
            "  [warn] no compiled inkling2_sm86_ops*.so found under src/ or build/ "
            "(INKLING2_SM86_CUDA_FUSE/BLEND will require compiling and re-running apply_patches.py)"
        )

    # 3. Backup (once) and patch each .py file cleanly from its .orig.ingine base
    for rel_path, patch_fn in PATCHES:
        target = nvidia_dir / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing target file: {target}")
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.exists():
            shutil.copy2(target, backup)
            print(f"  [backup] {backup.name}")
        base_text = backup.read_text(encoding="utf-8")
        patched_text = patch_fn(base_text)
        target.write_text(patched_text, encoding="utf-8")
        installed_py.append(target)
        print(f"  [patch] {rel_path}")

    # 4. Syntax-check every touched .py file
    for py_file in installed_py:
        py_compile.compile(str(py_file), doraise=True)
    print(f"  [py_compile] OK ({len(installed_py)} files)")
    return installed_py


def revert_nvidia_dir(nvidia_dir: Path) -> None:
    ops_dir = nvidia_dir / "ops"
    for rel_path, _ in PATCHES:
        target = nvidia_dir / rel_path
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if backup.is_file():
            shutil.copy2(backup, target)
            backup.unlink()
            print(f"  [revert] restored {rel_path}")
    q8_dst = ops_dir / "target_gemv_q8.py"
    if q8_dst.is_file():
        q8_dst.unlink()
        print("  [revert] removed ops/target_gemv_q8.py")
    for so in sorted(ops_dir.glob("inkling2_sm86_ops*.so")):
        so.unlink()
        print(f"  [revert] removed ops/{so.name}")


def verify_only(vllm_src_dir: Path = VLLM_SRC_DIR, src_dir: Path = SRC_DIR) -> None:
    src_nvidia = vllm_src_dir / "inkling2" / "nvidia"
    if not src_nvidia.is_dir():
        raise FileNotFoundError(f"Missing snapshot directory: {src_nvidia}")
    with tempfile.TemporaryDirectory(prefix="ingine_opt_verify_") as tmp:
        tmp_nvidia = Path(tmp) / "vllm" / "models" / "inkling2" / "nvidia"
        shutil.copytree(src_nvidia, tmp_nvidia)
        print(f"Pass 1 (fresh apply) in {tmp_nvidia}:")
        patched_1 = apply_to_nvidia_dir(
            tmp_nvidia, src_dir=src_dir, allow_missing_artifacts=True
        )
        snap_1 = {p.relative_to(tmp_nvidia): p.read_bytes() for p in patched_1}

        print("Pass 2 (idempotency re-apply):")
        patched_2 = apply_to_nvidia_dir(
            tmp_nvidia, src_dir=src_dir, allow_missing_artifacts=True
        )
        snap_2 = {p.relative_to(tmp_nvidia): p.read_bytes() for p in patched_2}
        if snap_1 != snap_2:
            raise RuntimeError("Idempotency check failed: pass 2 differed from pass 1")
        print("  [idempotency] PASS (byte-identical on second apply)")

        print("Pass 3 (revert check):")
        revert_nvidia_dir(tmp_nvidia)
        for rel_path, _ in PATCHES:
            orig_bytes = (src_nvidia / rel_path).read_bytes()
            reverted_bytes = (tmp_nvidia / rel_path).read_bytes()
            if orig_bytes != reverted_bytes:
                raise RuntimeError(f"Revert check failed for {rel_path}")
        print("  [revert] PASS (byte-identical to vllm-src snapshot)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply or verify ingine-opt vLLM patches for Inkling-2-Mini."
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
        help=f"Directory holding target_gemv_q8.py and compiled .so (default: {SRC_DIR}).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Apply patches to a temporary copy of vllm-src/ and run py_compile + idempotency checks.",
    )
    parser.add_argument(
        "--revert",
        action="store_true",
        help="Restore .orig.ingine backups and remove installed ops from --site-packages.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        verify_only(VLLM_SRC_DIR, args.src_dir)
        return 0

    if args.site_packages is None:
        parser.error("--site-packages is required unless --verify-only is set")

    nvidia_dir = args.site_packages / "vllm" / "models" / "inkling2" / "nvidia"
    if args.revert:
        print(f"Reverting patches in {nvidia_dir}:")
        revert_nvidia_dir(nvidia_dir)
        return 0

    print(f"Applying ingine-opt patches to {nvidia_dir}:")
    apply_to_nvidia_dir(nvidia_dir, src_dir=args.src_dir, allow_missing_artifacts=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
