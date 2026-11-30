# SPDX-License-Identifier: Apache-2.0
"""Squidling `.safetensors` weight overlay loader (`INKLING2_ES_WEIGHTS`) for vLLM TP2.

Loads evolved overlays produced by `MLTQ/Squidling`'s `squidling-es` (FP-Solve
closed-form Cholesky editing + EGGROLL ES + sparse skill-token unembed rows)
directly onto vLLM's Inkling-2-Mini weights inside `process_weights_after_loading`
with **zero runtime overhead** and full TP2 sharding fidelity.

Supported `squidling-es-v1` overlay tensor names:
- `es.layer.{l}.router` `[128, 2304]` FP32 -> `model.layers[l].mlp.gate.weight` (bf16, replicated)
- `es.layer.{l}.router_bias` `[1, 128]` FP32 -> `model.layers[l].mlp.gate.bias` (fp32, replicated)
- `es.layer.{l}.qkv_gate_down` `[192, 4608]` FP32 -> `controller_down[:3]` (bf16, replicated)
- `es.layer.{l}.qkv_gate_gain` `[6912, 64]` FP32 -> `controller_gain_forget[:3, :2304, :]` (bf16)
- `es.layer.{l}.qkv_gate_forget` `[6912, 64]` FP32 -> `controller_gain_forget[:3, 2304:, :]` (bf16)
- `es.layer.{l}.mlp1_gate_down` `[64, 4608]` FP32 -> `controller_down[3]` (bf16)
- `es.layer.{l}.mlp1_gate_gain` `[2304, 64]` FP32 -> `controller_gain_forget[3, :2304, :]` (bf16)
- `es.layer.{l}.mlp1_gate_forget` `[2304, 64]` FP32 -> `controller_gain_forget[3, 2304:, :]` (bf16)
- `es.message_queries` `[48, 2304]` FP32 (raw unscaled) -> `model.message_queries` (`* hidden**-0.5`)
- `es.layer.{l}.wo` `[2304, 3072]` FP32 -> `attn.wo_ud.weight` (TP2 column-sharded)
- `es.layer.{l}.wproj` `[R, 2304]` FP32 -> `attn.qkvr.weight` (+ `k_sconv`/`v_sconv.weight_proj` on full layers),
  handling Squidling vs vLLM segment ordering (`[q, gate, r, sink, k, v]` vs `[q, r, gate, sink, k, v]`)
  and TP2 head sharding per segment.
- `es.unembed.row_ids` `[K]` I32 + `es.unembed.rows` `[K, 2304]` FP32 -> `lm_head.weight` (TP2 vocab-sharded).

Env var (default unset):
- `INKLING2_ES_WEIGHTS`: path to a Squidling `.safetensors` overlay file.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import torch
from safetensors import safe_open

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)

logger = logging.getLogger(__name__)

_LAYER_RE = re.compile(r"^es\.layer\.(\d+)\.(.+)$")


def es_weights_path() -> str | None:
    raw = os.environ.get("INKLING2_ES_WEIGHTS", "").strip()
    return raw if raw else None


def _copy_cast(dst: torch.Tensor, src_cpu: torch.Tensor) -> None:
    dst.copy_(src_cpu.to(device=dst.device, dtype=dst.dtype))


def _apply_wproj_overlay(attn, wproj_cpu: torch.Tensor, tp_rank: int, tp_size: int) -> None:
    """Slice Squidling's `[R, H]` wproj into vLLM's TP-sharded `qkvr` (+ dynamic convs).

    Squidling segment order (`model_data.h`):
      0: wq_du     (num_heads_global * head_dim)
      1: gate_attn (num_heads_global * head_dim)
      2: wr_du     (num_heads_global * d_rel)
      3: attn_sink (num_heads_global)
      4: wk_dv     (num_kv_heads_global * head_dim)
      5: wv_dv     (num_kv_heads_global * head_dim)
      [full only]
      6: k_sconv.weight_proj (num_kv_heads_global * conv_k)
      7: v_sconv.weight_proj (num_kv_heads_global * conv_k)

    vLLM `qkvr` segment order (`model.py:_shards`, `attention.py:split_sizes`):
      0: wq_du     (num_heads_local * head_dim)
      1: wr_du     (num_heads_local * d_rel)
      2: gate_attn (num_heads_local * head_dim)
      3: attn_sink (num_heads_local)
      4: wk_dv     (num_kv_heads_local * head_dim)
      5: wv_dv     (num_kv_heads_local * head_dim)
    """
    n_heads_g = attn.num_heads * tp_size
    n_kv_g = attn.num_kv_heads * tp_size
    hd = attn.head_dim
    d_rel = attn.d_rel
    sq_sizes = [
        n_heads_g * hd,   # 0: q
        n_heads_g * hd,   # 1: gate
        n_heads_g * d_rel,  # 2: r
        n_heads_g,        # 3: sink
        n_kv_g * hd,      # 4: k
        n_kv_g * hd,      # 5: v
    ]
    is_full = not attn.is_local
    conv_k = 0
    if is_full and getattr(attn.k_sconv, "dynamic", False):
        conv_k = attn.k_sconv.weight_proj.shape[0] * tp_size
        sq_sizes.extend([conv_k, conv_k])

    total_expected = sum(sq_sizes)
    if wproj_cpu.shape[0] != total_expected:
        raise ValueError(
            f"es_overlay: wproj rows {wproj_cpu.shape[0]} != expected {total_expected}"
        )

    sq_segs = list(wproj_cpu.split(sq_sizes, dim=0))
    # Map Squidling [q, gate, r, sink, k, v] -> vLLM [q, r, gate, sink, k, v]
    vllm_order = [sq_segs[0], sq_segs[2], sq_segs[1], sq_segs[3], sq_segs[4], sq_segs[5]]

    dst_w = attn.qkvr.weight.data
    offset = 0
    for seg_idx, (full_seg, local_sz) in enumerate(zip(vllm_order, attn.split_sizes[:6])):
        if full_seg.shape[0] != local_sz * tp_size:
            raise ValueError(
                f"es_overlay: qkvr seg {seg_idx} size {full_seg.shape[0]} != {local_sz * tp_size}"
            )
        shard = full_seg.narrow(0, tp_rank * local_sz, local_sz)
        _copy_cast(dst_w.narrow(0, offset, local_sz), shard)
        offset += local_sz

    if is_full and conv_k > 0:
        local_ck = conv_k // tp_size
        _copy_cast(
            attn.k_sconv.weight_proj.data,
            sq_segs[6].narrow(0, tp_rank * local_ck, local_ck),
        )
        _copy_cast(
            attn.v_sconv.weight_proj.data,
            sq_segs[7].narrow(0, tp_rank * local_ck, local_ck),
        )


@torch.no_grad()
def apply_es_overlay(model_wrapper, path: str | Path | None = None) -> dict[str, int]:
    """Apply a Squidling `.safetensors` ES/FP-Solve overlay to `Inkling2ForConditionalGeneration`.

    Must run after checkpoint loading and BEFORE `process_weights_after_loading`
    quantizes dense shadows (`qkvr`, `wo_ud`, `lm_head`) or copies `message_queries`.
    """
    overlay_path = str(path) if path is not None else es_weights_path()
    if not overlay_path:
        return {"tensors": 0, "unembed_rows": 0}
    p = Path(overlay_path)
    if not p.is_file():
        raise FileNotFoundError(f"INKLING2_ES_WEIGHTS not found: {p}")

    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    llm = model_wrapper.model
    lm_head = model_wrapper.lm_head
    hidden = llm.config.hidden_size

    applied = 0
    unembed_applied = 0

    with safe_open(str(p), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        key_set = set(keys)

        for key in keys:
            if key in ("es.unembed.row_ids", "es.unembed.rows"):
                continue

            if key == "es.message_queries":
                if not hasattr(llm, "message_queries"):
                    continue
                mq = sf.get_tensor(key).float()  # [12*4, H] raw unscaled in Squidling
                n_core = len(llm.loop_core)
                mq = mq.view(n_core, 4, hidden)
                # Update both raw source params (in case process_weights_after_loading runs later)
                # and the pre-scaled `message_queries` buffer.
                # vLLM stacks (attn, k, v, mlp) = (queries[:,0], kv[:,0], kv[:,1], queries[:,1])
                if hasattr(llm, "middle_cycle_cross_pass_queries"):
                    q_raw = torch.stack((mq[:, 0], mq[:, 3]), dim=1).reshape(2 * n_core, hidden)
                    kv_raw = torch.stack((mq[:, 1], mq[:, 2]), dim=1).reshape(2 * n_core, hidden)
                    _copy_cast(llm.middle_cycle_cross_pass_queries.data, q_raw)
                    _copy_cast(llm.middle_cycle_cross_pass_kv_queries.data, kv_raw)
                _copy_cast(llm.message_queries.data, mq * (hidden ** -0.5))
                applied += 1
                continue

            m = _LAYER_RE.match(key)
            if not m:
                logger.warning("es_overlay: ignoring unrecognized tensor %s", key)
                continue

            layer_idx = int(m.group(1))
            field = m.group(2)
            layer = llm.layers[layer_idx]
            t = sf.get_tensor(key)

            if field == "router":
                _copy_cast(layer.mlp.gate.weight.data, t)
            elif field == "router_bias":
                _copy_cast(layer.mlp.gate.bias.data, t.reshape(-1))
            elif field == "qkv_gate_down":
                _copy_cast(layer.controller_down.data[:3], t.view(3, -1, 2 * hidden))
            elif field == "qkv_gate_gain":
                _copy_cast(layer.controller_gain_forget.data[:3, :hidden, :], t.view(3, hidden, -1))
            elif field == "qkv_gate_forget":
                _copy_cast(layer.controller_gain_forget.data[:3, hidden:, :], t.view(3, hidden, -1))
            elif field == "mlp1_gate_down":
                _copy_cast(layer.controller_down.data[3], t.view(-1, 2 * hidden))
            elif field == "mlp1_gate_gain":
                _copy_cast(layer.controller_gain_forget.data[3, :hidden, :], t.view(hidden, -1))
            elif field == "mlp1_gate_forget":
                _copy_cast(layer.controller_gain_forget.data[3, hidden:, :], t.view(hidden, -1))
            elif field == "wo":
                # RowParallelLinear shards dim 1 across TP ranks
                local_cols = layer.attn.wo_ud.weight.shape[1]
                if t.shape[1] != local_cols * tp_size:
                    raise ValueError(
                        f"es_overlay: layer {layer_idx} wo shape {tuple(t.shape)} != (*, {local_cols * tp_size})"
                    )
                shard = t.narrow(1, tp_rank * local_cols, local_cols)
                _copy_cast(layer.attn.wo_ud.weight.data, shard)
            elif field == "wproj":
                _apply_wproj_overlay(layer.attn, t, tp_rank, tp_size)
            else:
                logger.warning("es_overlay: ignoring unsupported field %s on layer %d", field, layer_idx)
                continue
            applied += 1

        if "es.unembed.row_ids" in key_set and "es.unembed.rows" in key_set:
            row_ids = sf.get_tensor("es.unembed.row_ids").to(torch.int64).tolist()
            rows = sf.get_tensor("es.unembed.rows")  # [K, hidden]
            w_lm = lm_head.weight.data
            v_start = getattr(lm_head, "vocab_start_index", 0)
            v_end = getattr(lm_head, "vocab_end_index", v_start + w_lm.shape[0])
            local_ids = []
            local_rows = []
            for idx, gid in enumerate(row_ids):
                if v_start <= gid < v_end:
                    local_ids.append(gid - v_start)
                    local_rows.append(idx)
            if local_ids:
                idx_dev = torch.tensor(local_ids, dtype=torch.long, device=w_lm.device)
                rows_dev = rows[local_rows].to(device=w_lm.device, dtype=w_lm.dtype)
                w_lm.index_copy_(0, idx_dev, rows_dev)
                unembed_applied = len(local_ids)

    if tp_rank == 0:
        logger.info(
            "[es_overlay] Applied %s: %d dense tensors, %d local sparse unembed rows (TP=%d)",
            p,
            applied,
            unembed_applied,
            tp_size,
        )
    return {"tensors": applied, "unembed_rows": unembed_applied}
