# SPDX-License-Identifier: Apache-2.0
"""Opt-in DFlash2 draft & speculator fast-path kernels for sm_86 (`INKLING2_DFLASH2_OPT=1`).

Includes:
1. Fused `_dflash2_score_edges_softcap_kernel` (`torch.ops.vllm.dflash2_score_edges_softcap`)
   computing `tanh(scores / cap) * cap` in registers via libdevice `tanh` before `tl.store`,
   eliminating the separate `[num_reqs, steps, 64, 64]` elementwise launch + HBM round-trip.
2. `compute_candidates_opt`: packs TP2 `(values_f32_bits, ids_i32)` into `[M, 2 * K]` `int32`
   to execute ONE `tensor_model_parallel_all_gather` over NVLink instead of two.
3. `sample_and_cache_opt`: fuses `_selector_walk_kernel` and `_cache_draft_logits_kernel`
   into a single eager Triton launch `_selector_walk_and_cache_kernel[(num_reqs,)]`.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import _topk
from vllm.model_executor.models.dflash2_gemv_q8 import MAX_M as Q8_MAX_M
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row


def dflash2_opt_enabled() -> bool:
    return os.environ.get("INKLING2_DFLASH2_OPT", "0") == "1"


def dflash2_radix_topk_enabled() -> bool:
    return os.environ.get("INKLING2_DFLASH2_RADIX_TOPK", "0") == "1"


def _ensure_sm86_ops() -> bool:
    try:
        import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401

        return True
    except Exception:
        return False


def _radix_topk_or_topk(logits: torch.Tensor, k: int):
    if (
        dflash2_radix_topk_enabled()
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and 1 <= k <= 64
        and logits.shape[-1] >= k
        and _ensure_sm86_ops()
    ):
        return torch.ops.inkling2_sm86.radix_topk_bf16(logits.contiguous(), k)
    return _topk(logits, k)


@triton.jit
def _dflash2_score_edges_softcap_kernel(
    predecessor_ptr,
    successor_ptr,
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    output_ptr,
    anchor_stride,
    vocab_size,
    post_softcap,
    inv_softcap,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    position = tl.program_id(0)
    req_idx = position // NUM_STEPS
    step = position % NUM_STEPS
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    k_mask = k < TOP_K
    r_mask = r < RANK
    candidate_ids = tl.load(
        candidate_ptr + position * TOP_K + k, mask=k_mask, other=0
    ).to(tl.int64)
    if step == 0:
        anchor = tl.load(anchor_ptr + req_idx * anchor_stride).to(tl.int64)
        anchor = tl.minimum(tl.maximum(0, anchor), vocab_size - 1)
        predecessor_ids = tl.zeros_like(candidate_ids) + anchor
    else:
        predecessor_ids = tl.load(
            candidate_ptr + (position - 1) * TOP_K + k, mask=k_mask, other=0
        ).to(tl.int64)

    unary = tl.load(unary_ptr + position * TOP_K + k, mask=k_mask, other=0.0)
    hidden = tl.load(hidden_ptr + position * RANK + r, mask=r_mask, other=0.0)
    mask = k_mask[:, None] & r_mask[None, :]
    predecessors = tl.load(
        predecessor_ptr + predecessor_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    successors = tl.load(
        successor_ptr + candidate_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    weighted = predecessors.to(tl.float32) * hidden[None, :].to(tl.float32)
    edges = tl.dot(weighted.to(successors.dtype), tl.trans(successors))
    val = unary[None, :].to(tl.float32) + edges.to(tl.float32)
    if HAS_SOFTCAP:
        val = tldevice.tanh(val * inv_softcap) * post_softcap
    tl.store(
        output_ptr + (position * TOP_K + k[:, None]) * TOP_K + k[None, :],
        val,
        mask=k_mask[:, None] & k_mask[None, :],
    )


def _score_edges_output(candidate_ids: torch.Tensor) -> torch.Tensor:
    num_reqs, steps, top_k = candidate_ids.shape
    return candidate_ids.new_empty(
        (num_reqs, steps, top_k, top_k), dtype=torch.float32
    )


def dflash2_score_edges_softcap_impl(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    post_softcap: float,
) -> torch.Tensor:
    output = _score_edges_output(candidate_ids)
    num_reqs, steps, top_k = candidate_ids.shape
    if num_reqs * steps == 0:
        return output
    vocab_size, rank = predecessor_table.shape
    has_cap = post_softcap > 0.0
    inv_cap = (1.0 / post_softcap) if has_cap else 0.0
    _dflash2_score_edges_softcap_kernel[(num_reqs * steps,)](
        predecessor_table,
        successor_table,
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_token_ids,
        output,
        anchor_token_ids.stride(0),
        vocab_size,
        float(post_softcap),
        float(inv_cap),
        NUM_STEPS=steps,
        TOP_K=top_k,
        RANK=rank,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        BLOCK_R=max(16, triton.next_power_of_2(rank)),
        HAS_SOFTCAP=has_cap,
        num_warps=4,
    )
    return output


def dflash2_score_edges_softcap_fake(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    post_softcap: float,
) -> torch.Tensor:
    return _score_edges_output(candidate_ids)


direct_register_custom_op(
    op_name="dflash2_score_edges_softcap",
    op_func=dflash2_score_edges_softcap_impl,
    fake_impl=dflash2_score_edges_softcap_fake,
)


def compute_candidates_opt(
    model_self: Any, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    k = model_self.model.candidate_selector.top_k
    q8 = getattr(model_self, "_lm_head_q8", None)
    if (
        q8 is not None
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and 0 < hidden_states.shape[0] <= Q8_MAX_M
    ):
        lp = model_self.candidate_logits_processor
        lm_head = model_self.lm_head
        logits = torch.ops.vllm.dflash2_linear_q8(
            hidden_states, lm_head.weight, q8[0], q8[1], None
        )
        lp._mask_outside_vocab(logits, lm_head)
        values, ids = _radix_topk_or_topk(logits, k)
        org_start = int(lm_head.shard_indices.org_vocab_start_index)
        if lm_head.tp_size > 1 and org_start + logits.shape[-1] < (1 << 30):
            m = values.shape[0]
            vals_i32 = values.float().contiguous().view(torch.int32)
            ids_i32 = (ids.to(torch.int32) + org_start).contiguous()
            packed = torch.cat((vals_i32, ids_i32), dim=-1)
            gathered = tensor_model_parallel_all_gather(packed, dim=-1).view(
                m, lm_head.tp_size, 2, k
            )
            all_vals = gathered[:, :, 0, :].reshape(m, -1).view(torch.float32)
            all_ids = gathered[:, :, 1, :].reshape(m, -1).to(torch.int64)
            values, selected = _topk(all_vals, k)
            ids = all_ids.gather(-1, selected)
        else:
            ids = ids.to(torch.int64) + org_start
            if lm_head.tp_size > 1:
                values = tensor_model_parallel_all_gather(values, dim=-1)
                ids = tensor_model_parallel_all_gather(ids, dim=-1)
                values, selected = _topk(values, k)
                ids = ids.gather(-1, selected)
            values = values.float()
        if lp.scale != 1.0:
            values = values * lp.scale
        if lp.soft_cap is not None:
            values = torch.tanh(values / lp.soft_cap) * lp.soft_cap
        return ids, values
    return model_self.candidate_logits_processor.get_top_k_tokens(
        model_self.lm_head, hidden_states, k
    )


@triton.jit
def _selector_walk_and_cache_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    draft_logits_ptr,
    cached_candidate_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            spec_step_seed(seed, step),
            sample_pos,
            temperature,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        scores_f32 = scores.to(tl.float32)
        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores_f32,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index

        req_state_step = tl.load(req_state_ptr + flat)
        dl_row = draft_logits_row(req_state_step, draft_logits_row_mapping_ptr)
        dl_mask = (dl_row >= 0) & mask
        safe_dl_row = tl.maximum(dl_row, 0).to(tl.int64)
        cache_base = (safe_dl_row * num_steps + step) * top_k
        old_token_ids = tl.load(
            cached_candidate_ptr + cache_base + offsets, mask=dl_mask, other=0
        )
        logits_base = (
            draft_logits_ptr
            + safe_dl_row * draft_logits_stride_0
            + step * draft_logits_stride_1
        )
        tl.store(logits_base + old_token_ids, -float("inf"), mask=dl_mask)
        tl.store(logits_base + candidates, scores_f32, mask=dl_mask)
        tl.store(cached_candidate_ptr + cache_base + offsets, candidates, mask=dl_mask)


def sample_and_cache_opt(
    sampler_self: Any,
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    num_reqs: int,
    sample_pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_logits: Any,
    use_fp64: bool,
) -> None:
    candidate_ids = candidate_ids.contiguous()
    sample_pos = sample_pos.contiguous()
    idx_mapping = idx_mapping.contiguous()
    block_k = triton.next_power_of_2(sampler_self.top_k)
    _selector_walk_and_cache_kernel[(num_reqs,)](
        scores.contiguous(),
        candidate_ids,
        sample_pos,
        idx_mapping,
        temperature,
        seeds,
        draft_tokens,
        sampler_self.scores,
        draft_logits.values,
        sampler_self.cached_candidate_ids,
        draft_logits.row_mapping,
        draft_logits.values.stride(0),
        draft_logits.values.stride(1),
        num_steps=sampler_self.num_steps,
        top_k=sampler_self.top_k,
        BLOCK_K=block_k,
        USE_FP64=use_fp64,
        num_warps=1,
    )
