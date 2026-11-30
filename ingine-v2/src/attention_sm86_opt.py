# SPDX-License-Identifier: Apache-2.0
"""Opt-in sm_86 (Ampere, RTX A6000) attention & conv-tail optimizations for Inkling2.

All levers default to OFF ("0"):
- `INKLING2_ATTN_SM86=1`:
    1. Coalesced 128-bit `K` load (`K + kv_ptrs[:, None] + offs_d[None, :]` + `tl.dot(q, tl.trans(k))`),
       `eviction_policy="evict_first"` on far keys, and `V` loaded after softmax (bit-exact).
    2. Local-window prefill (`WINDOW > 0, MODE == 0`) 3-interval interior-split kernel with
       `num_stages=2` (`BLOCK_N=64`) or `num_stages=3` (`BLOCK_N=32`) so dynamic shared memory stays
       well under RTX A6000 (`sm_86`)'s 101,376-byte limit.
    3. Full-layer prefill (`WINDOW == 0, MODE == 0`) FlashInfer HND FAR + Triton NEAR hybrid
       (`num_stages=3` for `sm_86`), gated by `INKLING2_ATTN_FI_HYBRID` (default `"1"` when
       `INKLING2_ATTN_SM86=1`).
- `INKLING2_CONV_TAIL=1`:
    `InklingConvTailManager(DFlashSlidingWindowManager)` adapted to `vllm-0.34.0rc1.dev1149`,
    backing only each chunk's trailing conv-state tail + replay/prefix boundaries instead of
    allocating blocks across the entire prefill chunk across all 48 conv caches.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_SHEAR_TILE = tl.constexpr(128)

MODE_OUT_LSE = 0
MODE_GATED = 1
MODE_PARTIAL = 2

_SM86_FI_WRAPPERS: dict[torch.device, Any] = {}
_CONV_TAIL_INSTALLED = False


def attn_sm86_enabled() -> bool:
    return os.environ.get("INKLING2_ATTN_SM86", "0") == "1"


def conv_tail_enabled() -> bool:
    return os.environ.get("INKLING2_CONV_TAIL", "0") == "1"


def _is_ampere_gpu() -> bool:
    return bool(
        current_platform.is_cuda() and not current_platform.has_device_capability(90)
    )


def _get_sm86_fi_wrapper(device: torch.device):
    w = _SM86_FI_WRAPPERS.get(device)
    if w is None:
        import flashinfer

        ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=device)
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="HND")
        _SM86_FI_WRAPPERS[device] = w
    return w


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
    half = tl.arange(0, D // 2)
    pair = tl.load(
        ptr.to(tl.pointer_type(tl.uint16))
        + tl.multiple_of(offsets // 2, D // 2)[:, None]
        + half[None, :],
        mask=mask[:, None],
        other=0,
    )
    lo, hi = tl.inline_asm_elementwise(
        "{ .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $2; mov.b32 {$0, $1}, pair; }",
        "=h,=h,h",
        [pair],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=1,
    )
    return tl.interleave(lo, hi).to(dtype)


@triton.jit
def _rel_attention_sm86_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    Gate,
    Sink,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if not DRAFT:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h

    num_far = 0
    if WINDOW == 0 and not DRAFT:
        far_hi = (pos_lo - E + 1) // BLOCK_N
        num_far = tl.minimum(
            tl.maximum(far_hi - n_lo - split + num_splits - 1, 0) // num_splits,
            num_iters,
        )
    for i in range(num_far):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + offs_n
        page = tl.load(block_table + keys // PAGE)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        if K.dtype.element_ty.primitive_bitwidth == 8:
            k = _load_fp8_kv(K, kv_ptrs, keys >= 0, q.dtype, D)
        else:
            k = tl.load(
                K + kv_ptrs[:, None] + offs_d[None, :], eviction_policy="evict_first"
            ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if V.dtype.element_ty.primitive_bitwidth == 8:
            v = _load_fp8_kv(V, kv_ptrs, keys >= 0, q.dtype, D)
        else:
            v = tl.load(
                V + kv_ptrs[:, None] + offs_d[None, :], eviction_policy="evict_first"
            ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for i in range(num_far, num_iters):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        if K.dtype.element_ty.primitive_bitwidth == 8:
            k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D)
        else:
            k = tl.load(
                K + kv_ptrs[:, None] + offs_d[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if not DRAFT:
            in_extent = visible & (dist < E) & row_valid[:, None]
            bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if V.dtype.element_ty.primitive_bitwidth == 8:
            v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)
        else:
            v = tl.load(
                V + kv_ptrs[:, None] + offs_d[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
            + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(
            Lse + head * stride_lse_h + token * stride_lse_t,
            lse2 * 0.6931471805599453,
            mask=row_valid,
        )
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        if not DRAFT:
            gate = tl.load(
                Gate + token[:, None] * stride_gate + cols,
                mask=row_valid[:, None],
                other=0.0,
            )
            sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
            o = o * _sigmoid(gate.to(tl.float32))
            o = o * _sigmoid(lse2 * 0.6931471805599453 - sink.to(tl.float32))[:, None]
        tl.store(
            Out + token[:, None] * stride_out_t + cols,
            o.to(Out.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


@triton.jit
def _rel_attention_local_prefill_sm86_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """sm_86 fast local-window prefill kernel (num_stages<=3 for 100 KB smem cap)."""
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1

    n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = (tl.minimum(pos_hi + 1, seqlen_k) + BLOCK_N - 1) // BLOCK_N

    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h

    int_lo = tl.maximum(n_lo, tl.cdiv(tl.maximum(pos_hi - (WINDOW - 1), 0), BLOCK_N))
    int_hi = tl.minimum(n_hi, (pos_lo + 1) // BLOCK_N)
    int_hi = tl.maximum(int_hi, int_lo)
    int_lo = tl.minimum(int_lo, n_hi)

    for n in range(n_lo, int_lo):
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & (dist < WINDOW) & key_valid[None, :]
        bias = tl.load(
            rel_row[:, None] + keys[None, :], mask=visible & row_valid[:, None], other=0.0
        )
        s = tl.where(visible, s + bias.to(tl.float32) * LOG2E, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for n in range(int_lo, int_hi):
        keys = n * BLOCK_N + offs_n
        page = tl.load(block_table + keys // PAGE)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(K + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        bias = tl.load(
            rel_row[:, None] + keys[None, :], mask=row_valid[:, None], other=0.0
        )
        s += bias.to(tl.float32) * LOG2E
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for n in range(int_hi, n_hi):
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & (dist < WINDOW) & key_valid[None, :]
        bias = tl.load(
            rel_row[:, None] + keys[None, :], mask=visible & row_valid[:, None], other=0.0
        )
        s = tl.where(visible, s + bias.to(tl.float32) * LOG2E, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    tl.store(
        Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :],
        o,
        mask=row_valid[:, None],
    )
    tl.store(
        Lse + head * stride_lse_h + token * stride_lse_t,
        lse2 * 0.6931471805599453,
        mask=row_valid,
    )


@triton.jit
def _rel_attention_near_sm86_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    FarLens,
    FarOut,
    FarLse,
    Out,
    Lse,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    stride_fo_t,
    stride_fo_h,
    stride_fl_t,
    stride_fl_h,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1

    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    far_len_tile = tl.load(FarLens + (q_start + first_tok).to(tl.int64))
    if far_len_tile > 0:
        n_lo = far_len_tile // BLOCK_N
        flse = tl.load(
            FarLse + token * stride_fl_t + head * stride_fl_h,
            mask=row_valid,
            other=float("-inf"),
        ).to(tl.float32)
        fout = tl.load(
            FarOut
            + token[:, None] * stride_fo_t
            + head[:, None] * stride_fo_h
            + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        m_i = flse
        l_i = tl.where(row_valid & (flse > float("-inf")), 1.0, 0.0)
        acc = fout
    else:
        n_lo = 0
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

    n_hi = (tl.minimum(pos_hi + 1, seqlen_k) + BLOCK_N - 1) // BLOCK_N
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h

    far_hi = tl.minimum(n_hi, tl.maximum(n_lo, (pos_lo - E + 1) // BLOCK_N))
    int_lo = tl.minimum(
        n_hi, tl.maximum(far_hi, tl.cdiv(tl.maximum(pos_hi - (E - 1), 0), BLOCK_N))
    )
    int_hi = tl.maximum(int_lo, tl.minimum(n_hi, (pos_lo + 1) // BLOCK_N))

    for n in range(n_lo, far_hi):
        keys = n * BLOCK_N + offs_n
        page = tl.load(block_table + keys // PAGE)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(K + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for n in range(far_hi, int_lo):
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s = tl.where(visible, s + bias.to(tl.float32) * LOG2E, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for n in range(int_lo, int_hi):
        keys = n * BLOCK_N + offs_n
        page = tl.load(block_table + keys // PAGE)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(K + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        bias = tl.load(
            rel_row[:, None] + keys[None, :], mask=row_valid[:, None], other=0.0
        )
        s += bias.to(tl.float32) * LOG2E
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for n in range(int_hi, n_hi):
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s = tl.where(visible, s + bias.to(tl.float32) * LOG2E, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    tl.store(
        Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :],
        o,
        mask=row_valid[:, None],
    )
    tl.store(
        Lse + head * stride_lse_h + token * stride_lse_t,
        lse2 * 0.6931471805599453,
        mask=row_valid,
    )


@triton.jit
def _rel_attention_near_causal_sm86_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    FarRowIdx,
    FarOut,
    FarLse,
    Out,
    Lse,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    stride_fo_t,
    stride_fo_h,
    stride_fl_t,
    stride_fl_h,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1

    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    far_row = tl.load(FarRowIdx + token, mask=row_valid, other=-1).to(tl.int64)
    has_far = row_valid & (far_row >= 0)
    safe_far = tl.maximum(far_row, 0)
    flse = tl.load(
        FarLse + safe_far * stride_fl_t + head * stride_fl_h,
        mask=has_far,
        other=float("-inf"),
    ).to(tl.float32)
    fout = tl.load(
        FarOut
        + safe_far[:, None] * stride_fo_t
        + head[:, None] * stride_fo_h
        + offs_d[None, :],
        mask=has_far[:, None],
        other=0.0,
    ).to(tl.float32)
    m_i = flse
    l_i = tl.where(has_far & (flse > float("-inf")), 1.0, 0.0)
    acc = fout

    n_lo = tl.maximum(pos_lo - (E - 1), 0) // BLOCK_N
    n_hi = (tl.minimum(pos_hi + 1, seqlen_k) + BLOCK_N - 1) // BLOCK_N
    int_lo = tl.maximum(n_lo, tl.cdiv(tl.maximum(pos_hi - (E - 1), 0), BLOCK_N))
    int_hi = tl.minimum(n_hi, (pos_lo + 1) // BLOCK_N)
    int_hi = tl.maximum(int_hi, int_lo)
    int_lo = tl.minimum(int_lo, n_hi)

    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h

    for n in range(n_lo, int_lo):
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & (dist < E) & key_valid[None, :]
        bias = tl.load(
            rel_row[:, None] + keys[None, :], mask=visible & row_valid[:, None], other=0.0
        )
        s = tl.where(visible, s + bias.to(tl.float32) * LOG2E, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for n in range(int_lo, int_hi):
        keys = n * BLOCK_N + offs_n
        page = tl.load(block_table + keys // PAGE)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(K + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        bias = tl.load(
            rel_row[:, None] + keys[None, :], mask=row_valid[:, None], other=0.0
        )
        s += bias.to(tl.float32) * LOG2E
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for n in range(int_hi, n_hi):
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & (dist < E) & key_valid[None, :]
        bias = tl.load(
            rel_row[:, None] + keys[None, :], mask=visible & row_valid[:, None], other=0.0
        )
        s = tl.where(visible, s + bias.to(tl.float32) * LOG2E, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    tl.store(
        Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :],
        o,
        mask=row_valid[:, None],
    )
    tl.store(
        Lse + head * stride_lse_h + token * stride_lse_t,
        lse2 * 0.6931471805599453,
        mask=row_valid,
    )


def rel_attention_full_hybrid_sm86(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    rel_logits: torch.Tensor,
    *,
    md: Any,
    num_decodes: int,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    q_lens_cpu: np.ndarray,
    seq_lens_cpu: np.ndarray,
    max_query_len: int,
    softmax_scale: float,
) -> bool:
    """sm_86 full-layer prefill hybrid: FlashInfer HND FAR + Triton NEAR (num_stages=3)."""
    if (
        not attn_sm86_enabled()
        or not _is_ampere_gpu()
        or os.environ.get("INKLING2_ATTN_FI_HYBRID", "1") == "0"
        or lse is None
        or q.dtype != torch.bfloat16
        or kv_cache.dtype != torch.bfloat16
        or kv_cache.ndim != 4
    ):
        return False
    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return False
    page, num_kv_heads = key_cache.shape[1:3]
    if (
        kv_cache.shape[1] != num_kv_heads
        or kv_cache.shape[2] != page
        or kv_cache.shape[3] != 2 * head_dim
    ):
        return False
    num_reqs = cache_seqlens.shape[0]
    if (
        len(q_lens_cpu) != num_reqs
        or len(seq_lens_cpu) != num_reqs
        or int(q_lens_cpu.sum()) != num_tokens
    ):
        return False
    min_sk = int(os.environ.get("INKLING2_ATTN_FI_MIN_SK", "8192"))
    if max((int(s) for s in seq_lens_cpu), default=0) < min_sk:
        return False

    group = num_heads // num_kv_heads
    tokens_per_tile = 128 // group
    extent = rel_logits.shape[2] - 256
    block_n = 32
    align_k = max(page, block_n)

    plan_cache = getattr(md, "_sm86_fi_plan_cache", None)
    if plan_cache is None:
        plan_cache = {}
        try:
            md._sm86_fi_plan_cache = plan_cache
        except Exception:
            pass
    plan_key = (
        num_decodes,
        num_tokens,
        num_heads,
        num_kv_heads,
        head_dim,
        page,
        extent,
    )
    cached = plan_cache.get(plan_key)

    if cached is None:
        try:
            use_causal = os.environ.get("INKLING2_SM86_NO_CAUSAL_FI") != "1" and all(
                (int(seq_lens_cpu[r]) - int(q_lens_cpu[r])) < 65536
                for r in range(num_reqs)
            )
            if use_causal:
                qo_indptr = [0]
                kv_indptr = [0]
                far_reqs_c: list[tuple[int, int]] = []
                kv_last_page_len = []
                far_row_idx = np.full(num_tokens, -1, dtype=np.int32)
                q_ranges: list[tuple[int, int]] = []
                max_far_pages = 0
                tok_off = 0
                far_tok_off = 0
                for r in range(num_reqs):
                    ql = int(q_lens_cpu[r])
                    sk = int(seq_lens_cpu[r])
                    past = sk - ql
                    if sk > extent:
                        skip = max(0, extent - past)
                        far_q_len = ql - skip
                        far_kv_len = sk - extent
                        if far_q_len > 0 and far_kv_len > 0:
                            far_row_idx[tok_off + skip : tok_off + ql] = np.arange(
                                far_tok_off, far_tok_off + far_q_len, dtype=np.int32
                            )
                            q_ranges.append((tok_off + skip, tok_off + ql))
                            far_tok_off += far_q_len
                            qo_indptr.append(far_tok_off)
                            n_pages = (far_kv_len + page - 1) // page
                            if n_pages > max_far_pages:
                                max_far_pages = n_pages
                            far_reqs_c.append((r, n_pages))
                            kv_indptr.append(kv_indptr[-1] + n_pages)
                            kv_last_page_len.append(far_kv_len - (n_pages - 1) * page)
                    tok_off += ql
                if max_far_pages == 0:
                    plan_cache[plan_key] = (False, False, None, None, None)
                    return False
                bt_cpu = (
                    block_table[:, :max_far_pages].to("cpu", non_blocking=False).numpy()
                )
                kv_indices_np = np.concatenate(
                    [bt_cpu[r, :np_r] for r, np_r in far_reqs_c]
                ).astype(np.int32, copy=False)
                fi_wrapper = _get_sm86_fi_wrapper(q.device)
                fi_wrapper.plan(
                    torch.tensor(qo_indptr, dtype=torch.int32),
                    torch.tensor(kv_indptr, dtype=torch.int32),
                    torch.from_numpy(kv_indices_np),
                    torch.tensor(kv_last_page_len, dtype=torch.int32),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    page,
                    causal=True,
                    sm_scale=softmax_scale,
                    q_data_type=torch.bfloat16,
                    kv_data_type=torch.bfloat16,
                )
                far_row_gpu = torch.from_numpy(far_row_idx).to(
                    q.device, non_blocking=True
                )
                cached = (True, True, fi_wrapper, far_row_gpu, q_ranges)
                plan_cache[plan_key] = cached
            else:
                chunk_q = 24 * tokens_per_tile
                qo_indptr = [0]
                kv_indptr = [0]
                far_reqs: list[tuple[int, int]] = []
                kv_last_page_len = []
                far_lens_tok = np.zeros(num_tokens, dtype=np.int32)
                max_far_pages = 0
                tok_off = 0
                for r in range(num_reqs):
                    ql = int(q_lens_cpu[r])
                    sk = int(seq_lens_cpu[r])
                    past = sk - ql
                    sub_step = chunk_q if (ql > chunk_q and past < 65536) else ql
                    pos_in_req = 0
                    while pos_in_req < ql:
                        sub_len = min(sub_step, ql - pos_in_req)
                        sub_past = past + pos_in_req
                        far_len = max(0, ((sub_past - extent + 1) // align_k) * align_k)
                        far_lens_tok[tok_off : tok_off + sub_len] = far_len
                        qo_indptr.append(qo_indptr[-1] + sub_len)
                        if far_len > 0:
                            n_pages = far_len // page
                            if n_pages > max_far_pages:
                                max_far_pages = n_pages
                            far_reqs.append((r, n_pages))
                            kv_indptr.append(kv_indptr[-1] + n_pages)
                            kv_last_page_len.append(page)
                        else:
                            kv_indptr.append(kv_indptr[-1])
                            kv_last_page_len.append(0)
                        tok_off += sub_len
                        pos_in_req += sub_len
                if max_far_pages == 0:
                    plan_cache[plan_key] = (False, False, None, None, None)
                    return False
                bt_cpu = (
                    block_table[:, :max_far_pages].to("cpu", non_blocking=False).numpy()
                )
                kv_indices_np = np.concatenate(
                    [bt_cpu[r, :np_r] for r, np_r in far_reqs]
                ).astype(np.int32, copy=False)
                fi_wrapper = _get_sm86_fi_wrapper(q.device)
                fi_wrapper.plan(
                    torch.tensor(qo_indptr, dtype=torch.int32),
                    torch.tensor(kv_indptr, dtype=torch.int32),
                    torch.from_numpy(kv_indices_np),
                    torch.tensor(kv_last_page_len, dtype=torch.int32),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    page,
                    causal=False,
                    sm_scale=softmax_scale,
                    q_data_type=torch.bfloat16,
                    kv_data_type=torch.bfloat16,
                )
                far_lens_gpu = torch.from_numpy(far_lens_tok).to(
                    q.device, non_blocking=True
                )
                cached = (True, False, fi_wrapper, far_lens_gpu, None)
                plan_cache[plan_key] = cached
        except Exception:
            return False

    any_far, is_causal, fi_wrapper, far_meta_gpu, q_ranges = cached
    if not any_far:
        return False

    q_in = q if q.is_contiguous() else q.contiguous()
    kc_fi, vc_fi = kv_cache.split(head_dim, dim=-1)
    grid = (triton.cdiv(max_query_len, tokens_per_tile), num_kv_heads, num_reqs)

    if is_causal:
        if len(q_ranges) == 1:
            lo, hi = q_ranges[0]
            q_far = q_in[lo:hi]
        else:
            q_far = torch.cat([q_in[lo:hi] for lo, hi in q_ranges], dim=0)
        far_out, far_lse = fi_wrapper.run(q_far, (kc_fi, vc_fi), return_lse=True)
        _rel_attention_near_causal_sm86_kernel[grid](
            q_in,
            key_cache,
            value_cache,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            far_meta_gpu,
            far_out,
            far_lse,
            out,
            lse,
            softmax_scale,
            q_in.stride(0),
            q_in.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            rel_logits.stride(0),
            block_table.stride(0),
            far_out.stride(0),
            far_out.stride(1),
            far_lse.stride(0),
            far_lse.stride(1),
            out.stride(0),
            out.stride(1),
            lse.stride(0),
            lse.stride(1),
            H=num_heads,
            G=group,
            D=head_dim,
            E=extent,
            PAGE=page,
            BLOCK_M=128,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )
        return True

    far_out, far_lse = fi_wrapper.run(q_in, (kc_fi, vc_fi), return_lse=True)
    _rel_attention_near_sm86_kernel[grid](
        q_in,
        key_cache,
        value_cache,
        rel_logits,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        far_meta_gpu,
        far_out,
        far_lse,
        out,
        lse,
        softmax_scale,
        q_in.stride(0),
        q_in.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel_logits.stride(0),
        block_table.stride(0),
        far_out.stride(0),
        far_out.stride(1),
        far_lse.stride(0),
        far_lse.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        BLOCK_M=128,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )
    return True


def _block_m(max_query_len: int, group: int) -> int:
    rows = max_query_len * group
    return 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128


def rel_attention_sm86(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    rel_logits: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
) -> None:
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1
    assert mode != MODE_GATED or num_splits == 1
    draft = rel_logits is None
    extent = 0
    if rel_logits is not None:
        extent = rel_logits.shape[2] - 256
        assert rel_logits.stride(1) == rel_logits.shape[2]
        assert rel_logits.stride(2) == 1
    if mode == MODE_GATED and not draft:
        assert gate is not None and sinks is not None
        assert gate.stride(1) == sinks.stride(1) == 1

    block_m = _block_m(max_query_len, group)
    tokens_per_tile = block_m // group
    num_reqs = cache_seqlens.shape[0]
    ampere = _is_ampere_gpu()

    if (
        mode == MODE_OUT_LSE
        and window > 0
        and not draft
        and num_splits == 1
        and block_m >= 128
        and key_cache.element_size() == 2
        and ampere
        and lse is not None
    ):
        grid_loc = (triton.cdiv(max_query_len, tokens_per_tile), num_kv_heads, num_reqs)
        _loc_bn64 = num_tokens <= 4096
        _rel_attention_local_prefill_sm86_kernel[grid_loc](
            q,
            key_cache,
            value_cache,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            out,
            lse,
            softmax_scale,
            q.stride(0),
            q.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            rel_logits.stride(0),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            lse.stride(0),
            lse.stride(1),
            H=num_heads,
            G=group,
            D=head_dim,
            E=extent,
            PAGE=page,
            WINDOW=window,
            BLOCK_M=block_m,
            BLOCK_N=64 if _loc_bn64 else 32,
            num_warps=8 if _loc_bn64 else 4,
            num_stages=2 if _loc_bn64 else 3,
        )
        return

    rel = q if rel_logits is None else rel_logits
    gate = q if gate is None else gate
    sinks = q if sinks is None else sinks
    if lse is None:
        lse = out
    grid = (
        triton.cdiv(max_query_len, tokens_per_tile),
        num_kv_heads * num_splits,
        num_reqs,
    )
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    elif mode == MODE_GATED:
        assert out.is_contiguous()
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        assert out.is_contiguous() and lse.is_contiguous()
        out_strides = (0, 0, 0, 0)
    _full_dec_128 = (not draft) and (window == 0) and (block_m <= 32) and ampere
    block_n = (
        (64 if window else 32)
        if block_m >= 128
        else (128 if ((window or _full_dec_128) and block_m <= 32) else 64)
    )
    # Keep dynamic shared memory strictly below 100 KB on sm_86.
    stages = (2 if block_n >= 64 else 3) if block_m >= 128 else 2
    _rel_attention_sm86_kernel[grid](
        q,
        key_cache,
        value_cache,
        rel,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse,
        gate,
        sinks,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel.stride(0),
        block_table.stride(0),
        *out_strides,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=(8 if window else 4) if block_m >= 128 else (8 if _full_dec_128 else 4),
        num_stages=stages,
    )


def maybe_install_conv_tail_manager() -> bool:
    """Install `InklingConvTailManager` when `INKLING2_CONV_TAIL=1` (idempotent)."""
    global _CONV_TAIL_INSTALLED
    if not conv_tail_enabled():
        return False
    if _CONV_TAIL_INSTALLED:
        return True

    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core.kv_cache_coordinator import replay_boundaries
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashSlidingWindowManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    class InklingConvTailManager(DFlashSlidingWindowManager):
        """Conv-state cache manager backing only each chunk's trailing tail + replay boundaries."""

        find_longest_cache_hit = classmethod(
            SlidingWindowManager.find_longest_cache_hit.__func__
        )
        reachable_block_mask = classmethod(
            SlidingWindowManager.reachable_block_mask.__func__
        )

        _boundaries: dict[str, tuple[int, ...]] = {}

        @classmethod
        def max_admission_blocks(
            cls, config, block_size, max_in_flight_tokens, max_model_len
        ):
            n = super().max_admission_blocks(
                config, block_size, max_in_flight_tokens, max_model_len
            )
            assert n is not None
            return n + 3 * cdiv(config.params.sliding_window - 1, block_size)

        def _boundary_blocks(self, request_id: str, lo: int, hi: int) -> list[int]:
            align = self.cache_hit_alignment_tokens or self.block_size
            need = cdiv(self.manager_config.params.sliding_window - 1, self.block_size)
            out: set[int] = set()
            for boundary in self._boundaries.get(request_id, ()):
                end = (boundary // align * align) // self.block_size
                out.update(range(max(end - need, lo), min(end, hi)))
            return sorted(out)

        def get_num_blocks_to_allocate(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=False,
            prefill_end=0,
        ) -> int:
            n = super().get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end,
            )
            held = len(self.req_to_blocks.get(request_id, ())) + len(
                new_computed_blocks
            )
            unbacked = self._num_unbacked_leading_blocks(num_tokens_main_model)
            return n + len(self._boundary_blocks(request_id, held, unbacked))

        def allocate_new_blocks(
            self, request_id: str, num_tokens: int, num_tokens_main_model: int
        ) -> list:
            start = len(self.req_to_blocks.get(request_id, ()))
            out = super().allocate_new_blocks(
                request_id, num_tokens, num_tokens_main_model
            )
            blocks = self.req_to_blocks[request_id]
            pick = [
                i
                for i in self._boundary_blocks(request_id, start, len(blocks))
                if blocks[i].is_null
            ]
            if pick:
                new = self.block_pool.get_new_blocks(len(pick))
                for i, block in zip(pick, new):
                    blocks[i] = block
                    out[i - start] = block
                if self._record_new_block_ids:
                    self.new_block_ids.extend(b.block_id for b in new)
            return out

        def pop_blocks_for_free(self, request_id: str):
            self._boundaries.pop(request_id, None)
            return super().pop_blocks_for_free(request_id)

    orig_allocate_slots = KVCacheManager.allocate_slots

    def _conv_tail_allocate_slots(self, request, *args, **kwargs):
        co = self.coordinator
        boundaries = replay_boundaries(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=co.block_pool.num_hash_lookahead_tokens,
        )
        junction = getattr(request, "shared_prefix_boundary", 0)
        InklingConvTailManager._boundaries[request.request_id] = (
            (*boundaries, junction) if junction else boundaries
        )
        return orig_allocate_slots(self, request, *args, **kwargs)

    def _conv_tail_kv_cache_config(self, vllm_config):
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self._dtype,
        )
        return InklingConvTailManager.layer_config(
            spec,
            sliding_window=self.sliding_window,
            num_speculative_tokens=vllm_config.num_speculative_tokens,
            max_in_flight_steps=vllm_config.max_concurrent_batches,
            num_lookahead_tokens=vllm_config.num_lookahead_tokens,
        )

    # The class travels inside the KV-cache config (pickled TP worker -> EngineCore),
    # so it must be importable by name as `<this module>.InklingConvTailManager`.
    InklingConvTailManager.__module__ = __name__
    InklingConvTailManager.__qualname__ = "InklingConvTailManager"
    globals()["InklingConvTailManager"] = InklingConvTailManager

    InklingConvState.get_kv_cache_config = _conv_tail_kv_cache_config
    KVCacheManager.allocate_slots = _conv_tail_allocate_slots
    _CONV_TAIL_INSTALLED = True
    return True


def __getattr__(name: str):
    # Unpickling in the EngineCore process: install lazily (also patches allocate_slots there).
    if name == "InklingConvTailManager":
        os.environ.setdefault("INKLING2_CONV_TAIL", "1")
        if maybe_install_conv_tail_manager() and name in globals():
            return globals()[name]
    raise AttributeError(name)
