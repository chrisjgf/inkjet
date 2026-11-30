# SPDX-License-Identifier: Apache-2.0
"""Weight-only INT8 (W8A16) low-M GEMV/BMM for Inkling-2-Mini target weights.

Symmetric per-row INT8 quantization of bf16 weights, decoded by Triton
kernels on Ampere (sm_86). Tuned for the Inkling-2-Mini TP2 shapes:

- `qkvr`: `[4304, 2304]` bf16 (x_q=x_k=x_v locally, or split at k_start/v_start)
- `wo_ud`: `[2304, 1536]` bf16
- `lm_head`: `[100512, 2304]` bf16 -> fp32
- `controller_down`: `[B, 64, 4608]` bf16 (narrow N -> split-K)
- `controller_gain_forget`: `[B, 4608, 64]` bf16 -> fp32 (tiny K)

Env flags (all default off):
- `INKLING2_TARGET_QUANT`: `"int8"` enables INT8 low-M GEMV for qkvr/wo_ud
- `INKLING2_TARGET_QUANT_LM_HEAD`: `"1"` enables it for lm_head [100512, 2304] -> fp32
- `INKLING2_TARGET_QUANT_CTRL`: `"1"` enables it for the loop controllers
- `INKLING2_TARGET_QUANT_MAX_M`: int, default 32, clamped to <= 64
- `INKLING2_TARGET_QUANT_EVICT`: `"1"` (default) uses evict_first on weight loads

Registered via `direct_register_custom_op` (as a torch.ops.vllm custom op,
so torch.compile + CUDA graphs trace cleanly without guarding on M):
- `torch.ops.vllm.inkling2_target_linear_q8(x, w_bf16, q, scale, bias, out_fp32: bool)`
- `torch.ops.vllm.inkling2_target_qkv_bmm_q8(x_q, x_k, x_v, w_bf16, q, scale, k_start: int, v_start: int)`
"""

import os

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

MAX_M = 64


def target_quant_mode() -> str:
    """INKLING2_TARGET_QUANT: int8_g128 | int8 | off (default off)."""
    return os.environ.get("INKLING2_TARGET_QUANT", "off").strip().lower()


def target_quant_enabled() -> bool:
    """True when INKLING2_TARGET_QUANT enables per-row or group-128 INT8."""
    return target_quant_mode() in ("int8", "int8_g128")


def target_quant_lm_head_mode() -> str:
    """INKLING2_TARGET_QUANT_LM_HEAD: off | 0 | 1 | int8 | int8_g128 (default off).

    When set to `"1"`/`"true"`/`"on"`, inherits `target_quant_mode()` (or `"int8"`
    if `INKLING2_TARGET_QUANT=off`). Setting `"int8_g128"` explicitly enables
    group-128 INT8 on `lm_head` even when attention projections stay BF16.
    """
    raw = os.environ.get("INKLING2_TARGET_QUANT_LM_HEAD", "0").strip().lower()
    if raw in ("0", "false", "no", "off", ""):
        return "off"
    if raw in ("int8", "int8_g128"):
        return raw
    if raw in ("1", "true", "yes", "on"):
        m = target_quant_mode()
        return m if m in ("int8", "int8_g128") else "int8"
    return "off"


def target_quant_lm_head_enabled() -> bool:
    """True when lm_head quantization is enabled."""
    return target_quant_lm_head_mode() in ("int8", "int8_g128")


def target_quant_ctrl_enabled() -> bool:
    """INKLING2_TARGET_QUANT_CTRL: "1" enables INT8 for the loop controllers (default "0")."""
    return os.environ.get("INKLING2_TARGET_QUANT_CTRL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def target_quant_max_m() -> int:
    """INKLING2_TARGET_QUANT_MAX_M: int, default 32, clamped to <= 64."""
    try:
        m = int(os.environ.get("INKLING2_TARGET_QUANT_MAX_M", "32").strip())
    except ValueError:
        m = 32
    return min(max(m, 1), MAX_M)


def evict_first() -> bool:
    """INKLING2_TARGET_QUANT_EVICT: "1" (default) uses eviction_policy="evict_first"."""
    return os.environ.get("INKLING2_TARGET_QUANT_EVICT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


@torch.no_grad()
def quantize_rows_int8(
    weight: torch.Tensor, chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization of bf16 `weight`.

    Accepts [N, K] or [B, N, K]. Returns `(q: int8 [.., K], scale: fp32 [..])`
    with the same leading shape as the weight.
    """
    assert weight.dim() in (2, 3)
    trailing = weight.shape[-1]
    rows_total = weight.numel() // trailing if trailing else 0
    flat = weight.reshape(rows_total, trailing)
    q = torch.empty((rows_total, trailing), dtype=torch.int8, device=weight.device)
    scale = torch.empty((rows_total,), dtype=torch.float32, device=weight.device)
    for start in range(0, rows_total, chunk):
        stop = min(start + chunk, rows_total)
        rows = flat[start:stop].float()
        s = rows.abs().amax(dim=1).clamp_min(1e-30) / 127.0
        v = rows / s[:, None]
        q[start:stop].copy_(v.round_().clamp_(-127, 127).to(torch.int8))
        scale[start:stop].copy_(s)
    return (
        q.reshape(weight.shape).contiguous(),
        scale.reshape(weight.shape[:-1]).contiguous(),
    )


@torch.no_grad()
def quantize_group128_int8(
    weight: torch.Tensor, chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-128 INT8 quantization of 2D bf16 `weight` [N, K].

    Returns `(q: int8 [N, K], scale: fp32 [K // 128, N])`, with `scale`
    transposed to `[G, N]` so every BK=128 tile reads a coalesced `[BN]` slice.
    Cuts worst-row outlier L2 error on Inkling-2-Mini by ~4x vs per-row INT8
    and beats per-row FP8 E4M3 by ~3.6x mean L2 error.
    """
    assert weight.dim() == 2
    n, k = weight.shape
    assert k > 0 and k % 128 == 0, f"group128 requires K % 128 == 0, got {k}"
    g = k // 128
    q = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    scale_t = torch.empty((g, n), dtype=torch.float32, device=weight.device)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        rows = weight[start:stop].float().view(stop - start, g, 128)
        s = rows.abs().amax(dim=2).clamp_min(1e-30) / 127.0  # [c, g]
        v = rows / s[:, :, None]
        q[start:stop].copy_(
            v.round_().clamp_(-127, 127).to(torch.int8).view(stop - start, k)
        )
        scale_t[:, start:stop].copy_(s.transpose(0, 1))
    return q.contiguous(), scale_t.contiguous()


@torch.no_grad()
def quantize_target_int8(
    weight: torch.Tensor, mode: str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch between per-row (`int8`) and group-128 (`int8_g128`) quantization."""
    m = target_quant_mode() if mode is None else mode
    if m == "int8_g128" and weight.dim() == 2 and weight.shape[1] % 128 == 0:
        return quantize_group128_int8(weight)
    return quantize_rows_int8(weight)


# ---------------------------------------------------------------------------
# 2D GEMV: x [..., K] @ q[N, K].T * scale[N]  (+ bias[N])
# ---------------------------------------------------------------------------


def _gemv_config(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """Return (mp, bn, bk, num_warps, num_stages) tuned on RTX A6000 (sm_86)."""
    if m <= 16:
        mp = 16
    elif m <= 32:
        mp = 32
    else:
        mp = 64
    if n >= 16384:  # lm_head: 100512 x 2304
        bn, bk, warps, stages = (32, 256, 4, 2) if mp <= 16 else (64, 128, 4, 3)
    elif mp <= 16:  # qkvr (4304x2304) and wo_ud (2304x1536): 32x128 beats 32x256 by 2x on wo_ud
        bn, bk, warps, stages = 32, 128, 4, 3
    else:  # M=17..64: 64x128 keeps 502 GB/s on qkvr and 11.1us on wo_ud
        bn, bk, warps, stages = 64, 128, 4, 3
    bk = min(bk, max(16, triton.next_power_of_2(k)))
    if mp == 64:
        stages = 2
    return mp, bn, bk, warps, stages


@triton.jit
def _gemv_q8_2d_kernel(
    X,
    W,
    S,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.program_id(1) * MP + tl.arange(0, MP)
    mask_cols = cols < N
    mask_rows = rows < M
    acc = tl.zeros((MP, BN), tl.float32)
    ks = tl.arange(0, BK)
    for _ in range(0, K, BK):
        w_ptrs = W + cols[None, :].to(tl.int64) * SW + ks[:, None]
        mask_w = mask_cols[None, :] & (ks[:, None] < K)
        if EVICT_FIRST:
            w = tl.load(w_ptrs, mask=mask_w, other=0, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs, mask=mask_w, other=0)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            mask=mask_rows[:, None] & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.bfloat16))
        ks += BK
    acc = acc * tl.load(S + cols, mask_cols, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + cols, mask_cols, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        mask_rows[:, None] & mask_cols[None, :],
    )


def gemv_q8_2d(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """bf16 `x [..., K]` @ `q [N, K].T * scale [N]` (+ `bias [N]`)."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = q.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m:
        mp, bn, bk, warps, stages = _gemv_config(m, n, k)
        _gemv_q8_2d_kernel[(triton.cdiv(n, bn), triton.cdiv(m, mp))](
            x2,
            q,
            scale,
            bias,
            out,
            m,
            n,
            k,
            x2.stride(0),
            q.stride(0),
            out.stride(0),
            HAS_BIAS=bias is not None,
            EVICT_FIRST=evict_first(),
            BN=bn,
            BK=bk,
            MP=mp,
            num_warps=warps,
            num_stages=stages,
        )
    return out.view(*lead, n)


@triton.jit
def _gemv_q8_g128_2d_kernel(
    X,
    W,
    S,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SS,
    SY,
    HAS_BIAS: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    BN: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.program_id(1) * MP + tl.arange(0, MP)
    mask_cols = cols < N
    mask_rows = rows < M
    acc = tl.zeros((MP, BN), tl.float32)
    ks = tl.arange(0, 128)
    num_g = K // 128
    for g in range(0, num_g):
        w_ptrs = W + cols[None, :].to(tl.int64) * SW + ks[:, None]
        mask_w = mask_cols[None, :] & (ks[:, None] < K)
        if EVICT_FIRST:
            w = tl.load(w_ptrs, mask=mask_w, other=0, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs, mask=mask_w, other=0)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            mask=mask_rows[:, None] & (ks[None, :] < K),
            other=0,
        )
        s = tl.load(S + g * SS + cols, mask=mask_cols, other=0.0)
        acc += tl.dot(x, w.to(tl.bfloat16)) * s[None, :]
        ks += 128
    if HAS_BIAS:
        acc += tl.load(B + cols, mask_cols, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        mask_rows[:, None] & mask_cols[None, :],
    )


def gemv_q8_g128_2d(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """bf16 `x [..., K]` @ group-128 `q [N, K].T * scale [K//128, N]` (+ `bias [N]`)."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = q.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m:
        if m <= 16:
            mp = 16
        elif m <= 32:
            mp = 32
        else:
            mp = 64
        bn = 32 if mp <= 16 else 64
        warps = 4
        stages = 2 if mp == 64 else 3
        _gemv_q8_g128_2d_kernel[(triton.cdiv(n, bn), triton.cdiv(m, mp))](
            x2,
            q,
            scale,
            bias,
            out,
            m,
            n,
            k,
            x2.stride(0),
            q.stride(0),
            scale.stride(0),
            out.stride(0),
            HAS_BIAS=bias is not None,
            EVICT_FIRST=evict_first(),
            BN=bn,
            MP=mp,
            num_warps=warps,
            num_stages=stages,
        )
    return out.view(*lead, n)


# ---------------------------------------------------------------------------
# 3D BMM: x [B, M, K] @ q[B, N, K].T * scale[B, N]
# ---------------------------------------------------------------------------


def _bmm_config(
    num_sms: int, b: int, n: int, k: int
) -> tuple[int, int, int, int, int, int]:
    """Return (bn, bk, split, k_per_split, num_warps, num_stages).

    Split-K only when the narrow output cannot fill the SMs otherwise (e.g.
    controller_down: N=64 -> few column tiles). Narrow K (controller_gain_forget)
    stays at split=1.
    """
    bk = min(128, max(16, triton.next_power_of_2(k)))
    k_tiles = triton.cdiv(k, bk)
    for bn in (16, 32):
        n_tiles = triton.cdiv(n, bn)
        split = min(32, k_tiles, num_sms // (b * n_tiles))
        if split >= 3:
            tiles_per_split = triton.cdiv(k_tiles, split)
            split = triton.cdiv(k_tiles, tiles_per_split)
            return bn, bk, split, tiles_per_split * bk, 4, 4
    bk = min(256, max(16, triton.next_power_of_2(k)))
    return 32, bk, 1, triton.cdiv(k, bk) * bk, 4, 3


@triton.jit
def _bmm_q8_3d_partial_kernel(
    X,
    W,
    S,
    Y,
    P,
    M,
    N,
    K,
    SXB,
    SXM,
    SWB,
    SWN,
    SYB,
    SYM,
    SPLIT: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    # Program (n, b, s): column tile n of batch b over K range s.
    # With SPLIT > 1 writes unscaled fp32 partials to P [SPLIT, B, MP, N];
    # otherwise writes the scaled output directly.
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    s = tl.program_id(2)
    rows = tl.arange(0, MP)
    cols = pid_n * BN + tl.arange(0, BN)
    mask_cols = cols < N
    k_start = s * K_PER_SPLIT
    mask_rows = rows < M
    acc = tl.zeros((MP, BN), tl.float32)
    ks = k_start + tl.arange(0, BK)
    b64 = b.to(tl.int64)
    x_ptrs = X + b64 * SXB + rows[:, None] * SXM + ks[None, :]
    w_ptrs = W + b64 * SWB + cols[None, :].to(tl.int64) * SWN + ks[:, None]
    for _ in range(0, tl.minimum(K - k_start, K_PER_SPLIT), BK):
        mask_w = mask_cols[None, :] & (ks[:, None] < K)
        if EVICT_FIRST:
            w = tl.load(w_ptrs, mask=mask_w, other=0, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs, mask=mask_w, other=0)
        x = tl.load(
            x_ptrs,
            mask=mask_rows[:, None] & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.bfloat16))
        x_ptrs += BK
        w_ptrs += BK
        ks += BK
    if SPLIT == 1:
        acc = acc * tl.load(S + b * N + cols, mask_cols, other=0)[None, :]
        tl.store(
            Y + b * SYB + rows[:, None] * SYM + cols[None, :],
            acc.to(Y.dtype.element_ty),
            mask_rows[:, None] & mask_cols[None, :],
        )
    else:
        num_b = tl.num_programs(1)
        offs = rows[:, None] * N + cols[None, :]
        mask_p = mask_rows[:, None] & mask_cols[None, :]
        tl.store(
            P + (s * num_b + b) * MP * N + offs,
            acc,
            mask_p,
        )


@triton.jit
def _bmm_q8_3d_reduce_kernel(
    P,
    S,
    Y,
    B,
    M,
    N,
    SPLIT: tl.constexpr,
    MP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Sums fp32 partials in split order (deterministic), applies scale, stores.
    pid = tl.program_id(0)
    total = B * M * N
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    b = offs // (M * N)
    rem = offs % (M * N)
    r = rem // N
    c = rem % N
    base = (b * MP + r) * N + c
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in tl.static_range(SPLIT):
        acc += tl.load(P + i * (B * MP * N) + base, mask)
    scale = tl.load(S + b * N + c, mask)
    tl.store(Y + offs, (acc * scale).to(Y.dtype.element_ty), mask)


def bmm_q8_3d(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """bf16 `x [B, M, K]` @ `q [B, N, K].T * scale [B, N]`."""
    assert x.dim() == 3 and q.dim() == 3
    b, m, k = x.shape
    qb, n, qk = q.shape
    assert qb == b and qk == k
    assert scale.shape == (b, n)
    x = x.contiguous()
    q = q.contiguous()
    scale = scale.contiguous()
    out = torch.empty((b, m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m == 0:
        return out
    num_sms = num_compute_units()
    mp = max(16, triton.next_power_of_2(m))
    bn, bk, split, k_per_split, warps, stages = _bmm_config(num_sms, b, n, k)
    if mp == 64:
        stages = 2
    if split > 1:
        partials = torch.empty(
            (split, b, mp, n), dtype=torch.float32, device=x.device
        )
        _bmm_q8_3d_partial_kernel[(triton.cdiv(n, bn), b, split)](
            x,
            q,
            scale,
            None,
            partials,
            m,
            n,
            k,
            x.stride(0),
            x.stride(1),
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            SPLIT=split,
            K_PER_SPLIT=k_per_split,
            EVICT_FIRST=evict_first(),
            BN=bn,
            BK=bk,
            MP=mp,
            num_warps=warps,
            num_stages=stages,
        )
        BLOCK = 1024
        _bmm_q8_3d_reduce_kernel[(triton.cdiv(b * m * n, BLOCK),)](
            partials,
            scale,
            out,
            b,
            m,
            n,
            SPLIT=split,
            MP=mp,
            BLOCK=BLOCK,
            num_warps=4,
        )
    else:
        _bmm_q8_3d_partial_kernel[(triton.cdiv(n, bn), b, 1)](
            x,
            q,
            scale,
            out,
            None,
            m,
            n,
            k,
            x.stride(0),
            x.stride(1),
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            SPLIT=1,
            K_PER_SPLIT=k_per_split,
            EVICT_FIRST=evict_first(),
            BN=bn,
            BK=bk,
            MP=mp,
            num_warps=warps,
            num_stages=stages,
        )
    return out


# ---------------------------------------------------------------------------
# Grouped qkv bmm: x_q @ W[0, S1).T + x_k @ W[S1, S2).T + x_v @ W[S2, N).T
# ---------------------------------------------------------------------------


@triton.jit
def _segment_input(b, XQ, XK, XV, SXQ, SXK, SXV):
    if b == 0:
        x, stride = XQ, SXQ
    elif b == 1:
        x, stride = XK, SXK
    else:
        x, stride = XV, SXV
    return x, stride


@triton.jit
def _qkv_bmm_q8_kernel(
    XQ,
    XK,
    XV,
    W,
    S,
    Y,
    M,
    N,
    K,
    S1,
    S2,
    SXQ,
    SXK,
    SXV,
    SWN,
    SYM,
    EVICT_FIRST: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    # Columns [0, S1) from XQ, [S1, S2) from XK, [S2, N) from XV. Tiles not
    # straddling a boundary load one x and do one dot.
    n0 = tl.program_id(0) * BN
    n1 = tl.minimum(n0 + BN, N) - 1
    b_lo = (n0 >= S1).to(tl.int32) + (n0 >= S2).to(tl.int32)
    b_hi = (n1 >= S1).to(tl.int32) + (n1 >= S2).to(tl.int32)
    rows = tl.arange(0, MP)
    cols = n0 + tl.arange(0, BN)
    mask_rows = rows < M
    mask_cols = cols < N
    ks = tl.arange(0, BK)
    if b_lo == b_hi:
        x, sx = _segment_input(b_lo, XQ, XK, XV, SXQ, SXK, SXV)
        x_ptrs = x + rows[:, None] * sx + ks[None, :]
        w_ptrs = W + cols[None, :].to(tl.int64) * SWN + ks[:, None]
        acc = tl.zeros((MP, BN), tl.float32)
        for _ in range(0, K, BK):
            mask_w = mask_cols[None, :] & (ks[:, None] < K)
            if EVICT_FIRST:
                w = tl.load(w_ptrs, mask=mask_w, other=0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs, mask=mask_w, other=0)
            xv = tl.load(
                x_ptrs,
                mask=mask_rows[:, None] & (ks[None, :] < K),
                other=0,
            )
            acc += tl.dot(xv, w.to(tl.bfloat16))
            x_ptrs += BK
            w_ptrs += BK
            ks += BK
        result = acc
    else:
        x_lo, sx_lo = _segment_input(b_lo, XQ, XK, XV, SXQ, SXK, SXV)
        x_hi, sx_hi = _segment_input(b_hi, XQ, XK, XV, SXQ, SXK, SXV)
        x_lo_ptrs = x_lo + rows[:, None] * sx_lo + ks[None, :]
        x_hi_ptrs = x_hi + rows[:, None] * sx_hi + ks[None, :]
        w_ptrs = W + cols[None, :].to(tl.int64) * SWN + ks[:, None]
        acc_lo = tl.zeros((MP, BN), tl.float32)
        acc_hi = tl.zeros((MP, BN), tl.float32)
        for _ in range(0, K, BK):
            mask_w = mask_cols[None, :] & (ks[:, None] < K)
            if EVICT_FIRST:
                w = tl.load(w_ptrs, mask=mask_w, other=0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs, mask=mask_w, other=0)
            x_mask = mask_rows[:, None] & (ks[None, :] < K)
            acc_lo += tl.dot(tl.load(x_lo_ptrs, mask=x_mask, other=0), w.to(tl.bfloat16))
            acc_hi += tl.dot(tl.load(x_hi_ptrs, mask=x_mask, other=0), w.to(tl.bfloat16))
            x_lo_ptrs += BK
            x_hi_ptrs += BK
            w_ptrs += BK
            ks += BK
        segment = (cols >= S1).to(tl.int32) + (cols >= S2).to(tl.int32)
        result = tl.where((segment == b_lo)[None, :], acc_lo, acc_hi)
    result = result * tl.load(S + cols, mask_cols, other=0)[None, :]
    tl.store(
        Y + rows[:, None] * SYM + cols[None, :],
        result.to(Y.dtype.element_ty),
        mask_rows[:, None] & mask_cols[None, :],
    )


def qkv_bmm_q8(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    k_start: int,
    v_start: int,
) -> torch.Tensor:
    """One launch of three linears on consecutive row ranges of `q` [N, K].

    Output columns [0, k_start) from x_q, [k_start, v_start) from x_k, and
    the rest from x_v, each [M, K] with M <= 64.
    """
    m, k = x_q.shape
    n = q.shape[0]
    mp = max(16, triton.next_power_of_2(m))
    bn = 32 if mp <= 16 or (v_start - k_start) < 64 else 64
    num_stages = 4 if mp <= 16 else (3 if mp == 32 else 2)
    assert 0 < m <= MAX_M and q.shape == (n, k)
    assert all(
        x.shape == (m, k) and x.stride(1) == 1 and x.dtype == torch.bfloat16
        for x in (x_q, x_k, x_v)
    )
    assert q.stride(1) == 1 and scale.shape == (n,) and scale.stride(0) == 1
    assert 0 < k_start and k_start + bn <= v_start <= n
    assert scale.dtype == torch.float32
    out = torch.empty((m, n), dtype=x_q.dtype, device=x_q.device)
    if m:
        _qkv_bmm_q8_kernel[(triton.cdiv(n, bn),)](
            x_q,
            x_k,
            x_v,
            q,
            scale,
            out,
            m,
            n,
            k,
            k_start,
            v_start,
            x_q.stride(0),
            x_k.stride(0),
            x_v.stride(0),
            q.stride(0),
            out.stride(0),
            EVICT_FIRST=evict_first(),
            BN=bn,
            BK=128,
            MP=mp,
            num_warps=4,
            num_stages=num_stages,
        )
    return out


@triton.jit
def _qkv_bmm_q8_g128_kernel(
    XQ,
    XK,
    XV,
    W,
    S,
    Y,
    M,
    N,
    K,
    S1,
    S2,
    SXQ,
    SXK,
    SXV,
    SWN,
    SS,
    SYM,
    EVICT_FIRST: tl.constexpr,
    BN: tl.constexpr,
    MP: tl.constexpr,
):
    n0 = tl.program_id(0) * BN
    n1 = tl.minimum(n0 + BN, N) - 1
    b_lo = (n0 >= S1).to(tl.int32) + (n0 >= S2).to(tl.int32)
    b_hi = (n1 >= S1).to(tl.int32) + (n1 >= S2).to(tl.int32)
    rows = tl.arange(0, MP)
    cols = n0 + tl.arange(0, BN)
    mask_rows = rows < M
    mask_cols = cols < N
    ks = tl.arange(0, 128)
    num_g = K // 128
    if b_lo == b_hi:
        x, sx = _segment_input(b_lo, XQ, XK, XV, SXQ, SXK, SXV)
        x_ptrs = x + rows[:, None] * sx + ks[None, :]
        w_ptrs = W + cols[None, :].to(tl.int64) * SWN + ks[:, None]
        acc = tl.zeros((MP, BN), tl.float32)
        for g in range(0, num_g):
            mask_w = mask_cols[None, :] & (ks[:, None] < K)
            if EVICT_FIRST:
                w = tl.load(w_ptrs, mask=mask_w, other=0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs, mask=mask_w, other=0)
            xv = tl.load(
                x_ptrs,
                mask=mask_rows[:, None] & (ks[None, :] < K),
                other=0,
            )
            s = tl.load(S + g * SS + cols, mask=mask_cols, other=0.0)
            acc += tl.dot(xv, w.to(tl.bfloat16)) * s[None, :]
            x_ptrs += 128
            w_ptrs += 128
            ks += 128
        result = acc
    else:
        x_lo, sx_lo = _segment_input(b_lo, XQ, XK, XV, SXQ, SXK, SXV)
        x_hi, sx_hi = _segment_input(b_hi, XQ, XK, XV, SXQ, SXK, SXV)
        x_lo_ptrs = x_lo + rows[:, None] * sx_lo + ks[None, :]
        x_hi_ptrs = x_hi + rows[:, None] * sx_hi + ks[None, :]
        w_ptrs = W + cols[None, :].to(tl.int64) * SWN + ks[:, None]
        acc_lo = tl.zeros((MP, BN), tl.float32)
        acc_hi = tl.zeros((MP, BN), tl.float32)
        for g in range(0, num_g):
            mask_w = mask_cols[None, :] & (ks[:, None] < K)
            if EVICT_FIRST:
                w = tl.load(w_ptrs, mask=mask_w, other=0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs, mask=mask_w, other=0)
            x_mask = mask_rows[:, None] & (ks[None, :] < K)
            s = tl.load(S + g * SS + cols, mask=mask_cols, other=0.0)
            w_bf16 = w.to(tl.bfloat16)
            acc_lo += tl.dot(tl.load(x_lo_ptrs, mask=x_mask, other=0), w_bf16) * s[None, :]
            acc_hi += tl.dot(tl.load(x_hi_ptrs, mask=x_mask, other=0), w_bf16) * s[None, :]
            x_lo_ptrs += 128
            x_hi_ptrs += 128
            w_ptrs += 128
            ks += 128
        segment = (cols >= S1).to(tl.int32) + (cols >= S2).to(tl.int32)
        result = tl.where((segment == b_lo)[None, :], acc_lo, acc_hi)
    tl.store(
        Y + rows[:, None] * SYM + cols[None, :],
        result.to(Y.dtype.element_ty),
        mask_rows[:, None] & mask_cols[None, :],
    )


def qkv_bmm_q8_g128(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    k_start: int,
    v_start: int,
) -> torch.Tensor:
    """Group-128 variant of `qkv_bmm_q8`: `scale` has shape `[K // 128, N]`."""
    m, k = x_q.shape
    n = q.shape[0]
    mp = max(16, triton.next_power_of_2(m))
    bn = 32 if mp <= 16 or (v_start - k_start) < 64 else 64
    num_stages = 4 if mp <= 16 else (3 if mp == 32 else 2)
    assert 0 < m <= MAX_M and q.shape == (n, k) and k % 128 == 0
    assert scale.shape == (k // 128, n) and scale.stride(1) == 1 and scale.dtype == torch.float32
    out = torch.empty((m, n), dtype=x_q.dtype, device=x_q.device)
    if m:
        _qkv_bmm_q8_g128_kernel[(triton.cdiv(n, bn),)](
            x_q,
            x_k,
            x_v,
            q,
            scale,
            out,
            m,
            n,
            k,
            k_start,
            v_start,
            x_q.stride(0),
            x_k.stride(0),
            x_v.stride(0),
            q.stride(0),
            scale.stride(0),
            out.stride(0),
            EVICT_FIRST=evict_first(),
            BN=bn,
            MP=mp,
            num_warps=4,
            num_stages=num_stages,
        )
    return out


# ---------------------------------------------------------------------------
# PyTorch custom ops
# ---------------------------------------------------------------------------


def _linear_q8_impl(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_fp32: bool,
) -> torch.Tensor:
    out_dtype = torch.float32 if out_fp32 else x.dtype
    if w_bf16.dim() == 3:
        m = x.shape[1] if x.dim() == 3 and x.shape[-1] == q.shape[-1] else 0
        if (
            0 < m <= target_quant_max_m()
            and bias is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            return bmm_q8_3d(x, q, scale, out_dtype=out_dtype)
        out = (
            torch.bmm(x, w_bf16.transpose(1, 2), out_dtype=torch.float32)
            if out_fp32
            else torch.bmm(x, w_bf16.transpose(1, 2))
        )
        if bias is not None:
            out = out + (bias.to(torch.float32) if out_fp32 else bias)
        return out
    k = x.shape[-1] if x.dim() else 0
    m = x.numel() // k if k else 0
    if (
        0 < m <= target_quant_max_m()
        and x.is_cuda
        and x.dtype == torch.bfloat16
    ):
        if scale.dim() == 2:
            return gemv_q8_g128_2d(x, q, scale, bias, out_dtype=out_dtype)
        return gemv_q8_2d(x, q, scale, bias, out_dtype=out_dtype)
    if out_fp32:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, k)
        out = torch.mm(x2, w_bf16.t(), out_dtype=torch.float32)
        if bias is not None:
            out = out + bias.to(torch.float32)
        return out.view(*lead, w_bf16.shape[0])
    return F.linear(x, w_bf16, bias)


def _linear_q8_fake(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_fp32: bool,
) -> torch.Tensor:
    out_dtype = torch.float32 if out_fp32 else x.dtype
    if w_bf16.dim() == 3:
        return x.new_empty(*x.shape[:-1], q.shape[1], dtype=out_dtype)
    return x.new_empty(*x.shape[:-1], q.shape[0], dtype=out_dtype)


direct_register_custom_op(
    op_name="inkling2_target_linear_q8",
    op_func=_linear_q8_impl,
    fake_impl=_linear_q8_fake,
)


def _qkv_bmm_q8_impl(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    w_bf16: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    k_start: int,
    v_start: int,
) -> torch.Tensor:
    m = x_q.shape[0] if x_q.dim() == 2 else 0
    if (
        0 < m <= target_quant_max_m()
        and x_q.is_cuda
        and x_q.dtype == torch.bfloat16
    ):
        if scale.dim() == 2:
            return qkv_bmm_q8_g128(x_q, x_k, x_v, q, scale, k_start, v_start)
        return qkv_bmm_q8(x_q, x_k, x_v, q, scale, k_start, v_start)
    return torch.cat(
        [
            F.linear(x_q, w_bf16[:k_start]),
            F.linear(x_k, w_bf16[k_start:v_start]),
            F.linear(x_v, w_bf16[v_start:]),
        ],
        dim=-1,
    )


def _qkv_bmm_q8_fake(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    w_bf16: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    k_start: int,
    v_start: int,
) -> torch.Tensor:
    return x_q.new_empty(*x_q.shape[:-1], q.shape[0])


direct_register_custom_op(
    op_name="inkling2_target_qkv_bmm_q8",
    op_func=_qkv_bmm_q8_impl,
    fake_impl=_qkv_bmm_q8_fake,
)
