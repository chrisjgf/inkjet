# SPDX-License-Identifier: Apache-2.0
"""Weight-only 8-bit (int8 or fp8-e4m3, per-output-row fp32 scale) low-M
Triton GEMV for DFlash2 draft projections on Ampere/Blackwell.

Adapted from sxuff/inkling-2-mini-spark gemv_q8.py with sm_86-tuned tiles and
a torch custom_op wrapper so torch.compile + CUDA graphs trace cleanly without
guarding on M.
"""

import os

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

MAX_M = 64


def draft_quant_mode() -> str | None:
    """DFLASH2_DRAFT_QUANT: int8 | fp8 | off (default off)."""
    mode = os.environ.get("DFLASH2_DRAFT_QUANT", "off").lower()
    if mode in ("", "0", "off", "none", "bf16"):
        return None
    if mode not in ("int8", "fp8"):
        raise ValueError(f"DFLASH2_DRAFT_QUANT={mode!r}: expected int8, fp8 or off")
    return mode


def draft_quant_layers_enabled() -> bool:
    return os.environ.get("DFLASH2_DRAFT_QUANT_LAYERS", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@torch.no_grad()
def quantize_rows(
    weight: torch.Tensor,
    mode: str,
    chunk: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric quantization of bf16 `weight` [N, K]."""
    n, k = weight.shape
    dtype = torch.int8 if mode == "int8" else torch.float8_e4m3fn
    q = torch.empty((n, k), dtype=dtype, device=weight.device)
    scale = torch.empty((n,), dtype=torch.float32, device=weight.device)
    qmax = 127.0 if mode == "int8" else 448.0
    for start in range(0, n, chunk):
        rows = weight[start : start + chunk].float()
        s = rows.abs().amax(1).clamp_min(1e-30) / qmax
        v = rows / s[:, None]
        if mode == "int8":
            v = v.round_().clamp_(-127, 127)
        else:
            v = v.clamp_(-448.0, 448.0)
        q[start : start + chunk].copy_(v.to(q.dtype))
        scale[start : start + chunk].copy_(s)
    return q, scale


@triton.jit
def _gemv_q8_kernel(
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
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.program_id(1) * MP + tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.bfloat16))
    acc = acc * tl.load(S + cols, cols < N, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def _config(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """Return (mp, bn, bk, num_warps, num_stages) tuned on RTX A6000 (sm_86)."""
    if m <= 16:
        if n >= 16384:
            return 16, 32, 256, 4, 2
        if n >= 4096 and k <= 2560:
            return 16, 32, 128, 4, 3
        return 16, 32, 256, 4, 3
    mp = 32 if m <= 32 else 64
    if k > 2560:
        return mp, 32, 256, 4, 2 if mp == 64 else 3
    return mp, 64, 128, 4, 2 if mp == 64 else 3


def gemv_q8(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = q.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m:
        mp, bn, bk, warps, stages = _config(m, n, k)
        _gemv_q8_kernel[(triton.cdiv(n, bn), triton.cdiv(m, mp))](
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
            BN=bn,
            BK=bk,
            MP=mp,
            num_warps=warps,
            num_stages=stages,
        )
    return out.view(*lead, n)


def _dflash2_linear_q8_impl(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    m = x.numel() // x.shape[-1] if x.numel() else 0
    if 0 < m <= MAX_M and x.is_cuda and x.dtype == torch.bfloat16:
        return gemv_q8(x, q, scale, bias)
    return F.linear(x, w_bf16, bias)


def _dflash2_linear_q8_fake(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return x.new_empty(*x.shape[:-1], q.shape[0])


direct_register_custom_op(
    op_name="dflash2_linear_q8",
    op_func=_dflash2_linear_q8_impl,
    fake_impl=_dflash2_linear_q8_fake,
)
