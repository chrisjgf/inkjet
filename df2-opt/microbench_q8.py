import time, torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton

@triton.jit
def _gemv_q8_kernel(
    X, W, S, Y, M, N, K, SX, SW, SY,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr,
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
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )

def quantize_rows(w):
    n, k = w.shape
    q = torch.empty((n, k), dtype=torch.int8, device=w.device)
    sc = torch.empty((n,), dtype=torch.float32, device=w.device)
    for st in range(0, n, 8192):
        r = w[st:st+8192].float()
        s = r.abs().amax(1).clamp_min(1e-30) / 127.0
        q[st:st+8192].copy_((r / s[:, None]).round_().clamp_(-127, 127).to(torch.int8))
        sc[st:st+8192].copy_(s)
    return q, sc

def bench(fn, warmup=15, iters=60):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

torch.manual_seed(0)
shapes = [
    ("lm_head_tp2", 100512, 2304, [7, 28]),
    ("qkv_tp2",     3072,   2304, [8, 32]),
    ("o_tp2",       2304,   2048, [8, 32]),
    ("gate_up_tp2", 6912,   2304, [8, 32]),
    ("down_tp2",    2304,   3456, [8, 32]),
    ("fc_repl",     2304,   9216, [8, 32]),
]
tiles = [
    (32, 256, 4, 2),
    (32, 256, 4, 3),
    (32, 128, 4, 3),
    (64, 128, 4, 3),
    (64, 256, 4, 2),
    (64, 128, 8, 3),
    (16, 256, 4, 3),
]
for name, n, k, ms in shapes:
    w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
    q, sc = quantize_rows(w)
    for m in ms:
        x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        ref = F.linear(x, w)
        t_bf16 = bench(lambda: F.linear(x, w))
        mp = 16 if m <= 16 else 32
        best = None
        for bn, bk, nw, ns in tiles:
            out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            grid = (triton.cdiv(n, bn), triton.cdiv(m, mp))
            try:
                t = bench(lambda: _gemv_q8_kernel[grid](x, q, sc, out, m, n, k, x.stride(0), q.stride(0), out.stride(0), BN=bn, BK=bk, MP=mp, num_warps=nw, num_stages=ns))
            except Exception as ex:
                continue
            if best is None or t < best[0]:
                best = (t, (bn, bk, nw, ns), out.clone())
        t_q8, cfg, out_q8 = best
        diff = (ref.float() - out_q8.float()).abs().max().item()
        bw_bf16 = (n * k * 2) / (t_bf16 * 1e-3) / 1e9
        bw_q8 = (n * k * 1) / (t_q8 * 1e-3) / 1e9
        print(f"{name:12s} M={m:2d} N={n:6d} K={k:4d} | bf16={t_bf16*1000:6.1f}us ({bw_bf16:5.0f} GB/s) | q8={t_q8*1000:6.1f}us ({bw_q8:5.0f} GB/s) cfg={cfg} | save={(t_bf16-t_q8)*1000:+6.1f}us ({t_bf16/t_q8:.2f}x) maxdiff={diff:.4f}")
