#!/usr/bin/env python3
"""Tests and microbenchmarks for ingine-opt kernels.

Part 1 (src/target_gemv_q8.py): INT8 low-M target GEMV ops
(quantize_rows_int8, gemv_q8_2d, qkv_bmm_q8, bmm_q8_3d) and their registered
torch.ops.vllm.* custom ops (incl. M > max_m BF16 fallback and CUDA graph
capture + replay).

Part 2 (src/csrc, inkling2_sm86_ops): fused sm_86 CUDA ops (conv_mix, attn_res,
pair_rms_norm, blend_rms_norm, up_blend_rms) vs the vLLM Triton reference ops,
plus CUDA graph capture + replay for all five.

Run inside titan's vllm-venv-df2-opt (torch, vllm, triton, and the compiled
inkling2_sm86_ops):

    python3 tests/test_kernels.py [--bench] [--only <substring>]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]

# Part 1 reads its env flags in target_gemv_q8, most likely at import time:
# set them before the module is imported. Keeping max_m small makes the
# fallback test cheap; the direct-function tests never consult the flags.
os.environ.setdefault("INKLING2_TARGET_QUANT", "1")
os.environ.setdefault("INKLING2_TARGET_QUANT_LM_HEAD", "1")
os.environ.setdefault("INKLING2_TARGET_QUANT_CTRL", "1")
os.environ.setdefault("INKLING2_TARGET_QUANT_EVICT", "1")
os.environ.setdefault("INKLING2_TARGET_QUANT_MAX_M", "4")

PASS = [0]
FAIL = [0]
FAILURES: list[tuple[str, str]] = []
TESTS: list[tuple[str, object]] = []


def test(name: str):
    def deco(fn):
        def wrapper():
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - one failing test must not hide the rest
                FAIL[0] += 1
                FAILURES.append((name, repr(e)))
                print(f"FAIL {name}: {e!r}")
            else:
                PASS[0] += 1
                print(f"ok   {name}")

        wrapper.__name__ = name
        TESTS.append((name, wrapper))
        return wrapper

    return deco


def row_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    """Minimum per-row cosine similarity between [M, N] tensors."""
    a32 = a.float()
    b32 = b.float()
    denom = a32.norm(dim=1) * b32.norm(dim=1)
    cos = (a32 * b32).sum(dim=1) / denom.clamp_min(1e-30)
    return cos.min().item()


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def dequant_bf16_2d(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.to(torch.float32) * scale[:, None]).to(torch.bfloat16)


def dequant_bf16_3d(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.to(torch.float32) * scale[:, :, None]).to(torch.bfloat16)


def close_bf16(a: torch.Tensor, b: torch.Tensor, what: str, rtol=0.02, atol=0.02):
    assert torch.allclose(a.float(), b.float(), rtol=rtol, atol=atol), (
        f"{what}: max diff {max_diff(a, b):.6f}"
    )


def close_fp32(a: torch.Tensor, b: torch.Tensor, what: str, rtol=1e-3, atol=1e-4):
    assert torch.allclose(a.float(), b.float(), rtol=rtol, atol=atol), (
        f"{what}: max diff {max_diff(a, b):.6f}"
    )


# ----------------------------------------------------------------/ loaders

def load_part1():
    """Import target_gemv_q8: the repo checkout first, then installed vllm."""
    src_mod = REPO_ROOT / "src" / "target_gemv_q8.py"
    if src_mod.exists():
        spec = importlib.util.spec_from_file_location("target_gemv_q8", src_mod)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    try:
        from vllm.models.inkling2.nvidia.ops import target_gemv_q8 as installed

        return installed
    except ImportError:
        pass
    raise SystemExit(
        "Part 1: src/target_gemv_q8.py not found and no installed "
        "vllm.models.inkling2.nvidia.ops.target_gemv_q8 — pi-1 has not "
        "produced the module yet."
    )


def load_part2():
    """Import the compiled inkling2_sm86_ops extension."""
    cand_dirs = [
        REPO_ROOT / "build",
        REPO_ROOT / "build" / "lib",
    ]
    env_dir = os.environ.get("INKLING2_SM86_OPS_DIR")
    if env_dir:
        cand_dirs.append(Path(env_dir))
    for d in cand_dirs:
        if d.exists() and list(d.glob("inkling2_sm86_ops*.so")):
            sys.path.insert(0, str(d))
            break
    try:
        import inkling2_sm86_ops  # noqa: F401

        return inkling2_sm86_ops
    except ImportError as e:
        raise SystemExit(
            f"Part 2: inkling2_sm86_ops not importable: {e}\n"
            f"Build it first: python3 {REPO_ROOT}/src/csrc/build.py"
        )


# -------------------------------------------------------------/ reference impl

def reference_conv_mix(
    x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
    query_start, stream_offset, stream_width, conv_out, residual, addend,
    stack, last, queries, norm_weight, norm_eps, eps,
):
    """The exact titan Ampere path: short_conv + attn_res (vLLM Triton)."""
    from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
    from vllm.models.inkling2.nvidia.ops.sconv import short_conv

    short_conv(
        x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
        query_start, stream_offset, stream_width, addend, residual, conv_out,
    )
    return attn_res(
        stack,
        conv_out if last is None else last,
        None if last is None else conv_out,
        queries, norm_weight, norm_eps, True, eps,
    )


def op_conv_mix(
    x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
    query_start, stream_offset, stream_width, conv_out, residual, addend,
    stack, last, queries, norm_weight, norm_eps, eps,
):
    return torch.ops.inkling2_sm86.conv_mix(
        x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
        query_start, stream_offset, stream_width, conv_out, residual, addend,
        stack, last, queries, norm_weight, norm_eps, eps,
    )


def reference_attn_res(stack, last, addend, queries, norm_weight, norm_eps,
                      normalize_values, eps):
    from vllm.models.inkling2.nvidia.ops.attn_res import attn_res

    return attn_res(stack, last, addend, queries, norm_weight, norm_eps,
                    normalize_values, eps)


def op_attn_res(stack, last, addend, queries, norm_weight, norm_eps,
                normalize_values, eps):
    return torch.ops.inkling2_sm86.attn_res(
        stack, last, addend, queries, norm_weight, norm_eps,
        normalize_values, eps,
    )


def reference_pair_rms_norm(dest, message):
    from vllm.models.inkling2.nvidia.ops.loop import pair_rms_norm

    return pair_rms_norm(dest, message)


def op_pair_rms_norm(dest, message, eps=1e-6):
    return torch.ops.inkling2_sm86.pair_rms_norm(dest, message, eps)


def reference_blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps):
    from vllm.models.inkling2.nvidia.ops.loop import blend_rms_norm

    return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)


def op_blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps):
    return torch.ops.inkling2_sm86.blend_rms_norm(
        dest, message, gain_forget, norm_weight, norm_eps
    )


def reference_up_blend_rms(hidden, up_weight, up_scale, dest, message,
                          norm_weight, norm_eps):
    """bmm(hidden, up_weight^T) in fp32, then blend_rms_norm — the model path."""
    if up_scale is not None:
        # int8 W8A16 path: exact per-channel scale, fp32 dot (matches the kernel)
        w_deq = up_weight.to(torch.float32) * up_scale[:, :, None]
        gain_forget = torch.bmm(hidden.to(torch.float32), w_deq.transpose(1, 2))
    else:
        gain_forget = torch.bmm(hidden, up_weight.transpose(1, 2), out_dtype=torch.float32)
    return reference_blend_rms_norm(dest, message, gain_forget, norm_weight,
                                    norm_eps)


def op_up_blend_rms(hidden, up_weight, up_scale, dest, message,
                    norm_weight, norm_eps):
    return torch.ops.inkling2_sm86.up_blend_rms(
        hidden, up_weight, up_scale, dest, message, norm_weight, norm_eps
    )


# -----------------------------------------------------------/ conv_mix inputs

# Generation params for the conv_mix cases. Row layout (T tokens):
#   1 request (T < 8) or two requests split at T//2 (T >= 8); req1 starts at
#   batch row T//2 and gets positions [8, 8 + T//2) so its first tokens read
#   pre-cached taps (positions < current batch); padding rows get slot -1.
def make_conv_mix_case(
    T: int,
    N_STACK: int,
    Q: int,
    seed: int,
    D: int = 192,
    stream_width: int = 48,
    padding: bool = True,
    stack_padded: bool = False,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    num_heads = D // stream_width
    block_size = 4

    req_split = T // 2 if T >= 8 else T
    req_count = 2 if req_split < T else 1

    positions = torch.arange(T, dtype=torch.int64, device="cuda")
    seq_idx = torch.zeros(T, dtype=torch.int32, device="cuda")
    query_start = torch.zeros(T, dtype=torch.int32, device="cuda")
    if req_count == 2:
        positions[req_split:] = 8 + torch.arange(T - req_split, dtype=torch.int64, device="cuda")
        seq_idx[req_split:] = 1
        query_start[req_split:] = req_split

    padding_rows = set()
    if padding and T >= 4:
        padding_rows = {T // 3, T // 2}

    max_blocks = 8
    num_blocks = req_count * max_blocks
    block_table = torch.zeros(req_count, max_blocks, dtype=torch.int32, device="cuda")
    next_phys = 0
    for r in range(req_count):
        block_table[r] = torch.arange(
            next_phys, next_phys + max_blocks, dtype=torch.int32, device="cuda"
        )
        next_phys += max_blocks

    slot_mapping = torch.zeros(T, dtype=torch.int64, device="cuda")
    for t in range(T):
        req = int(seq_idx[t])
        pos = int(positions[t])
        slot = int(block_table[req, pos // block_size]) * block_size + pos % block_size
        slot_mapping[t] = -1 if t in padding_rows else slot

    cache = torch.randn(
        num_blocks, num_heads, block_size, stream_width,
        dtype=torch.bfloat16, device="cuda", generator=g,
    )
    x = torch.randn(T, D, dtype=torch.bfloat16, device="cuda", generator=g)
    conv_weight = torch.randn(D, 4, dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
    conv_out = torch.zeros(T, D, dtype=torch.bfloat16, device="cuda")

    # stack: [N_STACK, T, D] bf16, either packed or strided with a pad
    if stack_padded:
        pad = 8
        buf = torch.randn(
            (N_STACK - 1) * (T * D + pad) + T * D,
            dtype=torch.bfloat16, device="cuda", generator=g,
        )
        stack = buf.as_strided((N_STACK, T, D), (T * D + pad, D, 1))
    else:
        stack = torch.randn(N_STACK, T, D, dtype=torch.bfloat16, device="cuda", generator=g)

    queries = torch.randn(Q, D, dtype=torch.float32, device="cuda", generator=g) / (D ** 0.5)
    return {
        "x": x,
        "conv_weight": conv_weight,
        "cache": cache,
        "positions": positions,
        "block_table": block_table,
        "seq_idx": seq_idx,
        "slot_mapping": slot_mapping,
        "query_start": query_start,
        "stream_offset": 0,
        "stream_width": stream_width,
        "conv_out": conv_out,
        "stack": stack,
        "queries": queries,
        "num_heads": num_heads,
        "block_size": block_size,
        "padding_rows": padding_rows,
    }


# -----------------------------------------------------------------/ main run

def run_conv_mix_case(
    name: str,
    T: int,
    N_STACK: int,
    Q: int,
    seed: int,
    D: int = 192,
    stream_width: int = 48,
    with_residual: bool = False,
    with_addend: bool = False,
    with_last: bool = False,
    with_norm: bool = True,
    norm_dtype: torch.dtype = torch.bfloat16,
    stack_padded: bool = False,
):
    case = make_conv_mix_case(T, N_STACK, Q, seed, D=D, stream_width=stream_width,
                              stack_padded=stack_padded)

    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    full_cache = case["cache"].clone()
    cases_residual = (
        torch.randn(T, D, dtype=torch.bfloat16, device="cuda", generator=g) if with_residual else None
    )
    addend = (
        torch.randn(T, D, dtype=torch.bfloat16, device="cuda", generator=g) if with_addend else None
    )
    last = (
        torch.randn(T, D, dtype=torch.bfloat16, device="cuda", generator=g) if with_last else None
    )
    norm_weight = None
    if with_norm:
        norm_weight = torch.randn(Q, D, dtype=norm_dtype, device="cuda", generator=g)

    norm_eps = 1e-6
    eps = 1e-6

    def build():
        cache = full_cache.clone()
        conv_out = torch.zeros(T, D, dtype=torch.bfloat16, device="cuda")
        return cache, conv_out

    # Reference path: short_conv + attn_res (vLLM Triton).
    cache_ref, conv_out_ref = build()
    out_ref = reference_conv_mix(
        case["x"], case["conv_weight"], cache_ref, case["positions"],
        case["block_table"], case["seq_idx"], case["slot_mapping"],
        case["query_start"], case["stream_offset"], case["stream_width"],
        conv_out_ref, cases_residual, addend, case["stack"],
        last, case["queries"], norm_weight, norm_eps, eps,
    )

    # Fused op.
    cache_op, conv_out_op = build()
    out_op = op_conv_mix(
        case["x"], case["conv_weight"], cache_op, case["positions"],
        case["block_table"], case["seq_idx"], case["slot_mapping"],
        case["query_start"], case["stream_offset"], case["stream_width"],
        conv_out_op, cases_residual, addend, case["stack"],
        last, case["queries"], norm_weight, norm_eps, eps,
    )

    assert out_op.shape == out_ref.shape, f"{name}: out shape {out_op.shape} vs {out_ref.shape}"
    assert out_op.dtype == out_ref.dtype, f"{name}: out dtype {out_op.dtype} vs {out_ref.dtype}"
    # The cache is an exact bf16 copy of x at the written slots.
    assert torch.equal(cache_op, cache_ref), f"{name}: cache mismatch"
    t_conv_out = conv_out_op.float()
    r_conv_out = conv_out_ref.float()
    close_bf16(t_conv_out, r_conv_out, f"{name} conv_out")
    if with_norm:
        close_bf16(out_op, out_ref, f"{name} out")
    else:
        close_fp32(out_op, out_ref, f"{name} out", rtol=1e-3, atol=1e-4)

    # No-norm path: out is the fp32 mixes; check the docstring contract.
    if not with_norm:
        assert out_op.dtype == torch.float32 and out_ref.dtype == torch.float32


def run_attn_res_case(
    name: str,
    N_STACK: int,
    Q: int,
    T: int,
    seed: int,
    normalize_values: bool,
    with_addend: bool = False,
    with_norm: bool = True,
    norm_dtype: torch.dtype = torch.bfloat16,
    D: int = 192,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    stack = torch.randn(N_STACK, T, D, dtype=torch.bfloat16, device="cuda", generator=g)
    last = torch.randn(T, D, dtype=torch.bfloat16, device="cuda", generator=g)
    addend = (
        torch.randn(T, D, dtype=torch.bfloat16, device="cuda", generator=g) if with_addend else None
    )
    queries = torch.randn(Q, D, dtype=torch.float32, device="cuda", generator=g) / (D ** 0.5)
    norm_weight = (
        torch.randn(Q, D, dtype=norm_dtype, device="cuda", generator=g) if with_norm else None
    )
    eps = 1e-6
    norm_eps = 1e-6

    out_ref = reference_attn_res(stack, last, addend, queries, norm_weight,
                                norm_eps, normalize_values, eps)
    out_op = op_attn_res(stack, last, addend, queries, norm_weight,
                          norm_eps, normalize_values, eps)

    assert out_op.shape == out_ref.shape, f"{name}: shape {out_op.shape} vs {out_ref.shape}"
    assert out_op.dtype == out_ref.dtype, f"{name}: dtype {out_op.dtype} vs {out_ref.dtype}"
    if with_norm:
        close_bf16(out_op, out_ref, f"{name} out")
    else:
        close_fp32(out_op, out_ref, f"{name} out")


def run_loop_case(
    name: str,
    S: int,
    T: int,
    D: int,
    R: int,
    seed: int,
    expand_dest: bool = False,
    expand_norm: bool = False,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dest = torch.randn(1, T, D, dtype=torch.float32, device="cuda", generator=g)
    if expand_dest:
        dest = dest.expand(S, -1, -1)
    else:
        dest = dest.repeat(S, 1, 1)
    message = torch.randn(S, T, D, dtype=torch.float32, device="cuda", generator=g)
    norm_weight = torch.randn(1, D, dtype=torch.float32, device="cuda", generator=g)
    if expand_norm:
        norm_weight = norm_weight.expand(S, -1)
    else:
        norm_weight = norm_weight.repeat(S, 1)

    # pair_rms_norm
    out_ref = reference_pair_rms_norm(dest, message)
    out_op = op_pair_rms_norm(dest, message, 1e-6)
    assert out_op.shape == out_ref.shape and out_op.dtype == out_ref.dtype, name
    close_bf16(out_op, out_ref, f"{name} pair_rms_norm")

    # blend_rms_norm
    gain_forget = torch.randn(S, T, 2 * D, dtype=torch.float32, device="cuda", generator=g)
    out_ref = reference_blend_rms_norm(dest, message, gain_forget, norm_weight, 1e-6)
    out_op = op_blend_rms_norm(dest, message, gain_forget, norm_weight, 1e-6)
    assert out_op.shape == out_ref.shape and out_op.dtype == out_ref.dtype, name
    close_bf16(out_op, out_ref, f"{name} blend_rms_norm")

    # up_blend_rms: bf16 lossless path
    hidden = torch.randn(S, T, R, dtype=torch.bfloat16, device="cuda", generator=g)
    up_w = torch.randn(S, 2 * D, R, dtype=torch.bfloat16, device="cuda", generator=g) * 0.05
    out_ref = reference_up_blend_rms(hidden, up_w, None, dest, message, norm_weight, 1e-6)
    out_op = op_up_blend_rms(hidden, up_w, None, dest, message, norm_weight, 1e-6)
    assert out_op.shape == out_ref.shape and out_op.dtype == out_ref.dtype, name
    close_bf16(out_op, out_ref, f"{name} up_blend_rms bf16")

    # up_blend_rms: int8 W8A16 path
    up_w_int = torch.randint(-127, 128, (S, 2 * D, R), dtype=torch.int8, device="cuda", generator=g)
    up_scale = torch.rand(S, 2 * D, dtype=torch.float32, device="cuda", generator=g).abs() / 20 + 1e-4
    out_ref = reference_up_blend_rms(hidden, up_w_int, up_scale, dest, message, norm_weight, 1e-6)
    out_op = op_up_blend_rms(hidden, up_w_int, up_scale, dest, message, norm_weight, 1e-6)
    assert out_op.shape == out_ref.shape and out_op.dtype == out_ref.dtype, name
    # The int8 path quantizes the weight; compare with looser tolerance.
    close_bf16(out_op, out_ref, f"{name} up_blend_rms int8", rtol=0.05, atol=0.05)


# -----------------------------------------------------------------/ graphs

def graph_check(name: str, fn, reset=None):
    """Capture fn() in a CUDA graph, replay, and compare against a fresh eager call."""
    if reset is not None:
        reset()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()  # warmup on a side stream
    torch.cuda.current_stream().wait_stream(stream)
    if reset is not None:
        reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fn()
    graph.replay()
    torch.cuda.synchronize()

    if reset is not None:
        reset()
    torch.cuda.synchronize()
    eager_out = fn()
    torch.cuda.synchronize()

    if isinstance(captured, torch.Tensor) and isinstance(eager_out, torch.Tensor):
        assert torch.equal(captured, eager_out), f"{name}: graph replay mismatch"
    graph.replay()
    torch.cuda.synchronize()


# -------------------------------------------------------------/ benchmarks

def bench(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters  # ms


def gb_s(bytes_moved, ms):
    return bytes_moved / (ms * 1e-3) / 1e9


def bench_part1(mod):
    print("=== Part 1 microbenchmarks (qkvr 4304x2304, controller_down 3x64x4608) ===")
    savings = {}
    for m in (1, 8, 32):
        savings[m] = 0.0
        w = torch.randn(4304, 2304, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = mod.quantize_rows_int8(w)
        x = torch.randn(m, 2304, dtype=torch.bfloat16, device="cuda")
        t_ref = bench(lambda: F.linear(x, w))
        t_new = bench(lambda: mod.gemv_q8_2d(x, q, sc))
        bytes_new = 4304 * 2304 + 4304 * 4 + m * 2304 * 2 + m * 4304 * 2
        bytes_ref = 4304 * 2304 * 2 + m * 2304 * 2 + m * 4304 * 2
        print(
            f"  gemv_q8_2d M={m:2d}: bf16={t_ref*1000:7.1f}us ({gb_s(bytes_ref, t_ref):6.0f} GB/s) "
            f"| q8={t_new*1000:7.1f}us ({gb_s(bytes_new, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[m] += t_ref - t_new

        # qkv_bmm_q8: k_start=3276 (NOT a multiple of 32), v_start=3788
        x_q = torch.randn(m, 2304, dtype=torch.bfloat16, device="cuda")
        x_k = torch.randn(m, 2304, dtype=torch.bfloat16, device="cuda")
        x_v = torch.randn(m, 2304, dtype=torch.bfloat16, device="cuda")

        def qkv_ref():
            return torch.cat(
                [F.linear(x_q, w[:3276]), F.linear(x_k, w[3276:3788]), F.linear(x_v, w[3788:])],
                dim=1,
            )

        t_ref = bench(qkv_ref)
        t_new = bench(lambda: mod.qkv_bmm_q8(x_q, x_k, x_v, q, sc, 3276, 3788))
        bytes_new = 4304 * 2304 + 4304 * 4 + 3 * m * 2304 * 2 + m * 4304 * 2
        bytes_ref = 4304 * 2304 * 2 + 3 * m * 2304 * 2 + m * 4304 * 2
        print(
            f"  qkv_bmm_q8 M={m:2d}: bf16={t_ref*1000:7.1f}us ({gb_s(bytes_ref, t_ref):6.0f} GB/s) "
            f"| q8={t_new*1000:7.1f}us ({gb_s(bytes_new, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[m] += t_ref - t_new

    for m in (1, 8, 32):
        w = torch.randn(3, 64, 4608, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = mod.quantize_rows_int8(w)
        x = torch.randn(3, m, 4608, dtype=torch.bfloat16, device="cuda")
        t_ref = bench(lambda: torch.bmm(x, w.transpose(1, 2)))
        t_new = bench(lambda: mod.bmm_q8_3d(x, q, sc))
        bytes_new = 3 * 64 * 4608 + 3 * 64 * 4 + 3 * m * 4608 * 2 + 3 * m * 64 * 2
        bytes_ref = 3 * 64 * 4608 * 2 + 3 * m * 4608 * 2 + 3 * m * 64 * 2
        print(
            f"  bmm_q8_3d M={m:2d}: bf16={t_ref*1000:7.1f}us ({gb_s(bytes_ref, t_ref):6.0f} GB/s) "
            f"| q8={t_new*1000:7.1f}us ({gb_s(bytes_new, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[m] += t_ref - t_new
    return savings


def bench_part2():
    from vllm.models.inkling2.nvidia.ops.attn_res import attn_res as vllm_attn_res
    from vllm.models.inkling2.nvidia.ops.loop import (
        blend_rms_norm as vllm_blend,
        pair_rms_norm as vllm_pair,
    )

    print("=== Part 2 microbenchmarks (D=2304, T in {1,8,32}) ===")
    savings = {}
    for T in (1, 8, 32):
        savings[T] = 0.0
        D, H, W_out = 2304, 4, 576
        N_STACK, Q = 3, 3
        del H, W_out
        stack = torch.randn(N_STACK, T, D, dtype=torch.bfloat16, device="cuda")
        last = torch.randn(T, D, dtype=torch.bfloat16, device="cuda")
        queries = torch.randn(Q, D, dtype=torch.float32, device="cuda") / (D ** 0.5)
        norm_weight = torch.randn(Q, D, dtype=torch.bfloat16, device="cuda")

        # attn_res
        t_ref = bench(lambda: vllm_attn_res(stack, last, None, queries, norm_weight, 1e-6, True, 1e-6))
        t_new = bench(lambda: op_attn_res(stack, last, None, queries, norm_weight, 1e-6, True, 1e-6))
        bytes_sz = (N_STACK + 1) * T * D * 2 + Q * T * D * 2
        print(
            f"  attn_res T={T:2d}: ref={t_ref*1000:7.1f}us ({gb_s(bytes_sz, t_ref):6.0f} GB/s) "
            f"| cuda={t_new*1000:7.1f}us ({gb_s(bytes_sz, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[T] += t_ref - t_new

        # pair_rms_norm
        dest = torch.randn(3, T, D, dtype=torch.float32, device="cuda")
        message = torch.randn(3, T, D, dtype=torch.float32, device="cuda")
        t_ref = bench(lambda: vllm_pair(dest, message))
        t_new = bench(lambda: op_pair_rms_norm(dest, message, 1e-6))
        bytes_sz = 2 * 3 * T * D * 4 + 3 * T * 2 * D * 2
        print(
            f"  pair_rms T={T:2d}: ref={t_ref*1000:7.1f}us ({gb_s(bytes_sz, t_ref):6.0f} GB/s) "
            f"| cuda={t_new*1000:7.1f}us ({gb_s(bytes_sz, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[T] += t_ref - t_new

        # blend_rms_norm
        gain_forget = torch.randn(3, T, 2 * D, dtype=torch.float32, device="cuda")
        t_ref = bench(lambda: vllm_blend(dest, message, gain_forget, norm_weight, 1e-6))
        t_new = bench(lambda: op_blend_rms_norm(dest, message, gain_forget, norm_weight, 1e-6))
        bytes_sz = 2 * 3 * T * D * 4 + 3 * T * 2 * D * 4 + 3 * T * D * 2
        print(
            f"  blend_rms T={T:2d}: ref={t_ref*1000:7.1f}us ({gb_s(bytes_sz, t_ref):6.0f} GB/s) "
            f"| cuda={t_new*1000:7.1f}us ({gb_s(bytes_sz, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[T] += t_ref - t_new

        # up_blend_rms (bf16)
        hidden = torch.randn(3, T, 64, dtype=torch.bfloat16, device="cuda")
        up_w = torch.randn(3, 2 * D, 64, dtype=torch.bfloat16, device="cuda") * 0.05
        t_ref = bench(lambda: reference_up_blend_rms(hidden, up_w, None, dest, message, norm_weight, 1e-6))
        t_new = bench(lambda: op_up_blend_rms(hidden, up_w, None, dest, message, norm_weight, 1e-6))
        bytes_sz = 3 * T * 64 * 2 + 3 * 2 * D * 64 * 2 + 2 * 3 * T * D * 4 + 3 * T * D * 2
        print(
            f"  up_blend T={T:2d}: ref={t_ref*1000:7.1f}us ({gb_s(bytes_sz, t_ref):6.0f} GB/s) "
            f"| cuda={t_new*1000:7.1f}us ({gb_s(bytes_sz, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[T] += t_ref - t_new

    # conv_mix (fused vs short_conv + attn_res) at T=1 and T=32
    for T in (1, 32):
        case = make_conv_mix_case(T, 3, 3, 42, D=2304, stream_width=576)
        addend = torch.randn(T, 2304, dtype=torch.bfloat16, device="cuda")
        last = torch.randn(T, 2304, dtype=torch.bfloat16, device="cuda")

        def ref_run():
            cache = case["cache"].clone()
            conv_out = torch.zeros(T, 2304, dtype=torch.bfloat16, device="cuda")
            return reference_conv_mix(
                case["x"], case["conv_weight"], cache, case["positions"],
                case["block_table"], case["seq_idx"], case["slot_mapping"],
                case["query_start"], case["stream_offset"], case["stream_width"],
                conv_out, None, addend, case["stack"], last,
                case["queries"], None, 1e-6, 1e-6,
            )

        def new_run():
            cache = case["cache"].clone()
            conv_out = torch.zeros(T, 2304, dtype=torch.bfloat16, device="cuda")
            return op_conv_mix(
                case["x"], case["conv_weight"], cache, case["positions"],
                case["block_table"], case["seq_idx"], case["slot_mapping"],
                case["query_start"], case["stream_offset"], case["stream_width"],
                conv_out, None, addend, case["stack"], last,
                case["queries"], None, 1e-6, 1e-6,
            )

        t_ref = bench(ref_run)
        t_new = bench(new_run)
        bytes_sz = case["x"].numel() * 2 + T * 2304 * 2 * 2 + 3 * T * 2304 * 2 + 3 * T * 2304 * 2
        print(
            f"  conv_mix T={T:2d}: ref={t_ref*1000:7.1f}us ({gb_s(bytes_sz, t_ref):6.0f} GB/s) "
            f"| cuda={t_new*1000:7.1f}us ({gb_s(bytes_sz, t_new):6.0f} GB/s) "
            f"| save={(t_ref-t_new)*1000:+7.1f}us ({t_ref/t_new:.2f}x)"
        )
        savings[T] = savings.get(T, 0.0) + (t_ref - t_new)
    return savings


# -----------------------------------------------------------------/ tests

def build_tests(part1, part2_ext):
    @test("quantize 2D bf16")
    def _():
        w = torch.randn(288, 512, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        assert q.dtype == torch.int8 and sc.dtype == torch.float32
        assert q.shape == (288, 512) and sc.shape == (288,)
        assert int(q.abs().max()) <= 127 and bool((sc > 0).all())
        wr = q.to(torch.float32) * sc[:, None]
        err = (wr - w.float()).abs().max().item()
        assert err <= sc.max().item() / 2 + 1e-6, err

    @test("quantize 2D fp32 (lm_head)")
    def _():
        w = torch.randn(256, 256, dtype=torch.float32, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        assert q.dtype == torch.int8 and sc.dtype == torch.float32
        wr = q.to(torch.float32) * sc[:, None]
        err = (wr - w.float()).abs().max().item()
        assert err <= sc.max().item() / 2 + 1e-6, err

    @test("quantize 3D controller_down")
    def _():
        w = torch.randn(3, 64, 4608, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        assert q.shape == (3, 64, 4608) and sc.shape == (3, 64)
        assert q.dtype == torch.int8 and sc.dtype == torch.float32
        assert bool((sc > 0).all())

    @test("gemv qkvr M in [1,4,8,16,32]")
    def _():
        w = torch.randn(4304, 2304, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        w_deq = dequant_bf16_2d(q, sc)
        for m in (1, 4, 8, 16, 32):
            x = torch.randn(m, 2304, dtype=torch.bfloat16, device="cuda")
            out = part1.gemv_q8_2d(x, q, sc)
            assert out.shape == (m, 4304) and out.dtype == torch.bfloat16
            ref = F.linear(x, w_deq)
            ref_orig = F.linear(x, w)
            assert max_diff(out, ref) < 0.05, max_diff(out, ref)
            assert row_cos(out, ref) > 0.9999, row_cos(out, ref)
            assert row_cos(out, ref_orig) > 0.9995, row_cos(out, ref_orig)

    @test("gemv wo_ud M in [1,4,8,16,32]")
    def _():
        w = torch.randn(2304, 1536, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        w_deq = dequant_bf16_2d(q, sc)
        for m in (1, 4, 8, 16, 32):
            x = torch.randn(m, 1536, dtype=torch.bfloat16, device="cuda")
            out = part1.gemv_q8_2d(x, q, sc)
            assert out.shape == (m, 2304) and out.dtype == torch.bfloat16
            ref = F.linear(x, w_deq)
            ref_orig = F.linear(x, w)
            assert max_diff(out, ref) < 0.05, max_diff(out, ref)
            assert row_cos(out, ref) > 0.9999, row_cos(out, ref)
            assert row_cos(out, ref_orig) > 0.9995, row_cos(out, ref_orig)

    @test("gemv lm_head fp32 M in [1,4,8,16,32]")
    def _():
        w = torch.randn(100512, 2304, dtype=torch.float32, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        w_deq = dequant_bf16_2d(q, sc)
        for m in (1, 4, 8, 16, 32):
            x = torch.randn(m, 2304, dtype=torch.bfloat16, device="cuda")
            out = part1.gemv_q8_2d(x, q, sc, out_dtype=torch.float32)
            assert out.shape == (m, 100512) and out.dtype == torch.float32
            ref = F.linear(x, w_deq)
            ref_orig = F.linear(x.float(), w)
            assert max_diff(out, ref) < 0.05, max_diff(out, ref)
            assert row_cos(out, ref) > 0.9999, row_cos(out, ref)
            assert row_cos(out, ref_orig) > 0.9995, row_cos(out, ref_orig)

    @test("qkv_bmm_q8 boundary-straddling M in [1,7,8,16,32]")
    def _():
        n, k = 4304, 2304
        k_start, v_start = 3276, 3788  # 3276 is NOT a multiple of 32
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        w_deq = dequant_bf16_2d(q, sc)
        for m in (1, 7, 8, 16, 32):
            x_q = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            x_k = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            x_v = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            out = part1.qkv_bmm_q8(x_q, x_k, x_v, q, sc, k_start, v_start)
            assert out.shape == (m, n) and out.dtype == torch.bfloat16
            ref = torch.cat(
                [F.linear(x_q, w_deq[:k_start]), F.linear(x_k, w_deq[k_start:v_start]), F.linear(x_v, w_deq[v_start:])],
                dim=1,
            )
            ref_orig = torch.cat(
                [F.linear(x_q, w[:k_start]), F.linear(x_k, w[k_start:v_start]), F.linear(x_v, w[v_start:])],
                dim=1,
            )
            assert max_diff(out, ref) < 0.05, max_diff(out, ref)
            assert row_cos(out, ref) > 0.9999, row_cos(out, ref)
            assert row_cos(out, ref_orig) > 0.9995, row_cos(out, ref_orig)

    @test("bmm_q8_3d controller_down M in [1,8,16,32]")
    def _():
        w = torch.randn(3, 64, 4608, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        w_deq = dequant_bf16_3d(q, sc)
        for m in (1, 8, 16, 32):
            x = torch.randn(3, m, 4608, dtype=torch.bfloat16, device="cuda")
            out = part1.bmm_q8_3d(x, q, sc)
            assert out.shape == (3, m, 64) and out.dtype == torch.bfloat16
            ref = torch.bmm(x, w_deq.transpose(1, 2))
            ref_orig = torch.bmm(x, w.transpose(1, 2))
            assert max_diff(out, ref) < 0.05, max_diff(out, ref)
            assert row_cos(out.reshape(3 * m, 64), ref.reshape(3 * m, 64)) > 0.9999, (
                row_cos(out.reshape(3 * m, 64), ref.reshape(3 * m, 64))
            )
            assert row_cos(out.reshape(3 * m, 64), ref_orig.reshape(3 * m, 64)) > 0.9995

    @test("bmm_q8_3d controller_gain_forget fp32 M in [1,8,16,32]")
    def _():
        w = torch.randn(3, 4608, 64, dtype=torch.float32, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        w_deq = dequant_bf16_3d(q, sc)
        for m in (1, 8, 16, 32):
            x = torch.randn(3, m, 64, dtype=torch.bfloat16, device="cuda")
            out = part1.bmm_q8_3d(x, q, sc, out_dtype=torch.float32)
            assert out.shape == (3, m, 4608) and out.dtype == torch.float32
            ref = torch.bmm(x, w_deq.transpose(1, 2))
            ref_orig = torch.bmm(x.float(), w.transpose(1, 2))
            assert max_diff(out, ref) < 0.05, max_diff(out, ref)
            assert row_cos(out.reshape(3 * m, 4608), ref.reshape(3 * m, 4608)) > 0.9999
            assert row_cos(out.reshape(3 * m, 4608), ref_orig.reshape(3 * m, 4608)) > 0.9995

    @test("custom op linear: INT8 path + BF16 fallback")
    def _():
        n, k = 4304, 2304
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.01
        # INKLING2_TARGET_QUANT_MAX_M=4: M <= 4 takes the INT8 path, else BF16.
        for m, expected in ((2, "int8"), (8, "fallback")):
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            out = torch.ops.vllm.inkling2_target_linear_q8(x, w, q, sc, bias, False)
            ref = F.linear(x, w, bias)
            if expected == "int8":
                assert out.dtype == torch.bfloat16
                assert max_diff(out, ref) < 0.05, max_diff(out, ref)
                assert row_cos(out, ref) > 0.9995, row_cos(out, ref)
            else:
                assert torch.equal(out, ref), "fallback must be the exact BF16 path"
        # fp32-out variant takes the INT8 path with an fp32 output.
        m = 2
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        out = torch.ops.vllm.inkling2_target_linear_q8(x, w, q, sc, bias, True)
        assert out.dtype == torch.float32 and out.shape == (m, n)
        ref = F.linear(x, w, bias).float()
        assert row_cos(out, ref) > 0.9995

    @test("custom op qkv: INT8 path + BF16 fallback")
    def _():
        n, k = 4304, 2304
        k_start, v_start = 3276, 3788
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        for m, expected in ((2, "int8"), (8, "fallback")):
            x_q = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            x_k = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            x_v = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            out = torch.ops.vllm.inkling2_target_qkv_bmm_q8(
                x_q, x_k, x_v, w, q, sc, k_start, v_start
            )
            ref = torch.cat(
                [F.linear(x_q, w[:k_start]), F.linear(x_k, w[k_start:v_start]), F.linear(x_v, w[v_start:])],
                dim=1,
            )
            if expected == "int8":
                assert row_cos(out, ref) > 0.9995, row_cos(out, ref)
            else:
                assert torch.equal(out, ref), "fallback must be the exact BF16 path"

    @test("custom op graph capture + replay (linear + qkv)")
    def _():
        n, k = 4304, 2304
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        q, sc = part1.quantize_rows_int8(w)
        bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.01
        m = 2
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

        def linear_fn():
            return torch.ops.vllm.inkling2_target_linear_q8(x, w, q, sc, bias, False)

        graph_check("linear", linear_fn)

        k_start, v_start = 3276, 3788
        x_q = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        x_k = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        x_v = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

        def qkv_fn():
            return torch.ops.vllm.inkling2_target_qkv_bmm_q8(
                x_q, x_k, x_v, w, q, sc, k_start, v_start
            )

        graph_check("qkv", qkv_fn)

    @test("conv_mix: basic decode (T=1, N_STACK=1, Q=1)")
    def _():
        run_conv_mix_case("basic", 1, 1, 1, 11)

    @test("conv_mix: T=4 residual+addend (N_STACK=2, Q=3)")
    def _():
        run_conv_mix_case("t4", 4, 2, 3, 21, with_residual=True, with_addend=True)

    @test("conv_mix: T=8 last+fp32 norm, pre-cached taps (N_STACK=3, Q=1)")
    def _():
        run_conv_mix_case("t8", 8, 3, 1, 31, with_last=True, norm_dtype=torch.float32)

    @test("conv_mix: T=16 padding + residual + last + bf16 norm (N_STACK=4, Q=3)")
    def _():
        run_conv_mix_case("t16", 16, 4, 3, 41, with_residual=True, with_addend=True,
                           with_last=True)

    @test("conv_mix: T=32 mixed reqs + padding + fp32 stack stride (N_STACK=5, Q=1)")
    def _():
        run_conv_mix_case("t32", 32, 5, 1, 51, stack_padded=True)

    @test("conv_mix: no norm_weight → fp32 out (T=8, N_STACK=2, Q=3)")
    def _():
        run_conv_mix_case("nonorm", 8, 2, 3, 61, with_norm=False, with_addend=True)

    @test("conv_mix: realistic D=2304 (T=32, N_STACK=3, Q=3)")
    def _():
        run_conv_mix_case("real", 32, 3, 3, 71, D=2304, stream_width=576,
                          with_residual=True, with_addend=True, with_last=True)

    @test("conv_mix: T=12 residual+addend no last, bf16 norm (N_STACK=2, Q=1)")
    def _():
        run_conv_mix_case("t12", 12, 2, 1, 81, with_residual=True, with_addend=True)

    @test("attn_res: N_STACK in {1,2,4}, Q in {1,3,4}")
    def _():
        run_attn_res_case("n1q1", 1, 1, 8, 91, True, with_addend=True)
        run_attn_res_case("n1q4", 1, 4, 8, 92, True)
        run_attn_res_case("n2q3", 2, 3, 8, 93, True)
        run_attn_res_case("n2q1", 2, 1, 8, 94, False)
        run_attn_res_case("n4q3", 4, 3, 8, 95, False, with_addend=True)
        run_attn_res_case("n2q2", 2, 2, 8, 96, True, with_norm=False)

    @test("loop ops: pair/blend/up_blend (S=3, broadcasts)")
    def _():
        run_loop_case("broadcast", 3, 8, 256, 64, 101, expand_dest=True, expand_norm=True)

    @test("loop ops: S=1, full weights (D=256, R=64)")
    def _():
        run_loop_case("full", 1, 8, 256, 64, 102)

    @test("graph capture + replay: attn_res / pair / blend / up_blend")
    def _():
        D = 192
        stack = torch.randn(2, 8, D, dtype=torch.bfloat16, device="cuda")
        last = torch.randn(8, D, dtype=torch.bfloat16, device="cuda")
        addend = torch.randn(8, D, dtype=torch.bfloat16, device="cuda")
        queries = torch.randn(2, D, dtype=torch.float32, device="cuda") / (D ** 0.5)
        norm_weight = torch.randn(2, D, dtype=torch.bfloat16, device="cuda")

        def attn_fn():
            return op_attn_res(stack, last, addend, queries, norm_weight, 1e-6, True, 1e-6)

        graph_check("attn_res", attn_fn)

        dest = torch.randn(3, 8, D, dtype=torch.float32, device="cuda")
        message = torch.randn(3, 8, D, dtype=torch.float32, device="cuda")

        def pair_fn():
            return op_pair_rms_norm(dest, message, 1e-6)

        graph_check("pair_rms_norm", pair_fn)

        gain_forget = torch.randn(3, 8, 2 * D, dtype=torch.float32, device="cuda")

        # norm_weight must be [3, D] shaped here
        norm_weight_s3 = torch.randn(3, D, dtype=torch.bfloat16, device="cuda")

        def blend_fn2():
            return op_blend_rms_norm(dest, message, gain_forget, norm_weight_s3, 1e-6)

        graph_check("blend_rms_norm", blend_fn2)

        hidden = torch.randn(3, 8, 64, dtype=torch.bfloat16, device="cuda")
        up_w = torch.randn(3, 2 * D, 64, dtype=torch.bfloat16, device="cuda") * 0.05

        def up_fn():
            return op_up_blend_rms(hidden, up_w, None, dest, message, norm_weight_s3, 1e-6)

        graph_check("up_blend_rms", up_fn)

    @test("graph capture + replay: conv_mix (mutated cache/conv_out)")
    def _():
        T, N_STACK, Q, D = 8, 2, 3, 192
        case = make_conv_mix_case(T, N_STACK, Q, 111, D=D, stream_width=64)
        norm_weight = torch.randn(Q, D, dtype=torch.bfloat16, device="cuda")
        # need D == num_heads * stream_width: keep D = 192 = 3 * 64
        addend = torch.randn(T, D, dtype=torch.bfloat16, device="cuda")

        full_cache = case["cache"].clone()
        conv_out_pristine = torch.zeros(T, D, dtype=torch.bfloat16, device="cuda")

        def reset():
            case["cache"].copy_(full_cache)
            case["conv_out"].copy_(conv_out_pristine)

        # Note: make_conv_mix_case creates the cache inside the case dict;
        # we clone and reset manually to pristine state before capture.
        case["cache"].copy_(full_cache)
        case["conv_out"].copy_(conv_out_pristine)

        def fn():
            return op_conv_mix(
                case["x"], case["conv_weight"], case["cache"], case["positions"],
                case["block_table"], case["seq_idx"], case["slot_mapping"],
                case["query_start"], case["stream_offset"], case["stream_width"],
                case["conv_out"], None, addend, case["stack"], None,
                case["queries"], norm_weight, 1e-6, 1e-6,
            )

        graph_check("conv_mix", fn, reset=reset)


# -----------------------------------------------------------------/ main

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true",
                        help="run the microbenchmarks after the tests")
    parser.add_argument("--only", type=str, default=None,
                        help="run only tests whose name contains this substring")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available; the kernels cannot run. Exiting.")
        sys.exit(1)

    torch.manual_seed(0)

    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | device {torch.cuda.get_device_name(0)}")

    part1 = load_part1()
    part2 = load_part2()

    build_tests(part1, part2)
    for name, fn in TESTS:
        if args.only and args.only not in name:
            continue
        print(f"--- {name}")
        fn()

    print()
    if FAIL[0]:
        print(f"{FAIL[0]} test(s) FAILED, {PASS[0]} passed:")
        for name, err in FAILURES:
            print(f"  {name}: {err}")
        sys.exit(1)
    print(f"all {PASS[0]} tests passed")

    if args.bench:
        part1_savings = bench_part1(part1)
        part2_savings = bench_part2()
        print("\nprojected per-step savings across 48 visits:")
        for m, delta in part1_savings.items():
            print(f"  M={m:2d} (Part 1): {delta * 48:.2f} ms/step")
        for t, delta in part2_savings.items():
            print(f"  T={t:2d} (Part 2): {delta * 48:.2f} ms/step")


if __name__ == "__main__":
    main()
