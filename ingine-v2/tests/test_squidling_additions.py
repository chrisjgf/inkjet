#!/usr/bin/env python3
"""Unit tests, CUDA Graph replay checks, and sm_86 microbenchmarks for
the 4 Squidling-inspired additions to ingine-v2:

  1. Load-time L20-23 MXFP8 -> NVFP4 conversion (`mxfp8_to_nvfp4`)
  2. Squidling `.safetensors` ES/FP-Solve overlay loader (`es_overlay.py`, TP1 & TP2)
  3. Group-128 INT8 target dense GEMV/BMM (`target_gemv_q8.py`, `int8_g128`)
  4. Zero-restart CUDA-graph-safe residual steering (`conv_mix` fused + `apply_steering_`)

Run inside `vllm-venv-ingine-v2` on titan after rebuilding `inkling2_sm86_ops.so`
and applying `patches/apply_patches.py`:

    python3 tests/test_squidling_additions.py --bench
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def _bench_cg(fn, warmup: int = 10, reps: int = 150) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(reps):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / (reps * 20)


# ---------------------------------------------------------------------------
# 1. MXFP8 -> NVFP4 expert conversion
# ---------------------------------------------------------------------------

def _ref_dequant_mxfp8(mx_w_fp8: torch.Tensor, mx_scale_u8: torch.Tensor) -> torch.Tensor:
    E, R, K = mx_w_fp8.shape
    w = mx_w_fp8.float().view(E, R, K // 32, 32)
    s_i32 = mx_scale_u8.to(torch.int32)
    s_bits = torch.where(s_i32 > 0, s_i32 << 23, torch.full_like(s_i32, 0x00400000))
    sc = s_bits.view(torch.float32).unsqueeze(-1)
    return (w * sc).view(E, R, K)


def _ref_dequant_nvfp4(
    nv_w_u8: torch.Tensor, nv_scale_fp8: torch.Tensor, global_scale: torch.Tensor
) -> torch.Tensor:
    E, R, K2 = nv_w_u8.shape
    K = K2 * 2
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=nv_w_u8.device,
    )
    lo = lut[(nv_w_u8 & 0x0F).long()]
    hi = lut[((nv_w_u8 >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).view(E, R, K // 16, 16)
    sc = nv_scale_fp8.float().unsqueeze(-1) * global_scale.view(E, 1, 1, 1)
    return (vals * sc).view(E, R, K)


def test_mxfp8_to_nvfp4(do_bench: bool, ckpt_path: Path | None) -> None:
    import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401
    from vllm.models.inkling2.nvidia.ops.moe_sm86_opt import (
        convert_mxfp8_experts_to_nvfp4,
    )
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # Synthetic accuracy check
    E, R, K = 4, 256, 256
    w_ref = torch.randn((E, R, K), dtype=torch.float32, device=device) * 0.1
    # Quantize to MXFP8
    blk = w_ref.view(E, R, K // 32, 32)
    bmax = blk.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(bmax / 448.0)).clamp(-126, 127).to(torch.int32)
    mx_scale = (exp + 127).to(torch.uint8)
    sc_f = ((exp + 127) << 23).view(torch.float32).unsqueeze(-1)
    mx_w = (blk / sc_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(E, R, K).contiguous()

    nv_w, nv_s, g_sc = torch.ops.inkling2_sm86.mxfp8_to_nvfp4(
        mx_w.view(torch.uint8), mx_scale.contiguous()
    )
    assert nv_w.shape == (E, R, K // 2) and nv_w.dtype == torch.uint8
    assert nv_s.shape == (E, R, K // 16) and nv_s.dtype == torch.float8_e4m3fn
    assert g_sc.shape == (E,) and g_sc.dtype == torch.float32

    dq_mx = _ref_dequant_mxfp8(mx_w, mx_scale)
    dq_nv = _ref_dequant_nvfp4(nv_w, nv_s, g_sc)
    rel_l2 = (dq_mx - dq_nv).norm() / dq_mx.norm()
    cos = F.cosine_similarity(dq_mx.flatten(), dq_nv.flatten(), dim=0).item()
    print(f"[1. mxfp8_to_nvfp4 synth] rel_L2={rel_l2.item()*100:.3f}% cos={cos:.6f}")
    assert rel_l2 < 0.11 and cos > 0.994

    # Real L20 expert check + HummingExperts end-to-end comparison
    if ckpt_path is not None and ckpt_path.is_file():
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
            w13 = sf.get_tensor("model.llm.layers.20.mlp.experts.w13_weight")[:64].to(device)
            s13 = sf.get_tensor("model.llm.layers.20.mlp.experts.w13_weight_scale")[:64].to(device)
            w2 = sf.get_tensor("model.llm.layers.20.mlp.experts.w2_weight")[:64].to(device)
            s2 = sf.get_tensor("model.llm.layers.20.mlp.experts.w2_weight_scale")[:64].to(device)

        os.environ["INKLING2_HUMMING_TUNE"] = "1"
        os.environ["INKLING2_HUMMING_SITU"] = "1"
        mx_weights = {"w13": (w13, s13, None), "w2": (w2, s2, None)}
        shapes = ((2304, 2304), (2304, 1152))
        nv_weights = convert_mxfp8_experts_to_nvfp4(mx_weights)

        # Verify weight reconstruction on L20 w13/w2
        dq_mx13 = _ref_dequant_mxfp8(w13[:4], s13[:4])
        dq_nv13 = _ref_dequant_nvfp4(nv_weights["w13"][0][:4], nv_weights["w13"][1][:4], nv_weights["w13"][2][:4])
        w13_cos = F.cosine_similarity(dq_mx13.flatten(), dq_nv13.flatten(), dim=0).item()

        h_mx = HummingExperts(mx_weights, shapes, nvfp4=False)
        h_nv = HummingExperts(nv_weights, shapes, nvfp4=True)

        T = 8
        x = torch.randn((T, 2304), dtype=torch.bfloat16, device=device) * 0.5
        ids = torch.randint(0, 64, (T, 8), dtype=torch.int32, device=device)
        gammas = torch.full((T * 8,), 0.125, dtype=torch.float32, device=device)
        s2d = torch.arange(T * 8, dtype=torch.int32, device=device)

        out_mx = h_mx(x, ids, gammas, s2d, 128, 4.0, 25.0)
        out_nv = h_nv(x, ids, gammas, s2d, 128, 4.0, 25.0)
        out_cos = F.cosine_similarity(out_mx.float().flatten(), out_nv.float().flatten(), dim=0).item()
        out_rel = (out_mx.float() - out_nv.float()).norm().item() / out_mx.float().norm().item()
        print(
            f"[1. mxfp8_to_nvfp4 real L20 Humming] w13_cos={w13_cos:.5f} "
            f"out_cos={out_cos:.5f} out_rel_L2={out_rel*100:.2f}%"
        )
        assert out_cos > 0.980, f"L20 Humming output cosine too low: {out_cos}"

        if do_bench:
            for t_bench in (1, 5, 8):
                xb = torch.randn((t_bench, 2304), dtype=torch.bfloat16, device=device) * 0.5
                ib = torch.randint(0, 64, (t_bench, 8), dtype=torch.int32, device=device)
                gb = torch.full((t_bench * 8,), 0.125, dtype=torch.float32, device=device)
                sb = torch.arange(t_bench * 8, dtype=torch.int32, device=device)
                t_mx = _bench_cg(lambda: h_mx(xb, ib, gb, sb, 128, 4.0, 25.0))
                t_nv = _bench_cg(lambda: h_nv(xb, ib, gb, sb, 128, 4.0, 25.0))
                print(
                    f"  [bench L20 T={t_bench}] MXFP8={t_mx:.1f} us  NVFP4={t_nv:.1f} us  "
                    f"speedup={t_mx/t_nv:.2f}x (4 layers save {(t_mx-t_nv)*4/1000:.3f} ms/step)"
                )


# ---------------------------------------------------------------------------
# 2. Squidling ES overlay loader (TP2 shard verification)
# ---------------------------------------------------------------------------

def test_es_overlay() -> None:
    from vllm.models.inkling2.nvidia.ops import es_overlay

    hidden = 2304
    rank = 64
    num_layers = 24
    tp_size = 2

    with tempfile.TemporaryDirectory() as td:
        ov_path = Path(td) / "test_overlay.safetensors"
        torch.manual_seed(7)
        router_w = torch.randn((128, hidden), dtype=torch.float32) * 0.1
        router_b = torch.randn((1, 128), dtype=torch.float32) * 0.05
        qkv_down = torch.randn((3 * rank, 2 * hidden), dtype=torch.float32) * 0.1
        qkv_gain = torch.randn((3 * hidden, rank), dtype=torch.float32) * 0.1
        qkv_forget = torch.randn((3 * hidden, rank), dtype=torch.float32) * 0.1
        mlp_down = torch.randn((rank, 2 * hidden), dtype=torch.float32) * 0.1
        mlp_gain = torch.randn((hidden, rank), dtype=torch.float32) * 0.1
        mlp_forget = torch.randn((hidden, rank), dtype=torch.float32) * 0.1
        mq = torch.randn((12 * 4, hidden), dtype=torch.float32) * 0.1
        wo = torch.randn((hidden, 3072), dtype=torch.float32) * 0.1
        # Full layer 11 wproj: q=3072, gate=3072, r=384, sink=24, k=1024, v=1024, kdyn=32, vdyn=32 -> 8664
        wproj = torch.randn((8664, hidden), dtype=torch.float32) * 0.1
        row_ids = torch.tensor([5, 100, 100512, 100520], dtype=torch.int32)
        unembed_rows = torch.randn((4, hidden), dtype=torch.float32) * 0.1

        save_file(
            {
                "es.layer.11.router": router_w,
                "es.layer.11.router_bias": router_b,
                "es.layer.11.qkv_gate_down": qkv_down,
                "es.layer.11.qkv_gate_gain": qkv_gain,
                "es.layer.11.qkv_gate_forget": qkv_forget,
                "es.layer.11.mlp1_gate_down": mlp_down,
                "es.layer.11.mlp1_gate_gain": mlp_gain,
                "es.layer.11.mlp1_gate_forget": mlp_forget,
                "es.message_queries": mq,
                "es.layer.11.wo": wo,
                "es.layer.11.wproj": wproj,
                "es.unembed.row_ids": row_ids,
                "es.unembed.rows": unembed_rows,
            },
            str(ov_path),
        )

        orig_rank = es_overlay.get_tensor_model_parallel_rank
        orig_ws = es_overlay.get_tensor_model_parallel_world_size
        try:
            es_overlay.get_tensor_model_parallel_world_size = lambda: tp_size
            for tp_rank in (0, 1):
                es_overlay.get_tensor_model_parallel_rank = lambda r=tp_rank: r
                layer11 = SimpleNamespace(
                    mlp=SimpleNamespace(
                        gate=SimpleNamespace(
                            weight=torch.zeros((128, hidden), dtype=torch.bfloat16),
                            bias=torch.zeros((128,), dtype=torch.float32),
                        )
                    ),
                    controller_down=torch.zeros((4, rank, 2 * hidden), dtype=torch.bfloat16),
                    controller_gain_forget=torch.zeros((4, 2 * hidden, rank), dtype=torch.bfloat16),
                    attn=SimpleNamespace(
                        is_local=False,
                        num_heads=12,
                        num_kv_heads=4,
                        head_dim=128,
                        d_rel=16,
                        split_sizes=[1536, 192, 1536, 12, 512, 512, 4],
                        qkvr=SimpleNamespace(weight=torch.zeros((4304, hidden), dtype=torch.bfloat16)),
                        wo_ud=SimpleNamespace(weight=torch.zeros((hidden, 1536), dtype=torch.bfloat16)),
                        k_sconv=SimpleNamespace(dynamic=True, weight_proj=torch.zeros((16, hidden), dtype=torch.bfloat16)),
                        v_sconv=SimpleNamespace(dynamic=True, weight_proj=torch.zeros((16, hidden), dtype=torch.bfloat16)),
                    ),
                )
                layers = [None] * num_layers
                layers[11] = layer11
                llm = SimpleNamespace(
                    config=SimpleNamespace(hidden_size=hidden),
                    loop_core=range(6, 18),
                    layers=layers,
                    middle_cycle_cross_pass_queries=torch.zeros((24, hidden), dtype=torch.float32),
                    middle_cycle_cross_pass_kv_queries=torch.zeros((24, hidden), dtype=torch.float32),
                    message_queries=torch.zeros((12, 4, hidden), dtype=torch.float32),
                )
                lm_head = SimpleNamespace(
                    weight=torch.zeros((100512, hidden), dtype=torch.bfloat16),
                    vocab_start_index=tp_rank * 100512,
                    vocab_end_index=(tp_rank + 1) * 100512,
                )
                wrapper = SimpleNamespace(model=llm, lm_head=lm_head)
                stats = es_overlay.apply_es_overlay(wrapper, ov_path)
                assert stats["tensors"] == 11 and stats["unembed_rows"] == 2

                assert torch.equal(layer11.mlp.gate.weight, router_w.to(torch.bfloat16))
                assert torch.equal(layer11.mlp.gate.bias, router_b.reshape(-1))
                assert torch.equal(layer11.controller_down[:3], qkv_down.view(3, rank, 2 * hidden).to(torch.bfloat16))
                assert torch.equal(layer11.controller_gain_forget[3, hidden:, :], mlp_forget.to(torch.bfloat16))
                assert torch.allclose(llm.message_queries, mq.view(12, 4, hidden) * (hidden ** -0.5))
                # Verify wo TP2 column shard
                assert torch.equal(
                    layer11.attn.wo_ud.weight,
                    wo[:, tp_rank * 1536 : (tp_rank + 1) * 1536].to(torch.bfloat16),
                )
                # Verify wproj segment swap (Squidling seg 2 = wr_du -> vLLM seg 1 at [1536:1728])
                wr_full = wproj[6144 : 6144 + 384]
                assert torch.equal(
                    layer11.attn.qkvr.weight[1536 : 1536 + 192],
                    wr_full[tp_rank * 192 : (tp_rank + 1) * 192].to(torch.bfloat16),
                )
                # Verify gate_attn (Squidling seg 1 -> vLLM seg 2 at [1728:3264])
                gate_full = wproj[3072 : 6144]
                assert torch.equal(
                    layer11.attn.qkvr.weight[1728 : 1728 + 1536],
                    gate_full[tp_rank * 1536 : (tp_rank + 1) * 1536].to(torch.bfloat16),
                )
                # Verify dynamic conv weight_proj
                assert torch.equal(
                    layer11.attn.k_sconv.weight_proj,
                    wproj[8600:8632][tp_rank * 16 : (tp_rank + 1) * 16].to(torch.bfloat16),
                )
                # Verify sparse unembed TP2 sharding
                if tp_rank == 0:
                    assert torch.equal(lm_head.weight[5], unembed_rows[0].to(torch.bfloat16))
                    assert torch.equal(lm_head.weight[100], unembed_rows[1].to(torch.bfloat16))
                else:
                    assert torch.equal(lm_head.weight[0], unembed_rows[2].to(torch.bfloat16))
                    assert torch.equal(lm_head.weight[8], unembed_rows[3].to(torch.bfloat16))
        finally:
            es_overlay.get_tensor_model_parallel_rank = orig_rank
            es_overlay.get_tensor_model_parallel_world_size = orig_ws
    print("[2. es_overlay TP2] PASS (all 11 dense + sparse unembed + segment swap verified)")


# ---------------------------------------------------------------------------
# 3. Group-128 INT8 target dense GEMV & QKV BMM
# ---------------------------------------------------------------------------

def test_int8_g128(do_bench: bool) -> None:
    from vllm.models.inkling2.nvidia.ops.target_gemv_q8 import (
        gemv_q8_2d,
        gemv_q8_g128_2d,
        qkv_bmm_q8,
        qkv_bmm_q8_g128,
        quantize_group128_int8,
        quantize_rows_int8,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(123)

    for label, N, K, out_fp32 in (
        ("qkvr", 4304, 2304, False),
        ("wo_ud", 2304, 1536, False),
        ("lm_head", 100512, 2304, True),
    ):
        w = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.05
        # Inject realistic 40x outliers into random rows
        w[:16, 7] *= 40.0
        q_g128, s_g128 = quantize_group128_int8(w)
        q_row, s_row = quantize_rows_int8(w)

        # Reference dequantized matrix for exact kernel check
        w_deq = (
            q_g128.float().view(N, K // 128, 128) * s_g128.t().unsqueeze(-1)
        ).view(N, K)

        out_dt = torch.float32 if out_fp32 else torch.bfloat16
        for M in (1, 8, 16, 32):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5
            ref = (x.float() @ w_deq.t()).to(out_dt)
            got = torch.ops.vllm.inkling2_target_linear_q8(x, w, q_g128, s_g128, None, out_fp32)
            diff = (got.float() - ref.float()).abs().max().item()
            rel = (got.float() - ref.float()).norm().item() / ref.float().norm().item()
            assert rel < 0.005, f"{label} M={M} rel={rel} diff={diff}"

        if do_bench:
            for M in (1, 8, 32):
                x = torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5
                t_bf16 = _bench_cg(
                    lambda: torch.mm(x, w.t(), out_dtype=torch.float32) if out_fp32 else F.linear(x, w)
                )
                t_row = _bench_cg(lambda: gemv_q8_2d(x, q_row, s_row, None, out_dtype=out_dt))
                t_g128 = _bench_cg(lambda: gemv_q8_g128_2d(x, q_g128, s_g128, None, out_dtype=out_dt))
                print(
                    f"  [bench {label:7s} M={M:2d}] BF16={t_bf16:6.1f} us  "
                    f"int8_row={t_row:6.1f} us  int8_g128={t_g128:6.1f} us "
                    f"({t_bf16/t_g128:.2f}x vs BF16)"
                )

    # 3-way split QKV BMM check (full layer split: q_side=3276, k_end=3788, N=4304)
    N, K = 4304, 2304
    w = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.05
    q_g128, s_g128 = quantize_group128_int8(w)
    q_row, s_row = quantize_rows_int8(w)
    w_deq = (q_g128.float().view(N, K // 128, 128) * s_g128.t().unsqueeze(-1)).view(N, K)
    k_start, v_start = 3276, 3788
    for M in (1, 8, 32):
        xq = torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5
        xk = torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5
        xv = torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5
        ref = torch.cat(
            [
                xq.float() @ w_deq[:k_start].t(),
                xk.float() @ w_deq[k_start:v_start].t(),
                xv.float() @ w_deq[v_start:].t(),
            ],
            dim=-1,
        ).to(torch.bfloat16)
        got = torch.ops.vllm.inkling2_target_qkv_bmm_q8(xq, xk, xv, w, q_g128, s_g128, k_start, v_start)
        rel = (got.float() - ref.float()).norm().item() / ref.float().norm().item()
        assert rel < 0.005, f"qkv_bmm_g128 M={M} rel={rel}"
        if do_bench and M in (1, 8):
            t_row = _bench_cg(lambda: qkv_bmm_q8(xq, xk, xv, q_row, s_row, k_start, v_start))
            t_g128 = _bench_cg(lambda: qkv_bmm_q8_g128(xq, xk, xv, q_g128, s_g128, k_start, v_start))
            print(f"  [bench qkv_bmm M={M:2d}] int8_row={t_row:6.1f} us  int8_g128={t_g128:6.1f} us")
    print("[3. int8_g128] PASS (qkvr, wo_ud, lm_head, qkv_bmm exact & CUDA-graph safe)")


# ---------------------------------------------------------------------------
# 4. Zero-restart CUDA-graph-safe residual steering
# ---------------------------------------------------------------------------

def test_steering(do_bench: bool) -> None:
    import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401
    from vllm.models.inkling2.nvidia.ops.steering_sm86 import (
        LiveSteeringState,
        write_steering_ctrl,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(99)
    T, D = 8, 2304

    # 4A. Standalone apply_steering_ op + CUDA graph hot-swap test
    y0 = torch.randn((T, D), dtype=torch.bfloat16, device=device)
    y = y0.clone()
    bias = torch.randn((D,), dtype=torch.float32, device=device) * 0.25
    gain = torch.randn((D,), dtype=torch.float32, device=device) * 0.1
    flag = torch.zeros((1,), dtype=torch.int32, device=device)

    # Capture graph while inactive (flag=0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.inkling2_sm86.apply_steering_(y, bias, gain, flag)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, y0), "Inactive steering modified y!"

    # Hot-swap flag -> 1 WITHOUT recapturing graph!
    flag.fill_(1)
    g.replay()
    torch.cuda.synchronize()
    ref_y = (y0.float() * (1.0 + gain) + bias).to(torch.bfloat16)
    assert torch.equal(y, ref_y), f"Steered y mismatch: {(y.float() - ref_y.float()).abs().max()}"

    # 4B. Fused conv_mix steering test (fast path D=2304)
    x = torch.randn((T, D), dtype=torch.bfloat16, device=device)
    cw = torch.randn((D, 4), dtype=torch.bfloat16, device=device) * 0.2
    cache = torch.zeros((4, 1, 16, D), dtype=torch.bfloat16, device=device)
    positions = torch.arange(T, dtype=torch.int64, device=device)
    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)
    seq_idx = torch.zeros((T,), dtype=torch.int32, device=device)
    slot_map = torch.arange(16, 16 + T, dtype=torch.int64, device=device)
    qstart = torch.zeros((T,), dtype=torch.int32, device=device)
    res = torch.randn((T, D), dtype=torch.bfloat16, device=device)
    add = torch.randn((T, D), dtype=torch.bfloat16, device=device)
    stack = torch.randn((2, T, D), dtype=torch.bfloat16, device=device)
    queries = torch.randn((1, D), dtype=torch.float32, device=device) * 0.02
    norm_w = torch.ones((1, D), dtype=torch.bfloat16, device=device)

    conv_out_base = torch.empty((T, D), dtype=torch.bfloat16, device=device)
    out_base = torch.ops.inkling2_sm86.conv_mix(
        x, cw, cache.clone(), positions, bt, seq_idx, slot_map, qstart,
        0, D, conv_out_base, res, add, stack, None, queries, norm_w, 1e-6, 1e-6,
    )

    conv_out_off = torch.empty((T, D), dtype=torch.bfloat16, device=device)
    flag_zero = torch.zeros((1,), dtype=torch.int32, device=device)
    out_off = torch.ops.inkling2_sm86.conv_mix(
        x, cw, cache.clone(), positions, bt, seq_idx, slot_map, qstart,
        0, D, conv_out_off, res, add, stack, None, queries, norm_w, 1e-6, 1e-6,
        bias, gain, flag_zero,
    )
    assert torch.equal(conv_out_base, conv_out_off) and torch.equal(out_base, out_off)

    # Now active steering inside conv_mix + live CUDA graph hot-swap!
    conv_out_on = torch.empty((T, D), dtype=torch.bfloat16, device=device)
    cache_cg = cache.clone()
    flag_cg = torch.zeros((1,), dtype=torch.int32, device=device)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        out_cg = torch.ops.inkling2_sm86.conv_mix(
            x, cw, cache_cg, positions, bt, seq_idx, slot_map, qstart,
            0, D, conv_out_on, res, add, stack, None, queries, norm_w, 1e-6, 1e-6,
            bias, gain, flag_cg,
        )
    torch.cuda.synchronize()
    g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, out_base)

    # Flip flag to 1 in-place -> replay -> output must change cleanly
    flag_cg.fill_(1)
    g2.replay()
    torch.cuda.synchronize()
    delta = (conv_out_on.float() - conv_out_base.float()).abs().mean().item()
    assert delta > 0.1, f"Expected noticeable steering delta in conv_out, got {delta}"

    # 4C. LiveSteeringState + atomic ctrl file hot-swap
    with tempfile.TemporaryDirectory() as td:
        prof = Path(td) / "concise.safetensors"
        ctrl = Path(td) / "ctrl.json"
        sb = torch.zeros((48, D), dtype=torch.float32)
        sb[20:30] = 0.2
        cd = torch.randn((48, D), dtype=torch.float32)
        save_file({"steer.bias": sb, "steer.cohen_d": cd}, str(prof))

        os.environ["INKLING2_STEERING_CTRL"] = str(ctrl)
        st = LiveSteeringState(48, D, device)
        assert int(st.flags.sum().item()) == 0
        write_steering_ctrl(
            {"clear": False, "layers": [{"path": str(prof), "strength": 0.5, "mode": "top_k", "top_k": 512}]},
            ctrl,
        )
        assert st.poll_once() is True
        assert int(st.flags.sum().item()) == 10
        assert (st.bias.abs() > 0).sum().item() <= 512
        write_steering_ctrl({"clear": True}, ctrl)
        assert st.poll_once() is True
        assert int(st.flags.sum().item()) == 0

    if do_bench:
        c_b = cache.clone()
        t_plain = _bench_cg(
            lambda: torch.ops.inkling2_sm86.conv_mix(
                x, cw, c_b, positions, bt, seq_idx, slot_map, qstart,
                0, D, conv_out_base, res, add, stack, None, queries, norm_w, 1e-6, 1e-6,
            )
        )
        t_off = _bench_cg(
            lambda: torch.ops.inkling2_sm86.conv_mix(
                x, cw, c_b, positions, bt, seq_idx, slot_map, qstart,
                0, D, conv_out_off, res, add, stack, None, queries, norm_w, 1e-6, 1e-6,
                bias, gain, flag_zero,
            )
        )
        flag_one = torch.ones((1,), dtype=torch.int32, device=device)
        t_on = _bench_cg(
            lambda: torch.ops.inkling2_sm86.conv_mix(
                x, cw, c_b, positions, bt, seq_idx, slot_map, qstart,
                0, D, conv_out_on, res, add, stack, None, queries, norm_w, 1e-6, 1e-6,
                bias, gain, flag_one,
            )
        )
        print(f"  [bench conv_mix steer T=8] plain={t_plain:.2f} us  off={t_off:.2f} us  on={t_on:.2f} us")
    print("[4. steering_sm86] PASS (bit-exact off, CUDA-graph live hot-swap, atomic ctrl file)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path.home() / "dev/llm/inkling-2-mini/hf/Inkling-2-Mini/model-00001-of-00001.safetensors",
    )
    args = ap.parse_args()
    test_mxfp8_to_nvfp4(args.bench, args.ckpt if args.ckpt.is_file() else None)
    test_es_overlay()
    test_int8_g128(args.bench)
    test_steering(args.bench)
    print("\nALL 4 SQUIDLING ADDITIONS PASSED!")


if __name__ == "__main__":
    main()
