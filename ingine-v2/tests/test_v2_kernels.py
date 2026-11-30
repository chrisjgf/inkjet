#!/usr/bin/env python3
"""Unit tests, CUDA Graph replay checks, and sm_86 microbenchmarks for ingine-v2.

Run inside `vllm-venv-ingine-v2` on titan after building `inkling2_sm86_ops.so`
and applying `patches/apply_patches.py`:

    python3 tests/test_v2_kernels.py --bench
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


def _bench_cudagraph(fn, warmup: int = 10, reps: int = 200) -> float:
    """Return per-call latency in microseconds inside a captured CUDA Graph."""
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


def _bench_eager(fn, warmup: int = 10, reps: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(reps):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / reps


def test_moe_route_and_select(do_bench: bool, bench_rows: list[tuple[str, float, float, str]]) -> None:
    import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.models.inkling2.nvidia.ops.linear import k_group_partials
    from vllm.models.inkling2.nvidia.ops.moe_sm86_opt import select_and_align_sm86
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

    device = torch.device("cuda:0")
    torch.manual_seed(1234)
    gate_w = torch.randn((128, 2304), dtype=torch.bfloat16, device=device) * 0.04
    bias = torch.randn((128,), dtype=torch.float32, device=device) * 0.05
    route_scale = 2.5

    os.environ["INKLING2_SM86_CUDA_ROUTE"] = "1"
    try:
        # 1. route_align_tp (T in 1..8) + select_align_tp (T in 12..64)
        for bounds_list, num_local in (([0, 64], 64), ([64, 128], 64), ([0, 128], 128)):
            eb = torch.tensor(bounds_list, dtype=torch.int32, device=device)
            for bm in (8, 16):
                for T in (1, 5, 7, 8, 12, 24, 32, 64):
                    for with_pad in (False, True):
                        x = torch.randn((T, 2304), dtype=torch.bfloat16, device=device)
                        is_pad = None
                        if with_pad:
                            is_pad = torch.zeros((T,), dtype=torch.bool, device=device)
                            is_pad[-1] = True
                            if T >= 4:
                                is_pad[1] = True

                        ref_ids, ref_w, ref_s2d = select_experts(
                            x, gate_w, bias, 8, route_scale, eb, is_pad
                        )
                        ref_sorted, ref_exp, ref_npad = moe_align_block_size(
                            ref_ids, bm, num_local, ignore_invalid_experts=True
                        )[:3]

                        res = select_and_align_sm86(
                            x, gate_w, bias, 8, route_scale, eb, num_local, bm, is_pad
                        )
                        assert res is not None, f"Returned None for T={T}, bm={bm}"
                        (ids, w, s2d), align_map = res
                        sorted_ids, exp_ids, npad = align_map[bm]

                        assert torch.equal(ids, ref_ids), (
                            f"ids mismatch T={T} bm={bm} bounds={bounds_list} pad={with_pad}"
                        )
                        assert torch.equal(s2d, ref_s2d), f"src2dst mismatch T={T}"
                        assert torch.allclose(w, ref_w, atol=2e-5, rtol=2e-5), (
                            f"weights max_diff={(w - ref_w).abs().max().item()}"
                        )
                        n_pad_val = int(npad.item())
                        assert n_pad_val == int(ref_npad.item()), (
                            f"num_padded {n_pad_val} != {int(ref_npad.item())}"
                        )
                        n_mb = n_pad_val // bm
                        assert torch.equal(exp_ids[:n_mb], ref_exp[:n_mb]), (
                            f"expert_ids mismatch T={T}"
                        )
                        # moe_align_block_size uses cross-thread atomicAdd so within an expert
                        # its row order is arbitrary for T > 8, whereas our scan is deterministic
                        # row-ascending. Verify each expert's routed row set + padding count match!
                        numel = T * 8
                        for e_id in range(num_local):
                            blk_mask = exp_ids[:n_mb] == e_id
                            if blk_mask.any():
                                ours_e = sorted_ids[:n_pad_val].view(n_mb, bm)[blk_mask].reshape(-1)
                                refs_e = ref_sorted[:n_pad_val].view(n_mb, bm)[blk_mask].reshape(-1)
                                ours_valid = ours_e[ours_e < numel].sort().values
                                refs_valid = refs_e[refs_e < numel].sort().values
                                assert torch.equal(ours_valid, refs_valid), (
                                    f"expert {e_id} row set mismatch T={T}"
                                )
                                assert int((ours_e == numel).sum()) == int((refs_e == numel).sum())

        # 2. CUDA Graph capture + 10x replay check (ensuring g_counter / g_done reset cleanly!)
        eb0 = torch.tensor([0, 64], dtype=torch.int32, device=device)
        for T_cg in (8, 32):
            x_cg = torch.randn((T_cg, 2304), dtype=torch.bfloat16, device=device)
            _ = select_and_align_sm86(x_cg, gate_w, bias, 8, route_scale, eb0, 64, 8, None)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_cg = select_and_align_sm86(
                    x_cg, gate_w, bias, 8, route_scale, eb0, 64, 8, None
                )
            for _ in range(10):
                x_cg.normal_()
                g.replay()
                torch.cuda.synchronize()
                ref_i, ref_w, _ = select_experts(x_cg, gate_w, bias, 8, route_scale, eb0, None)
                ref_s, ref_e, ref_n = moe_align_block_size(
                    ref_i, 8, 64, ignore_invalid_experts=True
                )[:3]
                (ids_g, w_g, _), amap_g = out_cg
                s_g, e_g, n_g = amap_g[8]
                np_v = int(n_g.item())
                assert torch.equal(ids_g, ref_i)
                assert torch.allclose(w_g, ref_w, atol=2e-5, rtol=2e-5)
                assert np_v == int(ref_n.item())
                assert torch.equal(e_g[: np_v // 8], ref_e[: np_v // 8])
                numel_cg = T_cg * 8
                s_valid = s_g[:np_v][s_g[:np_v] < numel_cg].sort().values
                r_valid = ref_s[:np_v][ref_s[:np_v] < numel_cg].sort().values
                assert torch.equal(s_valid, r_valid)
        print("[PASS] route_align_tp & select_align_tp (TP2/TP1, padding, CUDA Graph 10x replay)")

        if do_bench:
            for T_b in (8, 32):
                x_b = torch.randn((T_b, 2304), dtype=torch.bfloat16, device=device)

                def _stock():
                    ids_s, w_s, s2d_s = select_experts(
                        x_b, gate_w, bias, 8, route_scale, eb0, None
                    )
                    moe_align_block_size(ids_s, 8 if T_b <= 8 else 16, 64, ignore_invalid_experts=True)

                bm_b = 8 if T_b <= 8 else 16

                def _fast():
                    select_and_align_sm86(
                        x_b, gate_w, bias, 8, route_scale, eb0, 64, bm_b, None
                    )

                us_stock = _bench_cudagraph(_stock)
                us_fast = _bench_cudagraph(_fast)
                save_ms = (us_stock - us_fast) * 48 / 1000.0
                bench_rows.append(
                    (
                        f"MoE route+align (T={T_b}, BM={bm_b})",
                        us_stock,
                        us_fast,
                        f"{save_ms:+.3f} ms / 48 visits",
                    )
                )
                assert k_group_partials is not None
    finally:
        os.environ["INKLING2_SM86_CUDA_ROUTE"] = "0"


def test_conv_mix_conv_tail() -> None:
    import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401

    device = torch.device("cuda:0")
    torch.manual_seed(77)
    T, D, H, N = 8, 2304, 1, 16
    x = torch.randn((T, D), dtype=torch.bfloat16, device=device)
    w = torch.randn((D, 4), dtype=torch.bfloat16, device=device) * 0.1
    cache0 = torch.full((4, H, N, D), -7.0, dtype=torch.bfloat16, device=device)
    cache1 = cache0.clone()
    positions = torch.arange(T, dtype=torch.int64, device=device)
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    seq_idx = torch.zeros((T,), dtype=torch.int32, device=device)
    # First 4 tokens map to null block 0 (slots 0..3 < N=16); next 4 map to block 1 (slots 16..19 >= N=16)
    slot_mapping = torch.tensor([0, 1, 2, 3, 16, 17, 18, 19], dtype=torch.int64, device=device)
    query_start = torch.zeros((T,), dtype=torch.int32, device=device)
    conv_out0 = torch.empty_like(x)
    conv_out1 = torch.empty_like(x)
    stack = torch.randn((2, T, D), dtype=torch.bfloat16, device=device)
    queries = torch.randn((2, D), dtype=torch.float32, device=device) * 0.1
    norm_w = torch.ones((2, D), dtype=torch.bfloat16, device=device)

    os.environ["INKLING2_CONV_TAIL"] = "0"
    out0 = torch.ops.inkling2_sm86.conv_mix(
        x, w, cache0, positions, block_table, seq_idx, slot_mapping, query_start,
        0, D, conv_out0, None, None, stack, None, queries, norm_w, 1e-6, 1e-6,
    )
    os.environ["INKLING2_CONV_TAIL"] = "1"
    try:
        out1 = torch.ops.inkling2_sm86.conv_mix(
            x, w, cache1, positions, block_table, seq_idx, slot_mapping, query_start,
            0, D, conv_out1, None, None, stack, None, queries, norm_w, 1e-6, 1e-6,
        )
    finally:
        os.environ["INKLING2_CONV_TAIL"] = "0"

    # Block 0 untouched when INKLING2_CONV_TAIL=1, written when 0!
    assert torch.all(cache1[0] == -7.0), "Block 0 was modified under INKLING2_CONV_TAIL=1!"
    assert not torch.all(cache0[0] == -7.0), "Block 0 should be written under INKLING2_CONV_TAIL=0!"
    assert torch.equal(cache1[1, 0, :4], x[4:]), "Block 1 slots 16..19 were not written!"
    assert torch.equal(out0, out1), "conv_mix output differed when skipping block 0!"
    print("[PASS] conv_mix INKLING2_CONV_TAIL=1 null-block skip & bit-identical output")


def test_humming_tune_and_situ(do_bench: bool, bench_rows: list[tuple[str, float, float, str]]) -> None:
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts

    device = torch.device("cuda:0")
    torch.manual_seed(99)
    E = 8
    N13, K13 = 2304, 2304
    N2, K2 = 2304, 1152

    for nvfp4 in (True, False):
        if nvfp4:
            w13 = torch.randint(0, 256, (E, N13, K13 // 2), dtype=torch.uint8, device=device)
            s13 = torch.ones((E, N13, K13 // 16), dtype=torch.float8_e4m3fn, device=device)
            gs13 = torch.full((E,), 0.02, dtype=torch.float32, device=device)
            w2 = torch.randint(0, 256, (E, N2, K2 // 2), dtype=torch.uint8, device=device)
            s2 = torch.ones((E, N2, K2 // 16), dtype=torch.float8_e4m3fn, device=device)
            gs2 = torch.full((E,), 0.02, dtype=torch.float32, device=device)
        else:
            w13 = torch.randn((E, N13, K13), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
            s13 = torch.full((E, N13, K13 // 32), 123, dtype=torch.uint8, device=device)
            gs13 = None
            w2 = torch.randn((E, N2, K2), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
            s2 = torch.full((E, N2, K2 // 32), 123, dtype=torch.uint8, device=device)
            gs2 = None

        weights_dict = {
            "w13": (w13.clone(), s13.clone(), None if gs13 is None else gs13.clone()),
            "w2": (w2.clone(), s2.clone(), None if gs2 is None else gs2.clone()),
        }
        os.environ["INKLING2_HUMMING_TUNE"] = "0"
        os.environ["INKLING2_HUMMING_SITU"] = "0"
        stock_exp = HummingExperts(weights_dict, ((N13, K13), (N2, K2)), nvfp4=nvfp4)

        os.environ["INKLING2_HUMMING_TUNE"] = "1"
        os.environ["INKLING2_HUMMING_SITU"] = "1"
        try:
            opt_exp = HummingExperts(
                {
                    "w13": (w13.clone(), s13.clone(), None if gs13 is None else gs13.clone()),
                    "w2": (w2.clone(), s2.clone(), None if gs2 is None else gs2.clone()),
                },
                ((N13, K13), (N2, K2)),
                nvfp4=nvfp4,
            )
            for T in (1, 5, 8, 24):
                x = torch.randn((T, 2304), dtype=torch.bfloat16, device=device) * 0.2
                ids = torch.randint(-1, E, (T, 8), dtype=torch.int32, device=device)
                # Ensure at least half are valid local experts
                ids[:, :4] = torch.randint(0, E, (T, 4), dtype=torch.int32, device=device)
                gammas = torch.rand((T * 8,), dtype=torch.float32, device=device) * 0.25
                s2d = torch.where(
                    ids.view(-1) >= 0,
                    torch.arange(T * 8, dtype=torch.int32, device=device),
                    torch.full((T * 8,), -1, dtype=torch.int32, device=device),
                )

                os.environ["INKLING2_HUMMING_SITU"] = "0"
                ref_out = stock_exp(x, ids, gammas, s2d, E * 2, 4.0, 25.0)
                os.environ["INKLING2_HUMMING_SITU"] = "1"
                opt_out = opt_exp(x, ids, gammas, s2d, E * 2, 4.0, 25.0)

                valid_mask = s2d >= 0
                if valid_mask.any():
                    a = ref_out[valid_mask].float()
                    b = opt_out[valid_mask].float()
                    cos = torch.nn.functional.cosine_similarity(
                        a.flatten(), b.flatten(), dim=0
                    ).item()
                    max_d = (a - b).abs().max().item()
                    assert cos > 0.9999 and max_d < 5e-2, (
                        f"Humming nvfp4={nvfp4} T={T}: cos={cos:.6f} max_diff={max_d:.5f}"
                    )

            if do_bench and nvfp4:
                T_b = 8
                x_b = torch.randn((T_b, 2304), dtype=torch.bfloat16, device=device) * 0.2
                ids_b = torch.randint(0, E, (T_b, 8), dtype=torch.int32, device=device)
                gam_b = torch.rand((T_b * 8,), dtype=torch.float32, device=device) * 0.25
                s2d_b = torch.arange(T_b * 8, dtype=torch.int32, device=device)

                os.environ["INKLING2_HUMMING_SITU"] = "0"
                us_st = _bench_cudagraph(
                    lambda: stock_exp(x_b, ids_b, gam_b, s2d_b, E * 2, 4.0, 25.0)
                )
                os.environ["INKLING2_HUMMING_SITU"] = "1"
                us_op = _bench_cudagraph(
                    lambda: opt_exp(x_b, ids_b, gam_b, s2d_b, E * 2, 4.0, 25.0)
                )
                bench_rows.append(
                    (
                        "HummingExperts w13+SiTU+w2 (E=8, T=8, NVFP4)",
                        us_st,
                        us_op,
                        f"{(us_st - us_op) * 44 / 1000.0:+.3f} ms / 44 visits",
                    )
                )
        finally:
            os.environ["INKLING2_HUMMING_TUNE"] = "0"
            os.environ["INKLING2_HUMMING_SITU"] = "0"
    print("[PASS] HummingExperts sm_86 tile tuning + fused SiTU epilogue (NVFP4 & MXFP8)")


def test_attention_sm86(do_bench: bool, bench_rows: list[tuple[str, float, float, str]]) -> None:
    from vllm.models.inkling2.nvidia.ops.attention_sm86_opt import (
        MODE_GATED,
        MODE_OUT_LSE,
        rel_attention_full_hybrid_sm86,
        rel_attention_sm86,
    )
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import rel_attention

    device = torch.device("cuda:0")
    torch.manual_seed(321)
    H, HKV, D, PAGE = 8, 1, 128, 16

    os.environ["INKLING2_ATTN_SM86"] = "1"
    try:
        # 1. Coalesced K decode (bit-exact check!)
        seqlen_k = 4096
        q_len = 8
        n_blocks = (seqlen_k + PAGE - 1) // PAGE + 2
        kv_cache = torch.randn((n_blocks, HKV, PAGE, 2 * D), dtype=torch.bfloat16, device=device) * 0.2
        key_cache, val_cache = kv_cache.transpose(1, 2).split(D, dim=-1)
        q = torch.randn((q_len, H, D), dtype=torch.bfloat16, device=device) * 0.2
        E = 1024
        rel = torch.randn((q_len + 128, H, E + 256), dtype=torch.bfloat16, device=device) * 0.1
        gate = torch.randn((q_len, H * D), dtype=torch.bfloat16, device=device)
        sinks = torch.randn((q_len, H), dtype=torch.bfloat16, device=device)
        bt = torch.arange(n_blocks, dtype=torch.int32, device=device).unsqueeze(0)
        seqlens = torch.tensor([seqlen_k], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)

        out_ref = torch.empty((q_len, H * D), dtype=torch.bfloat16, device=device)
        out_opt = torch.empty_like(out_ref)
        rel_attention(
            q, key_cache, val_cache, out_ref, None, rel, gate, sinks,
            block_table=bt, cache_seqlens=seqlens, cu_seqlens_q=cu_q,
            max_query_len=q_len, softmax_scale=D**-0.5, window=0, num_splits=1, mode=MODE_GATED,
        )
        rel_attention_sm86(
            q, key_cache, val_cache, out_opt, None, rel, gate, sinks,
            block_table=bt, cache_seqlens=seqlens, cu_seqlens_q=cu_q,
            max_query_len=q_len, softmax_scale=D**-0.5, window=0, num_splits=1, mode=MODE_GATED,
        )
        assert torch.allclose(out_ref.float(), out_opt.float(), atol=1e-3, rtol=1e-3), (
            f"Decode max_diff={(out_ref.float() - out_opt.float()).abs().max().item()}"
        )

        # 2. Local-window prefill (WINDOW=512, q_len=1024, past=1024) — verifies sm_86 smem < 100 KB!
        q_loc_len = 1024
        sk_loc = 2048
        nb_loc = (sk_loc + PAGE - 1) // PAGE + 2
        kv_loc = torch.randn((nb_loc, HKV, PAGE, 2 * D), dtype=torch.bfloat16, device=device) * 0.2
        kc_l, vc_l = kv_loc.transpose(1, 2).split(D, dim=-1)
        q_loc = torch.randn((q_loc_len, H, D), dtype=torch.bfloat16, device=device) * 0.2
        rel_loc = torch.randn((q_loc_len + 128, H, 512 + 256), dtype=torch.bfloat16, device=device) * 0.1
        bt_l = torch.arange(nb_loc, dtype=torch.int32, device=device).unsqueeze(0)
        sl_l = torch.tensor([sk_loc], dtype=torch.int32, device=device)
        cu_l = torch.tensor([0, q_loc_len], dtype=torch.int32, device=device)
        out_l_ref = torch.empty((q_loc_len, H, D), dtype=torch.float32, device=device)
        lse_l_ref = torch.empty((H, q_loc_len), dtype=torch.float32, device=device)
        out_l_opt = torch.empty_like(out_l_ref)
        lse_l_opt = torch.empty_like(lse_l_ref)

        rel_attention(
            q_loc, kc_l, vc_l, out_l_ref, lse_l_ref, rel_loc,
            block_table=bt_l, cache_seqlens=sl_l, cu_seqlens_q=cu_l,
            max_query_len=q_loc_len, softmax_scale=D**-0.5, window=512, num_splits=1, mode=MODE_OUT_LSE,
        )
        rel_attention_sm86(
            q_loc, kc_l, vc_l, out_l_opt, lse_l_opt, rel_loc,
            block_table=bt_l, cache_seqlens=sl_l, cu_seqlens_q=cu_l,
            max_query_len=q_loc_len, softmax_scale=D**-0.5, window=512, num_splits=1, mode=MODE_OUT_LSE,
        )
        assert (out_l_ref - out_l_opt).abs().max().item() < 2e-3
        assert (lse_l_ref - lse_l_opt).abs().max().item() < 2e-3

        # 3. Full-layer FlashInfer HND FAR + Triton NEAR hybrid (q_len=2048, past=14336 -> sk=16384, E=1024)
        q_f_len = 2048
        sk_f = 16384
        nb_f = (sk_f + PAGE - 1) // PAGE + 2
        kv_f = torch.randn((nb_f, HKV, PAGE, 2 * D), dtype=torch.bfloat16, device=device) * 0.2
        kc_f, vc_f = kv_f.transpose(1, 2).split(D, dim=-1)
        q_f = torch.randn((q_f_len, H, D), dtype=torch.bfloat16, device=device) * 0.2
        rel_f = torch.randn((q_f_len + 128, H, E + 256), dtype=torch.bfloat16, device=device) * 0.1
        bt_f = torch.arange(nb_f, dtype=torch.int32, device=device).unsqueeze(0)
        sl_f = torch.tensor([sk_f], dtype=torch.int32, device=device)
        cu_f = torch.tensor([0, q_f_len], dtype=torch.int32, device=device)
        out_f_ref = torch.empty((q_f_len, H, D), dtype=torch.float32, device=device)
        lse_f_ref = torch.empty((H, q_f_len), dtype=torch.float32, device=device)
        out_f_opt = torch.empty_like(out_f_ref)
        lse_f_opt = torch.empty_like(lse_f_ref)

        rel_attention(
            q_f, kc_f, vc_f, out_f_ref, lse_f_ref, rel_f,
            block_table=bt_f, cache_seqlens=sl_f, cu_seqlens_q=cu_f,
            max_query_len=q_f_len, softmax_scale=D**-0.5, window=0, num_splits=1, mode=MODE_OUT_LSE,
        )
        md_stub = SimpleNamespace()
        handled = rel_attention_full_hybrid_sm86(
            q_f, kv_f, kc_f, vc_f, out_f_opt, lse_f_opt, rel_f,
            md=md_stub, num_decodes=0, block_table=bt_f, cache_seqlens=sl_f,
            cu_seqlens_q=cu_f, q_lens_cpu=np.array([q_f_len], dtype=np.int64),
            seq_lens_cpu=np.array([sk_f], dtype=np.int64),
            max_query_len=q_f_len, softmax_scale=D**-0.5,
        )
        assert handled, "FlashInfer HND hybrid returned False!"
        assert (out_f_ref - out_f_opt).abs().max().item() < 2e-3
        assert (lse_f_ref - lse_f_opt).abs().max().item() < 2e-3
        print("[PASS] attention_sm86_opt (coalesced-K decode, local interior split, FlashInfer HND FAR + NEAR)")

        if do_bench:
            us_loc_ref = _bench_eager(
                lambda: rel_attention(
                    q_loc, kc_l, vc_l, out_l_ref, lse_l_ref, rel_loc,
                    block_table=bt_l, cache_seqlens=sl_l, cu_seqlens_q=cu_l,
                    max_query_len=q_loc_len, softmax_scale=D**-0.5, window=512, num_splits=1, mode=MODE_OUT_LSE,
                ),
                reps=50,
            )
            us_loc_opt = _bench_eager(
                lambda: rel_attention_sm86(
                    q_loc, kc_l, vc_l, out_l_opt, lse_l_opt, rel_loc,
                    block_table=bt_l, cache_seqlens=sl_l, cu_seqlens_q=cu_l,
                    max_query_len=q_loc_len, softmax_scale=D**-0.5, window=512, num_splits=1, mode=MODE_OUT_LSE,
                ),
                reps=50,
            )
            bench_rows.append(
                (
                    "Local prefill attn (1K chunk, W=512)",
                    us_loc_ref,
                    us_loc_opt,
                    f"{us_loc_ref / max(us_loc_opt, 1e-6):.2f}x faster (40 visits)",
                )
            )
            us_full_ref = _bench_eager(
                lambda: rel_attention(
                    q_f, kc_f, vc_f, out_f_ref, lse_f_ref, rel_f,
                    block_table=bt_f, cache_seqlens=sl_f, cu_seqlens_q=cu_f,
                    max_query_len=q_f_len, softmax_scale=D**-0.5, window=0, num_splits=1, mode=MODE_OUT_LSE,
                ),
                reps=50,
            )
            us_full_opt = _bench_eager(
                lambda: rel_attention_full_hybrid_sm86(
                    q_f, kv_f, kc_f, vc_f, out_f_opt, lse_f_opt, rel_f,
                    md=md_stub, num_decodes=0, block_table=bt_f, cache_seqlens=sl_f,
                    cu_seqlens_q=cu_f, q_lens_cpu=np.array([q_f_len], dtype=np.int64),
                    seq_lens_cpu=np.array([sk_f], dtype=np.int64),
                    max_query_len=q_f_len, softmax_scale=D**-0.5,
                ),
                reps=50,
            )
            bench_rows.append(
                (
                    "Full prefill attn (2K chunk @ 16K ctx)",
                    us_full_ref,
                    us_full_opt,
                    f"{us_full_ref / max(us_full_opt, 1e-6):.2f}x faster (8 visits)",
                )
            )
    finally:
        os.environ["INKLING2_ATTN_SM86"] = "0"


def test_vision_sm86() -> None:
    """Opt-in Ampere sm_86 FA2 vision path (INKLING2_VISION_SM86=1).

    Compares `Inkling2VisionAttention.forward` against an explicit per-image
    `F.scaled_dot_product_attention` reference, and runs a tiny
    `Inkling2VisionEncoder` end-to-end.
    """
    import torch.nn.functional as F

    from vllm.models.inkling2.nvidia.ops.vision import apply_rotary_qk_
    from vllm.models.inkling2.nvidia.vision import (
        Inkling2VisionAttention,
        Inkling2VisionEncoder,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    os.environ["INKLING2_VISION_SM86"] = "1"
    try:
        # ---- 1. Inkling2VisionAttention: packed 2-image batch ----
        grid = [[1, 2, 2], [1, 3, 2]]
        token_counts = [17, 25]
        total_tokens = sum(token_counts)
        width = 1024
        num_heads = 16
        head_dim = width // num_heads

        tiny_cfg = {
            "num_hidden_layers": 2,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "mlp_ratio": 4,
            "layer_norm_eps": 1e-6,
            "native_patch_size": 20,
            "adapter_merge_size": 2,
            "posemb_grid_size": 8,
            "projection_hidden_dim": 256,
            "projector_bias": True,
        }
        encoder = Inkling2VisionEncoder(tiny_cfg, text_hidden_size=256).to(
            device=device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            for p in encoder.parameters():
                if p.is_floating_point():
                    if p.ndim >= 2:
                        p.normal_(0.0, 0.02)
                    else:
                        p.fill_(0.01)

        metadata = encoder.metadata(grid, device)
        attn = Inkling2VisionAttention(width=width, num_heads=num_heads).to(
            device=device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            for p in attn.parameters():
                p.normal_(0.0, 0.02)
        hidden = torch.randn((total_tokens, width), dtype=torch.bfloat16, device=device)

        with torch.no_grad():
            out = attn(hidden, metadata)
            assert tuple(out.shape) == (total_tokens, width)
            assert torch.isfinite(out.float()).all(), "attention output is not finite"

            qkv = attn.qkv_proj(hidden)
            apply_rotary_qk_(qkv, metadata.meta, num_heads)
            q, k, v = qkv.view(total_tokens, 3, num_heads, head_dim).unbind(1)
            ref_attn = torch.empty((total_tokens, width), dtype=torch.bfloat16, device=device)
            offset = 0
            for n_tokens in token_counts:
                sl = slice(offset, offset + n_tokens)
                out_sl = F.scaled_dot_product_attention(
                    q[sl].transpose(0, 1).unsqueeze(0).float(),
                    k[sl].transpose(0, 1).unsqueeze(0).float(),
                    v[sl].transpose(0, 1).unsqueeze(0).float(),
                    scale=head_dim**-0.5,
                )
                ref_attn[sl] = (
                    out_sl.squeeze(0).transpose(0, 1).reshape(n_tokens, width).to(torch.bfloat16)
                )
                offset += n_tokens
            ref = attn.out_proj(ref_attn)

        max_diff = (out.float() - ref.float()).abs().max().item()
        assert max_diff < 5e-3, f"attention max_diff={max_diff:.5f}"

        # ---- 2. Tiny Inkling2VisionEncoder end-to-end ----
        pixels = torch.randn((6, 40, 40, 3), dtype=torch.bfloat16, device=device)
        grid_thw = torch.tensor([[1, 2, 2], [1, 1, 2]], dtype=torch.int64, device=device)
        with torch.no_grad():
            out2 = encoder(pixels, grid_thw)
        assert tuple(out2.shape) == (6, 256), f"unexpected output shape {tuple(out2.shape)}"
        assert out2.dtype == torch.bfloat16, f"unexpected output dtype {out2.dtype}"
        assert torch.isfinite(out2.float()).all(), "encoder output is not finite"
        print("[PASS] vision_sm86 (FA2 sm_86 varlen vs SDPA reference + tiny end-to-end)")
    finally:
        os.environ["INKLING2_VISION_SM86"] = "0"


def test_dflash2_opt(do_bench: bool, bench_rows: list[tuple[str, float, float, str]]) -> None:
    import vllm.model_executor.models.dflash2_opt  # noqa: F401
    from vllm.model_executor.models.qwen3_dflash2 import _score_edges
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

    device = torch.device("cuda:0")
    torch.manual_seed(555)

    # 1. Fused score_edges + softcap
    V, R, B, S, K = 8192, 64, 2, 7, 64
    pred = torch.randn((V, R), dtype=torch.bfloat16, device=device) * 0.1
    succ = torch.randn((V, R), dtype=torch.bfloat16, device=device) * 0.1
    cand = torch.randint(0, V, (B, S, K), dtype=torch.int64, device=device)
    unary = torch.randn((B, S, K), dtype=torch.float32, device=device) * 4.0
    hid = torch.randn((B, S, R), dtype=torch.bfloat16, device=device) * 0.5
    anc = torch.randint(0, V, (B,), dtype=torch.int32, device=device)

    for cap in (30.0, 0.0):
        ref = _score_edges(pred, succ, cand, unary, hid, anc, K)
        if cap > 0.0:
            ref = torch.tanh(ref / cap) * cap
        opt = torch.ops.vllm.dflash2_score_edges_softcap(
            pred, succ, cand, unary, hid, anc, cap
        )
        assert torch.allclose(ref, opt, atol=1e-5, rtol=1e-5), (
            f"score_edges_softcap cap={cap} max_diff={(ref - opt).abs().max().item()}"
        )

    # 2. Fused CandidateSampler walk + cache_draft_logits across 3 steps
    sampler_ref = CandidateSampler(max_num_reqs=4, num_steps=S, top_k=K, device=device)
    sampler_opt = CandidateSampler(max_num_reqs=4, num_steps=S, top_k=K, device=device)
    dl_ref = SimpleNamespace(
        values=torch.full((4, S, V), -float("inf"), dtype=torch.float32, device=device),
        row_mapping=torch.tensor([0, 1, -1, 2], dtype=torch.int32, device=device),
    )
    dl_opt = SimpleNamespace(
        values=dl_ref.values.clone(),
        row_mapping=dl_ref.row_mapping.clone(),
    )
    temp = torch.tensor([1.0, 0.7, 1.0, 0.0], dtype=torch.float32, device=device)
    seeds = torch.tensor([42, 99, 7, 13], dtype=torch.int64, device=device)
    idx_map = torch.tensor(
        [[0] * S, [1] * S], dtype=torch.int32, device=device
    ).flatten()

    for step_iter in range(3):
        c_ids = torch.stack(
            [
                torch.stack([torch.randperm(V, device=device)[:K] for _ in range(S)])
                for _ in range(B)
            ]
        )
        sc = torch.randn((B, S, K, K), dtype=torch.float32, device=device) * 3.0
        spos = torch.arange(10 + step_iter * S, 10 + (step_iter + 1) * S, device=device).repeat(B)
        tok_ref = torch.zeros((B * S,), dtype=torch.int32, device=device)
        tok_opt = torch.zeros_like(tok_ref)

        os.environ["INKLING2_DFLASH2_OPT"] = "0"
        sampler_ref.sample(c_ids, sc, B, spos, idx_map, temp, seeds, tok_ref, dl_ref, True)
        os.environ["INKLING2_DFLASH2_OPT"] = "1"
        try:
            sampler_opt.sample(c_ids, sc, B, spos, idx_map, temp, seeds, tok_opt, dl_opt, True)
        finally:
            os.environ["INKLING2_DFLASH2_OPT"] = "0"

        assert torch.equal(tok_ref, tok_opt), f"draft_tokens mismatch on iter {step_iter}"
        assert torch.equal(sampler_ref.scores[:B], sampler_opt.scores[:B])
        assert torch.equal(
            sampler_ref.cached_candidate_ids[:B], sampler_opt.cached_candidate_ids[:B]
        )
        assert torch.equal(dl_ref.values, dl_opt.values), f"draft_logits mismatch on iter {step_iter}"

    print("[PASS] dflash2_opt (score_edges_softcap & fused selector_walk_and_cache across 3 steps)")

    if do_bench:
        c_b = torch.stack([torch.randperm(V, device=device)[:K] for _ in range(S)]).unsqueeze(0)
        sc_b = torch.randn((1, S, K, K), dtype=torch.float32, device=device)
        spos_b = torch.arange(10, 10 + S, device=device)
        imap_b = torch.zeros((S,), dtype=torch.int32, device=device)
        tok_b = torch.zeros((S,), dtype=torch.int32, device=device)

        os.environ["INKLING2_DFLASH2_OPT"] = "0"
        us_w_ref = _bench_eager(
            lambda: sampler_ref.sample(c_b, sc_b, 1, spos_b, imap_b, temp, seeds, tok_b, dl_ref, True)
        )
        os.environ["INKLING2_DFLASH2_OPT"] = "1"
        try:
            us_w_opt = _bench_eager(
                lambda: sampler_opt.sample(c_b, sc_b, 1, spos_b, imap_b, temp, seeds, tok_b, dl_opt, True)
            )
        finally:
            os.environ["INKLING2_DFLASH2_OPT"] = "0"
        bench_rows.append(
            (
                "DFlash2 CandidateSampler walk+cache (eager, B=1)",
                us_w_ref,
                us_w_opt,
                f"{(us_w_ref - us_w_opt) / 1000.0:+.3f} ms / step",
            )
        )


def test_dflash2_radix_topk(do_bench: bool, bench_rows: list[tuple[str, float, float, str]]) -> None:
    import vllm.models.inkling2.nvidia.ops.inkling2_sm86_ops  # noqa: F401
    from vllm.model_executor.models.dflash2_opt import _radix_topk_or_topk

    device = torch.device("cuda:0")
    torch.manual_seed(777)

    def _check_parity(logits: torch.Tensor, k: int, tag: str) -> None:
        ref_vals, _ = torch.topk(logits, k, dim=-1, largest=True, sorted=True)
        vals, ids = torch.ops.inkling2_sm86.radix_topk_bf16(logits, k)
        assert vals.dtype == torch.bfloat16 and vals.shape == (logits.shape[0], k), tag
        assert ids.dtype == torch.int64 and ids.shape == (logits.shape[0], k), tag
        assert torch.equal(vals, ref_vals), (
            f"{tag}: values mismatch max_diff={(vals.float() - ref_vals.float()).abs().max().item()}"
        )
        assert ((ids >= 0) & (ids < logits.shape[1])).all(), f"{tag}: out-of-range ids"
        gathered = logits.gather(1, ids)
        assert torch.equal(gathered, vals), f"{tag}: gather(ids) != vals"
        for row in range(logits.shape[0]):
            r_ids = ids[row]
            assert torch.unique(r_ids).numel() == k, f"{tag}: duplicate ids on row {row}"
            if k > 1:
                r_vals = vals[row]
                # Tie-break order: strictly ascending index within equal BF16 bit patterns.
                same_bits = r_vals[:-1].view(torch.uint16) == r_vals[1:].view(torch.uint16)
                if same_bits.any():
                    assert (r_ids[:-1][same_bits] < r_ids[1:][same_bits]).all(), (
                        f"{tag}: tie-break not ascending on row {row}"
                    )

    # 1. Standard shapes across DFlash2 batch sizes and edge k/N
    for m, n, k in (
        (1, 100512, 64),
        (7, 100512, 64),
        (16, 100512, 64),
        (56, 100512, 64),
        (4, 100512, 1),
        (4, 100512, 17),
        (4, 64, 64),
        (3, 128, 32),
    ):
        x = torch.randn((m, n), dtype=torch.bfloat16, device=device) * 5.0
        _check_parity(x, k, f"gauss({m},{n},{k})")

    # 2. All-equal tensor -> strictly 0..k-1
    eq = torch.full((4, 100512), 1.5, dtype=torch.bfloat16, device=device)
    vals_eq, ids_eq = torch.ops.inkling2_sm86.radix_topk_bf16(eq, 64)
    expected_ids = torch.arange(64, dtype=torch.int64, device=device).unsqueeze(0).expand(4, 64)
    assert torch.equal(vals_eq, eq[:, :64]), "all-equal vals mismatch"
    assert torch.equal(ids_eq, expected_ids), "all-equal ids must be 0..63"

    # 3. Heavy ties across thousands of columns + negative values
    ties = torch.randint(-4, 5, (7, 100512), device=device).to(torch.bfloat16)
    _check_parity(ties, 64, "heavy_ties")

    # 4. Extremes: +inf, -inf, subnormals, signed zeros
    ext = torch.randn((4, 100512), dtype=torch.bfloat16, device=device)
    ext[:, 10] = float("inf")
    ext[:, 50000] = float("inf")
    ext[:, 99999] = float("-inf")
    ext[1, :] = float("-inf")
    ext[1, 12345] = -0.0
    ext[1, 54321] = 0.0
    ext[2, :1000] = torch.tensor(1e-38, dtype=torch.bfloat16, device=device)
    _check_parity(ext, 64, "extremes")

    # 5. CUDA Graph capture + 10x replay with mutated input buffer
    cg_in = torch.randn((7, 100512), dtype=torch.bfloat16, device=device) * 4.0
    # Warmup
    for _ in range(3):
        torch.ops.inkling2_sm86.radix_topk_bf16(cg_in, 64)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_vals, cg_ids = torch.ops.inkling2_sm86.radix_topk_bf16(cg_in, 64)
    torch.cuda.synchronize()
    for step_i in range(10):
        fresh = torch.randn((7, 100512), dtype=torch.bfloat16, device=device) * 4.0
        cg_in.copy_(fresh)
        g.replay()
        torch.cuda.synchronize()
        ref_v, _ = torch.topk(fresh, 64, dim=-1, largest=True, sorted=True)
        assert torch.equal(cg_vals, ref_v), f"cudagraph replay {step_i} vals mismatch"
        assert torch.equal(fresh.gather(1, cg_ids), cg_vals), (
            f"cudagraph replay {step_i} gather mismatch"
        )

    # 6. _radix_topk_or_topk dispatch integration with INKLING2_DFLASH2_RADIX_TOPK=1 vs 0
    logits_2d = torch.randn((14, 100512), dtype=torch.bfloat16, device=device) * 4.0
    os.environ["INKLING2_DFLASH2_RADIX_TOPK"] = "0"
    ref_c_vals, ref_c_ids = _radix_topk_or_topk(logits_2d, 64)
    os.environ["INKLING2_DFLASH2_RADIX_TOPK"] = "1"
    try:
        opt_c_vals, opt_c_ids = _radix_topk_or_topk(logits_2d, 64)
    finally:
        os.environ["INKLING2_DFLASH2_RADIX_TOPK"] = "0"
    assert torch.equal(ref_c_vals, opt_c_vals), (
        f"_radix_topk_or_topk values mismatch: max_diff={(ref_c_vals.float() - opt_c_vals.float()).abs().max().item()}"
    )
    assert opt_c_ids.shape == ref_c_ids.shape and opt_c_ids.dtype == torch.int64
    assert torch.equal(logits_2d.gather(1, opt_c_ids), opt_c_vals)

    print("[PASS] dflash2_radix_topk (exact parity, ties, extremes, CUDA graph 10x, _radix_topk_or_topk)")

    if do_bench:
        for m in (7, 28, 56):
            xb = torch.randn((m, 100512), dtype=torch.bfloat16, device=device) * 4.0
            us_ref = _bench_cudagraph(lambda: torch.topk(xb, 64, dim=-1, largest=True, sorted=True))
            us_opt = _bench_cudagraph(lambda: torch.ops.inkling2_sm86.radix_topk_bf16(xb, 64))
            bench_rows.append(
                (
                    f"DFlash2 radix_topk_bf16 (M={m}, N=100512, k=64)",
                    us_ref,
                    us_opt,
                    f"{us_ref / us_opt:.2f}x ({(us_ref - us_opt) / 1000.0:+.3f} ms)",
                )
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run sm_86 latency microbenchmarks")
    args = parser.parse_args()

    t0 = time.time()
    bench_rows: list[tuple[str, float, float, str]] = []
    test_moe_route_and_select(args.bench, bench_rows)
    test_conv_mix_conv_tail()
    test_humming_tune_and_situ(args.bench, bench_rows)
    test_attention_sm86(args.bench, bench_rows)
    test_vision_sm86()
    test_dflash2_opt(args.bench, bench_rows)
    test_dflash2_radix_topk(args.bench, bench_rows)

    if bench_rows:
        print("\n| Kernel / Path | Stock (µs) | ingine-v2 (µs) | Step Impact |")
        print("|---|---:|---:|---|")
        for label, us_s, us_o, impact in bench_rows:
            print(f"| {label} | {us_s:.2f} | {us_o:.2f} | {impact} |")
    print(f"\nALL ingine-v2 KERNEL TESTS PASSED in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
