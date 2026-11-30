#!/usr/bin/env python3
"""mktable.py - Generate RESULTS.md ledger, comparison, and quality tables strictly from raw JSON/log files."""
import json
import re
import statistics
from pathlib import Path

MAYA = Path(__file__).resolve().parent
OUT = MAYA / "titan-out"
RUNS = OUT / "runs"
CFGS = OUT / "configs"
LOGS = OUT / "logs"
QUAL = MAYA / "quality" / "results" / "inkling-df2-card"


def jload(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def read_speed2(label: str):
    p = RUNS / f"speed2-{label}.json"
    if not p.exists():
        return None
    raw = p.read_text().strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        return [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def fmt_speed2_decode(rows):
    if not rows:
        return "—"
    by_k = {}
    for r in rows:
        pt = r.get("prompt_tokens", 0)
        if pt < 10000:
            by_k["3K"] = r.get("decode_tok_s")
        elif pt < 50000:
            by_k["25K"] = r.get("decode_tok_s")
        else:
            by_k["79K"] = r.get("decode_tok_s")
    parts = [f"{by_k[k]:.1f}" if k in by_k and by_k[k] is not None else "—" for k in ("3K", "25K", "79K")]
    return " / ".join(parts)


def read_nvsmi(label: str):
    p = RUNS / f"nvsmi-{label}.txt"
    if not p.exists():
        return "—"
    mems = []
    for line in p.read_text().splitlines():
        m = re.match(r"^\s*(\d+),\s*(\d+)\s*MiB,\s*49140\s*MiB", line)
        if m:
            mems.append(f"g{m.group(1)}:{m.group(2)}")
    return ", ".join(mems) + " MiB" if mems else "—"


def cfg_summary(name: str):
    c = jload(CFGS / f"{name}.json")
    if not c:
        return "—"
    env = c.get("env", {})
    args = c.get("args", [])
    defaults = {
        "IK2_KV": "fp8",
        "IK2_GATE_TILE": "64",
        "IK2_GATE_BF16": "1",
        "IK2_Q8_UNROLL": "1",
        "IK2_BATCH_PREFILL": "1",
        "IK2_SLOT_RAM_GB": "16",
    }
    has_draft = "--draft" in args
    if has_draft:
        defaults["IK2_DRAFT_CTX"] = "65536"
    diffs = []
    for k, v in env.items():
        if defaults.get(k) != v:
            diffs.append(f"{k}={v}")
    for k in defaults:
        if k not in env:
            diffs.append(f"{k}=unset")
    if "--chunk" in args:
        idx = args.index("--chunk")
        diffs.append(f"--chunk {args[idx+1]}")
    if "--gpus" in args:
        idx = args.index("--gpus")
        diffs.append(f"--gpus {args[idx+1]}")
    return ", ".join(diffs) if diffs else "guide defaults"


def build_ledger():
    # (run, arm_desc, cards, drafter, nvsmi_label, verdict, note)
    w1_rows = [
        ("m01-g0-plain", "replica GPU 0, plain", "0", "off", "m01-plain", "BASELINE", ""),
        ("m01-g1-plain", "replica GPU 1, plain", "1", "off", "m01-plain", "BASELINE", ""),
        ("m01-g0-plain-both", "replica GPU 0 (both active)", "0+1", "off", "m01-plain", "INFO", ""),
        ("m01-g1-plain-both", "replica GPU 1 (both active)", "0+1", "off", "m01-plain", "INFO", ""),
        ("m02-g0-dspark", "replica GPU 0, DSpark", "0", "DSpark", "ac1", "WIN_ARM", ""),
        ("m02-g1-dspark", "replica GPU 1, DSpark", "1", "DSpark", "ac1", "WIN_ARM", ""),
        ("m02-g0-dspark-both", "replica GPU 0, DSpark (both)", "0+1", "DSpark", "ac1", "INFO", ""),
        ("m02-g1-dspark-both", "replica GPU 1, DSpark (both)", "0+1", "DSpark", "ac1", "INFO", ""),
        ("m03-tp", "2-GPU IK2_TP=1, plain", "0,1", "off", "m03-tp", "REJECT", "non-resident cache path"),
        ("m04-ep", "2-GPU IK2_EP=1, plain", "0,1", "off", "m04-ep", "REJECT", "non-resident cache path"),
        ("m05-tp-dspark", "2-GPU IK2_TP=1, DSpark", "0,1", "DSpark", None, "IMPOSSIBLE", "refused by engine"),
        ("m06-ep-dspark", "2-GPU IK2_EP=1, DSpark", "0,1", "DSpark", None, "IMPOSSIBLE", "refused by engine"),
    ]

    w2_rows = [
        ("k00-ctl-a", "Lane 0 control (start)", "0", "DSpark", None, "CONTROL", ""),
        ("k01-width4", "IK2_DRAFT_WIDTH=4", "0", "DSpark", None, "NEUTRAL", ""),
        ("k02-width6", "IK2_DRAFT_WIDTH=6", "0", "DSpark", None, "NEUTRAL", ""),
        ("k03-width7", "IK2_DRAFT_WIDTH=7", "0", "DSpark", None, "ACCEPT", "+6.9% code"),
        ("k04-width8", "IK2_DRAFT_WIDTH=8", "0", "DSpark", None, "ACCEPT*", "superseded by width=7"),
        ("k05-adapt0", "IK2_DRAFT_ADAPT=0", "0", "DSpark", None, "REJECT", "prose -23.4%"),
        ("k06-adapt0-width3", "IK2_DRAFT_ADAPT=0 WIDTH=3", "0", "DSpark", None, "REJECT", "code & prose down"),
        ("k07-probe4", "IK2_DRAFT_PROBE=4", "0", "DSpark", None, "REJECT", "prose < floor"),
        ("k08-probe16", "IK2_DRAFT_PROBE=16", "0", "DSpark", None, "NEUTRAL", "+2.7% (<3% band)"),
        ("k09-decay070", "IK2_DRAFT_DECAY=0.7", "0", "DSpark", None, "NEUTRAL", ""),
        ("k10-decay095", "IK2_DRAFT_DECAY=0.95", "0", "DSpark", None, "NEUTRAL", "+2.9% (<3% band)"),
        ("k11-draftctx-all", "IK2_DRAFT_CTX=unset", "0", "DSpark", None, "ACCEPT", "+4.0% code; 79K not comparable (800 generated tokens against 81-111)"),
        ("k00-ctl-a2", "Lane 0 control (end)", "0", "DSpark", None, "CONTROL", ""),
        ("k20-ctl-b", "Lane 1 control (start)", "1", "DSpark", None, "CONTROL", ""),
        ("k21-kv-f16", "IK2_KV=f16", "1", "DSpark", None, "ACCEPT", "exact KV, within band"),
        ("k22-cand0", "IK2_CAND=0", "1", "DSpark", None, "REJECT", "prose < floor"),
        ("k23-expert-mma0", "IK2_EXPERT_MMA=0", "1", "DSpark", None, "REJECT", "prose 100.73 < 101.82"),
        ("k24-split4", "IK2_EXPERT_MMA_SPLIT=4", "1", "DSpark", None, "NEUTRAL", ""),
        ("k25-split6", "IK2_EXPERT_MMA_SPLIT=6", "1", "DSpark", None, "NEUTRAL", ""),
        ("k26-down2", "IK2_EXPERT_MMA_SPLIT_DOWN=2", "1", "DSpark", None, "ACCEPT*", "superseded by down=6"),
        ("k27-down6", "IK2_EXPERT_MMA_SPLIT_DOWN=6", "1", "DSpark", None, "ACCEPT", "+3.7% code"),
        ("k28-down8", "IK2_EXPERT_MMA_SPLIT_DOWN=8", "1", "DSpark", None, "NEUTRAL", ""),
        ("k29-attn-mma0", "IK2_ATTN_MMA=0", "1", "DSpark", None, "REJECT", "prose 101.57 < 101.82"),
        ("k30-attn-mma2", "IK2_ATTN_MMA=2", "1", "DSpark", None, "ACCEPT", "+3.7% code"),
        ("k31-gate-default", "gate bf16/tile unset", "1", "DSpark", None, "REJECT", "code -3.5%"),
        ("k32-q8-unroll-off", "IK2_Q8_UNROLL unset", "1", "DSpark", None, "NEUTRAL", ""),
        ("k33-graph0", "IK2_GRAPH=0", "1", "DSpark", None, "REJECT", "code & prose down"),
        ("k34-chunk4096", "--chunk 4096", "1", "DSpark", None, "NEUTRAL", "prefill +15%"),
        ("k20-ctl-b2", "Lane 1 control (end)", "1", "DSpark", None, "CONTROL", ""),
        ("k90-combined", "5-knob combo (GPU 0, reps=3)", "0", "DSpark", "k90-combined", "REJECT", "lost vs k90-ctl"),
        ("k90-ctl", "control (GPU 1, reps=3)", "1", "DSpark", "k90-combined", "CONTROL", ""),
        ("k91-ctl", "control (GPU 0, reps=3)", "0", "DSpark", None, "CONTROL", ""),
        ("k91-combined", "5-knob combo (GPU 1, reps=3)", "1", "DSpark", None, "REJECT", "won GPU1 only"),
        ("k92-width7", "IK2_DRAFT_WIDTH=7 (GPU 0, reps=3)", "0", "DSpark", None, "KEPT", "within noise of the control"),
        ("k92-ctl", "control (GPU 1, reps=3)", "1", "DSpark", None, "CONTROL", ""),
        ("k93-ctl", "control (GPU 0, reps=3)", "0", "DSpark", None, "CONTROL", ""),
        ("k93-width7", "IK2_DRAFT_WIDTH=7 (GPU 1, reps=3)", "1", "DSpark", None, "KEPT", "within noise of the control"),
        ("k94-w7f16ctx", "width7+kv=f16+ctx=unset (GPU 0)", "0", "DSpark", None, "REJECT", "lost vs k94-ctl"),
        ("k94-ctl", "control (GPU 1, reps=3)", "1", "DSpark", None, "CONTROL", ""),
        ("k95-ctl", "control (GPU 0, reps=3)", "0", "DSpark", None, "CONTROL", ""),
        ("k95-w7f16ctx", "width7+kv=f16+ctx=unset (GPU 1)", "1", "DSpark", None, "REJECT", "won GPU1 only"),
    ]

    s5b_rows = [
        ("df2-k7-card", "vLLM TP2 + DFlash2 k=7 (T=1.0)", "0,1", "DFlash2 k=7", "df2-k7", "OVERALL_WIN", "speed2-df2-k7"),
        ("df2-k7-greedy", "vLLM TP2 + DFlash2 k=7 (T=0.0)", "0,1", "DFlash2 k=7", "df2-k7", "INFO", "greedy check"),
        ("df2-k8-card", "vLLM TP2 + DFlash2 k=8 (T=1.0)", "0,1", "DFlash2 k=8", "df2-k8", "REJECT", "prose -9.5 vs k=7"),
        ("df2-k8-greedy", "vLLM TP2 + DFlash2 k=8 (T=0.0)", "0,1", "DFlash2 k=8", "df2-k8", "INFO", "slower than k=7"),
    ]

    lines = [
        "| Run | Arm / Setting | GPUs | Drafter | Code c1 | Prose c1 | Draft acc | speed2 dec (3K/25K/79K) | Memory | Verdict | Files |",
        "|---|---|---|---|---:|---:|---:|---|---|---|---|",
    ]

    for run, desc, gpus, drafter, nv, verdict, note in w1_rows + w2_rows:
        s = jload(RUNS / f"sets-{run}.json")
        sp_key = run[:-5] if run.endswith("-both") else run
        sp = read_speed2(run)
        code = f"{s['code_median']:.2f}" if s and s.get("code_median") is not None else "—"
        prose = f"{s['prose_median']:.2f}" if s and s.get("prose_median") is not None else "—"
        dacc = f"{s['draft_accept_rate']:.3f}" if s and s.get("draft_accept_rate") is not None else "n/a"
        sp_str = fmt_speed2_decode(sp)
        mem = read_nvsmi(nv) if nv else "—"
        files = []
        base_cfg = run[:-5] if run.endswith("-both") else run
        if (CFGS / f"{base_cfg}.json").exists():
            files.append(f"`configs/{base_cfg}.json`")
        if (RUNS / f"sets-{run}.json").exists():
            files.append(f"`runs/sets-{run}.json`")
        if (RUNS / f"speed2-{run}.json").exists():
            files.append(f"`runs/speed2-{run}.json`")
        if (LOGS / f"{base_cfg}-engine.log").exists() and verdict == "IMPOSSIBLE":
            files.append(f"`logs/{base_cfg}-engine.log`")
        v_str = f"{verdict} ({note})" if note else verdict
        lines.append(
            f"| `{run}` | {desc} | {gpus} | {drafter} | {code} | {prose} | {dacc} | {sp_str} | {mem} | {v_str} | {', '.join(files)} |"
        )

    for run, desc, gpus, drafter, nv, verdict, note in s5b_rows:
        s = jload(RUNS / f"sets-{run}.json")
        sp_label = "df2-k7" if run == "df2-k7-card" else ("df2-k8" if run == "df2-k8-card" else None)
        sp = read_speed2(sp_label) if sp_label else None
        code = f"{s['code_median']:.2f}" if s else "—"
        prose = f"{s['prose_median']:.2f}" if s else "—"
        sp_str = fmt_speed2_decode(sp)
        mem = read_nvsmi(nv) if nv else "—"
        files = [f"`runs/sets-{run}.json`"]
        if sp_label:
            files.append(f"`runs/speed2-{sp_label}.json`")
            files.append(f"`logs/{sp_label}.log`")
        v_str = f"{verdict} ({note})" if note else verdict
        lines.append(
            f"| `{run}` | {desc} | {gpus} | {drafter} | {code} | {prose} | n/a | {sp_str} | {mem} | {v_str} | {', '.join(files)} |"
        )

    return "\n".join(lines)


def build_comparison():
    ledger = [json.loads(line) for line in (OUT / "ledger.jsonl").read_text().splitlines() if line.strip()]

    def measured_rows(name):
        rows = [r for r in ledger if r["name"] == name]
        return rows[1:]  # pass 1 is warmup, passes 2..4 are measured

    arms = [
        ("cmp-maya", "maya-ik2 winner (`serve-maya-best.sh`)"),
        ("cmp-vllm", "vLLM TP2 + DSpark (`hc/serve-best.sh`)"),
        ("cmp-df2", "vLLM TP2 + DFlash2 (`serve-df2.sh`, k=7)"),
    ]

    data = {}
    for key, _ in arms:
        m = measured_rows(key)
        s = jload(RUNS / f"sets-{key}.json")
        sp_runs = [read_speed2(f"{key}-r{i}") for i in (1, 2, 3)]

        def med_vals(field):
            vals = [r[field] for r in m]
            return statistics.median(vals), vals

        def sp_med(idx, field):
            vals = [r[idx][field] for r in sp_runs]
            return statistics.median(vals), vals

        longs = [r["long"] for r in m if "long" in r]
        data[key] = {
            "c1": med_vals("c1_decode"),
            "c4": med_vals("c4_aggregate"),
            "p4k": med_vals("prefill_4096"),
            "p32k": med_vals("prefill_32768"),
            "ttft": med_vals("ttft_short_ms"),
            "sp3_dec": sp_med(0, "decode_tok_s"),
            "sp25_dec": sp_med(1, "decode_tok_s"),
            "sp79_dec": sp_med(2, "decode_tok_s"),
            "sp3_pre": sp_med(0, "prefill_tok_s"),
            "sp25_pre": sp_med(1, "prefill_tok_s"),
            "sp79_pre": sp_med(2, "prefill_tok_s"),
            "code": s["code_median"],
            "prose": s["prose_median"],
            "code_mm": (s["code_min"], s["code_max"]),
            "prose_mm": (s["prose_min"], s["prose_max"]),
            "longs": longs,
        }

    def fmv(pair, dec=2):
        med, vals = pair
        vs = ", ".join(f"{v:.{dec}f}" for v in vals)
        return f"**{med:.{dec}f}** [{vs}]"

    rows = [
        ("bench.py c1 decode (tok/s)", "c1", 2, "`ledger.jsonl`"),
        ("bench.py c4 aggregate (tok/s)", "c4", 2, "`ledger.jsonl`"),
        ("bench.py prefill ~4K (tok/s)", "p4k", 1, "`ledger.jsonl`"),
        ("bench.py prefill ~32K (tok/s)", "p32k", 1, "`ledger.jsonl`"),
        ("bench.py TTFT short (ms)", "ttft", 1, "`ledger.jsonl`"),
        ("speed2 decode 3K (tok/s)", "sp3_dec", 1, "`runs/speed2-cmp-*-r{1,2,3}.json`"),
        ("speed2 decode 25K (tok/s)", "sp25_dec", 1, "`runs/speed2-cmp-*-r{1,2,3}.json`"),
        ("speed2 decode 79K (tok/s)", "sp79_dec", 1, "`runs/speed2-cmp-*-r{1,2,3}.json`"),
        ("speed2 prefill 3K (tok/s)", "sp3_pre", 1, "`runs/speed2-cmp-*-r{1,2,3}.json`"),
        ("speed2 prefill 25K (tok/s)", "sp25_pre", 1, "`runs/speed2-cmp-*-r{1,2,3}.json`"),
        ("speed2 prefill 79K (tok/s)", "sp79_pre", 1, "`runs/speed2-cmp-*-r{1,2,3}.json`"),
    ]

    lines = [
        "| Metric | maya-ik2 winner (`cmp-maya`) | vLLM TP2 + DSpark (`cmp-vllm`) | vLLM TP2 + DFlash2 (`cmp-df2`) | Source |",
        "|---|---|---|---|---|",
    ]
    for label, field, dec, src in rows:
        lines.append(
            f"| {label} | {fmv(data['cmp-maya'][field], dec)} | {fmv(data['cmp-vllm'][field], dec)} | {fmv(data['cmp-df2'][field], dec)} | {src} |"
        )
    lines.append(
        f"| **Code-set c1 median (n=18, T=1.0)** | **{data['cmp-maya']['code']:.2f}** (min {data['cmp-maya']['code_mm'][0]:.2f}, max {data['cmp-maya']['code_mm'][1]:.2f}) | **{data['cmp-vllm']['code']:.2f}** (min {data['cmp-vllm']['code_mm'][0]:.2f}, max {data['cmp-vllm']['code_mm'][1]:.2f}) | **{data['cmp-df2']['code']:.2f}** (min {data['cmp-df2']['code_mm'][0]:.2f}, max {data['cmp-df2']['code_mm'][1]:.2f}) | `runs/sets-cmp-*.json` |"
    )
    lines.append(
        f"| **Prose-set c1 median (n=18, T=1.0)** | **{data['cmp-maya']['prose']:.2f}** (min {data['cmp-maya']['prose_mm'][0]:.2f}, max {data['cmp-maya']['prose_mm'][1]:.2f}) | **{data['cmp-vllm']['prose']:.2f}** (min {data['cmp-vllm']['prose_mm'][0]:.2f}, max {data['cmp-vllm']['prose_mm'][1]:.2f}) | **{data['cmp-df2']['prose']:.2f}** (min {data['cmp-df2']['prose_mm'][0]:.2f}, max {data['cmp-df2']['prose_mm'][1]:.2f}) | `runs/sets-cmp-*.json` |"
    )

    def fmt_long(longs):
        return "; ".join(
            f"{x['retrieval']} ({x['prompt_tokens']} tok, prefill {x['prefill']:.1f}, dec {x['decode']:.1f})"
            for x in longs
        )

    longs_125k = [r["long"] for r in ledger if r["name"] == "cmp-df2-125k" and "long" in r]
    lines.append(
        f"| Needle at 121K (`--long 155150`) | {fmt_long(data['cmp-maya']['longs'])} | {fmt_long(data['cmp-vllm']['longs'])} | {fmt_long(data['cmp-df2']['longs'])} | `ledger.jsonl` |"
    )
    lines.append(
        f"| Needle at 125K (`--long 160000`) | not run | not run | {fmt_long(longs_125k)} | `ledger.jsonl` |"
    )
    lines.append(
        f"| Memory/card (start → depth/end) | {read_nvsmi('cmp-maya-start')} → {read_nvsmi('long')} | {read_nvsmi('cmp-vllm-start')} → {read_nvsmi('cmp-vllm')} | {read_nvsmi('cmp-df2-start')} → {read_nvsmi('long-df2-125k')} | `runs/nvsmi-*.txt` |"
    )
    return "\n".join(lines), data


def build_quality():
    qual_r2 = MAYA / "quality" / "results" / "inkling-df2-card-r2"
    specs = [
        ("gsm8k", "GSM8K (200)", "accuracy", 95.5, 92.5),
        ("mmlu_pro", "MMLU-Pro (140)", "accuracy", 73.6, 70.6),
        ("ifeval", "IFEval strict (200)", "prompt_level_strict_acc", 87.0, 84.0),
        ("humaneval", "HumanEval (164)", "pass@1", 97.6, 94.6),
        ("math500", "MATH-500 (60)", "accuracy", 98.3, 95.3),
    ]
    lines = [
        "| Suite | vLLM TP2 + DFlash2 (`inkling-df2-card`) | Trunc / Err | Mean tokens | Flash-Next (titan) | Floor (-3 pts) | Margin vs floor | Status | Source |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for key, label, metric, fn, floor in specs:
        sc = jload(QUAL / f"{key}.score.json")
        val = sc[metric] * 100.0
        r2_path = qual_r2 / f"{key}.score.json"
        if r2_path.exists():
            sc2 = jload(r2_path)
            val2 = sc2[metric] * 100.0
            mean_val = (val + val2) / 2.0
            margin = mean_val - floor
            st = "PASS" if mean_val >= floor else "FAIL"
            score_str = f"**{mean_val:.1f}%** mean (r1 {val:.1f}%, r2 {val2:.1f}%)"
            trunc_str = f"{sc['truncated']},{sc2['truncated']} / {sc['errors']},{sc2['errors']}"
            tok_str = f"{sc['mean_completion_tokens']} / {sc2['mean_completion_tokens']}"
            src_str = f"`quality/results/inkling-df2-card/{key}.score.json`, `quality/results/inkling-df2-card-r2/{key}.score.json`"
        else:
            margin = val - floor
            st = "PASS" if val >= floor else "FAIL"
            score_str = f"**{val:.1f}%**"
            trunc_str = f"{sc['truncated']} / {sc['errors']}"
            tok_str = f"{sc['mean_completion_tokens']}"
            src_str = f"`quality/results/inkling-df2-card/{key}.score.json`"
        lines.append(
            f"| {label} | {score_str} | {trunc_str} | {tok_str} | {fn:.1f}% | {floor:.1f}% | {margin:+.1f} | **{st}** | {src_str} |"
        )
    return "\n".join(lines)


def build_results_md() -> str:
    ledger_md = build_ledger()
    cmp_md, _ = build_comparison()
    qual_md = build_quality()
    return f"""# Inkling 2 Mini on titan (2× RTX A6000, sm_86): maya-ik2 & vLLM TP2 + DFlash2 Results

## 1. Verdict

- **Best `maya-ik2` config (`serve-maya-best.sh`, 2× single-card resident DSpark replicas, `IK2_DRAFT_WIDTH=7`)**: **160.26 code / 105.29 prose** tok/s (`titan-out/runs/sets-cmp-maya.json`, T=1.0) — **does not beat vLLM TP2 + DSpark** (184.80 code / 130.38 prose, `titan-out/runs/sets-cmp-vllm.json`; loses by −13.3% code, −19.2% prose, and ~3× slower prefill).
- **Overall winner (Addendum 1, Stage 5b — `serve-df2.sh`, vLLM TP2 + `incoai/Inkling-2-Mini-DFlash2`, `k=7`)**: **203.56 code / 152.81 prose** tok/s (`titan-out/runs/sets-cmp-df2.json`, T=1.0; greedy 256.89 / 177.95 in `runs/sets-df2-k7-greedy.json`) — **beats vLLM TP2 + DSpark** on both code (+10.2%) and prose (+17.2%), plus +16.3% `bench.py` c1 (168.71 vs 145.09) and +18.7% c4 aggregate (376.82 vs 317.36).
- **Against the Flash-Next hybrid** (not measured in this run; earlier figures: about 106 tok/s decode from the brief, about 150 tok/s on the bench.py panel with its own harness and about 3.4K tok/s prefill from `../RESULTS.md`, 2026-11-23 table): `vLLM TP2 + DFlash2` is faster per request on decode (168.71 bench c1, 203.56 code / 152.81 prose) and about 2.5 times that earlier prefill figure (8.5–8.8K tok/s), and **passes 5/5 Bonsai quality suites** under card sampling above the Flash-Next − 3 pt floors (MMLU-Pro 72.1% mean across two runs [75.0%, 69.3%] vs 73.6%, which is at the 70.6 floor rather than clearly above it (section 6), IFEval strict 89.5% vs 87.0%, GSM8K 95.5% vs 95.5%, MATH-500 98.3% vs 98.3%, HumanEval 96.3% vs 97.6%). Titan's default remains Flash-Next (`titan-hybrid` untouched).

## 2. Setup

- **Hardware**: titan (`x01`), 2× NVIDIA RTX A6000 (49,140 MiB each, sm_86, 280 W cap, ECC off, NVLink up), 128 GiB RAM, driver 580.178.04.
- **`maya-ik2` source**: `github.com/alesha-pro/maya-inkling-mini` pinned at `27daec5e608aa59dab45184e82a1f0611ea7c1aa` (VERSION `1.1.70`). **0 source patches** (`git status -s` shows only untracked `ik2/` tokenizer output).
- **CUDA toolchain**: Route A (micromamba + conda-forge, `$M/toolchain/cuda`): `cuda-version=12.9`, `cuda-nvcc 12.9.86` (`Build cuda_12.9.r12.9/compiler.36037853_0`), `cuda-cudart-dev 12.9.79`, `libcublas-dev 12.9.2.10`. Host compiler: system GNU `13.3.0`.
- **Build flags** (`titan-out/logs/build.log`):
  `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=OFF -DCUDAToolkit_ROOT=$TC -DCMAKE_CUDA_COMPILER=$TC/bin/nvcc -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++`, built with `cmake --build build -j 1 --target maya-ik2` under the 3 GiB cgroup cap (`capped.sh`).
  Proof in `titan-out/logs/build.log`: `-- Maya: CUDA enabled, arch 86`, `CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=86`, `ldd_not_found=0`, executable `build/maya-ik2` (8,127,256 bytes).
- **GGUF weights & DSpark drafter (deviation documented)**:
  - Unsloth replaced the root `Inkling-2-Mini-UD-Q4_K_XL.gguf` in `unsloth/Inkling-2-Mini-GGUF` on 2026-11-23 (`19bf97a66719` / `8078d149286eec7193795413b9e0643da6d11fa1`) with the mainline llama.cpp `inkling2_loop` architecture (`block_count=24`, sha256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`), which `maya-ik2@27daec5` rejected in Window 1 attempt 1 with `maya-ik2: no key inkling2.block_count` (`titan-out/logs/w1-attempt1-bad-gguf/`).
  - Replaced with the exact `inkling2`-layout `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17,629,759,456 bytes, sha256 `e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15`, bit-for-bit identical to `unsloth/Inkling-2-Mini-GGUF@8078d149` `Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` and `@a98a345`), synced read-only from dev-host under `capped.sh`.
  - Drafter symlinked: `$M/models/mtp.safetensors -> ~/dev/llm/inkling-2-mini/hf/Inkling-2-Mini/mtp.safetensors` (635,801,416 bytes).
  - Tokenizer exported cleanly (`vocab 200058, merges 424413, pre inkling2`, `round trip: 16 strings, 0 failed`).
- **vLLM TP2 + DFlash2 (Stage 5b, Addendum 1)**:
  - Copied `~/dev/llm/inkling-2-mini/vllm-venv` → `~/dev/llm/inkling-2-mini/vllm-venv-df2` (keeping all 5 sm_86 patches in `hc/patches/` intact; original `vllm-venv` and `hc/` untouched).
  - Downloaded `incoai/Inkling-2-Mini-DFlash2` (`model.safetensors` 989,975,616 bytes, `block_size=8`, `target_layer_ids=[5,23,41,48]`, `selector_softcap_mode="after_correction"`) to `~/dev/llm/inkling-2-mini/hf/Inkling-2-Mini-DFlash2`.
  - Applied 3 diffs from `tonyd2wild/Inkling-2-Mini-W4A16-RTX3090/overlay/dflash2/patches/` to `vllm-venv-df2/lib/python3.12/site-packages/` (archived in `titan/df2-patches/`):
    1. `v1_worker_gpu_spec_decode_eagle_eagle3_utils.py.diff`
    2. `v1_worker_gpu_spec_decode_dflash2_speculator.py.diff`
    3. `model_executor_models_qwen3_dflash2.py.diff`
    (`qwen3_dflash.py` fallback and `--kernel-config` overrides were not needed; titan's nightly wheel includes sm_86 kernels.)
  - Sourced `$M/toolchain.env` (`CUDA_HOME=$TC`, `PATH=$TC/bin:$PATH`) in `serve-df2.sh` so FlashInfer JIT `topk` compiles with CUDA 12.9 `nvcc` instead of system CUDA 12.0 `nvcc` (which failed with `nvcc fatal : Unknown option '--compress-mode=size'`).

## 3. Two-GPU modes in `maya-ik2`

Observed directly in source (`src/ik2/ik2_main.cu`) and Window 1 runs:
- **Single-GPU resident fast path (`m01`, `m02`, `cmp-maya`)**: Every expert stays in VRAM (`"resident": 1` confirmed in `titan-out/runs/metrics-cmp-maya-g0.json`, `metrics-cmp-maya-g1.json`, and `k90-combined` `/metrics`; `server.py` hides engine stdout lines from `*-engine.log`, so `/metrics` is the canonical proof). Plain decode runs 110.56–113.12 tok/s (`runs/sets-m01-*.json`), and with DSpark 153.76–159.20 code / 102.00–102.62 prose (`runs/sets-m02-*.json`). Both cards run independently behind `front.py` (`runs/ac1-models.txt`, `runs/nvsmi-ac1.txt`: two `maya-ik2` PIDs, 23,516 MiB per card).
- **Two-GPU TP (`m03-tp`, `IK2_TP=1`) and EP (`m04-ep`, `IK2_EP=1`)**: Both loaded and passed the 3-question smoke test (`runs/smoke-m03-tp.json`, `runs/smoke-m04-ep.json`), but run the non-resident host-pinned expert cache path designed for Inkling 2 Small (no CUDA-graph fast path): `m03-tp` measured **62.00 code / 61.66 prose** (`g0:15852, g1:9128 MiB`), `m04-ep` measured **64.60 code / 64.04 prose** (`g0:23350, g1:16626 MiB`) — roughly half the speed of a single resident card.
- **Two-GPU with DSpark (`m05-tp-dspark`, `m06-ep-dspark`)**: Refused immediately at startup by `ik2_main.cu:5274`. Observed engine log line in both `titan-out/logs/m05-tp-dspark-engine.log` and `titan-out/logs/m06-ep-dspark-engine.log`:
  `maya-ik2: --draft: one GPU only so far`

## 4. Ledger (Windows 1, 2, Confirmation, and Stage 5b)

Generated directly from `titan-out/runs/*.json`, `titan-out/configs/*.json`, and `titan-out/logs/*.log` by `mktable.py`. Note: `maya-ik2`'s SSE streaming path does not emit `timings.draft_n` / `draft_n_accepted` in chat-completion chunks, so `draft_accept` is `n/a` across all `sets.py` runs.

{ledger_md}

### Stage 5 decision-rule summary (`NOTES.md`)

- **Lane 0 (card 0)** controls: `k00-ctl-a` 156.12 / 105.10 (79K 71.0) and `k00-ctl-a2` 154.47 / 103.87 (79K 65.9); gap 1.06% → noise band **3.0%** (code threshold >160.80, prose floor ≥100.75). Accepted: `IK2_DRAFT_WIDTH=7` (166.86, +6.9%; `width=8` at 162.85 superseded), `IK2_DRAFT_CTX=` unset (162.38, +4.0%; 79K not comparable: 800 generated tokens against 81-111).
- **Lane 1 (card 1)** controls: `k20-ctl-b` 156.81 / 105.09 (79K 66.3) and `k20-ctl-b2` 155.06 / 104.97 (79K 63.9); gap 1.12% → noise band **3.0%** (code threshold >161.51, prose floor ≥101.82). Accepted: `IK2_KV=f16` (157.25 / 104.39 within band, preferred exact cache), `IK2_EXPERT_MMA_SPLIT_DOWN=6` (162.56, +3.7%; `down=2` at 162.50 superseded), `IK2_ATTN_MMA=2` (162.67, +3.7%). `IK2_EXPERT_MMA=0` (165.47 code, 100.73 prose) and `IK2_ATTN_MMA=0` (101.57 prose) failed the prose floor.
- **Swapped-card confirmation (`k90`–`k95`, `--reps 3`)**: The 5-knob combo (`k90`/`k91`, 28,684 MiB/card) lost on GPU 0 (149.56 vs 160.42 ctl) → **REJECT**. The 3-knob subset `width7 + kv=f16 + draftctx=unset` (`k94`/`k95`) also lost on GPU 0 (159.58 vs 162.22 ctl) → **REJECT**. `IK2_DRAFT_WIDTH=7` (`k92`/`k93`) is within noise of the defaults (code +1.4% and +0.1%, prose -0.4% and +1.2%; the +6.9% of window 2 did not repeat). `serve-maya-best.sh` keeps it only because stage 6 measured that config; it is not a measured gain.

## 5. Same-Harness Comparison (Stage 6)

All three arms measured sequentially inside the same window (`w34`, 2026-11-24 21:55–22:20 UTC) with identical harnesses (`bench.py`, `speed2.py`, `sets.py --reps 3` unseeded, card sampling `T=1.0, top_p=1.0`); the two 125K needle passes (`cmp-df2-125k`) ran in window `w5` (23:28–23:30 UTC). Pass 1 of `bench.py` is warm-up; medians below are over measured passes 2–4. Baseline launch config (`cmp-vllm`, DSpark 7 probabilistic, 262144 ctx, `--max-num-batched-tokens 8192`) is archived in `titan-out/logs/cmp-vllm.log` (`INFO 11-24 22:01:29`).

{cmp_md}

- **Verdict — `maya-ik2` vs `vLLM TP2 + DSpark`**: **NO WIN.** `maya-ik2` loses on both code (`160.26 < 184.80`, −13.3%) and prose (`105.29 < 130.38`, −19.2%), bench c1 (`107.56` vs `145.09`), c4 (`209.19` vs `317.36`, two decoding + two queued on `--parallel 1` replicas), and prefill (~3× slower).
- **Verdict — `vLLM TP2 + DFlash2 (k=7)` vs `vLLM TP2 + DSpark`**: **WIN.** Beats vLLM DSpark on both code (`203.56 > 184.80`, +10.2%) and prose (`152.81 > 130.38`, +17.2%) under card sampling (and +32.5% code / +45.4% prose greedy: `256.89 / 177.95` vs `193.87 / 122.36` in `runs/sets-df2-k7-greedy.json` and `runs/sets-cmp-vllm-greedy.json`), +16.3% bench c1 (`168.71` vs `145.09`), and +18.7% bench c4 (`376.82` vs `317.36`), at identical prefill (8.5–8.8K) and VRAM (40,352–40,362 MiB per card at load, 42,832–42,838 MiB at depth).
- **Greedy exactness check (Stage 5b step 5, 8 prompts, `temp=0.0`, `max_tokens=256`)**:
  - `df2-k7` vs `dspark-k7` (`hc/serve-best.sh`, both M=8 verification): **8/8 identical** (`titan-out/runs/greedy-dspark-vs-df2k7.json`).
  - `df2-k7` vs `df2-k8` (both `LL=1`): **8/8 identical** (`runs/greedy-df2-k7.json`, `runs/greedy-df2-k8.json`).
  - `df2-k7` vs `no-spec` (`M=1`): **2/8** at `LL=1` (`runs/greedy-nospec-vs-k7.json`) and **1/8** at `LL=0` (`runs/greedy-nospec-vs-k7-ll0.json`), identical for the first 144–615 chars before M=1 vs M=8 bf16 reduction-order drift on TP2 NVFP4 (same drift documented on titan for `TITAN_LL_GEMM` on 2026-11-23).
- **speed2 on maya is not comparable.** `speed2.py` sends temperature 0.6 / top_p 0.95 (its own body, as on 2026-11-22/23). The vLLM arms generated 425-800 tokens per run, often all hidden reasoning; maya stopped after 81-88 tokens in 6 of 9 runs, so its decode figure is about one second of generation taken from a wall time that includes a prefill measured on the other replica. The maya speed2 decode cells above are raw values, not a throughput estimate. The same holds for the 79K column of the window-2 rows: runs that generated 81-111 tokens read 64-71 tok/s, runs that generated 520-800 read 95-144. For maya at depth use the needle decode: 100 tok/s at 121K.

## 6. Quality (Stage 7 — Overall Winner `vLLM TP2 + DFlash2`, Card Sampling)

Run via `quality.py` (Bonsai harness unmodified) against `inkling-df2-card` (`temperature=1.0`, `top_p=1.0`, no `top_k`/`min_p`, `min_max_tokens=8192`, concurrency 8; 16 minutes total across all 764 items), plus a second MMLU-Pro run (`inkling-df2-card-r2`, 248 s) in window `w5`. **5/5 suites pass** against the Flash-Next − 3 pt floors.

{qual_md}

MMLU-Pro is judged on the mean of the two runs (floor 70.6): run 1 scored 75.0% (105/140), run 2 scored 69.3% (97/140), mean **72.1%** (+1.5 points over the 70.6 floor, PASS). Read this as at the floor, not clearly above it: run 2 alone is under the floor, one run on 140 items has a sampling error of about ±3.9 points (`../RESULTS.md:89`), and earlier Inkling 2 Mini runs of this suite scored 68.6 (this vLLM serve with DSpark, 2026-11-23), 70.0 (Strata) and 70.7 (llama.cpp), all in `../RESULTS.md`. IFEval strict reads 89.0 or 89.5 depending on the scoring run (the scorer flips `ifeval-2422`).

Raw printed score lines (`quality/quality.log`):
```json
{{"n": 200, "truncated": 0, "errors": 0, "mean_completion_tokens": 390, "accuracy": 0.955}}
{{"n": 140, "truncated": 2, "errors": 0, "mean_completion_tokens": 1061, "accuracy": 0.75}}
{{"n": 140, "truncated": 4, "errors": 0, "mean_completion_tokens": 1203, "accuracy": 0.6928571428571428}}
{{"n": 200, "truncated": 2, "errors": 0, "mean_completion_tokens": 1091, "prompt_level_strict_acc": 0.895, "prompt_level_loose_acc": 0.905, "inst_level_strict_acc": 0.9194630872483222}}
{{"n": 164, "truncated": 1, "errors": 0, "mean_completion_tokens": 834, "pass@1": 0.9634146341463414}}
{{"n": 60, "truncated": 1, "errors": 0, "mean_completion_tokens": 1167, "accuracy": 0.9833333333333333}}
```

## 7. Long Context (Criterion 5)

All three arms configured at 262,144-token context (`≥128K`) and tested with `bench.py --long 155150` (~121.2K prompt tokens), plus `bench.py --long 160000` (125,006 prompt tokens) on the overall winner `vLLM TP2 + DFlash2`:
- **`cmp-df2-125k` (vLLM TP2 + DFlash2, `k=7`, `--long 160000`, window `w5`)**:
  - Pass 1 (`titan-out/ledger.jsonl` line 16): `prompt_tokens=125006, ttft_s=19.2, prefill=6522.0 tok/s, decode=199.87 tok/s, retrieval="3/3"`
  - Pass 2 (`titan-out/ledger.jsonl` line 17): `prompt_tokens=125006, ttft_s=19.5, prefill=6408.3 tok/s, decode=188.27 tok/s, retrieval="3/3"`
  - Memory per card: **40,362 MiB** at load (`runs/nvsmi-cmp-df2-start.txt`) → **42,836 MiB** at 125K (`runs/nvsmi-long-df2-125k.txt`).
- **`cmp-df2` (vLLM TP2 + DFlash2, `k=7`, `--long 155150`, window `w34`)**:
  - Pass 3 (`titan-out/ledger.jsonl` line 6): `prompt_tokens=121188, ttft_s=18.8, prefill=6436.7 tok/s, decode=229.01 tok/s, retrieval="3/3"`
  - Pass 4 (`titan-out/ledger.jsonl` line 7): `prompt_tokens=121188, ttft_s=18.8, prefill=6430.0 tok/s, decode=236.68 tok/s, retrieval="3/3"`
  - Memory per card: **40,362 MiB** at load (`runs/nvsmi-cmp-df2-start.txt`) → **42,838 MiB** at 121K (`runs/nvsmi-long-df2.txt`).
- **`cmp-maya` (`serve-maya-best.sh`, `--long 155150`, window `w34`)**:
  - Pass 3 (`titan-out/ledger.jsonl` line 14): `prompt_tokens=121190, ttft_s=49.4, prefill=2451.5 tok/s, decode=100.21 tok/s, retrieval="3/3"`
  - Pass 4 (`titan-out/ledger.jsonl` line 15): `prompt_tokens=121190, ttft_s=49.9, prefill=2428.2 tok/s, decode=100.53 tok/s, retrieval="3/3"`
  - Memory per card: **23,566 / 23,542 MiB** at load (`runs/nvsmi-cmp-maya-start.txt`) → **23,630 / 23,622 MiB** at 121K (`runs/nvsmi-long.txt`).
- **`cmp-vllm` (vLLM TP2 + DSpark, `--long 155150`, window `w34`)**:
  - Pass 4 (`titan-out/ledger.jsonl` line 11): `prompt_tokens=121188, ttft_s=18.9, prefill=6412.3 tok/s, decode=255.87 tok/s, retrieval="3/3"`
  - Memory per card: **40,352 MiB** at load → **42,832 MiB** at end.

## 8. Recommended Config

- **Recommended Inkling 2 Mini serve on titan**: **`~/dev/llm/inkling-2-mini/maya/serve-df2.sh`** (source copy in `titan/serve-df2.sh`) — vLLM TP2 (`vllm-venv-df2` with the 5 sm_86 patches + 3 DFlash2 patches in `titan/df2-patches/`) + `incoai/Inkling-2-Mini-DFlash2` (`DF2_K=7`, `LL=1`, 256K ctx).
  - Expected throughput (card sampling): **203.6 code / 152.8 prose** tok/s (`sets.py`), **168.7 bench c1 / 376.8 c4**, **276.6 at 25K / 280.1 at 79K** (`speed2`) (temperature 0.6, mostly reasoning tokens), **8.5–8.8K prefill** (~6.4–6.5K at 121K–125K).
  - Memory per card: **40,362 MiB** at load, **42,836 MiB** at 121K–125K, of 49,140 MiB (`runs/nvsmi-cmp-df2-start.txt`, `runs/nvsmi-long-df2-125k.txt`).
  - Quality: **5/5 PASS** (GSM8K 95.5%, MMLU-Pro 72.1% mean [75.0%, 69.3%], IFEval strict 89.5%, HumanEval 96.3%, MATH-500 98.3%).
  - **Best `maya-ik2` script**: **`~/dev/llm/inkling-2-mini/maya/serve-maya-best.sh`** (source copy in `titan/serve-maya-best.sh`, 2× resident single-card DSpark replicas with `IK2_DRAFT_WIDTH=7` behind `front.py`, 23,566 / 23,542 MiB per card at load, 160.3 code / 105.3 prose, about 100 tok/s decode at 121K (needle run)). **Do not adopt `maya-ik2` over vLLM TP2 + DFlash2**: it is slower on code, prose, c4, and prefill, and limited to 1 active request per card.
- **Default status**: **Not switched.** `titan-hybrid` (Flash-Next) remains active and loaded on titan `:8000` and dev-host `:18008`.

### To make `vLLM TP2 + DFlash2` titan's default (steps NOT carried out)

The unit is `titan/titan-inkling-df2.service` (on titan `~/dev/llm/inkling-2-mini/maya/titan-inkling-df2.service`). It runs `serve-df2.sh` with `FOREGROUND=1 PORT=8000` and has `Conflicts=titan-hybrid.service`, so the two engines never hold the cards together. Its ExecStart line was run under a clean environment on port 8011 in window w5 (`titan-out/logs/w5.out`: `FG_READY=1 after ~50 s; main pid 1248068: /home/user/dev/llm/inkling-2-mini/vllm-venv-df2/bin/python3 -m vllm.entrypoints.cli.main serve /home/user/dev/llm/inkling-`, `FG_EXIT rc=0 after 1 s`). The reviewer ran the same line again in window rv2 (23:49–23:52 UTC) from `$HOME` with the user manager's own environment (`systemctl --user show-environment`), which is how systemd would start it: ready after about 45 s, smoke test passed, 125K needle 3/3, exit 0 one second after SIGTERM, cards empty afterwards (`titan-out/logs/rv2.out`). The unit itself was never installed or started.

1. Install: `cp ~/dev/llm/inkling-2-mini/maya/titan-inkling-df2.service ~/.config/systemd/user/ && systemctl --user daemon-reload`
2. Switch: `systemctl --user disable --now titan-hybrid && systemctl --user enable --now titan-inkling-df2`
3. Ready when `curl -s http://127.0.0.1:8000/v1/models | grep -c '"id":"inkling-2-mini"'` prints 1 (about a minute). Logs: `journalctl --user -u titan-inkling-df2 -f`. vLLM's `/v1/models` has no `"status": {{"value": "loaded"}}` field (`titan-out/runs/models-fg-test.json`), so anything that waits for that string never sees it. Confirmed for this folder's `window.sh` (`loaded()`, it would exit 5). `scripts/loop.sh:65-66` treats a missing status field as loaded and needs no change. The power-on job does need one: step 4.
4. On dev-host, three things name the hybrid or depend on its answers (confirmed by reading; none was changed):
   - `/home/user/.pi/agent/models.json`: line 11 `id` (`qwen3.8-flash-next-unsloth-ud-q4_k_xl` becomes `inkling-2-mini`), line 12 `name`, and line 15 `contextWindow` (524288 becomes 262144: the server runs with `--max-model-len 262144`). `/home/user/.pi/agent/settings.json:4` `defaultModel` takes the new id too.
   - `scripts/power-schedule.sh:46-49`, `model_loaded()`. The daily 09:00 power-on job (dev-host `titan-on.timer`) waits for `http://127.0.0.1:18008/health` to return JSON with `"loaded": true`. The hybrid returns that. vLLM's `/health` returns 200 with an empty body (`vllm/entrypoints/serve/instrumentator/health.py` in `vllm-venv-df2`), so every morning the job would wait 10 minutes and end with `ERROR: titan is up but its model has not loaded` while the model is serving. Replace the function with the test `scripts/loop.sh` uses; it holds for both engines (checked against the hybrid's live answer and the vLLM answer in `titan-out/runs/models-fg-test.json`):

     ```bash
     model_loaded() {{
       curl -sf -m 5 http://127.0.0.1:18008/v1/models 2>/dev/null |
         jq -e '(.data | length) > 0 and ((.data[0].status.value // "loaded") == "loaded")' >/dev/null 2>&1
     }}
     ```
   - The wiki pages `docs/infrastructure.md`, `wiki/tooling/sandboxed-agent.md` and `docs/model-benchmark.md` name the hybrid's model id.

   No change needed: `titan-llm-tunnel.service` (forwards the port only); `scripts/remote-exec:88` and `scripts/scrub-proxy.py:163-170` (both read the model id from `/v1/models`; titan-exec writes its own `models.json` with a 131,072 context). Not confirmed: titan `open-webui` (`:8080`), the local chat dispatcher, mobile clients, and how the prompts of those two tools behave with Inkling.
5. Limits against the hybrid: 262K context against 512K; no vision; Inkling always spends some reasoning tokens, even with `reasoning_effort: none`; short chats wait 40-77 s behind long prefills (measured on 2026-11-23, `../RESULTS.md`; not re-tested in this run); pi has not been driven against this serve (`../RESULTS.md:58` records only a tool-call smoke test on the llama.cpp build, and this run did not test tool calling).
6. Rollback: `systemctl --user disable --now titan-inkling-df2 && systemctl --user enable --now titan-hybrid`, then from dev-host `curl -s http://127.0.0.1:18008/v1/models` shows `"value": "loaded"` for `qwen3.8-flash-next-unsloth-ud-q4_k_xl`. Put `models.json` lines 11, 12 and 15 and `settings.json` line 4 back; the new `model_loaded()` works with both engines and can stay. To remove the unit: `rm ~/.config/systemd/user/titan-inkling-df2.service && systemctl --user daemon-reload`.

## 9. Open Issues

- **GGUF format drift upstream**: `unsloth/Inkling-2-Mini-GGUF` moved its `inkling2`-layout files to `Old_Support/` on 2026-11-23 when switching its root files to mainline llama.cpp's `inkling2_loop` layout. `maya-ik2@27daec5` requires the `Old_Support` (`inkling2`) layout until upstream `maya-inkling-mini` adds `inkling2_loop` key support.
- **`maya-ik2` draft acceptance telemetry**: `serve/server.py` does not include `timings.draft_n` / `draft_n_accepted` in streaming SSE chunks (`sets.py` recorded `draft_accept=None`).
- **`maya-ik2` `speed2` through `front.py`**: Alternating replicas across the 1-token prefill call and generation call introduces replica-subtraction noise on short prompts (`cmp-maya-r3` 3K); use the needle run (`100 tok/s` at 121K) for maya at depth.
- **Leftover `.orig` file in `vllm-venv-df2`**: Applying `model_executor_models_qwen3_dflash2.py.diff` with offset hunks left one `vllm/model_executor/models/qwen3_dflash2.py.orig` backup file inside `vllm-venv-df2/lib/python3.12/site-packages/` (harmless, left untouched per review).
- **Optional INT8 Triton GEMV for DFlash2 draft LM head** (Addendum 1 optional follow-up): not attempted in this round to keep `vllm-venv-df2` minimal and fully verified on all 5 quality suites; remains a possible follow-up (the side research `~/todo/2026-11-24-ik2-titan-xresearch.md` expects +4–10%; not measured).

_Last updated: 2026-11-25._
"""


if __name__ == "__main__":
    import sys

    if "--write-results" in sys.argv:
        out_path = MAYA / "RESULTS.md"
        out_path.write_text(build_results_md())
        print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    else:
        print("=== LEDGER ===")
        print(build_ledger())
        print("\n=== COMPARISON ===")
        cmp_md, _ = build_comparison()
        print(cmp_md)
        print("\n=== QUALITY ===")
        print(build_quality())
