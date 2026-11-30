#!/usr/bin/env python3
"""sets.py - c1 decode tok/s on a fixed code set and a fixed prose set, and a 3-question smoke test. Standard library only.

  python3 sets.py BASE_URL LABEL [--reps 3] [--max-tokens 400] [--temperature 1.0] [--seed 0] [--out DIR]
  python3 sets.py BASE_URL LABEL --smoke [--out DIR]

One request at a time. The body is the bench.py configs' (temperature, top_p 1.0, reasoning_effort none) and
decode = (completion_tokens - 1) / (t_end - t_first_piece) with the token count from the server's usage: bench.py's
formula. --seed N > 0 sends a fixed seed per (rep, prompt): for maya-vs-maya A/B runs only; leave it 0 for the
comparison between engines. Writes DIR/sets-LABEL.json (or DIR/smoke-LABEL.json) and prints one SETS / SMOKE line.
"""
import argparse
import json
import statistics
import time
import urllib.request

CODE = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Write a TypeScript function that debounces an async function and returns a promise for the last call's result. "
    "Include the types and a short usage example.",
    "Write a Go HTTP handler that accepts a JSON POST of {\"url\": string}, validates it, and stores it in an in-memory "
    "map guarded by a mutex. Include the main function.",
    "Write a PostgreSQL schema for a simple issue tracker with users, projects, issues and comments, then three example "
    "queries that use joins.",
    "Write a Rust function that parses one CSV line with quoted fields into a Vec<String>, with unit tests.",
]
PROSE = [
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a 500-word essay on why cities built on rivers became centres of trade.",
    "Describe a walk through an autumn forest at dawn, in about 400 words, in the second person.",
    "Write a letter from a grandmother to her grandchild about the year she learned to sail.",
]
SMOKE = [
    ("What is the capital of Australia? Answer with one word.", "canberra"),
    ("What is 17 * 23? Reply with the number only.", "391"),
    ("Repeat this exactly and nothing else: zebra-4417-quartz", "zebra-4417-quartz"),
]


def chat(base, model, prompt, max_tokens, temperature, seed=0):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "temperature": temperature, "top_p": 1.0,
            "reasoning_effort": "none"}
    if seed > 0:
        body["seed"] = seed
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    t_first, text, usage, timings = None, [], {}, None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    if t_first is None:
                        t_first = time.monotonic()
                    text.append(piece)
    t_end = time.monotonic()
    ct = usage.get("completion_tokens")
    decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_first and t_end > t_first else None
    return {"decode": round(decode, 2) if decode else None, "completion_tokens": ct,
            "prompt_tokens": usage.get("prompt_tokens"), "ttft_ms": round(((t_first or t_end) - t0) * 1000, 1),
            "timings": timings or {}, "text": "".join(text)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("label")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if a.smoke:
        rows = []
        for q, want in SMOKE:
            r = chat(a.base, a.model, q, 200, 0.0)
            rows.append({"q": q, "want": want, "ok": want in r["text"].lower(), "text": r["text"][:300]})
        ok = all(x["ok"] for x in rows)
        with open(f"{a.out}/smoke-{a.label}.json", "w") as f:
            json.dump({"label": a.label, "time": stamp, "ok": ok, "rows": rows}, f, indent=1)
        print(f"SMOKE {a.label} {'PASS' if ok else 'FAIL'}: " +
              ", ".join(f"{x['want']}={'ok' if x['ok'] else 'NO'}" for x in rows), flush=True)
        raise SystemExit(0 if ok else 1)
    chat(a.base, a.model, "Say hello.", 16, a.temperature)      # warm-up, not measured
    out = {"label": a.label, "time": stamp, "base": a.base, "temperature": a.temperature, "seed": a.seed,
           "max_tokens": a.max_tokens, "reps": a.reps, "samples": []}
    for rep in range(a.reps):
        for s, (kind, prompts) in enumerate((("code", CODE), ("prose", PROSE))):
            for i, p in enumerate(prompts):
                seed = a.seed + rep * 100 + s * 50 + i if a.seed > 0 else 0
                r = chat(a.base, a.model, p, a.max_tokens, a.temperature, seed)
                t = r.pop("timings")
                r.pop("text")
                out["samples"].append({"set": kind, "prompt": i, "rep": rep, **r, "draft_n": t.get("draft_n"),
                                       "draft_n_accepted": t.get("draft_n_accepted"),
                                       "engine_tok_s": t.get("predicted_per_second")})
    for kind in ("code", "prose"):
        v = [x["decode"] for x in out["samples"] if x["set"] == kind and x["decode"]]
        out[f"{kind}_median"] = round(statistics.median(v), 2) if v else None
        out[f"{kind}_min"], out[f"{kind}_max"], out[f"{kind}_n"] = (min(v), max(v), len(v)) if v else (None, None, 0)
    offered = sum(x["draft_n"] or 0 for x in out["samples"])
    accepted = sum(x["draft_n_accepted"] or 0 for x in out["samples"])
    out["draft_accept_rate"] = round(accepted / offered, 3) if offered else None
    with open(f"{a.out}/sets-{a.label}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"SETS {a.label}: code {out['code_median']} prose {out['prose_median']} tok/s "
          f"(n={out['code_n']}+{out['prose_n']}, T={a.temperature}, seed={a.seed}, "
          f"draft_accept={out['draft_accept_rate']})", flush=True)


if __name__ == "__main__":
    main()
