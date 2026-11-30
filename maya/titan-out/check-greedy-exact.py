#!/usr/bin/env python3
"""check-greedy-exact.py - 8-prompt greedy exactness check (temp 0, DFlash2 vs no-spec)."""
import argparse
import json
import urllib.request

PROMPTS = [
    "Write a Python function to compute the nth Fibonacci number iteratively with type hints.",
    "Write a bash one-liner to find the 5 largest files under /var/log.",
    "What is 17 * 23 + 41? Show brief steps and give the final integer.",
    "Explain in three sentences why TCP uses a three-way handshake.",
    "Write a SQL query returning the top 3 customers by total order amount from tables customers(id, name) and orders(id, customer_id, amount).",
    "Write a Rust function that reverses words in a string slice without extra regex dependencies.",
    "List the planets of the solar system in order from the Sun, numbered 1 to 8.",
    "Write a short haiku about autumn rain on stone steps.",
]


def query(base, model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return {
        "prompt": prompt,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "finish_reason": data["choices"][0].get("finish_reason"),
        "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--ref", default="")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()
    rows = [query(a.base, a.model, p, a.max_tokens) for p in PROMPTS]
    res = {"base": a.base, "max_tokens": a.max_tokens, "rows": rows}
    if a.ref:
        ref = json.load(open(a.ref))["rows"]
        matches = 0
        diffs = []
        for i, (r, x) in enumerate(zip(ref, rows)):
            same = (r["content"] == x["content"]) and (r["reasoning"] == x["reasoning"])
            if same:
                matches += 1
            else:
                diffs.append({"i": i, "ref_content": r["content"][:160], "got_content": x["content"][:160],
                              "ref_reasoning": r["reasoning"][:120], "got_reasoning": x["reasoning"][:120]})
        res["matches"] = matches
        res["total"] = len(rows)
        res["diffs"] = diffs
        print(f"GREEDY_EXACT {matches}/{len(rows)}", flush=True)
    else:
        print(f"GREEDY_REF saved {len(rows)} prompts -> {a.out}", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
