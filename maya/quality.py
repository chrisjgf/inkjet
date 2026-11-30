#!/usr/bin/env python3
"""quality.py - the Bonsai quality harness (../../bonsai-2-27b/bench/bench.py, imported unmodified) against a maya-ik2
target, with the targets and every output kept under maya/quality/ instead of the harness's own folder.

  ../.venv/bin/python quality.py TARGET SUITE [--concurrency 2]      (run from maya/)
  ../.venv/bin/python quality.py TARGET SUITE --dry                   (paths, item count and one request body; no request)

Differences from running the harness directly, and why:
  * targets come from maya/quality-targets.json; generations and scores go to maya/quality/results/TARGET/
  * the harness's thinking-mode sampling adds top_k 20, and the older Inkling targets override it with top_k 0.
    maya's server turns a request's top_k 0 into top_k=64 (serve/server.py sampling_keys), so here no top_k and no
    min_p is sent at all: the engine then samples over its 1,000 largest logits at temperature 1.0, top_p 1.0.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

MAYA = Path(__file__).resolve().parent
Q = MAYA / "quality"
B = MAYA.parents[1] / "bonsai-2-27b" / "bench"
sys.path.insert(0, str(B))
import bench  # noqa: E402

(Q / "results").mkdir(parents=True, exist_ok=True)
bench.HERE, bench.RESULTS = Q, Q / "results"            # generations, scores and HumanEval's temp folder
bench.THINKING = {"temperature": 1.0, "top_p": 1.0}      # card sampling, no top_k / min_p (see above)

ap = argparse.ArgumentParser()
ap.add_argument("target")
ap.add_argument("suite", choices=bench.SUITES)
ap.add_argument("--concurrency", type=int, default=2)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
target = json.loads((MAYA / "quality-targets.json").read_text())[a.target]
target["name"] = a.target
for mode in ("thinking_off", "thinking_on"):
    bad = {"top_k", "min_p"} & set(target[mode])
    if bad:
        raise SystemExit(f"{a.target}.{mode}: remove {sorted(bad)} (maya's server maps top_k 0 to 64)")
suite = bench.SUITES[a.suite]
items = suite["items"](0)
if a.dry:
    body = {"model": target["model"], "messages": ["..."],
            "max_tokens": max(suite["max_tokens"], target.get("min_max_tokens", 0)),
            **(bench.THINKING if suite["mode"] == "on" else bench.GREEDY), **target["thinking_" + suite["mode"]]}
    print(json.dumps({"harness": str(B), "data": str(bench.DATA), "results": str(bench.RESULTS / a.target),
                      "items": len(items), "url": target["url"], "body": body}, indent=1))
    raise SystemExit(0)
recs = asyncio.run(bench.generate(target, a.suite, items, a.concurrency))
items = [i for i in items if i["id"] in recs]
score = bench.summarise(a.suite, items, recs)
(bench.RESULTS / a.target / f"{a.suite}.score.json").write_text(json.dumps(score, indent=1))
print(json.dumps({k: v for k, v in score.items() if k != "per_item"}))
