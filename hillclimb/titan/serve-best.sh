#!/usr/bin/env bash
# Inkling 2 Mini on titan, best config from the 2026-11-23 hill-climb: vLLM nightly 0.34.0rc1.dev1149+g3146a9df4
# (patched for sm_86, see patches/), TP2 over both A6000s, DSpark 7 probabilistic, 256K context, port 8011.
# Rebuild venv: uv venv --python 3.12 vllm-venv; uv pip install <wheel URL in PLAN.md>; cd vllm-venv/lib/python3.12/site-packages && for p in ../../../../hc/patches/*.patch; do patch -p1 < $p; done
cd "$(dirname "$0")" && CTX=${CTX:-262144} LL=1 exec ./launch.sh serve-best --max-num-batched-tokens 8192 "$@"
