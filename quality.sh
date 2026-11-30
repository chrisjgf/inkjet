#!/usr/bin/env bash
# Run the Bonsai quality harness against one Inkling build with model-card sampling.
# Usage: ./quality.sh ggml|unsloth [suites...]  (switches the server, waits for health, logs to logs/)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
variant="${1:?usage: quality.sh ggml|unsloth [suites...]}"; shift
suites=("${@:-gsm8k mmlu_pro ifeval humaneval math500}")
read -r -a suites <<<"${suites[*]}"
"$here/serve.sh" "$variant" 65536 4 -ub 256
for _ in $(seq 120); do curl -sf http://127.0.0.1:18040/health >/dev/null && break; sleep 5; done
curl -sf http://127.0.0.1:18040/health >/dev/null || { echo "server not healthy" >&2; docker logs --tail 30 inkling-2-mini >&2; exit 1; }
cd "$here/../bonsai-2-27b/bench"
for s in "${suites[@]}"; do
  echo "### $s $(date -u +%H:%M)"
  "$here/.venv/bin/python" bench.py "inkling-$variant-card" "$s" --concurrency 4 2>&1 | grep -vE '^\s+\S+ attempt' | tail -2
done
