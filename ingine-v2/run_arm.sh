#!/usr/bin/env bash
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "Usage: $0 <arm-name> [KEY=VAL ...]" >&2
  exit 2
fi
NAME=$1
shift
D=$HOME/dev/llm/inkling-2-mini
OPT=$D/ingine-v2
M=$D/maya
VENV=${VENV:-$D/vllm-venv-ingine-v2}
PORT=${PORT:-8011}
BASE="http://127.0.0.1:$PORT"
PY="$VENV/bin/python3"

mkdir -p "$OPT/logs" "$OPT/runs" "$OPT/configs"

"$OPT/stop.sh"
t0=$(date +%s)
env PORT="$PORT" VENV="$VENV" "$@" "$OPT/serve.sh" "$NAME"
pid=$(cat "$OPT/srv.pid")

# Wait for healthy (up to 360s in case Humming JIT compiles new SiTU/tile cubins on first run)
ready=0
for _ in $(seq 1 360); do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "SERVER DIED DURING STARTUP! Tail of log:"
    tail -n 80 "$OPT/logs/$NAME.log"
    exit 1
  fi
  if curl -sf -m 3 "$BASE/v1/models" | grep -q "inkling-2-mini"; then
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" != 1 ]; then
  echo "TIMEOUT WAITING FOR SERVER!"
  tail -n 80 "$OPT/logs/$NAME.log"
  "$OPT/stop.sh"
  exit 1
fi
t1=$(date +%s)
echo "=== $NAME READY in $((t1-t0))s ==="
grep -E "GPU KV cache size|Graph capturing finished" "$OPT/logs/$NAME.log" || true
nvidia-smi \
  --query-gpu=index,memory.used,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw \
  --format=csv,noheader | tee "$OPT/runs/nvsmi-$NAME-start.txt"

# 0. Warmup pass (ensures Triton / FlashInfer / Humming prefill & decode kernels are JIT-compiled BEFORE timing!)
"$PY" - <<PY
import urllib.request, json
for n_words in (32, 4200, 9500):
    prompt = "Explain why " + ("the quick brown fox jumps over the lazy dog " * (n_words // 9 + 1))
    body = json.dumps({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 32,
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }).encode()
    req = urllib.request.Request("$BASE/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        r.read()
print("WARMUP_OK")
PY

# 1. Smoke
"$PY" "$M/sets.py" "$BASE" "$NAME" --smoke --out "$OPT/runs"

# 2. Fixed greedy decode step.py (low noise)
"$PY" "$D/hc/step.py" "$NAME" | tee "$OPT/runs/step-$NAME.txt"

# 3. Seeded card-sampling sets.py (T=1.0, 18 code + 18 prose)
"$PY" "$M/sets.py" "$BASE" "$NAME" --reps 3 --seed 42 --temperature 1.0 --out "$OPT/runs" | tee "$OPT/runs/sets-$NAME.txt"

# 4. bench.py (c1, c4, prefill 4K/32K, TTFT)
cat > "$OPT/configs/$NAME.json" <<JSON
{"name": "$NAME", "base_url": "$BASE", "model": "inkling-2-mini", "concurrency": 4,
 "prefill_lengths": [4096, 32768], "temperature": 1.0, "extra_body": {"top_p": 1.0, "reasoning_effort": "none"}}
JSON
(cd "$OPT" && "$PY" "$D/hc/bench.py" run "$OPT/configs/$NAME.json") | tee "$OPT/runs/bench-$NAME.txt"

# 5. Greedy 8-prompt exactness
if [ -f "$OPT/runs/greedy-ctl-1.json" ] && [ "$NAME" != "ctl-1" ]; then
  "$PY" "$M/check-greedy-exact.py" "$BASE" "$OPT/runs/greedy-$NAME.json" --ref "$OPT/runs/greedy-ctl-1.json" | tee "$OPT/runs/greedy-$NAME.txt"
else
  "$PY" "$M/check-greedy-exact.py" "$BASE" "$OPT/runs/greedy-$NAME.json" | tee "$OPT/runs/greedy-$NAME.txt"
fi

nvidia-smi \
  --query-gpu=index,memory.used,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw \
  --format=csv,noheader | tee "$OPT/runs/nvsmi-$NAME-end.txt"
"$OPT/stop.sh"
echo "=== $NAME DONE ==="
