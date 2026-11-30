# lib.sh - helpers for the window batches; source it: . "$(dirname "$0")/lib.sh"
M=${MAYA_DIR:-$HOME/dev/llm/inkling-2-mini/maya}
HC=$HOME/dev/llm/inkling-2-mini/hc
cd "$M" || exit 1
mkdir -p runs logs run benchcfg
SIZES="2500 20000 63000"       # speed2.py sizes: about 3K / 25K / 79K prompt tokens
step() { echo "=== $(date -u +%T) $*"; "$@"; local rc=$?; echo "=== rc=$rc"; return $rc; }
# smoke PORT LABEL          3 fixed questions, greedy -> runs/smoke-LABEL.json; exit 1 on a wrong answer
smoke() { python3 "$M/sets.py" "http://127.0.0.1:$1" "$2" --smoke --out "$M/runs"; }
# sets PORT LABEL [args]    code set + prose set -> runs/sets-LABEL.json
sets() { timeout 3600 python3 "$M/sets.py" "http://127.0.0.1:$1" "$2" --out "$M/runs" "${@:3}"; }
# speed2 PORT LABEL SIZES.. hc/speed2.py (unchanged) -> runs/speed2-LABEL.json
speed2() { ( cd "$M/runs" && timeout 5400 python3 "$HC/speed2.py" "http://127.0.0.1:$1" "$2" "${@:3}" ); }
# benchcfg NAME PORT        writes benchcfg/NAME.json: the 2026-11-23 comparison body, concurrency 4
benchcfg() {
  cat > "$M/benchcfg/$1.json" <<JSON
{"name": "$1", "base_url": "http://127.0.0.1:$2", "model": "inkling-2-mini", "concurrency": 4,
 "prefill_lengths": [4096, 32768], "temperature": 1.0, "extra_body": {"top_p": 1.0, "reasoning_effort": "none"}}
JSON
}
# bench NAME [bench.py args] hc/bench.py (unchanged) from $M, so its row goes to $M/ledger.jsonl; output in runs/
bench() {
  local out="runs/bench-$1-$(date -u +%H%M%S).log"
  ( cd "$M" && timeout 7200 python3 "$HC/bench.py" run "benchcfg/$1.json" "${@:2}" > "$out" 2>&1 )
  echo "bench $1 ${*:2} rc=$? -> $out"; grep -E "c1 median|aggregate|prefill ~|long " "$out"
}
# snap LABEL                each card's memory, temperature and power, the GPU processes and the host RAM -> runs/nvsmi-LABEL.txt
snap() {
  { date -u +%FT%TZ
    nvidia-smi --query-gpu=index,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
    free -g | sed -n 2p; } > "$M/runs/nvsmi-$1.txt"
  cat "$M/runs/nvsmi-$1.txt"
}
# front_start [PORT]        front.py over the replicas on 18051 and 18052 (pid in run/front.pid)
front_start() {
  setsid nohup python3 "$M/front.py" --port "${1:-18050}" --backend 127.0.0.1:18051 --backend 127.0.0.1:18052 \
    > "$M/logs/front.log" 2>&1 < /dev/null &
  local p=$!
  echo "$p" > "$M/run/front.pid"
  disown "$p" 2>/dev/null || true
  sleep 1
}
