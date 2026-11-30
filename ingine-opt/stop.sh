#!/usr/bin/env bash
set -euo pipefail
OPT=$HOME/dev/llm/inkling-2-mini/ingine-opt
if [ -f "$OPT/srv.pid" ]; then
  pid=$(cat "$OPT/srv.pid")
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$OPT/srv.pid"
fi
for _ in $(seq 1 20); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1)
  [ "${u:-0}" -lt 500 ] && break
  sleep 1
done
nvidia-smi --query-gpu=index,memory.used,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw --format=csv,noheader
