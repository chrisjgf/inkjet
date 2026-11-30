#!/usr/bin/env bash
set -euo pipefail
OPT=$HOME/dev/llm/inkling-2-mini/ingine-v2
if [ -f "$OPT/srv.pid" ]; then
  pid=$(cat "$OPT/srv.pid")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
      sleep 2
    fi
  fi
  rm -f "$OPT/srv.pid"
fi
# Wait for GPU VRAM to drain before returning
for _ in $(seq 1 20); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1)
  [ "${u:-0}" -lt 500 ] && break
  sleep 1
done
