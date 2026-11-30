#!/usr/bin/env bash
# Graceful stop: SIGTERM the server's process group, wait up to 90 s, then report. Never SIGKILL blindly.
cd $HOME/dev/llm/inkling-2-mini/hc
[ -f srv.pid ] || { echo "no srv.pid"; exit 0; }
P=$(cat srv.pid); kill -0 $P 2>/dev/null || { echo "not running"; rm -f srv.pid; exit 0; }
kill -TERM -- -$P 2>/dev/null || kill -TERM $P
for i in $(seq 90); do kill -0 $P 2>/dev/null || break; sleep 1; done
if kill -0 $P 2>/dev/null; then echo "STILL RUNNING after 90 s: pid $P"; exit 1; fi
rm -f srv.pid; sleep 3; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
