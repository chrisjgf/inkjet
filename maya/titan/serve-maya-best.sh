#!/usr/bin/env bash
# Inkling 2 Mini on titan, the best maya-ik2 config of the 2026-11-24/25 hill-climb (dev-host:
# inkjet/maya/RESULTS.md). One resident replica per A6000 with the DSpark
# drafter (ports 18051 / 18052) behind front.py on 127.0.0.1:${PORT:-18050}. Stop: ./stop-all.sh
# It does not stop titan-hybrid: both cards must be free (run it inside window.sh).
set -euo pipefail
M=$(cd "$(dirname "$0")" && pwd)
SET="IK2_DRAFT_WIDTH=7"
bash "$M/launch.sh" best-g0 18051 0 262144 draft $SET
bash "$M/launch.sh" best-g1 18052 1 262144 draft $SET
setsid nohup python3 "$M/front.py" --port "${PORT:-18050}" --backend 127.0.0.1:18051 --backend 127.0.0.1:18052 \
  > "$M/logs/front.log" 2>&1 < /dev/null &
echo $! > "$M/run/front.pid"
sleep 1; curl -s -m 5 "http://127.0.0.1:${PORT:-18050}/v1/models"; echo
