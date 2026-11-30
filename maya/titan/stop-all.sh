#!/usr/bin/env bash
# stop-all.sh   Stop every server this folder started (replicas, front) and the vLLM comparison server (hc/stop.sh),
# then print each card's memory in use.
M=${MAYA_DIR:-$HOME/dev/llm/inkling-2-mini/maya}
HC=$HOME/dev/llm/inkling-2-mini/hc
names=$(ls "$M"/run/*.pid 2>/dev/null | xargs -r -n1 basename | sed 's/\.pid$//')
# shellcheck disable=SC2086
[ -n "$names" ] && bash "$M/stop.sh" $names
[ -f "$HC/srv.pid" ] && bash "$HC/stop.sh"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
exit 0
