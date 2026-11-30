#!/usr/bin/env bash
# window.sh NAME -- CMD...   One GPU window on titan.
#   1. waits (up to 45 min) for the hybrid to be idle: no line in its front/engine logs for 180 s and both cards < 10 %
#   2. stops titan-hybrid and waits for both cards to empty
#   3. runs CMD with a RAM guard beside it (MemAvailable < 12 GiB: our servers are stopped, run/ram.tripped is written)
#   4. ALWAYS (trap on EXIT, also after INT / TERM / HUP): stops our servers, starts titan-hybrid, waits until
#      127.0.0.1:8000/v1/models says "loaded". The last line of logs/window-NAME.log is HYBRID_RESTORED or
#      HYBRID_NOT_RESTORED.
# Exit 3: another window holds the lock. 4: HYBRID_BUSY (nothing was stopped). 5: the hybrid was not loaded at the
# start (nothing was touched). 6: the cards did not empty.
# To end a window early: kill -TERM <pid of window.sh> (the batch is ended, then the restore runs).
# WINDOW_DRY=1: no systemctl calls and no idle wait (tests the lock, the guard and the trap while the hybrid serves).
# Start it detached:
#   setsid nohup bash window.sh w1 -- bash w1-arms.sh > logs/w1.out 2>&1 < /dev/null &
set -uo pipefail
M=${MAYA_DIR:-$HOME/dev/llm/inkling-2-mini/maya}
NAME=${1:?name}; shift
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "usage: window.sh NAME -- CMD..."; exit 2; }
mkdir -p "$M/logs" "$M/run"
WL=$M/logs/window-$NAME.log
DRY=${WINDOW_DRY:-0}
GUARD=""
CMD_PID=""
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$WL"; }
loaded() { curl -s -m 5 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -q '"value": "loaded"'; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1; }
gpu_util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -n 1; }
hybrid_idle_s() {   # seconds since the hybrid last wrote to its newest front / engine log
  local newest=0 f t
  for f in $(ls -t "$HOME"/titan-hybrid/logs/front-hybrid-*.log 2>/dev/null | head -n 1) \
           $(ls -t "$HOME"/titan-hybrid/logs/engine-hybrid-*.log 2>/dev/null | head -n 1); do
    t=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    [ "$t" -gt "$newest" ] && newest=$t
  done
  echo $(( $(date +%s) - newest ))
}

exec 9> "$M/run/window.lock"
flock -n 9 || { log "LOCKED: another window is running"; exit 3; }

restore() {
  trap - EXIT
  trap '' INT TERM HUP      # a second signal must not interrupt the restore
  [ -n "$GUARD" ] && kill "$GUARD" 2>/dev/null
  if [ -n "$CMD_PID" ] && kill -0 "$CMD_PID" 2>/dev/null; then      # interrupted: end the batch before its servers
    kill -TERM -- "-$CMD_PID" 2>/dev/null
    sleep 3
    kill -KILL -- "-$CMD_PID" 2>/dev/null
  fi
  bash "$M/stop-all.sh" >> "$WL" 2>&1
  if [ "$DRY" = 1 ]; then log "DRY_RESTORE (hybrid untouched)"; return; fi
  local try i
  for try in 1 2; do
    systemctl --user reset-failed titan-hybrid 2>/dev/null
    systemctl --user start titan-hybrid
    for i in $(seq 180); do      # up to 15 min
      if loaded; then log "HYBRID_RESTORED (try $try, ~$((i * 5)) s)"; return; fi
      sleep 5
    done
    log "hybrid not loaded after 15 min on try $try: $(systemctl --user is-active titan-hybrid)"
    # give back the page cache our model files hold before the second try (no sudo needed)
    python3 - "$M"/models/*.gguf "$HOME"/dev/llm/inkling-2-mini/hf/Inkling-2-Mini/*.safetensors <<'PY' >> "$WL" 2>&1
import os, sys
for p in sys.argv[1:]:
    try:
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError as e:
        print("fadvise", p, e)
PY
  done
  log "HYBRID_NOT_RESTORED"
}

if [ "$DRY" != 1 ]; then
  loaded || { log "HYBRID_NOT_LOADED_AT_START: not opening a window, nothing touched"; exit 5; }
  idle=0
  for i in $(seq 90); do        # up to 45 min
    idle=$(hybrid_idle_s)
    [ "$idle" -ge 180 ] && [ "$(gpu_util)" -lt 10 ] && break
    idle=0
    sleep 30
  done
  [ "$idle" -ge 180 ] || { log "HYBRID_BUSY: no 180 s gap in 45 min; nothing stopped"; exit 4; }
  log "hybrid idle for ${idle} s: stopping it"
fi
trap restore EXIT
trap 'exit 130' INT TERM HUP
if [ "$DRY" != 1 ]; then
  systemctl --user stop titan-hybrid
  for i in $(seq 60); do [ "$(gpu_used)" -lt 1000 ] && break; sleep 3; done
  [ "$(gpu_used)" -lt 1000 ] || { log "GPUS_NOT_FREE: $(gpu_used) MiB still in use"; exit 6; }
fi
rm -f "$M/run/ram.tripped"
(
  while sleep 2; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$a" -ge 12 ] && continue
    log "RAM_TRIP: MemAvailable ${a} GiB < 12: stopping our servers"
    touch "$M/run/ram.tripped"
    bash "$M/stop-all.sh" >> "$WL" 2>&1
  done
) 9>&- &
GUARD=$!
log "WINDOW_OPEN $NAME: $* (MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB)"
# CMD in its own process group and without the lock's descriptor, so a signal to this script interrupts the wait at
# once (restore then ends CMD's group) and nothing CMD leaves behind can hold the lock
setsid "$@" 9>&- &
CMD_PID=$!
wait "$CMD_PID"
rc=$?
log "CMD_EXIT $rc"
exit $rc
