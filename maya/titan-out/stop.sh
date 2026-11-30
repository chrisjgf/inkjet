#!/usr/bin/env bash
# stop.sh NAME...   Stop our own servers by pidfile: SIGTERM to the process group, up to 60 s, then SIGKILL to that
# group only. A pidfile whose process is not one of ours (its command line does not name this folder) is only removed.
# Never pkill -f.
M=${MAYA_DIR:-$HOME/dev/llm/inkling-2-mini/maya}
for n in "$@"; do
  f=$M/run/$n.pid
  [ -f "$f" ] || continue
  p=$(cat "$f")
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q -F "$M"; then
    kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null
    for i in $(seq 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    if kill -0 "$p" 2>/dev/null; then
      echo "stop.sh: $n (pid $p) still running 60 s after SIGTERM: SIGKILL to its group"
      kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null
      sleep 2
    fi
    echo "stopped $n (pid $p)"
  fi
  rm -f "$f"
done
