#!/usr/bin/env bash
# w5-fg.sh   Round 2, inside window.sh. Runs the unit's ExecStart line the way systemd --user would (clean
# environment, foreground, SIGTERM to the main pid) on port 8011 instead of 8000, then two needle passes at 125K,
# then holds the server for one MMLU-Pro run driven from dev-host (run/w5.ready -> run/w5.done).
#   cd ~/dev/llm/inkling-2-mini/maya; setsid nohup bash window.sh w5 -- bash "$PWD/w5-fg.sh" > logs/w5.out 2>&1 < /dev/null &
. "$(dirname "$0")/lib.sh"
rm -f "$M/run/w5.ready" "$M/run/w5.done"
env -i HOME="$HOME" USER="$(id -un)" LOGNAME="$(id -un)" SHELL=/bin/bash \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  FOREGROUND=1 PORT=8011 /bin/bash "$M/serve-df2.sh" fg-test > "$M/logs/fg-test.log" 2>&1 < /dev/null &
FG=$!                              # no setsid here: env -> bash -> exec python keep this pid
echo "$FG" > "$HC/srv.pid"         # lets stop-all.sh (window.sh's restore) end it if this batch dies
ok=0
for i in $(seq 180); do
  if curl -s -m 3 http://127.0.0.1:8011/v1/models 2>/dev/null | grep -q '"id"'; then ok=1; break; fi
  kill -0 "$FG" 2>/dev/null || break
  sleep 5
done
echo "FG_READY=$ok after ~$((i * 5)) s; main pid $FG: $(tr '\0' ' ' < "/proc/$FG/cmdline" 2>/dev/null | cut -c1-120)"
if [ "$ok" = 1 ]; then
  curl -s -m 5 http://127.0.0.1:8011/v1/models > "$M/runs/models-fg-test.json"
  step smoke 8011 fg-test
  benchcfg cmp-df2-125k 8011
  step bench cmp-df2-125k --long 160000
  step bench cmp-df2-125k --long 160000
  snap long-df2-125k
  touch "$M/run/w5.ready"
  echo "=== $(date -u +%T) W5_READY: waiting up to 600 s for run/w5.done (the MMLU-Pro run from dev-host)"
  for i in $(seq 120); do [ -e "$M/run/w5.done" ] && break; sleep 5; done
  if [ -e "$M/run/w5.done" ]; then echo "W5_DONE_SEEN"; else echo "W5_DONE_NOT_SEEN after 600 s"; fi
else
  tail -n 30 "$M/logs/fg-test.log"
fi
kill -TERM "$FG" 2>/dev/null; t0=$(date +%s)
for i in $(seq 180); do kill -0 "$FG" 2>/dev/null || break; sleep 1; done
if kill -0 "$FG" 2>/dev/null; then
  echo "FG_STILL_RUNNING 180 s after SIGTERM"
else
  wait "$FG"; echo "FG_EXIT rc=$? after $(( $(date +%s) - t0 )) s"
fi
sleep 10
left=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | tr '\n' ' ')
echo "GPU_PIDS_AFTER_STOP [${left}] $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
bash "$M/stop-all.sh"              # hc/stop.sh: ends the main pid if it is still there, removes srv.pid
left=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | tr '\n' ' ')
if [ -n "${left// /}" ]; then      # the hybrid is stopped in a window, so anything left on the cards is ours
  echo "WORKERS_LEFT [$left]: SIGTERM by pid"
  # shellcheck disable=SC2086
  kill -TERM $left 2>/dev/null; sleep 15
  left=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | tr '\n' ' ')
  # shellcheck disable=SC2086
  [ -n "${left// /}" ] && { echo "WORKERS_STILL_LEFT [$left]: SIGKILL by pid"; kill -KILL $left 2>/dev/null; sleep 5; }
fi
rm -f "$M/run/w5.ready" "$M/run/w5.done"
echo "=== $(date -u +%T) W5_BATCH_DONE"
