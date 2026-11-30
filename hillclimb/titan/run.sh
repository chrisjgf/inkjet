#!/usr/bin/env bash
# run.sh NAME [launch args...]  (env SPEC etc. pass through) : relaunch, warm-up pass, 2 measured passes
cd ~/dev/llm/inkling-2-mini/hc; N=$1; shift
./stop.sh > /dev/null; ./launch.sh $N "$@" > /dev/null
for i in $(seq 160); do grep -q "Application startup complete" logs/$N.log && break; kill -0 $(cat srv.pid) 2>/dev/null || { echo "$N DEAD: $(grep -E "Error" logs/$N.log | tail -1 | cut -c1-250)"; exit 1; }; sleep 5; done
[ -f configs/$N.json ] || sed "s/v01-nospec/$N/" configs/v01-nospec.json > configs/$N.json
python3 bench.py run configs/$N.json > /dev/null 2>&1
python3 bench.py run configs/$N.json ${LONG:+--long $LONG} > /dev/null 2>&1
python3 bench.py run configs/$N.json > /dev/null 2>&1
echo "$N acc: $(grep "Mean acceptance length" logs/$N.log | tail -4 | grep -o "length: [0-9.]*" | tr '\n' ' ')"
