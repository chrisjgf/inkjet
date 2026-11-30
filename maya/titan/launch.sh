#!/usr/bin/env bash
# launch.sh NAME PORT GPUS CTX DRAFT [IK2_KEY=VAL ...] [-- extra maya-ik2 args]
#   GPUS   0 | 1 | 0,1     ("0,1" adds --gpus 2: also pass IK2_TP=1 or IK2_EP=1)
#   DRAFT  draft | nodraft (draft adds --draft models/mtp.safetensors and IK2_DRAFT_CTX=65536)
#   KEY=VAL sets an engine setting; KEY= (empty) removes a default.
# Writes configs/NAME.json (the exact config of the run), starts serve/server.py detached (pid in run/NAME.pid, logs in
# logs/NAME-server.log and logs/NAME-engine.log) and waits for /v1/models to say "loaded".
# Prints "READY NAME ..." (exit 0) or "FAILED NAME ..." with the log tails (exit 1).
set -uo pipefail
M=${MAYA_DIR:-$HOME/dev/llm/inkling-2-mini/maya}
REPO=$M/maya-inkling-mini
NAME=${1:?name}; PORT=${2:?port}; GPUS=${3:?gpus}; CTX=${4:?ctx}; DRAFT=${5:?draft|nodraft}; shift 5
ENVS=(); EXTRA=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
  ENVS+=("$1"); shift
done
mkdir -p "$M/configs" "$M/logs" "$M/run"
[ -e "$M/run/ram.tripped" ] && { echo "FAILED $NAME: run/ram.tripped exists (the window's RAM guard fired)"; exit 2; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 12 ] || { echo "FAILED $NAME: MemAvailable ${avail} GiB < 12 GiB"; exit 2; }
# shellcheck disable=SC1091
. "$M/toolchain.env"     # CUDA_LIBS=<dir(s) holding libcudart / libcublas / libcublasLt of the build's CUDA>
python3 - "$M" "$NAME" "$GPUS" "$CTX" "$DRAFT" "${#ENVS[@]}" ${ENVS[@]+"${ENVS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} <<'PY'
import json, sys
m, name, gpus, ctx, draft, n = sys.argv[1:7]
n = int(n)
envs, extra = sys.argv[7:7 + n], sys.argv[7 + n:]
env = {"IK2_KV": "fp8", "IK2_GATE_TILE": "64", "IK2_GATE_BF16": "1", "IK2_Q8_UNROLL": "1", "IK2_BATCH_PREFILL": "1",
       "IK2_SLOT_RAM_GB": "16"}
args = ["--model", f"{m}/models/Inkling-2-Mini-UD-Q4_K_XL.gguf", "--max-context", ctx]
if draft == "draft":
    args += ["--draft", f"{m}/models/mtp.safetensors"]
    env["IK2_DRAFT_CTX"] = "65536"
elif draft != "nodraft":
    sys.exit("DRAFT must be draft or nodraft")
if "," in gpus:
    args += ["--gpus", "2"]      # never the config's "gpu" list: server.py would add --layer-split, which maya-ik2 refuses
for kv in envs:
    k, v = kv.split("=", 1)
    if v == "":
        env.pop(k, None)
    else:
        env[k] = v
cfg = {"exe": f"{m}/maya-inkling-mini/build/maya-ik2", "args": args + extra, "env": env,
       "tokenizer": f"{m}/maya-inkling-mini/ik2/tokenizer", "model_name": "inkling-2-mini",
       "log": f"{m}/logs/{name}-engine.log"}
json.dump(cfg, open(f"{m}/configs/{name}.json", "w"), indent=1)
PY
[ $? -eq 0 ] || { echo "FAILED $NAME: could not write the config"; exit 2; }
ulimit -c 0     # no core dumps (a crashed engine would write tens of GB)
cd "$REPO" || { echo "FAILED $NAME: no checkout at $REPO"; exit 2; }
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  setsid nohup "$M/venv/bin/python" serve/server.py --engine maya --config "$M/configs/$NAME.json" \
  --host 127.0.0.1 --port "$PORT" > "$M/logs/$NAME-server.log" 2>&1 < /dev/null &
echo $! > "$M/run/$NAME.pid"
for i in $(seq "${LAUNCH_TRIES:-180}"); do
  if curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"value": "loaded"'; then
    echo "READY $NAME port $PORT gpus $GPUS after ~$((i * 5)) s"
    grep -h -i -E "resident|tensor-parallel|expert parallel|experts .* GiB|stay in host" \
      "$M/logs/$NAME-server.log" "$M/logs/$NAME-engine.log" 2>/dev/null | tail -n 6
    exit 0
  fi
  if ! kill -0 "$(cat "$M/run/$NAME.pid")" 2>/dev/null; then
    echo "FAILED $NAME: the server exited"
    tail -n 12 "$M/logs/$NAME-server.log" "$M/logs/$NAME-engine.log" 2>/dev/null
    rm -f "$M/run/$NAME.pid"
    exit 1
  fi
  sleep 5
done
echo "FAILED $NAME: not loaded after $(( ${LAUNCH_TRIES:-180} * 5 )) s"
tail -n 12 "$M/logs/$NAME-server.log" "$M/logs/$NAME-engine.log" 2>/dev/null
bash "$M/stop.sh" "$NAME"
exit 1
