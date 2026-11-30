#!/usr/bin/env bash
# serve-df2.sh [NAME] [extra vllm serve args...]
# FOREGROUND=1 PORT=8000 serve-df2.sh NAME   for a systemd unit
# Inkling 2 Mini on titan with vLLM TP2 + Inco AI DFlash2 drafter (Stage 5b, addendum-1.md).
# Uses the copied/patched venv ~/dev/llm/inkling-2-mini/vllm-venv-df2 and leaves hc/ untouched
# (writes PID to hc/srv.pid so stop-all.sh / hc/stop.sh stops it cleanly; logs to maya/logs/).
set -euo pipefail
D=$HOME/dev/llm/inkling-2-mini
M=${MAYA_DIR:-$D/maya}
NAME=${1:-serve-df2}; [ $# -gt 0 ] && shift
mkdir -p "$M/logs"
# Source CUDA 12.9 toolchain so FlashInfer JIT (topk) uses nvcc 12.9 instead of system nvcc 12.0.
if [ -f "$M/toolchain.env" ]; then
  # shellcheck disable=SC1091
  . "$M/toolchain.env"
  export CUDA_HOME="$TC"
  export PATH="$TC/bin:$PATH"
fi
export VLLM_CACHE_ROOT=$D/hc/cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$D/hc/cache/inductor
export TRITON_CACHE_DIR=$D/hc/cache/triton
export VLLM_USE_FLASHINFER_SAMPLER=${FI_SAMPLER:-0}
export VLLM_USE_BREAKABLE_CUDAGRAPH=${BREAKABLE:-1}
export TITAN_LL_GEMM=${LL:-1}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export HF_HUB_OFFLINE=1

K=${DF2_K:-7}
DEFAULT_SPEC="{\"method\":\"dflash\",\"model\":\"$D/hf/Inkling-2-Mini-DFlash2\",\"num_speculative_tokens\":$K}"
SPEC=${SPEC-$DEFAULT_SPEC}

args=(serve "$D/hf/Inkling-2-Mini"
  --served-model-name inkling-2-mini
  --host 127.0.0.1 --port "${PORT:-8011}"
  --tensor-parallel-size "${TP:-2}"
  --reasoning-parser inkling
  --tool-call-parser inkling
  --enable-auto-tool-choice
  --max-model-len "${CTX:-262144}"
  --max-num-batched-tokens "${MAX_BATCH:-8192}"
  --gpu-memory-utilization "${UTIL:-0.90}"
  --enable-prefix-caching
  --limit-mm-per-prompt '{"image":0}')
[ -n "$SPEC" ] && args+=(--speculative-config "$SPEC")

if [ "${FOREGROUND:-0}" = 1 ]; then
  # Supervised mode (a systemd unit): the server replaces this shell, logs go to stdout/stderr, no pidfile.
  exec "$D/vllm-venv-df2/bin/python3" -m vllm.entrypoints.cli.main "${args[@]}" "$@"
fi
setsid nohup "$D/vllm-venv-df2/bin/python3" -m vllm.entrypoints.cli.main "${args[@]}" "$@" \
  > "$M/logs/$NAME.log" 2>&1 < /dev/null &
echo $! > "$D/hc/srv.pid"
echo "pid $(cat "$D/hc/srv.pid") log $M/logs/$NAME.log"
