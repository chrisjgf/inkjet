#!/usr/bin/env bash
# Usage: launch.sh NAME [extra vllm serve args...]   (both A6000s, TP2 by default; pidfile srv.pid)
set -euo pipefail
D=$HOME/dev/llm/inkling-2-mini; NAME=$1; shift
cd $D/hc
export VLLM_CACHE_ROOT=$D/hc/cache/vllm TORCHINDUCTOR_CACHE_DIR=$D/hc/cache/inductor TRITON_CACHE_DIR=$D/hc/cache/triton
export VLLM_USE_FLASHINFER_SAMPLER=${FI_SAMPLER:-0}
export VLLM_USE_BREAKABLE_CUDAGRAPH=${BREAKABLE:-1}
export TITAN_LL_GEMM=${LL:-0}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1} HF_HUB_OFFLINE=1
SPEC=${SPEC-'{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'}
args=(serve $D/hf/Inkling-2-Mini --served-model-name inkling-2-mini --host 127.0.0.1 --port 8011
  --tensor-parallel-size ${TP:-2} --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice
  --max-model-len ${CTX:-131072} --gpu-memory-utilization ${UTIL:-0.90} --enable-prefix-caching --limit-mm-per-prompt {\"image\":0})
[ -n "$SPEC" ] && args+=(--speculative-config "$SPEC")
setsid nohup $D/vllm-venv/bin/vllm "${args[@]}" "$@" > logs/$NAME.log 2>&1 < /dev/null &
echo $! > srv.pid; echo "pid $(cat srv.pid) log logs/$NAME.log"
