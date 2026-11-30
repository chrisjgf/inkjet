#!/usr/bin/env bash
set -euo pipefail
D=$HOME/dev/llm/inkling-2-mini
M=$D/maya
OPT=$D/ingine-opt
VENV=${VENV:-$D/vllm-venv-ingine-opt}
NAME=${1:-exp}; [ $# -gt 0 ] && shift
mkdir -p "$OPT/logs"
if [ -f "$M/toolchain.env" ]; then
  . "$M/toolchain.env"
  export CUDA_HOME="$TC"
  export PATH="$TC/bin:$PATH"
fi
export VLLM_CACHE_ROOT=$D/hc/cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$D/hc/cache/inductor
export TRITON_CACHE_DIR=$D/hc/cache/triton
export VLLM_USE_FLASHINFER_SAMPLER=${FI_SAMPLER:-0}
export VLLM_USE_BREAKABLE_CUDAGRAPH=${BREAKABLE:-1}
export TITAN_LL_GEMM=${TITAN_LL_GEMM:-${LL:-1}}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export HF_HUB_OFFLINE=1

# Current live df2-opt winner defaults
export DFLASH2_DRAFT_QUANT=${DFLASH2_DRAFT_QUANT:-int8}
export DFLASH2_DRAFT_QUANT_LAYERS=${DFLASH2_DRAFT_QUANT_LAYERS:-1}
ADAPTIVE=${ADAPTIVE:-1}
export INKLING2_VARLEN_CG=${INKLING2_VARLEN_CG:-$ADAPTIVE}

# New ingine-opt opt-in flags (all default off/0 for clean baseline control)
export INKLING2_TARGET_QUANT=${INKLING2_TARGET_QUANT:-off}
export INKLING2_TARGET_QUANT_LM_HEAD=${INKLING2_TARGET_QUANT_LM_HEAD:-0}
export INKLING2_TARGET_QUANT_CTRL=${INKLING2_TARGET_QUANT_CTRL:-0}
export INKLING2_TARGET_QUANT_MAX_M=${INKLING2_TARGET_QUANT_MAX_M:-32}
export INKLING2_TARGET_QUANT_EVICT=${INKLING2_TARGET_QUANT_EVICT:-1}
export INKLING2_SM86_CUDA_FUSE=${INKLING2_SM86_CUDA_FUSE:-0}
export INKLING2_SM86_CUDA_BLEND=${INKLING2_SM86_CUDA_BLEND:-0}

K=${DF2_K:-7}
if [ "$ADAPTIVE" = 1 ]; then
  SPEC="{\"method\":\"dflash\",\"model\":\"$D/hf/Inkling-2-Mini-DFlash2\",\"num_speculative_tokens\":$K,\"enable_adaptive_verification\":true}"
else
  SPEC="{\"method\":\"dflash\",\"model\":\"$D/hf/Inkling-2-Mini-DFlash2\",\"num_speculative_tokens\":$K}"
fi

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
  --limit-mm-per-prompt '{"image":0}'
  --speculative-config "$SPEC")

if [ "${FOREGROUND:-0}" = 1 ]; then
  exec "$VENV/bin/python3" -m vllm.entrypoints.cli.main "${args[@]}" "$@"
fi
setsid nohup "$VENV/bin/python3" -m vllm.entrypoints.cli.main "${args[@]}" "$@" \
  > "$OPT/logs/$NAME.log" 2>&1 < /dev/null &
echo $! > "$OPT/srv.pid"
echo "pid $(cat "$OPT/srv.pid") log $OPT/logs/$NAME.log venv $VENV"
