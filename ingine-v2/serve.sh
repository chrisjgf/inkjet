#!/usr/bin/env bash
set -euo pipefail
D=$HOME/dev/llm/inkling-2-mini
M=$D/maya
OPT=$D/ingine-v2
VENV=${VENV:-$D/vllm-venv-ingine-v2}
NAME=${1:-exp}; [ $# -gt 0 ] && shift
mkdir -p "$OPT/logs"
if [ -f "$M/toolchain.env" ]; then
  . "$M/toolchain.env"
  export CUDA_HOME="$TC"
  export PATH="$TC/bin:$PATH"
fi
export VLLM_CACHE_ROOT=$D/hc/cache/vllm-v2
export TORCHINDUCTOR_CACHE_DIR=$D/hc/cache/inductor-v2
export TRITON_CACHE_DIR=$D/hc/cache/triton-v2
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

export VLLM_USE_FLASHINFER_SAMPLER=${FI_SAMPLER:-0}
export VLLM_USE_BREAKABLE_CUDAGRAPH=${BREAKABLE:-1}
export TITAN_LL_GEMM=${TITAN_LL_GEMM:-${LL:-1}}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export HF_HUB_OFFLINE=1

# Deployed ingine-opt winner defaults (= our control baseline in Round 2!)
export DFLASH2_DRAFT_QUANT=${DFLASH2_DRAFT_QUANT:-int8}
export DFLASH2_DRAFT_QUANT_LAYERS=${DFLASH2_DRAFT_QUANT_LAYERS:-1}
ADAPTIVE=${ADAPTIVE:-1}
export INKLING2_VARLEN_CG=${INKLING2_VARLEN_CG:-$ADAPTIVE}
export INKLING2_TARGET_QUANT=${INKLING2_TARGET_QUANT:-int8}
export INKLING2_TARGET_QUANT_LM_HEAD=${INKLING2_TARGET_QUANT_LM_HEAD:-1}
export INKLING2_TARGET_QUANT_CTRL=${INKLING2_TARGET_QUANT_CTRL:-0}
export INKLING2_TARGET_QUANT_MAX_M=${INKLING2_TARGET_QUANT_MAX_M:-32}
export INKLING2_TARGET_QUANT_EVICT=${INKLING2_TARGET_QUANT_EVICT:-1}
export INKLING2_SM86_CUDA_FUSE=${INKLING2_SM86_CUDA_FUSE:-1}
export INKLING2_SM86_CUDA_BLEND=${INKLING2_SM86_CUDA_BLEND:-1}

# New ingine-v2 opt-in flags (all default 0 so control = exact ingine-opt winner!)
export INKLING2_SM86_CUDA_ROUTE=${INKLING2_SM86_CUDA_ROUTE:-0}
export INKLING2_HUMMING_TUNE=${INKLING2_HUMMING_TUNE:-0}
export INKLING2_HUMMING_SITU=${INKLING2_HUMMING_SITU:-0}
export INKLING2_DFLASH2_OPT=${INKLING2_DFLASH2_OPT:-0}
export INKLING2_ATTN_SM86=${INKLING2_ATTN_SM86:-0}
export INKLING2_ATTN_FI_HYBRID=${INKLING2_ATTN_FI_HYBRID:-1}
export INKLING2_CONV_TAIL=${INKLING2_CONV_TAIL:-0}
export VISION=${VISION:-0}
export INKLING2_VISION_SM86=${INKLING2_VISION_SM86:-$VISION}
export INKLING2_DFLASH2_RADIX_TOPK=${INKLING2_DFLASH2_RADIX_TOPK:-0}
export INKLING2_EXPERTS_FP4=${INKLING2_EXPERTS_FP4:-0}
export INKLING2_ES_WEIGHTS=${INKLING2_ES_WEIGHTS:-}
export INKLING2_STEERING=${INKLING2_STEERING:-0}
export INKLING2_STEERING_PATH=${INKLING2_STEERING_PATH:-}
export INKLING2_STEERING_CTRL=${INKLING2_STEERING_CTRL:-/dev/shm/inkling2_steering.json}
export INKLING2_THINK_RESERVE=${INKLING2_THINK_RESERVE:-0}
export INKLING2_DEFAULT_THINK_BUDGET=${INKLING2_DEFAULT_THINK_BUDGET:-0}
INKLING2_THINK_END_STR=${INKLING2_THINK_END_STR:-}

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
  --speculative-config "$SPEC")
if [ "$VISION" != 1 ]; then
  args+=(--limit-mm-per-prompt '{"image":0}')
fi
if [ -n "$INKLING2_THINK_END_STR" ]; then
  R_CFG=$(INKLING2_THINK_END_STR="$INKLING2_THINK_END_STR" "$VENV/bin/python3" -c 'import json, os; s = os.environ["INKLING2_THINK_END_STR"].replace("\\n", "\n"); print(json.dumps({"reasoning_parser": "inkling", "reasoning_end_str": s}))')
  args+=(--reasoning-config "$R_CFG")
fi

if [ "${EAGER_LOAD:-0}" = 1 ]; then
  args+=(--safetensors-load-strategy eager)
fi

if [ "${FOREGROUND:-0}" = 1 ]; then
  exec "$VENV/bin/python3" -m vllm.entrypoints.cli.main "${args[@]}" "$@"
fi
setsid nohup "$VENV/bin/python3" -m vllm.entrypoints.cli.main "${args[@]}" "$@" \
  > "$OPT/logs/$NAME.log" 2>&1 < /dev/null &
echo $! > "$OPT/srv.pid"
echo "pid $(cat "$OPT/srv.pid") log $OPT/logs/$NAME.log venv $VENV"
