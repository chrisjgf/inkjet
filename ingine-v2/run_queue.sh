#!/usr/bin/env bash
set -euo pipefail

D=$HOME/dev/llm/inkling-2-mini
OPT=$D/ingine-v2
mkdir -p "$OPT/logs" "$OPT/runs" "$OPT/configs"

restore_live() {
  echo "=== [$(date -u +%FT%TZ)] Restoring titan-inkling-df2.service ==="
  "$OPT/stop.sh" || true
  systemctl --user start titan-inkling-df2.service || true
  for _ in $(seq 1 120); do
    if curl -sf -m 3 http://127.0.0.1:8000/v1/models | grep -q "inkling-2-mini"; then
      echo "=== [$(date -u +%FT%TZ)] Live titan-inkling-df2.service RESTORED ==="
      return 0
    fi
    sleep 2
  done
  echo "=== WARNING: live titan-inkling-df2.service did not answer within 240s ==="
}
trap restore_live EXIT

echo "=== [$(date -u +%FT%TZ)] Stopping live titan-inkling-df2.service cleanly ==="
systemctl --user stop titan-inkling-df2.service
for _ in $(seq 1 30); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1)
  [ "${u:-0}" -lt 500 ] && break
  sleep 1
done
nvidia-smi --query-gpu=index,memory.used,temperature.gpu,power.draw --format=csv,noheader

run_one() {
  local name=$1
  shift
  echo ""
  echo "================================================================"
  echo "=== [$(date -u +%FT%TZ)] ARM: $name ($*) ==="
  echo "================================================================"
  if ! "$OPT/run_arm.sh" "$name" "$@"; then
    echo "=== ARM FAILED: $name (continuing queue) ==="
    "$OPT/stop.sh" || true
  fi
}

# Bracketed single-lever + combo A/B protocol (ctl-1 = exact live ingine-opt winner!)
run_one ctl-1
run_one exp-route        INKLING2_SM86_CUDA_ROUTE=1
run_one exp-humming-tune INKLING2_HUMMING_TUNE=1
run_one exp-humming-both INKLING2_HUMMING_TUNE=1 INKLING2_HUMMING_SITU=1
run_one exp-df2-opt      INKLING2_DFLASH2_OPT=1
run_one exp-fi-sampler   FI_SAMPLER=1
run_one exp-attn         INKLING2_ATTN_SM86=1
run_one exp-conv-tail    INKLING2_CONV_TAIL=1
run_one exp-combo-v2     INKLING2_SM86_CUDA_ROUTE=1 INKLING2_HUMMING_TUNE=1 INKLING2_HUMMING_SITU=1 INKLING2_DFLASH2_OPT=1 INKLING2_ATTN_SM86=1 INKLING2_CONV_TAIL=1
run_one ctl-2

echo ""
echo "=== [$(date -u +%FT%TZ)] ALL ARMS COMPLETE ==="
