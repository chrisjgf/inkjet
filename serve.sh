#!/usr/bin/env bash
# Serve one Inkling 2 Mini build/quant pair on the RTX 3090 at 127.0.0.1:18040 (OpenAI API, model id
# inkling-2-mini). Usage: ./serve.sh ggml|unsloth [ctx] [parallel] [extra llama-server args...]
# (stop: docker rm -f inkling-2-mini)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
variant="${1:?usage: serve.sh ggml|unsloth [ctx] [parallel]}"
ctx="${2:-65536}"
parallel="${3:-1}"
shift $(( $# < 3 ? $# : 3 ))
case "$variant" in
  ggml) pr=32694 model=Inkling-2-Mini-IQ4_NL.gguf ;;
  unsloth) pr=32695 model=Inkling-2-Mini-UD-Q4_K_XL.gguf ;;
  *) echo "unknown variant $variant" >&2; exit 2 ;;
esac
bin="$here/src/pr$pr/build/bin"
[ -x "$bin/llama-server" ] || { echo "build pr$pr first (./build.sh $pr)" >&2; exit 1; }
[ -f "$here/models/$model" ] || { echo "missing models/$model (./fetch.sh)" >&2; exit 1; }
docker rm -f inkling-2-mini >/dev/null 2>&1 || true
docker run -d --name inkling-2-mini --gpus all --network host --user "$(id -u):$(id -g)" \
  -v "$bin:/bin-llama:ro" -v "$here/models:/models:ro" \
  -e LD_LIBRARY_PATH=/bin-llama inkling-llama-build:1 \
  /bin-llama/llama-server -m "/models/$model" --alias inkling-2-mini \
  --host 127.0.0.1 --port 18040 -ngl 99 -fa on -c "$ctx" -np "$parallel" --jinja --metrics "$@"
echo "starting $variant (pr$pr, $model, ctx $ctx, parallel $parallel): docker logs -f inkling-2-mini"
