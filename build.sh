#!/usr/bin/env bash
# Build llama.cpp from one Inkling 2 Mini PR checkout (src/pr<N>) for the RTX 3090 (sm_86),
# inside the CUDA devel image so the host needs no toolchain. Usage: ./build.sh 32694|32695
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
pr="${1:?usage: build.sh <pr-number>}"
[ -d "$here/src/pr$pr" ] || { echo "missing $here/src/pr$pr" >&2; exit 1; }
image=inkling-llama-build:1
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$here/src/pr$pr:/src" -w /src "$image" bash -c '
    set -euo pipefail
    command -v cmake >/dev/null || { echo "cmake missing in image" >&2; exit 1; }
    cmake -S . -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j 16 --target llama-server llama-bench llama-cli llama-perplexity
  '
ls -la "$here/src/pr$pr/build/bin/"
