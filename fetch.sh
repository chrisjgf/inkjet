#!/usr/bin/env bash
# Download the pinned Inkling 2 Mini GGUFs with the hf CLI (Xet, parallel chunks) and verify SHA-256.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export HF_XET_HIGH_PERFORMANCE=1
hf="$here/.venv/bin/hf"
cd "$here/models"
"$hf" download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --revision a98a3457c896cd784094c733e38ace2ac129ab74 --local-dir .
"$hf" download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf \
  --revision db61c5b492a6a034d986328d28274af0a439aa6c --local-dir .
sha256sum -c - <<'SUMS'
e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15  Inkling-2-Mini-UD-Q4_K_XL.gguf
cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4  Inkling-2-Mini-IQ4_NL.gguf
2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7  unsloth-mmproj-BF16.gguf
SUMS
echo FETCH-DONE
