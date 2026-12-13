#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

exec "${VLLM_BIN:-.venv-vllm/bin/vllm}" serve "${1:-models/final/merged}" \
  --served-model-name customer-support \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --generation-config vllm --dtype bfloat16 --max-model-len 1024 --max-num-seqs 8 --no-enable-prefix-caching \
  --max-num-batched-tokens 2048 --gpu-memory-utilization 0.80 --enforce-eager
