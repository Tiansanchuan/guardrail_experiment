#!/usr/bin/env bash
# Start an OpenAI-compatible vLLM server.
#   scripts/serve_vllm.sh Qwen/Qwen3-8B           # 1 GPU
#   DTYPE=half is the default (Turing GPUs like RTX 6000 have no bf16); DTYPE=bfloat16 on A100/H100
#   TP=2 scripts/serve_vllm.sh Qwen/Qwen3-32B     # 2 x 80 GB (or TP=4 on 40-48 GB cards)
set -euo pipefail

MODEL="${1:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
TP="${TP:-1}"
MAX_LEN="${MAX_LEN:-16384}"

exec vllm serve "$MODEL" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --dtype "${DTYPE:-half}" \
  --enable-prefix-caching \
  "${@:2}"
