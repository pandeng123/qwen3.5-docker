#!/bin/bash
set -e

MODEL_PATH=${MODEL_PATH:-/models/Qwen3.5-9B}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}

echo "Starting vLLM server..."
echo "  Model: $MODEL_PATH"
echo "  Port: $PORT"
echo "  Max context: $MAX_MODEL_LEN"

exec vllm serve "$MODEL_PATH" \
  --port "$PORT" \
  --host 0.0.0.0 \
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --reasoning-parser qwen3
