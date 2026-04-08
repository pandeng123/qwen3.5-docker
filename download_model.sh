#!/bin/bash
set -e

MODEL_DIR="./models/Qwen3.5-9B"

if [ -d "$MODEL_DIR" ] && [ -f "$MODEL_DIR/config.json" ]; then
  echo "Model already exists at $MODEL_DIR, skipping download."
  exit 0
fi

mkdir -p "$MODEL_DIR"
echo "Downloading Qwen3.5-9B from ModelScope..."

pip install modelscope -i https://mirrors.aliyun.com/pypi/simple/ -q

python3 - <<'EOF'
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen3.5-9B', local_dir='./models/Qwen3.5-9B')
print(f"Downloaded to: {model_dir}")
EOF

echo "Download complete. Model at: $MODEL_DIR"
