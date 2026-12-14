#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source "$HOME/.venvs/lerobot/bin/activate"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/pretrained/torch"
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"

if pgrep -f '[l]erobot-train' >/dev/null; then
  echo "检测到已有 lerobot-train 进程，请先正常停止旧进程，避免重复训练。"
  exit 1
fi

CHECKPOINT_LINK="$PWD/outputs/act_sheep_v1/checkpoints/last"
CHECKPOINT_DIR="$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve(strict=True))' "$CHECKPOINT_LINK")"

for required_file in \
  pretrained_model/train_config.json \
  pretrained_model/model.safetensors \
  training_state/optimizer_state.safetensors \
  training_state/rng_state.safetensors \
  training_state/training_step.json
do
  if [[ ! -f "$CHECKPOINT_DIR/$required_file" ]]; then
    echo "检查点不完整，缺少：$CHECKPOINT_DIR/$required_file"
    exit 1
  fi
done

STEP="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["step"])' "$CHECKPOINT_DIR/training_state/training_step.json")"
if (( STEP >= 50000 )); then
  echo "训练已经达到 $STEP 步，无需继续。"
  exit 0
fi

echo "将从 $CHECKPOINT_DIR 恢复，保持 batch_size=4，训练到 50000 步。"
lerobot-train \
  --config_path="$CHECKPOINT_DIR/pretrained_model/train_config.json" \
  --resume=true \
  --policy.device=mps \
  --batch_size=4 \
  --steps=50000 \
  2>&1 | tee -a "$PWD/outputs/act_sheep_v1/resume.log"
