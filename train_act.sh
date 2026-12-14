#!/bin/bash
# 用法: bash ~/so101-labs/train_act.sh [数据集目录名, 默认 sheep_v1]
set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA=${1:-sheep_v1}
source "$HOME/.venvs/lerobot/bin/activate"
export PATH="/opt/homebrew/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export TORCH_HOME="$PROJECT_ROOT/pretrained/torch"
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
lerobot-train \
  --dataset.repo_id="$DATA" \
  --dataset.root="$PROJECT_ROOT/datasets/$DATA" \
  --policy.type=act \
  --output_dir="$PROJECT_ROOT/outputs/act_$DATA" \
  --job_name="act_$DATA" \
  --policy.device=mps \
  --policy.push_to_hub=false \
  --steps=50000 --batch_size=4 --save_freq=5000 \
  --policy.optimizer_lr=5e-6 \
  --trackio.enable=false
