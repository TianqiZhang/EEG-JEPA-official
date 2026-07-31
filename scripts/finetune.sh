#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to eeg_jepa_encoder.pth}"
DATASET_DIR="${DATASET_DIR:?Set DATASET_DIR to a CBraMod-style LMDB dataset}"
DATASET="${DATASET:?Set DATASET to a name accepted by finetune.py}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for fine-tuning outputs}"
SEED="${SEED:-42}"

"${PYTHON_BIN}" "${ROOT}/finetune.py" \
  --checkpoint "${CHECKPOINT}" \
  --datasets_dir "${DATASET_DIR}" \
  --downstream_dataset "${DATASET}" \
  --output_dir "${OUTPUT_DIR}" \
  --seed "${SEED}" \
  --head gated_attn_pool \
  --hidden_dims 128 \
  --dropout 0.1 \
  --encoder_dropout 0.1 \
  --batch_size 32 \
  --eval_batch_size 128 \
  --epochs 28 \
  --early_patience 7 \
  --encoder_lr 3e-5 \
  --head_lr 1e-3 \
  --weight_decay 0.01 \
  --label_smoothing 0.05 \
  --class_weight_mode sqrt \
  --sampler_mode none \
  --amp
