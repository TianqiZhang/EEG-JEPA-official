#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the Stage-1 TUEG fixed19 record shards}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for Stage-1 checkpoints}"
NPROC="${NPROC:-4}"

"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NPROC}" \
  "${ROOT}/pretrain.py" \
  --dataset_format record_shards \
  --dataset_dir "${DATA_DIR}" \
  --model_dir "${OUTPUT_DIR}" \
  --epochs 100 \
  --schedule_epochs 100 \
  --batch_size 96 \
  --num_workers 4 \
  --prefetch_factor 2 \
  --distributed \
  --shard_sampling_mode indexed \
  --sampler_shuffle false \
  --crop_jitter_seconds 0 \
  --crop_validate false \
  --samples_per_epoch 1115752 \
  --lr 5e-4 \
  --final_lr 1e-5 \
  --warmup_epochs 10 \
  --target_depths 3,6,9 \
  --context_consistency_weight 0.5 \
  --context_consistency_warmup_epochs 20 \
  --lambda_var 1e-3 \
  --lambda_cov 1e-4 \
  --target_mask_ratio 0.40,0.55 \
  --target_support nmet \
  --nmet_base_primitive_probs 0.50,0.25,0.25 \
  --temporal_mask_scale 0.25,0.60 \
  --temporal_channel_scale 0.45,0.90 \
  --channel_mask_scale 0.10,0.35 \
  --channel_time_scale 0.60,1.00 \
  --full_channel_prob 0.15 \
  --full_channel_scale 0.05,0.16 \
  --topo_pair_prob 0.10 \
  --topo_pair_time_scale 0.50,1.00 \
  --full_topo_pair_prob 0.05 \
  --full_topo_pair_scale 0.05,0.20 \
  --npred 10 \
  --save_every 5
