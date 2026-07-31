#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MIXTURE_CONFIG="${MIXTURE_CONFIG:-${ROOT}/configs/stage2_multisource.json}"
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:?Set STAGE1_CHECKPOINT to Stage-1 latest.pth}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for Stage-2 checkpoints}"
NPROC="${NPROC:-6}"

"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NPROC}" \
  "${ROOT}/pretrain.py" \
  --dataset_format record_shards_mixture \
  --dataset_config "${MIXTURE_CONFIG}" \
  --model_dir "${OUTPUT_DIR}" \
  --resume "${STAGE1_CHECKPOINT}" \
  --epochs 125 \
  --schedule_epochs 200 \
  --batch_size 96 \
  --num_workers 4 \
  --prefetch_factor 2 \
  --distributed \
  --shard_sampling_mode indexed \
  --sampler_shuffle false \
  --crop_jitter_seconds 0 \
  --crop_validate false \
  --samples_per_epoch 1200000 \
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
