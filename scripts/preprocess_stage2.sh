#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TDBRAIN_ROOT="${TDBRAIN_ROOT:?Set TDBRAIN_ROOT to the BrainVision directory}"
HBN_ROOT="${HBN_ROOT:?Set HBN_ROOT to the HBN EEGLAB directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT for intermediate and fixed19 shards}"
NUM_WORKERS="${NUM_WORKERS:-8}"

ANY_ROOT="${OUTPUT_ROOT}/anylayout"
FIXED_ROOT="${OUTPUT_ROOT}/fixed19"
mkdir -p "${ANY_ROOT}" "${FIXED_ROOT}"

cd "${ROOT}"

"${PYTHON_BIN}" -m preprocessing.preprocess_anylayout_eeg_record_shards \
  --dataset_name tdbrain \
  --source_bucket clinical_eeg \
  --input_root "${TDBRAIN_ROOT}" \
  --output_dir "${ANY_ROOT}/tdbrain" \
  --extensions .vhdr \
  --num_workers "${NUM_WORKERS}" \
  --sfreq 200 \
  --l_freq 0.3 \
  --h_freq 75 \
  --notch_freq 60 \
  --trim_seconds 0 \
  --min_valid_channels 16 \
  --resume \
  --skip_existing_files

"${PYTHON_BIN}" -m preprocessing.preprocess_anylayout_eeg_record_shards \
  --dataset_name hbn \
  --source_bucket developmental_eeg \
  --input_root "${HBN_ROOT}" \
  --output_dir "${ANY_ROOT}/hbn" \
  --extensions .set \
  --num_workers "${NUM_WORKERS}" \
  --sfreq 200 \
  --l_freq 0.3 \
  --h_freq 75 \
  --notch_freq 60 \
  --trim_seconds 0 \
  --min_valid_channels 16 \
  --resume \
  --skip_existing_files

"${PYTHON_BIN}" -m preprocessing.convert_anylayout_to_fixed19_record_shards \
  --input_dir "${ANY_ROOT}/tdbrain" \
  --output_dir "${FIXED_ROOT}/tdbrain_fixed19" \
  --source_name tdbrain \
  --min_valid_channels 12 \
  --resume

"${PYTHON_BIN}" -m preprocessing.convert_anylayout_to_fixed19_record_shards \
  --input_dir "${ANY_ROOT}/hbn" \
  --output_dir "${FIXED_ROOT}/hbn_fixed19" \
  --source_name hbn \
  --min_valid_channels 12 \
  --resume
