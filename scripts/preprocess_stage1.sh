#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TUEG_ROOT="${TUEG_ROOT:?Set TUEG_ROOT to the directory containing TUEG EDF files}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for the fixed19 record shards}"
NUM_WORKERS="${NUM_WORKERS:-16}"

cd "${ROOT}"

"${PYTHON_BIN}" -m preprocessing.preprocess_tuh_eeg_record_shards \
  --input_root "${TUEG_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_workers "${NUM_WORKERS}" \
  --sfreq 200 \
  --l_freq 0.3 \
  --h_freq 75 \
  --notch_freq 60 \
  --trim_seconds 60 \
  --window_seconds 30 \
  --quality_stride_seconds 5 \
  --min_valid_channels 8 \
  --resume \
  --skip_existing_files
