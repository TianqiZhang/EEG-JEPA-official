#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-analysis/outputs}"
PYTHON="${PYTHON:-python}"

"${PYTHON}" analysis/plot_descriptor_hierarchy.py \
  --input-csv analysis/data/descriptor_peaks_three_models.csv \
  --output-root "${OUTPUT_ROOT}/descriptors"

"${PYTHON}" analysis/plot_layerwise_cka.py \
  --input-csv analysis/data/layerwise_cka_three_models.csv \
  --output-dir "${OUTPUT_ROOT}/cka"
