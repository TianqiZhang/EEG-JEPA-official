# Representation analysis

This directory reproduces the two layerwise analyses used in the paper:

1. the six-descriptor hierarchy and late-depth enrichment plot;
2. the three-model layerwise linear-CKA heatmap and cumulative-change plot.

The included CSV files contain aggregate analysis outputs only. They contain no
EEG samples, subject identifiers, checkpoints, or machine-specific paths.

Both paper figures can be regenerated at once:

```bash
bash scripts/analyze_representations.sh
```

## Six descriptor families

`plot_descriptor_hierarchy.py` summarizes validation-selected peak layers for
six descriptor families:

| Code | Descriptor family |
|---|---|
| `C` | complexity |
| `F` | spectral statistics |
| `T` | time morphology |
| `TF` | time-frequency interactions |
| `X` | cross-frequency interactions |
| `R` | cross-channel relations |

The plot groups these families into signal statistics (`C`, `F`, `T`),
within-signal interactions (`TF`, `X`), and cross-channel relations (`R`).
Its input must contain `model`, `dataset`, `feature_id`, `family`, and `layer`
columns. The bundled matched input also retains the negative-control statistics
used during descriptor selection.

```bash
python analysis/plot_descriptor_hierarchy.py \
  --input-csv analysis/data/descriptor_peaks_three_models.csv \
  --output-root analysis/outputs/descriptors
```

The paper-sized artifact is:

```text
analysis/outputs/descriptors/
  concept_hierarchy_three_models_matched_semantic_tiers_single_column_row.pdf
```

## Layerwise representation similarity

`plot_layerwise_cka.py` consumes a long-form table with columns `model`,
`dataset`, `layer_i`, `layer_j`, and `cka`.

```bash
python analysis/plot_layerwise_cka.py \
  --input-csv analysis/data/layerwise_cka_three_models.csv \
  --output-dir analysis/outputs/cka
```

To recompute that table, cache each model and dataset as:

```text
<embedding-root>/<model-subdir>/<dataset>_train.npz
```

Each NPZ must expose `embeddings` with shape `[samples, layers, dimension]`.
Rows must correspond to the same examples and ordering across models.

```bash
python analysis/compute_layerwise_cka.py \
  --embedding-root /path/to/layerwise_embeddings \
  --output-csv analysis/outputs/recomputed_cka.csv
```

The default subdirectories are `cbramod`, `eeg_i_jepa`, and `eeg_jepa`.
Alternative labels and locations can be supplied with repeated arguments:

```bash
python analysis/compute_layerwise_cka.py \
  --embedding-root /path/to/layerwise_embeddings \
  --model "Baseline=baseline_dir" \
  --model "EEG-JEPA=eeg_jepa_dir" \
  --output-csv /path/to/cka.csv
```

Linear CKA is computed after centering each layer's sample-by-feature matrix:

```text
CKA(X,Y) = ||X^T Y||_F^2 /
           sqrt(||X^T X||_F^2 ||Y^T Y||_F^2).
```
