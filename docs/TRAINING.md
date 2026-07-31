# Training and Fine-Tuning

This guide contains the end-to-end fixed19 workflow used by EEG-JEPA. Run all
commands from the repository root. Paths are supplied through command-line
arguments or environment variables; no data or output location is embedded in
the code.

## Stage-1 preprocessing

```bash
TUEG_ROOT=/path/to/tueg/edf \
OUTPUT_DIR=/path/to/data/pretraining/tueg_fixed19 \
bash scripts/preprocess_stage1.sh
```

The pipeline converts signals to microvolts, resamples to 200 Hz, applies a
0.3--75 Hz band-pass and 60 Hz notch filter, maps channels to the canonical
fixed19 montage, and materializes valid 30-second crop starts.

## Stage-1 pretraining

`NPROC` must equal the number of visible GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC=4 \
DATA_DIR=/path/to/data/pretraining/tueg_fixed19 \
OUTPUT_DIR=/path/to/runs/eeg_jepa_stage1 \
bash scripts/pretrain_stage1.sh
```

The run writes full training checkpoints and two encoder exports:

- `eeg_jepa_context_encoder.pth`: encoder state dictionary;
- `eeg_jepa_encoder.pth`: encoder state plus architecture metadata.

## Stage-2 preprocessing

```bash
TDBRAIN_ROOT=/path/to/tdbrain/bva \
HBN_ROOT=/path/to/hbn/eeg \
OUTPUT_ROOT=/path/to/data/stage2_preprocessed \
bash scripts/preprocess_stage2.sh
```

Move or link the resulting fixed19 directories under the layout referenced by
`configs/stage2_multisource.json`, or edit that JSON. Environment variables in
JSON paths are expanded at runtime. The default layout is:

```text
$EEG_JEPA_DATA_ROOT/pretraining/tueg_fixed19
$EEG_JEPA_DATA_ROOT/pretraining/tdbrain_fixed19
$EEG_JEPA_DATA_ROOT/pretraining/hbn_fixed19
```

## Stage-2 continuation

`--epochs 125` is the stopping epoch, so loading the Stage-1 epoch-100
checkpoint performs 25 additional epochs. The continuation retains the
long-horizon learning-rate and EMA schedule through `--schedule_epochs 200`.

```bash
export EEG_JEPA_DATA_ROOT=/path/to/data
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
NPROC=6 \
STAGE1_CHECKPOINT=/path/to/runs/eeg_jepa_stage1/latest.pth \
OUTPUT_DIR=/path/to/runs/eeg_jepa_stage2 \
bash scripts/pretrain_stage2.sh
```

## Downstream preprocessing

Fine-tuning consumes an exported context encoder and a CBraMod-style LMDB
dataset. The format is documented in `docs/DATA_FORMATS.md`. The shared
builder prepares BCI-2a, FACED, Mumtaz, and PhysioMI:

```bash
python -m preprocessing.build_downstream_lmdbs \
  --data_root /path/to/downstream/raw \
  --output_root /path/to/downstream/lmdb \
  --tasks bciciv2a,faced,mumtaz2016,physionet_mi
```

TUAB, TUEV, and ISRUC can use the LMDB files produced by the corresponding
CBraMod preprocessing pipeline. Dedicated builders are included for MAT and
BCI20-3.

## Full fine-tuning

```bash
CHECKPOINT=/path/to/runs/eeg_jepa_stage2/eeg_jepa_encoder.pth \
DATASET_DIR=/path/to/data/downstream/physionet_mi \
DATASET=PhysioMI \
OUTPUT_DIR=/path/to/runs/finetune/physionet_mi/seed42 \
SEED=42 \
bash scripts/finetune.sh
```

The paper tasks are `TUAB`, `TUEV`, `PhysioMI`, `BCI-2a`, `FACED`, `ISRUC`,
`Mumtaz`, `MAT`, and `BCI20-3`. Run `python finetune.py --help` for accepted
names and retained legacy aliases.
