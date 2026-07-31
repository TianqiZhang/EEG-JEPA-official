# Data formats

## Pretraining record shards

Each dataset directory contains `manifest.jsonl` and one or more shard
directories. A manifest row records the signal and valid-start offsets,
channel validity, sampling rate, and record metadata. Signals are stored as
contiguous float32 microvolt arrays; valid 30-second crop starts are stored as
int64 sample indices.

The included preprocessing programs generate this format directly. Stage 1
uses a fixed 19-channel TUEG directory. Stage 2 uses a JSON mixture over TUEG,
TDBRAIN, and HBN directories after fixed19 projection.

## Downstream LMDB

Fine-tuning expects one LMDB directory per task. The `__keys__` entry is a
pickled dictionary with `train`, `val`, and `test` lists. Each listed key maps
to a pickled dictionary:

```python
{
    "sample": float32_array,  # [channels, one_second_patches, 200]
    "label": integer_label,
}
```

Samples are stored in microvolts. `finetune.py` divides them by 100 before the
encoder. The bundled downstream builders demonstrate the same format used by
the CBraMod protocol.
