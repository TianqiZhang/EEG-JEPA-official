import json
from pathlib import Path

import numpy as np

from datasets.record_shard_dataset import EEGRecordShardDataset
from masks.nmet import NMETTargetSupportCollator
from preprocessing.preprocess_tuh_eeg_lmdb import CANONICAL_CHANNELS


def _write_synthetic_shards(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    shard = root / 'shard_000000'
    shard.mkdir()

    records = []
    signal_offset = 0
    starts_offset = 0
    with (shard / 'signals.f32').open('wb') as signal_fp, \
            (shard / 'valid_starts.i64').open('wb') as starts_fp:
        for i in range(2):
            signal = np.random.randn(19, 9000).astype('float32')
            starts = np.asarray([0, 1000, 2000, 3000], dtype='int64')
            signal.tofile(signal_fp)
            starts.tofile(starts_fp)
            record = {
                'record_id': f'rec_{i}',
                'source_path': f'synthetic/rec_{i}.edf',
                'montage': '01_tcp_ar',
                'sfreq': 200,
                'num_channels': 19,
                'num_samples': 9000,
                'window_seconds': 30,
                'quality_stride_seconds': 5,
                'canonical_channels': CANONICAL_CHANNELS,
                'valid_channels': [True] * 18 + [False],
                'valid_start_count': int(starts.size),
                'shard_id': 0,
                'shard_dir': 'shard_000000',
                'signal_file': 'shard_000000/signals.f32',
                'valid_starts_file': 'shard_000000/valid_starts.i64',
                'signal_offset_values': signal_offset,
                'valid_starts_offset_values': starts_offset,
                'dtype': 'float32',
                'start_dtype': 'int64',
            }
            signal_offset += signal.size
            starts_offset += starts.size
            records.append(record)

    with (root / 'manifest.jsonl').open('w') as fp:
        for record in records:
            fp.write(json.dumps(record) + '\n')


def test_record_shard_dataset_and_collator(tmp_path):
    _write_synthetic_shards(tmp_path)
    dataset = EEGRecordShardDataset(
        tmp_path,
        samples_per_epoch=8,
        sampling_mode='indexed',
        jitter_seconds=0,
    )
    x, valid_grid = dataset[0]
    assert x.shape == (19, 30, 200)
    assert valid_grid.shape == (19, 30)
    assert not bool(valid_grid[-1].any())

    collator = NMETTargetSupportCollator(ch_num=19, patch_num=30)
    batch = collator([dataset[i] for i in range(4)])
    xb, masks_enc, masks_pred, collated_valid = batch
    assert xb.shape == (4, 19, 30, 200)
    assert collated_valid.shape == (4, 19, 30)
    assert not collated_valid[:, -1].any()
    assert collated_valid.reshape(4, -1).gather(1, masks_enc[0]).all()
    assert collated_valid.reshape(4, -1).gather(1, masks_pred[0]).all()
