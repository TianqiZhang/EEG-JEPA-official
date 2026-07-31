import bisect
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class EEGRecordShardDataset(Dataset):
    """Continuous-record EEG shards with dynamic sliding-window sampling.

    Each record is stored as a contiguous [C, T] float32 slice inside a shard
    file. Valid 30s crop starts are precomputed at preprocessing time; at
    training time we can index starts exactly, sample globally at random, or
    walk records locally while drawing a random start inside each record.
    """

    def __init__(
        self,
        dataset_dir,
        window_seconds=30,
        sfreq=200,
        max_samples=None,
        samples_per_epoch=None,
        sampling_mode='random',
        jitter_seconds=2.0,
        min_abs_uv=1e-6,
        max_abs_uv=100.0,
        validate_crop=True,
        max_retries=8,
        return_metadata=False,
    ):
        super().__init__()
        self.dataset_dir = Path(dataset_dir)
        self.window_seconds = int(window_seconds)
        self.sfreq = int(sfreq)
        self.window_samples = int(self.window_seconds * self.sfreq)
        self.max_samples = max_samples
        self.samples_per_epoch = samples_per_epoch
        self.sampling_mode = sampling_mode
        self.jitter_samples = int(round(float(jitter_seconds) * self.sfreq))
        self.min_abs_uv = float(min_abs_uv)
        self.max_abs_uv = float(max_abs_uv)
        self.validate_crop = bool(validate_crop)
        self.max_retries = int(max_retries)
        self.return_metadata = return_metadata

        if self.sampling_mode not in {'indexed', 'random', 'record_local'}:
            raise ValueError(f'Unknown sampling_mode: {self.sampling_mode}')

        self.records = self._load_manifest()
        self.cum_counts = np.cumsum(
            [int(record['valid_start_count']) for record in self.records],
            dtype=np.int64,
        )
        self.total_starts = int(self.cum_counts[-1]) if len(self.cum_counts) else 0
        if self.total_starts <= 0:
            raise RuntimeError(f'No valid crop starts found in {dataset_dir}')

        if self.samples_per_epoch is None:
            length = len(self.records) if self.sampling_mode == 'record_local' else self.total_starts
        else:
            length = int(self.samples_per_epoch)
        if max_samples is not None:
            length = min(length, int(max_samples))
        self.length = int(length)

        self._signal_memmaps = {}
        self._start_memmaps = {}
        self._valid_grid_cache = {}

    def _load_manifest(self):
        manifest_path = self.dataset_dir / 'manifest.jsonl'
        if not manifest_path.exists():
            raise RuntimeError(f'Missing record-shard manifest: {manifest_path}')
        records = []
        with manifest_path.open('r') as fp:
            for line in fp:
                if not line.strip():
                    continue
                record = json.loads(line)
                if int(record.get('valid_start_count', 0)) <= 0:
                    continue
                if int(record['num_samples']) < self.window_samples:
                    continue
                records.append(record)
        if not records:
            raise RuntimeError(f'No usable records in {manifest_path}')
        return records

    def __len__(self):
        return self.length

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_signal_memmaps'] = {}
        state['_start_memmaps'] = {}
        state['_valid_grid_cache'] = {}
        return state

    def _get_memmap(self, cache, rel_path, dtype):
        rel_path = str(rel_path)
        mm = cache.get(rel_path)
        if mm is None:
            path = self.dataset_dir / rel_path
            mm = np.memmap(path, dtype=dtype, mode='r')
            cache[rel_path] = mm
        return mm

    def _global_to_record(self, global_idx):
        record_idx = bisect.bisect_right(self.cum_counts, int(global_idx))
        prev = int(self.cum_counts[record_idx - 1]) if record_idx > 0 else 0
        local_start_idx = int(global_idx) - prev
        return record_idx, local_start_idx

    def _sample_global_idx(self, idx):
        if self.sampling_mode == 'indexed':
            return int(idx) % self.total_starts
        return int(torch.randint(self.total_starts, (1,)).item())

    def _sample_record_local(self, idx):
        record_idx = int(idx) % len(self.records)
        starts_count = int(self.records[record_idx]['valid_start_count'])
        local_start_idx = int(torch.randint(starts_count, (1,)).item())
        return record_idx, local_start_idx

    def _sample_start(self, record, local_start_idx):
        starts_mm = self._get_memmap(
            self._start_memmaps,
            record['valid_starts_file'],
            np.int64,
        )
        starts_offset = int(record['valid_starts_offset_values'])
        starts_count = int(record['valid_start_count'])
        starts = starts_mm[starts_offset:starts_offset + starts_count]
        start = int(starts[int(local_start_idx) % starts_count])
        if self.jitter_samples > 0:
            delta = int(torch.randint(
                -self.jitter_samples,
                self.jitter_samples + 1,
                (1,),
            ).item())
            start = max(0, min(start + delta, int(record['num_samples']) - self.window_samples))
        return start

    def _record_signal_view(self, record):
        signal_mm = self._get_memmap(
            self._signal_memmaps,
            record['signal_file'],
            np.float32,
        )
        offset = int(record['signal_offset_values'])
        count = int(record['num_channels']) * int(record['num_samples'])
        return signal_mm[offset:offset + count].reshape(
            int(record['num_channels']),
            int(record['num_samples']),
        )

    def _valid_grid(self, record):
        key = record['record_id']
        cached = self._valid_grid_cache.get(key)
        if cached is None:
            valid_channels = torch.as_tensor(record['valid_channels'], dtype=torch.bool)
            cached = valid_channels[:, None].repeat(1, self.window_seconds)
            self._valid_grid_cache[key] = cached
        return cached

    def _crop_is_valid(self, crop, valid_channels):
        valid = crop[np.asarray(valid_channels, dtype=bool)]
        if valid.size == 0:
            return False
        if not np.isfinite(valid).all():
            return False
        max_abs = float(np.max(np.abs(valid)))
        return self.min_abs_uv < max_abs < self.max_abs_uv

    def __getitem__(self, idx):
        last_error = None
        for attempt in range(max(1, self.max_retries)):
            if self.sampling_mode == 'record_local':
                record_idx, local_start_idx = self._sample_record_local(idx + attempt)
            else:
                global_idx = self._sample_global_idx(idx + attempt)
                record_idx, local_start_idx = self._global_to_record(global_idx)
            record = self.records[record_idx]
            start = self._sample_start(record, local_start_idx)
            signal = self._record_signal_view(record)
            crop = signal[:, start:start + self.window_samples]

            if self.validate_crop and not self._crop_is_valid(crop, record['valid_channels']):
                last_error = (record['record_id'], start)
                continue

            x = np.array(crop.reshape(
                int(record['num_channels']),
                self.window_seconds,
                self.sfreq,
            ), dtype=np.float32, copy=True)
            x = torch.from_numpy(x)
            valid_grid = self._valid_grid(record).clone()
            if self.return_metadata:
                metadata = {
                    'record_id': record['record_id'],
                    'source_path': record['source_path'],
                    'start_sample': int(start),
                    'start_second': float(start) / float(self.sfreq),
                    'shard_id': int(record['shard_id']),
                }
                return x, valid_grid, metadata
            return x, valid_grid

        raise RuntimeError(f'Could not draw a valid crop after retries: {last_error}')

    def close(self):
        self._signal_memmaps.clear()
        self._start_memmaps.clear()
        self._valid_grid_cache.clear()
