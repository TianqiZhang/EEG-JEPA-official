import json
import os
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from datasets.record_shard_dataset import EEGRecordShardDataset


def _splitmix64(value):
    value = (int(value) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


def _unit_float(seed):
    return (_splitmix64(seed) >> 11) * (1.0 / (1 << 53))


class EEGRecordShardSourceMixtureDataset(Dataset):
    """Weighted mixture over fixed-channel EEG record-shard datasets."""

    def __init__(
        self,
        config_path,
        window_seconds=30,
        sfreq=200,
        samples_per_epoch=None,
        sampling_mode="indexed",
        jitter_seconds=2.0,
        min_abs_uv=1e-6,
        max_abs_uv=100.0,
        validate_crop=True,
        max_retries=8,
        return_metadata=False,
    ):
        super().__init__()
        self.config_path = Path(config_path)
        config = json.loads(self.config_path.read_text())
        sources = config.get("sources", [])
        if not sources:
            raise ValueError(f"No sources found in mixture config: {self.config_path}")

        self.names = []
        self.datasets = []
        raw_weights = []
        for source in sources:
            raw_path = os.path.expandvars(os.path.expanduser(str(source["path"])))
            path = Path(raw_path)
            if not path.is_absolute():
                path = (self.config_path.parent / path).resolve()
            weight = float(source.get("weight", 1.0))
            if weight <= 0:
                continue
            dataset = EEGRecordShardDataset(
                dataset_dir=path,
                window_seconds=window_seconds,
                sfreq=sfreq,
                max_samples=source.get("max_samples"),
                samples_per_epoch=None,
                sampling_mode=source.get("sampling_mode", sampling_mode),
                jitter_seconds=jitter_seconds,
                min_abs_uv=float(source.get("min_abs_uv", min_abs_uv)),
                max_abs_uv=float(source.get("max_abs_uv", max_abs_uv)),
                validate_crop=validate_crop,
                max_retries=max_retries,
                return_metadata=return_metadata,
            )
            self.names.append(source.get("name", path.name))
            self.datasets.append(dataset)
            raw_weights.append(weight)

        if not self.datasets:
            raise ValueError(f"All sources had non-positive weights in {self.config_path}")
        weights = np.asarray(raw_weights, dtype=np.float64)
        self.weights = weights / weights.sum()
        self.cum_weights = np.cumsum(self.weights)
        if samples_per_epoch is None:
            self.length = int(sum(len(dataset) for dataset in self.datasets))
        else:
            self.length = int(samples_per_epoch)
        if self.length <= 0:
            raise ValueError("Mixture dataset length must be positive")

        self.total_starts = self.length

    def __len__(self):
        return self.length

    def source_summary(self):
        return [
            {
                "name": name,
                "weight": float(weight),
                "records": len(dataset.records),
                "total_starts": int(dataset.total_starts),
                "length": len(dataset),
            }
            for name, weight, dataset in zip(self.names, self.weights, self.datasets)
        ]

    def _source_index(self, idx):
        draw = _unit_float(idx)
        return int(np.searchsorted(self.cum_weights, draw, side="right"))

    def _local_index(self, idx, source_idx):
        dataset = self.datasets[source_idx]
        hashed = _splitmix64((int(idx) + 1) * 0xD1B54A32D192ED03 + source_idx)
        return int(hashed % len(dataset))

    def __getitem__(self, idx):
        source_idx = self._source_index(idx)
        local_idx = self._local_index(idx, source_idx)
        return self.datasets[source_idx][local_idx]

    def close(self):
        for dataset in self.datasets:
            dataset.close()
