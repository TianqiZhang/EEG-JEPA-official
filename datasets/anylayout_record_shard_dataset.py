import re
from pathlib import Path

import torch

from datasets.record_shard_dataset import EEGRecordShardDataset


GEOM_DIM = 16
UNK_LABEL_ID = 0
UNK_TYPE_ID = 0
UNK_REF_ID = 0
UNK_COORD_SOURCE_ID = 0

CHANNEL_TYPE_TO_ID = {
    "unknown": 0,
    "scalp_referential": 1,
    "average_reference": 2,
    "linked_ears_reference": 3,
    "bipolar": 4,
    "psg_derivation": 5,
    "high_density_unknown_ref": 6,
}

REFERENCE_TO_ID = {
    "unknown": 0,
    "average": 1,
    "linked_ears": 2,
    "a1": 3,
    "a2": 4,
    "m1": 5,
    "m2": 6,
    "cz": 7,
    "fcz": 8,
    "common": 9,
}

COORD_SOURCE_TO_ID = {
    "unknown": 0,
    "standard_1020": 1,
    "standard_1010": 2,
    "measured": 3,
    "inferred": 4,
}

STANDARD_LABELS = [
    "FP1", "FP2", "FPZ", "AF3", "AF4", "AF7", "AF8",
    "F7", "F3", "FZ", "F4", "F8", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
    "T3", "T4", "T5", "T6", "T7", "T8",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "P7", "P3", "PZ", "P4", "P8", "PO7", "PO3", "POZ", "PO4", "PO8",
    "O1", "OZ", "O2", "A1", "A2", "M1", "M2",
]
LABEL_TO_ID = {name: i + 1 for i, name in enumerate(STANDARD_LABELS)}

# Coarse normalized 10-20/10-10 coordinates. These are deliberately simple:
# the first any-layout run needs stable semantics, not millimeter precision.
COORDS = {
    "FP1": (-0.35, 0.95, 0.15), "FP2": (0.35, 0.95, 0.15), "FPZ": (0.0, 1.0, 0.16),
    "AF7": (-0.62, 0.78, 0.18), "AF3": (-0.32, 0.78, 0.36), "AF4": (0.32, 0.78, 0.36), "AF8": (0.62, 0.78, 0.18),
    "F7": (-0.82, 0.48, 0.20), "F3": (-0.45, 0.48, 0.55), "FZ": (0.0, 0.52, 0.66), "F4": (0.45, 0.48, 0.55), "F8": (0.82, 0.48, 0.20),
    "FC5": (-0.68, 0.22, 0.38), "FC3": (-0.42, 0.24, 0.68), "FC1": (-0.18, 0.26, 0.78), "FCZ": (0.0, 0.27, 0.82), "FC2": (0.18, 0.26, 0.78), "FC4": (0.42, 0.24, 0.68), "FC6": (0.68, 0.22, 0.38),
    "T3": (-1.0, 0.0, 0.05), "T4": (1.0, 0.0, 0.05), "T7": (-1.0, 0.0, 0.05), "T8": (1.0, 0.0, 0.05),
    "C5": (-0.72, 0.0, 0.45), "C3": (-0.48, 0.0, 0.78), "C1": (-0.22, 0.0, 0.90), "CZ": (0.0, 0.0, 1.0), "C2": (0.22, 0.0, 0.90), "C4": (0.48, 0.0, 0.78), "C6": (0.72, 0.0, 0.45),
    "CP5": (-0.68, -0.22, 0.38), "CP3": (-0.42, -0.24, 0.68), "CP1": (-0.18, -0.26, 0.78), "CPZ": (0.0, -0.27, 0.82), "CP2": (0.18, -0.26, 0.78), "CP4": (0.42, -0.24, 0.68), "CP6": (0.68, -0.22, 0.38),
    "T5": (-0.82, -0.48, 0.20), "T6": (0.82, -0.48, 0.20), "P7": (-0.82, -0.48, 0.20), "P8": (0.82, -0.48, 0.20),
    "P3": (-0.45, -0.52, 0.55), "PZ": (0.0, -0.55, 0.66), "P4": (0.45, -0.52, 0.55),
    "PO7": (-0.62, -0.78, 0.18), "PO3": (-0.32, -0.78, 0.36), "POZ": (0.0, -0.82, 0.42), "PO4": (0.32, -0.78, 0.36), "PO8": (0.62, -0.78, 0.18),
    "O1": (-0.35, -0.95, 0.15), "OZ": (0.0, -1.0, 0.16), "O2": (0.35, -0.95, 0.15),
    "A1": (-0.90, -0.18, -0.18), "A2": (0.90, -0.18, -0.18), "M1": (-0.90, -0.18, -0.18), "M2": (0.90, -0.18, -0.18),
}


def normalize_label(label):
    label = str(label).upper().strip()
    label = label.replace("EEG", "").replace("-REF", "").replace("-LE", "")
    label = label.replace(" ", "").replace("_", "")
    aliases = {
        "FP1": "FP1", "FP2": "FP2", "FPZ": "FPZ",
        "T3": "T3", "T4": "T4", "T5": "T5", "T6": "T6",
        "T7": "T7", "T8": "T8", "M1": "M1", "M2": "M2",
        "A1": "A1", "A2": "A2",
    }
    return aliases.get(label, label)


def split_derivation(name):
    name = str(name).strip()
    parts = re.split(r"\s*-\s*", name)
    if len(parts) >= 2:
        return normalize_label(parts[0]), normalize_label(parts[1])
    return normalize_label(name), None


def xyz_for(label):
    label = normalize_label(label)
    if label in COORDS:
        return torch.tensor(COORDS[label], dtype=torch.float32), 1.0, "standard_1020"
    return torch.zeros(3, dtype=torch.float32), 0.0, "unknown"


def reference_from_record(record):
    montage = str(record.get("montage", "")).lower()
    if "tcp_le" in montage or montage == "02_tcp_le":
        return "linked_ears"
    if "tcp_ar" in montage:
        return "average"
    return "unknown"


def channel_type_from(name, cathode, reference):
    if cathode is not None:
        if cathode in {"M1", "M2", "A1", "A2"}:
            return "psg_derivation" if name.upper().endswith(("M1", "M2")) else "bipolar"
        return "bipolar"
    if reference == "average":
        return "average_reference"
    if reference == "linked_ears":
        return "linked_ears_reference"
    return "scalp_referential"


class AnyLayoutRecordShardDataset(EEGRecordShardDataset):
    """Record-shard dataset that also returns derivation-aware channel metadata."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._channel_meta_cache = {}

    def __getstate__(self):
        state = super().__getstate__()
        state["_channel_meta_cache"] = {}
        return state

    def _channel_names(self, record):
        names = record.get("channel_names")
        if names:
            return names
        names = record.get("canonical_channels")
        if names:
            return names
        return [f"CH{i:03d}" for i in range(int(record["num_channels"]))]

    def _channel_metadata(self, record):
        key = record["record_id"]
        cached = self._channel_meta_cache.get(key)
        if cached is not None:
            return cached

        channel_names = self._channel_names(record)
        reference = reference_from_record(record)
        channel_positions = record.get("channel_positions") or []
        has_channel_positions = record.get("has_channel_positions") or []
        features = []
        label_ids = []
        type_ids = []
        ref_ids = []
        coord_source_ids = []
        valid_channels = record.get("valid_channels", [True] * len(channel_names))

        for name, is_valid in zip(channel_names, valid_channels):
            anode_label, cathode_label = split_derivation(name)
            idx = len(features)
            measured_ok = (
                idx < len(channel_positions)
                and idx < len(has_channel_positions)
                and bool(has_channel_positions[idx])
            )
            if measured_ok:
                anode_xyz = torch.tensor(channel_positions[idx], dtype=torch.float32)
                if not torch.isfinite(anode_xyz).all():
                    anode_xyz, anode_conf, anode_source = xyz_for(anode_label)
                    measured_ok = False
                else:
                    anode_conf = 1.0
                    anode_source = "measured"
            else:
                anode_xyz, anode_conf, anode_source = xyz_for(anode_label)
            if cathode_label is None:
                cathode_xyz = torch.zeros(3, dtype=torch.float32)
                cathode_conf = 0.0
                source = anode_source
                has_cathode = 0.0
                direction = torch.zeros(3, dtype=torch.float32)
                midpoint = anode_xyz
            else:
                cathode_xyz, cathode_conf, cathode_source = xyz_for(cathode_label)
                source = anode_source if anode_conf >= cathode_conf else cathode_source
                has_cathode = float(cathode_conf > 0.0)
                direction = anode_xyz - cathode_xyz
                midpoint = 0.5 * (anode_xyz + cathode_xyz) if has_cathode else anode_xyz
            length = torch.norm(direction).view(1)
            coord_conf = torch.tensor([(anode_conf + cathode_conf) * 0.5 if cathode_label else anode_conf])
            reserved = torch.tensor([1.0 if is_valid else 0.0])
            geom = torch.cat([
                anode_xyz,
                cathode_xyz,
                midpoint,
                direction,
                length,
                torch.tensor([has_cathode]),
                coord_conf,
                reserved,
            ])
            assert geom.numel() == GEOM_DIM
            channel_type = channel_type_from(str(name), cathode_label, reference)
            features.append(geom)
            label_ids.append(LABEL_TO_ID.get(anode_label, UNK_LABEL_ID))
            type_ids.append(CHANNEL_TYPE_TO_ID.get(channel_type, UNK_TYPE_ID))
            ref_ids.append(REFERENCE_TO_ID.get(reference, UNK_REF_ID))
            coord_source_ids.append(COORD_SOURCE_TO_ID.get(source, UNK_COORD_SOURCE_ID))

        cached = {
            "channel_features": torch.stack(features).float(),
            "label_ids": torch.tensor(label_ids, dtype=torch.long),
            "channel_type_ids": torch.tensor(type_ids, dtype=torch.long),
            "reference_ids": torch.tensor(ref_ids, dtype=torch.long),
            "coord_source_ids": torch.tensor(coord_source_ids, dtype=torch.long),
        }
        self._channel_meta_cache[key] = cached
        return cached

    def __getitem__(self, idx):
        # Duplicate a compact copy of the parent __getitem__ loop so the crop and
        # channel metadata are guaranteed to refer to the same record.
        last_error = None
        for attempt in range(max(1, self.max_retries)):
            if self.sampling_mode == "record_local":
                record_idx, local_start_idx = self._sample_record_local(idx + attempt)
            else:
                global_idx = self._sample_global_idx(idx + attempt)
                record_idx, local_start_idx = self._global_to_record(global_idx)
            record = self.records[record_idx]
            start = self._sample_start(record, local_start_idx)
            signal = self._record_signal_view(record)
            crop = signal[:, start:start + self.window_samples]
            if self.validate_crop and not self._crop_is_valid(crop, record["valid_channels"]):
                last_error = (record["record_id"], start)
                continue
            x = torch.from_numpy(crop.reshape(
                int(record["num_channels"]),
                self.window_seconds,
                self.sfreq,
            ).astype("float32", copy=True))
            valid_grid = self._valid_grid(record).clone()
            if self.return_metadata:
                metadata = {
                    "record_id": record["record_id"],
                    "source_path": record["source_path"],
                    "start_sample": int(start),
                    "start_second": float(start) / float(self.sfreq),
                    "shard_id": int(record["shard_id"]),
                }
                return x, valid_grid, self._channel_metadata(record), metadata
            return x, valid_grid, self._channel_metadata(record)
        raise RuntimeError(f"Could not draw a valid crop after retries: {last_error}")

    def close(self):
        super().close()
        self._channel_meta_cache.clear()
