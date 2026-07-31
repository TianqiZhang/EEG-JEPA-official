#!/usr/bin/env python3
"""Build a MentalArithmetic/EEGMAT LMDB cache for CBraMod downstream finetuning."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import lmdb
import mne
import numpy as np


SELECTED_CHANNELS = [
    "EEG Fp1", "EEG Fp2", "EEG F3", "EEG F4",
    "EEG F7", "EEG F8", "EEG T3", "EEG T4",
    "EEG C3", "EEG C4", "EEG T5", "EEG T6",
    "EEG P3", "EEG P4", "EEG O1", "EEG O2",
    "EEG Fz", "EEG Cz", "EEG Pz",
]


def subject_split(subject: int) -> str | None:
    if 0 <= subject <= 25:
        return "train"
    if 26 <= subject <= 30:
        return "val"
    if 31 <= subject <= 35:
        return "test"
    return None


def open_lmdb(path: Path, map_size_gb: float):
    path.mkdir(parents=True, exist_ok=True)
    return lmdb.open(str(path), map_size=int(map_size_gb * (1024 ** 3)), subdir=True, max_dbs=1)


def put(txn, keys, split: str, key: str, sample: np.ndarray, label: int):
    payload = {"sample": np.asarray(sample, dtype=np.float32), "label": int(label)}
    txn.put(key.encode(), pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    keys[split].append(key)


def load_windows(path: Path, label: int, args) -> np.ndarray:
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    try:
        raw.pick_channels(SELECTED_CHANNELS, ordered=True)
        raw.filter(float(args.low_freq), float(args.high_freq), verbose="ERROR")
        if float(raw.info["sfreq"]) != float(args.target_sfreq):
            raw.resample(float(args.target_sfreq), verbose="ERROR")
        total_dur = float(raw.times[-1])
        if int(label) == 0:
            raw.crop(tmin=max(0.0, total_dur - float(args.crop_seconds)), tmax=total_dur, include_tmax=True)
        else:
            raw.crop(tmin=0.0, tmax=min(float(args.crop_seconds), total_dur), include_tmax=True)
        events = mne.make_fixed_length_events(
            raw,
            id=1,
            duration=float(args.window_seconds),
            overlap=float(args.overlap_seconds),
        )
        epochs = mne.Epochs(
            raw,
            events=events,
            event_id={"segment": 1},
            tmin=0.0,
            tmax=float(args.window_seconds) - 1.0 / float(raw.info["sfreq"]),
            baseline=None,
            preload=True,
            verbose="ERROR",
        )
        data = epochs.get_data(units="uV").astype(np.float32, copy=False)
    finally:
        raw.close()
    n_times = data.shape[-1]
    if n_times % int(args.patch_size) != 0:
        usable = (n_times // int(args.patch_size)) * int(args.patch_size)
        data = data[..., :usable]
        n_times = usable
    patch_num = n_times // int(args.patch_size)
    return data.reshape(data.shape[0], data.shape[1], patch_num, int(args.patch_size))


def build(args) -> dict:
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists() and not args.overwrite:
        print(f"[build] exists {metadata_path}; use --overwrite to rebuild", flush=True)
        return json.loads(metadata_path.read_text())
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    db = open_lmdb(output_dir, args.map_size_gb)
    keys = {"train": [], "val": [], "test": []}
    class_counts = {split: [0, 0] for split in keys}
    errors = []
    txn = db.begin(write=True)
    writes_since_commit = 0
    try:
        for subject in range(36):
            split = subject_split(subject)
            if split is None:
                continue
            for suffix, label in [("_1", 0), ("_2", 1)]:
                edf_path = data_root / f"Subject{subject:02d}{suffix}.edf"
                if not edf_path.exists():
                    errors.append({"file": str(edf_path), "error": "missing"})
                    print(f"[build/missing] {edf_path}", flush=True)
                    continue
                try:
                    windows = load_windows(edf_path, label, args)
                    for window_idx, sample in enumerate(windows):
                        key = f"Subject{subject:02d}{suffix}-{window_idx:04d}"
                        put(txn, keys, split, key, sample, label)
                        class_counts[split][int(label)] += 1
                        writes_since_commit += 1
                        if writes_since_commit >= int(args.commit_every):
                            txn.commit()
                            txn = db.begin(write=True)
                            writes_since_commit = 0
                    print(
                        f"[build/{split}] {edf_path.name} windows={len(windows)} label={label} "
                        f"counts={{k: len(v) for k, v in keys.items()}}",
                        flush=True,
                    )
                except Exception as exc:
                    errors.append({"file": str(edf_path), "error": repr(exc)})
                    print(f"[build/error] {edf_path}: {exc}", flush=True)
        txn.put(b"__keys__", pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
        txn.commit()
        metadata = {
            "dataset": "MentalArithmetic",
            "protocol": (
                "PhysioNet EEGMAT EDF, selected 19 EEG channels, 0.5-45 Hz, 500 Hz, "
                "last 60s baseline vs first 60s arithmetic, 2s windows with 1s overlap, "
                "subject split 00-25/26-30/31-35"
            ),
            "source": str(data_root),
            "shape": [len(SELECTED_CHANNELS), int(float(args.window_seconds) * float(args.target_sfreq) / int(args.patch_size)), int(args.patch_size)],
            "task": "binary",
            "num_classes": 2,
            "counts": {split: len(values) for split, values in keys.items()},
            "class_counts": class_counts,
            "errors": errors,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata
    finally:
        db.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--map_size_gb", type=float, default=20.0)
    parser.add_argument("--commit_every", type=int, default=1000)
    parser.add_argument("--low_freq", type=float, default=0.5)
    parser.add_argument("--high_freq", type=float, default=45.0)
    parser.add_argument("--target_sfreq", type=float, default=500.0)
    parser.add_argument("--crop_seconds", type=float, default=60.0)
    parser.add_argument("--window_seconds", type=float, default=2.0)
    parser.add_argument("--overlap_seconds", type=float, default=1.0)
    parser.add_argument("--patch_size", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    metadata = build(parse_args())
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
