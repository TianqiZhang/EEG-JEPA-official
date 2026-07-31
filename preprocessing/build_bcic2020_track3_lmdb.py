#!/usr/bin/env python3
"""Build a BCIC2020 Track 3 imagined-speech LMDB cache for CBraMod."""

from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import h5py
import lmdb
import numpy as np
import scipy.io
from scipy.signal import resample


NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def col_to_index(cell_ref: str) -> tuple[int, int]:
    match = re.match(r"([A-Z]+)([0-9]+)", cell_ref)
    if not match:
        raise ValueError(cell_ref)
    col_text, row_text = match.groups()
    col = 0
    for char in col_text:
        col = col * 26 + ord(char) - ord("A") + 1
    return int(row_text) - 1, col - 1


def read_xlsx_cells(path: Path) -> dict[tuple[int, int], str]:
    cells: dict[tuple[int, int], str] = {}
    with ZipFile(path) as zf:
        names = zf.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", NS):
                shared.append("".join(t.text or "" for t in si.findall(".//a:t", NS)))
        sheet_name = next(name for name in names if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"))
        root = ET.fromstring(zf.read(sheet_name))
        for cell in root.findall(".//a:sheetData/a:row/a:c", NS):
            ref = cell.get("r")
            if not ref:
                continue
            value_node = cell.find("a:v", NS)
            value = "" if value_node is None else value_node.text or ""
            if cell.get("t") == "s" and value:
                value = shared[int(value)]
            cells[col_to_index(ref)] = str(value)
    return cells


def read_test_labels(path: Path) -> dict[str, np.ndarray]:
    cells = read_xlsx_cells(path)
    by_sample: dict[str, np.ndarray] = {}
    for (row, col), value in list(cells.items()):
        if not value.startswith("Data_Sample"):
            continue
        labels = []
        label_col = col + 1
        data_row = row + 2
        while True:
            raw = cells.get((data_row, label_col), "")
            if raw == "":
                break
            labels.append(int(float(raw)) - 1)
            data_row += 1
        if labels:
            by_sample[f"{value}.mat"] = np.asarray(labels, dtype=np.int64)
    return by_sample


def load_train_val(path: Path, group: str):
    mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    epo = mat[group]
    x = np.asarray(epo.x, dtype=np.float32).transpose(2, 1, 0)
    y = np.asarray(epo.y)
    labels = np.argmax(y, axis=0).astype(np.int64)
    return x, labels


def load_test(path: Path, labels_by_file: dict[str, np.ndarray]):
    with h5py.File(path, "r") as h5:
        x = np.asarray(h5["epo_test"]["x"], dtype=np.float32)
    labels = labels_by_file[path.name]
    return x, labels


def to_patches(x: np.ndarray, target_samples: int, patch_size: int) -> np.ndarray:
    if x.shape[-1] != target_samples:
        x = resample(x, target_samples, axis=-1).astype(np.float32, copy=False)
    usable = (x.shape[-1] // patch_size) * patch_size
    x = x[..., :usable]
    return x.reshape(x.shape[0], x.shape[1], usable // patch_size, patch_size).astype(np.float32, copy=False)


def open_lmdb(path: Path, map_size_gb: float):
    path.mkdir(parents=True, exist_ok=True)
    return lmdb.open(str(path), map_size=int(map_size_gb * (1024 ** 3)), subdir=True, max_dbs=1)


def put(txn, keys, split: str, key: str, sample: np.ndarray, label: int):
    payload = {"sample": np.asarray(sample, dtype=np.float32), "label": int(label)}
    txn.put(key.encode(), pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    keys[split].append(key)


def build(args) -> dict:
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists() and not args.overwrite:
        print(f"[build] exists {metadata_path}; use --overwrite to rebuild", flush=True)
        return json.loads(metadata_path.read_text())
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)

    train_files = sorted((data_root / "Training set").glob("Data_Sample*.mat"))
    val_files = sorted((data_root / "Validation set").glob("Data_Sample*.mat"))
    test_files = sorted((data_root / "Test set").glob("Data_Sample*.mat"))
    labels_by_file = read_test_labels(data_root / "Test set" / "Track3_Answer Sheet_Test.xlsx")
    if len(train_files) != 15 or len(val_files) != 15 or len(test_files) != 15:
        raise RuntimeError(f"unexpected split counts train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    db = open_lmdb(output_dir, args.map_size_gb)
    keys = {"train": [], "val": [], "test": []}
    class_counts = {split: [0] * 5 for split in keys}
    errors = []
    txn = db.begin(write=True)
    writes_since_commit = 0
    try:
        split_specs = [
            ("train", train_files, "epo_train", None),
            ("val", val_files, "epo_validation", None),
            ("test", test_files, None, labels_by_file),
        ]
        for split, files, group, test_labels in split_specs:
            for mat_path in files:
                try:
                    if split == "test":
                        x, labels = load_test(mat_path, test_labels)
                    else:
                        x, labels = load_train_val(mat_path, group)
                    samples = to_patches(x, int(args.target_samples), int(args.patch_size))
                    if samples.shape[0] != len(labels):
                        raise RuntimeError(f"sample/label mismatch {samples.shape[0]} vs {len(labels)}")
                    for trial_idx, (sample, label) in enumerate(zip(samples, labels)):
                        key = f"{mat_path.stem}-{trial_idx:03d}"
                        put(txn, keys, split, key, sample, int(label))
                        class_counts[split][int(label)] += 1
                        writes_since_commit += 1
                        if writes_since_commit >= int(args.commit_every):
                            txn.commit()
                            txn = db.begin(write=True)
                            writes_since_commit = 0
                    print(f"[build/{split}] {mat_path.name} samples={len(labels)} counts={class_counts[split]}", flush=True)
                except Exception as exc:
                    errors.append({"file": str(mat_path), "error": repr(exc)})
                    print(f"[build/error] {mat_path}: {exc}", flush=True)
        txn.put(b"__keys__", pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
        txn.commit()
        metadata = {
            "dataset": "BCIC2020-3",
            "protocol": (
                "BCI Competition 2020 Track 3 imagined speech, official train/validation/test split, "
                "64 channels, 795 original samples at 256 Hz resampled to 600 samples, 5 classes"
            ),
            "source": str(data_root),
            "shape": [64, int(args.target_samples) // int(args.patch_size), int(args.patch_size)],
            "task": "multiclass",
            "num_classes": 5,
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
    parser.add_argument("--target_samples", type=int, default=600)
    parser.add_argument("--patch_size", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    metadata = build(parse_args())
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
