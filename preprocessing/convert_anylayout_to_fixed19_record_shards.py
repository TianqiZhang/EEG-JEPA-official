#!/usr/bin/env python3
"""Project any-layout record shards into fixed 19-channel record shards.

This is a storage-light bridge for fixed CBraMod pretraining. It reuses already
preprocessed any-layout shards, maps their channels onto the canonical TUH
19-channel order, and writes the same record-shard format consumed by
EEGRecordShardDataset.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.anylayout_record_shard_dataset import COORDS
from preprocessing.preprocess_tuh_eeg_record_shards import (
    CANONICAL_CHANNELS,
    ShardWriter,
    compute_valid_starts,
)


FIXED_INDEX = {name: idx for idx, name in enumerate(CANONICAL_CHANNELS)}
ALIASES = {
    "T7": "T3",
    "T8": "T4",
    "P7": "T5",
    "P8": "T6",
}
REFERENCE_SUFFIXES = (
    "-REF",
    "-LE",
    "-AR",
    "-AVG",
    "-AVERAGE",
    "-A1",
    "-A2",
    "-M1",
    "-M2",
)


def read_manifest(dataset_dir: Path):
    manifest = dataset_dir / "manifest.jsonl"
    if not manifest.exists():
        raise RuntimeError(f"Missing manifest: {manifest}")
    with manifest.open("r") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def normalize_single_label(name: str) -> str | None:
    value = str(name).upper().strip()
    value = re.sub(r"^EEG\s+", "", value)
    value = value.replace("_", "-")
    value = re.sub(r"\s+", "", value)
    for suffix in REFERENCE_SUFFIXES:
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    if "-" in value:
        return None
    value = re.sub(r"[^A-Z0-9]", "", value)
    value = ALIASES.get(value, value)
    if value in FIXED_INDEX:
        return value
    return None


def channel_names(record: dict) -> list[str]:
    names = record.get("canonical_channels") or record.get("channel_names")
    if names:
        return list(names)
    return [f"CH{i:03d}" for i in range(int(record["num_channels"]))]


def position_array(record: dict) -> tuple[np.ndarray | None, np.ndarray]:
    positions = record.get("channel_positions") or []
    has_positions = record.get("has_channel_positions") or []
    if not positions or not has_positions:
        return None, np.zeros(int(record["num_channels"]), dtype=bool)
    pos = np.asarray(positions, dtype=np.float32)
    has = np.asarray(has_positions, dtype=bool)
    if pos.ndim != 2 or pos.shape[0] != int(record["num_channels"]) or pos.shape[1] != 3:
        return None, np.zeros(int(record["num_channels"]), dtype=bool)
    finite = np.isfinite(pos).all(axis=1)
    nonzero = np.linalg.norm(pos, axis=1) > 1e-6
    return pos, has & finite & nonzero


def map_channels(record: dict, min_valid_channels: int, coord_distance_max: float) -> tuple[dict[int, int], Counter]:
    stats = Counter()
    names = channel_names(record)
    valid = np.asarray(record.get("valid_channels", [True] * int(record["num_channels"])), dtype=bool)
    out_to_src: dict[int, int] = {}
    used_src: set[int] = set()

    for src_idx, name in enumerate(names):
        if src_idx >= valid.shape[0] or not bool(valid[src_idx]):
            continue
        fixed_name = normalize_single_label(name)
        if fixed_name is None:
            continue
        out_idx = FIXED_INDEX[fixed_name]
        if out_idx not in out_to_src:
            out_to_src[out_idx] = src_idx
            used_src.add(src_idx)
            stats["mapped_by_name"] += 1

    pos, has_pos = position_array(record)
    if pos is not None:
        candidates: list[tuple[float, int, int]] = []
        for out_name, out_idx in FIXED_INDEX.items():
            if out_idx in out_to_src or out_name not in COORDS:
                continue
            target = np.asarray(COORDS[out_name], dtype=np.float32)
            for src_idx in np.nonzero(valid & has_pos)[0]:
                if int(src_idx) in used_src:
                    continue
                dist = float(np.linalg.norm(pos[int(src_idx)] - target))
                if dist <= coord_distance_max:
                    candidates.append((dist, out_idx, int(src_idx)))
        for dist, out_idx, src_idx in sorted(candidates):
            if out_idx in out_to_src or src_idx in used_src:
                continue
            out_to_src[out_idx] = src_idx
            used_src.add(src_idx)
            stats["mapped_by_coord"] += 1
            stats[f"coord_dist_le_{int(np.ceil(dist * 10)) / 10:.1f}"] += 1

    if len(out_to_src) < min_valid_channels:
        stats["skip_too_few_fixed_channels"] += 1
    return out_to_src, stats


def get_memmap(cache: dict[str, np.memmap], dataset_dir: Path, rel_path: str, dtype):
    rel_path = str(rel_path)
    mm = cache.get(rel_path)
    if mm is None:
        mm = np.memmap(dataset_dir / rel_path, dtype=dtype, mode="r")
        cache[rel_path] = mm
    return mm


def record_signal(cache: dict[str, np.memmap], dataset_dir: Path, record: dict) -> np.ndarray:
    mm = get_memmap(cache, dataset_dir, record["signal_file"], np.float32)
    offset = int(record["signal_offset_values"])
    count = int(record["num_channels"]) * int(record["num_samples"])
    return mm[offset: offset + count].reshape(int(record["num_channels"]), int(record["num_samples"]))


def input_valid_starts(cache: dict[str, np.memmap], dataset_dir: Path, record: dict) -> np.ndarray:
    mm = get_memmap(cache, dataset_dir, record["valid_starts_file"], np.int64)
    offset = int(record["valid_starts_offset_values"])
    count = int(record["valid_start_count"])
    return np.asarray(mm[offset: offset + count], dtype=np.int64)


def convert_one_record(record: dict, dataset_dir: Path, memmaps: dict[str, np.memmap], args) -> tuple[dict | None, Counter]:
    stats = Counter()
    out_to_src, map_stats = map_channels(record, args.min_valid_channels, args.coord_distance_max)
    stats.update(map_stats)
    if len(out_to_src) < args.min_valid_channels:
        return None, stats

    signal = record_signal(memmaps, dataset_dir, record)
    num_samples = int(record["num_samples"])
    fixed = np.zeros((len(CANONICAL_CHANNELS), num_samples), dtype=np.float32)
    valid_channels = np.zeros(len(CANONICAL_CHANNELS), dtype=bool)
    for out_idx, src_idx in out_to_src.items():
        fixed[out_idx] = signal[src_idx]
        valid_channels[out_idx] = True

    if args.valid_starts_mode == "reuse":
        valid_starts = input_valid_starts(memmaps, dataset_dir, record)
    else:
        valid_starts, qc_stats = compute_valid_starts(
            fixed,
            valid_channels,
            window_samples=int(args.window_seconds * args.sfreq),
            stride_samples=int(args.quality_stride_seconds * args.sfreq),
            min_abs_uv=args.min_abs_uv,
            max_abs_uv=args.max_abs_uv,
        )
        stats.update(qc_stats)

    if valid_starts.size <= 0:
        stats["skip_no_valid_starts"] += 1
        return None, stats

    out = {
        "record_id": f"{args.source_name}_{record.get('record_id', 'record')}",
        "source_record_id": record.get("record_id"),
        "source_dataset": args.source_name,
        "source_path": record.get("source_path", record.get("record_id", "")),
        "num_channels": len(CANONICAL_CHANNELS),
        "num_samples": num_samples,
        "sfreq": args.sfreq,
        "canonical_channels": list(CANONICAL_CHANNELS),
        "channel_names": list(CANONICAL_CHANNELS),
        "valid_channels": valid_channels.tolist(),
        "fixed19_source_channel_indices": {CANONICAL_CHANNELS[k]: int(v) for k, v in sorted(out_to_src.items())},
        "fixed19_source_channel_count": int(valid_channels.sum()),
        "signal": fixed,
        "valid_starts": valid_starts,
    }
    stats["accepted_records"] += 1
    stats["accepted_valid_starts"] += int(valid_starts.size)
    stats[f"accepted_source:{args.source_name}"] += 1
    stats[f"accepted_fixed_channels:{int(valid_channels.sum())}"] += 1
    return out, stats


def build_argparser():
    parser = argparse.ArgumentParser(description="Convert any-layout shards to fixed 19-channel shards")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--source_name", required=True)
    parser.add_argument("--max_shard_gb", type=float, default=2.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--sfreq", type=int, default=200)
    parser.add_argument("--window_seconds", type=int, default=30)
    parser.add_argument("--quality_stride_seconds", type=int, default=5)
    parser.add_argument("--min_valid_channels", type=int, default=8)
    parser.add_argument("--coord_distance_max", type=float, default=0.55)
    parser.add_argument("--valid_starts_mode", choices=["recompute", "reuse"], default="recompute")
    parser.add_argument("--min_abs_uv", type=float, default=1e-6)
    parser.add_argument("--max_abs_uv", type=float, default=500.0)
    parser.add_argument("--progress_every", type=int, default=100)
    return parser


def main():
    args = build_argparser().parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    writer = ShardWriter(
        output_dir=output_dir,
        max_shard_bytes=int(args.max_shard_gb * 1024 ** 3),
        resume=args.resume,
    )
    aggregate = Counter()
    memmaps: dict[str, np.memmap] = {}
    processed = 0
    try:
        for record in read_manifest(input_dir):
            if args.max_records is not None and processed >= args.max_records:
                break
            processed += 1
            out, stats = convert_one_record(record, input_dir, memmaps, args)
            aggregate.update(stats)
            if out is not None:
                writer.write_record(out)
            if args.progress_every > 0 and processed % args.progress_every == 0:
                print(
                    json.dumps(
                        {
                            "source": args.source_name,
                            "processed": processed,
                            "accepted_records": aggregate.get("accepted_records", 0),
                            "accepted_valid_starts": aggregate.get("accepted_valid_starts", 0),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        writer.close()
        memmaps.clear()

    metadata = {
        "format": "fixed19_record_shards_from_anylayout_v1",
        "input_dir": str(input_dir),
        "source_name": args.source_name,
        "canonical_channels": list(CANONICAL_CHANNELS),
        "sfreq": args.sfreq,
        "window_seconds": args.window_seconds,
        "quality_stride_seconds": args.quality_stride_seconds,
        "valid_starts_mode": args.valid_starts_mode,
        "processed_records": processed,
        "stats": dict(aggregate),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    (output_dir / "_logs" / "convert_stats.json").write_text(json.dumps(dict(aggregate), indent=2, sort_keys=True))
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
