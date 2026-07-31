#!/usr/bin/env python3
"""Preprocess heterogeneous EEG corpora into any-layout record shards.

The output format intentionally matches the continuous record-shard reader used
by any-layout JEPA pretraining: every accepted recording is stored as one
float32 [C, T] signal plus a compact list of valid sliding-window starts. Unlike
the first TUH preprocessor, this script keeps the native EEG channel set and
only pads dynamically inside the training collator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import mne
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.preprocess_tuh_eeg_record_shards import ShardWriter


EEG_EXTENSIONS = (".edf", ".bdf", ".vhdr", ".set")
NON_EEG_NAME_RE = re.compile(
    r"(EOG|EMG|ECG|EKG|CHIN|RESP|SAO2|SPO2|PLETH|AIRFLOW|SNORE|"
    r"ABDOM|THOR|CHEST|ORAL|NASAL|POSITION|BODY|TEMP|PULSE|TRIG|"
    r"STATUS|MARK|ANNOT|PHOTIC|DC|AUX|MISC)",
    re.IGNORECASE,
)


class TooFewChannels(RuntimeError):
    pass


def make_record_id(file_path: str, dataset_name: str) -> str:
    path = Path(file_path)
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    return f"{dataset_name}_{path.stem}_{digest}"


def discover_files(input_root: str, extensions: tuple[str, ...]) -> list[str]:
    root = Path(input_root)
    files: list[str] = []
    for ext in extensions:
        files.extend(str(path) for path in root.rglob(f"*{ext}"))
    return sorted(files)


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fp:
        return list(csv.DictReader(fp, delimiter="\t"))


def sidecar_stem(path: Path) -> str:
    name = path.name
    for suffix in ("_eeg.vhdr", "_eeg.set", ".vhdr", ".set", ".edf", ".bdf"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def find_sidecar(path: Path, suffix: str) -> Path | None:
    stem = sidecar_stem(path)
    candidates = [
        path.with_name(stem + suffix),
        path.with_name(path.stem + suffix),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(path.parent.glob(f"*{suffix}"))
    return matches[0] if matches else None


def normalize_channel_name(name: str) -> str:
    value = str(name).strip()
    value = re.sub(r"^EEG\s+", "", value, flags=re.IGNORECASE)
    value = value.replace("_", "-")
    value = re.sub(r"\s+", "", value)
    return value.upper()


def is_probably_eeg(name: str, ch_type: str) -> bool:
    if NON_EEG_NAME_RE.search(str(name)):
        return False
    if ch_type in {"eeg", "seeg", "ecog"}:
        return True
    upper = str(name).upper()
    return upper.startswith("EEG ") or bool(re.search(r"(FP|AF|F|FC|C|CP|P|PO|O|T|CZ|PZ|FZ)", upper))


def parse_channels_sidecar(path: Path) -> dict[str, dict[str, str]]:
    rows = read_tsv(path)
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        name = row.get("name") or row.get("channel") or row.get("label")
        if name:
            out[normalize_channel_name(name)] = row
    return out


def parse_electrodes_sidecar(path: Path) -> dict[str, tuple[float, float, float]]:
    rows = read_tsv(path)
    coords: dict[str, tuple[float, float, float]] = {}
    for row in rows:
        name = row.get("name") or row.get("label") or row.get("channel")
        if not name:
            continue
        values = []
        for key in ("x", "y", "z"):
            try:
                values.append(float(row.get(key, "nan")))
            except ValueError:
                values.append(float("nan"))
        if all(math.isfinite(v) for v in values):
            coords[normalize_channel_name(name)] = tuple(values)  # type: ignore[arg-type]
    return normalize_positions(coords)


def normalize_positions(
    coords: dict[str, tuple[float, float, float]]
) -> dict[str, tuple[float, float, float]]:
    if not coords:
        return {}
    names = list(coords)
    arr = np.asarray([coords[name] for name in names], dtype=np.float32)
    finite = np.isfinite(arr).all(axis=1)
    if not finite.any():
        return {}
    center = np.nanmean(arr[finite], axis=0, keepdims=True)
    arr = arr - center
    scale = float(np.nanmax(np.linalg.norm(arr[finite], axis=1)))
    if not math.isfinite(scale) or scale <= 0:
        scale = 1.0
    arr = arr / scale
    return {name: tuple(float(v) for v in row) for name, row in zip(names, arr)}


def read_raw_auto(path: Path):
    suffix = path.suffix.lower()
    if suffix in {".edf", ".bdf"}:
        return mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(path, preload=False, verbose="ERROR")
    if suffix == ".set":
        return mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
    raise ValueError(f"Unsupported EEG extension: {path}")


def pick_eeg_channels(raw, channels_tsv: Path | None) -> list[int]:
    sidecar = parse_channels_sidecar(channels_tsv) if channels_tsv else {}
    types = raw.get_channel_types()
    picks: list[int] = []
    seen: set[str] = set()
    for idx, (name, ch_type) in enumerate(zip(raw.ch_names, types)):
        norm = normalize_channel_name(name)
        row = sidecar.get(norm, {})
        row_type = str(row.get("type", "")).lower()
        status = str(row.get("status", "")).lower()
        if status == "bad":
            continue
        if row_type and row_type not in {"eeg", "ecog", "seeg"}:
            continue
        if not row_type and not is_probably_eeg(name, ch_type):
            continue
        if norm in seen:
            continue
        seen.add(norm)
        picks.append(idx)
    return picks


def robust_channel_mask(data_uv: np.ndarray, args) -> np.ndarray:
    finite_ratio = np.isfinite(data_uv).mean(axis=1)
    clean = np.nan_to_num(data_uv, nan=0.0, posinf=0.0, neginf=0.0)
    abs_p99 = np.percentile(np.abs(clean), 99.0, axis=1)
    abs_max = np.max(np.abs(clean), axis=1)
    return (
        (finite_ratio >= args.channel_min_finite_ratio)
        & (abs_p99 > args.min_abs_uv)
        & (abs_max < args.channel_max_abs_uv)
    )


def compute_valid_starts_anylayout(
    data_uv: np.ndarray,
    valid_channels: np.ndarray,
    window_samples: int,
    stride_samples: int,
    args,
) -> tuple[np.ndarray, Counter]:
    stats = Counter()
    if data_uv.shape[1] < window_samples:
        return np.empty(0, dtype=np.int64), Counter({"skip_too_short": 1})
    good = data_uv[valid_channels]
    if good.shape[0] < args.min_valid_channels:
        return np.empty(0, dtype=np.int64), Counter({"skip_too_few_channels": 1})

    n_chunks = data_uv.shape[1] // stride_samples
    usable = n_chunks * stride_samples
    n_window_chunks = window_samples // stride_samples
    if n_chunks < n_window_chunks:
        return np.empty(0, dtype=np.int64), Counter({"skip_too_short": 1})
    chunked = good[:, :usable].reshape(good.shape[0], n_chunks, stride_samples)
    finite_by_channel = np.isfinite(chunked).all(axis=2)
    clean = np.nan_to_num(chunked, nan=0.0, posinf=0.0, neginf=0.0)
    max_by_channel = np.max(np.abs(clean), axis=2)
    active_by_channel = max_by_channel > args.min_abs_uv
    not_extreme_by_channel = max_by_channel < args.max_abs_uv
    ok_by_channel = finite_by_channel & active_by_channel & not_extreme_by_channel

    windows = np.lib.stride_tricks.sliding_window_view(ok_by_channel.astype(np.uint8), n_window_chunks, axis=1)
    # windows: [channels, candidate_windows, n_window_chunks]
    ok_counts = windows.min(axis=2).sum(axis=0)
    min_count = max(args.min_valid_channels, int(math.ceil(good.shape[0] * args.min_window_valid_channel_fraction)))
    valid = ok_counts >= min_count

    stats["candidate_windows"] = int(valid.shape[0])
    stats["valid_windows"] = int(valid.sum())
    stats["reject_window_too_few_clean_channels"] = int((~valid).sum())
    starts = np.nonzero(valid)[0].astype(np.int64) * int(stride_samples)
    return starts, stats


def process_one_file(args_tuple):
    file_path, args = args_tuple
    path = Path(file_path)
    stats = Counter()
    try:
        raw = read_raw_auto(path)
    except Exception as exc:
        stats[f"error_open:{type(exc).__name__}"] += 1
        return None, stats

    try:
        channels_tsv = find_sidecar(path, "_channels.tsv")
        electrodes_tsv = find_sidecar(path, "_electrodes.tsv")
        picks = pick_eeg_channels(raw, channels_tsv)
        if len(picks) < args.min_valid_channels:
            raise TooFewChannels()
        raw.pick(picks)
        channel_names = [normalize_channel_name(name) for name in raw.ch_names]

        raw.load_data(verbose="ERROR")
        raw.resample(args.sfreq, npad="auto", verbose="ERROR")
        h_freq = min(float(args.h_freq), float(args.sfreq) / 2.0 - 1.0)
        if args.l_freq > 0 or h_freq > 0:
            raw.filter(
                l_freq=float(args.l_freq) if args.l_freq > 0 else None,
                h_freq=h_freq if h_freq > 0 else None,
                verbose="ERROR",
            )
        if args.notch_freq > 0 and args.notch_freq < float(args.sfreq) / 2.0:
            raw.notch_filter(freqs=[float(args.notch_freq)], verbose="ERROR")
        data = raw.get_data(units="uV").astype(np.float32, copy=False)
    except TooFewChannels:
        raw.close()
        stats["skip_too_few_channels"] += 1
        return None, stats
    except Exception as exc:
        raw.close()
        stats[f"error_read_or_filter:{type(exc).__name__}"] += 1
        return None, stats
    finally:
        try:
            raw.close()
        except Exception:
            pass

    valid_channels = robust_channel_mask(data, args)
    if int(valid_channels.sum()) < args.min_valid_channels:
        stats["skip_too_few_clean_channels"] += 1
        return None, stats

    trim = int(round(float(args.trim_seconds) * args.sfreq))
    window_samples = int(args.window_seconds * args.sfreq)
    if trim > 0 and data.shape[1] >= window_samples + 2 * trim:
        data = data[:, trim:-trim]

    valid_starts, qc_stats = compute_valid_starts_anylayout(
        data,
        valid_channels,
        window_samples=window_samples,
        stride_samples=int(args.quality_stride_seconds * args.sfreq),
        args=args,
    )
    stats.update(qc_stats)
    if valid_starts.size == 0:
        stats["skip_no_valid_windows"] += 1
        return None, stats

    channel_positions = {}
    if electrodes_tsv:
        channel_positions = parse_electrodes_sidecar(electrodes_tsv)
    positions = []
    has_position = []
    for name in channel_names:
        pos = channel_positions.get(normalize_channel_name(name))
        if pos is None:
            positions.append([0.0, 0.0, 0.0])
            has_position.append(False)
        else:
            positions.append(list(pos))
            has_position.append(True)

    record = {
        "record_id": make_record_id(file_path, args.dataset_name),
        "source_path": file_path,
        "source_dataset": args.dataset_name,
        "source_bucket": args.source_bucket,
        "montage": args.montage,
        "sfreq": args.sfreq,
        "num_channels": int(data.shape[0]),
        "num_samples": int(data.shape[1]),
        "window_seconds": args.window_seconds,
        "quality_stride_seconds": args.quality_stride_seconds,
        "channel_names": channel_names,
        "valid_channels": valid_channels.astype(bool).tolist(),
        "channel_positions": positions,
        "has_channel_positions": has_position,
        "coord_source": "measured" if any(has_position) else "unknown",
        "valid_start_count": int(valid_starts.size),
        "signal": data.astype(np.float32, copy=False),
        "valid_starts": valid_starts,
    }
    stats["accepted_records"] += 1
    stats[f"accepted_dataset:{args.dataset_name}"] += 1
    stats["accepted_valid_starts"] += int(valid_starts.size)
    stats["accepted_channels"] += int(valid_channels.sum())
    return record, stats


def write_record_shards(file_paths: list[str], args) -> dict:
    writer = ShardWriter(
        output_dir=args.output_dir,
        max_shard_bytes=args.max_shard_gb * 1024**3,
        resume=args.resume,
    )
    aggregate = Counter()
    metas = []
    if args.resume and writer.existing_sources and args.skip_existing_files:
        before = len(file_paths)
        file_paths = [path for path in file_paths if path not in writer.existing_sources]
        aggregate["skipped_existing_files"] = before - len(file_paths)
        print(f"Skipping {aggregate['skipped_existing_files']} existing files.")

    tasks = [(path, args) for path in file_paths]
    pool = None
    completed = False
    try:
        if args.num_workers > 1:
            pool = Pool(processes=args.num_workers, maxtasksperchild=args.maxtasksperchild)
            iterator = pool.imap_unordered(process_one_file, tasks, chunksize=args.chunksize)
        else:
            iterator = map(process_one_file, tasks)
        for record, stats in tqdm(iterator, total=len(tasks), mininterval=10):
            aggregate.update(stats)
            if record is None:
                continue
            meta = writer.write_record(record)
            if meta is not None:
                metas.append(meta)
        completed = True
    finally:
        if pool is not None:
            if completed:
                pool.close()
            else:
                pool.terminate()
            pool.join()
        writer.close()

    metadata = {
        "format": "anylayout_record_shards_v1",
        "dataset_name": args.dataset_name,
        "source_bucket": args.source_bucket,
        "input_root": args.input_root,
        "sfreq": args.sfreq,
        "window_seconds": args.window_seconds,
        "quality_stride_seconds": args.quality_stride_seconds,
        "num_records_added": len(metas),
        "stats": dict(aggregate),
    }
    output_dir = Path(args.output_dir)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    (output_dir / "_logs").mkdir(exist_ok=True)
    (output_dir / "_logs" / "preprocess_stats.json").write_text(
        json.dumps(dict(aggregate), indent=2, sort_keys=True)
    )
    return metadata


def build_argparser():
    parser = argparse.ArgumentParser(description="Preprocess arbitrary-layout EEG files into record shards")
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--source_bucket", default="unknown")
    parser.add_argument("--input_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--file_list", type=str, default=None)
    parser.add_argument("--extensions", default=",".join(EEG_EXTENSIONS))
    parser.add_argument("--exclude_path_regex", action="append", default=[])
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--maxtasksperchild", type=int, default=2)
    parser.add_argument("--chunksize", type=int, default=1)
    parser.add_argument("--max_shard_gb", type=float, default=2.0)
    parser.add_argument("--window_seconds", type=int, default=30)
    parser.add_argument("--quality_stride_seconds", type=int, default=5)
    parser.add_argument("--sfreq", type=int, default=200)
    parser.add_argument("--l_freq", type=float, default=0.3)
    parser.add_argument("--h_freq", type=float, default=75.0)
    parser.add_argument("--notch_freq", type=float, default=60.0)
    parser.add_argument("--trim_seconds", type=int, default=0)
    parser.add_argument("--min_valid_channels", type=int, default=2)
    parser.add_argument("--min_window_valid_channel_fraction", type=float, default=0.70)
    parser.add_argument("--channel_min_finite_ratio", type=float, default=0.995)
    parser.add_argument("--min_abs_uv", type=float, default=1e-6)
    parser.add_argument("--max_abs_uv", type=float, default=500.0)
    parser.add_argument("--channel_max_abs_uv", type=float, default=5000.0)
    parser.add_argument("--montage", default="native_anylayout")
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle_files", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip_existing_files", action="store_true")
    return parser


def main():
    args = build_argparser().parse_args()
    random.seed(args.seed)
    if args.file_list:
        files = [line.strip() for line in Path(args.file_list).read_text().splitlines() if line.strip()]
    else:
        extensions = tuple(ext.strip().lower() for ext in args.extensions.split(",") if ext.strip())
        files = discover_files(args.input_root, extensions)
    for pattern in args.exclude_path_regex:
        regex = re.compile(pattern)
        files = [path for path in files if not regex.search(path)]
    if args.shuffle_files:
        random.shuffle(files)
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise RuntimeError(f"No EEG files found under {args.input_root}")
    print(f"Found {len(files)} EEG files for {args.dataset_name}")
    print(f"Writing any-layout record shards to {args.output_dir}")
    metadata = write_record_shards(files, args)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
