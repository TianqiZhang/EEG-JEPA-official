import argparse
import hashlib
import json
import random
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

from preprocessing.preprocess_tuh_eeg_lmdb import (
    CANONICAL_CHANNELS,
    canonicalize_raw,
    iter_edf_files,
    montage_from_path,
    normalize_channel_name,
)


class TooFewCanonicalChannels(RuntimeError):
    pass


def make_record_id(file_path):
    path = Path(file_path)
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    return f'{path.stem}_{digest}'


def pick_canonical_channels(raw):
    """Drop non-canonical EDF channels before preload/filtering to reduce I/O."""
    picks = []
    seen = set()
    for idx, name in enumerate(raw.ch_names):
        key = normalize_channel_name(name)
        if key in CANONICAL_CHANNELS and key not in seen:
            picks.append(idx)
            seen.add(key)
    if picks:
        raw.pick(picks)
    return raw


def unit_scale_to_uv(unit):
    unit = str(unit or '').strip().lower()
    unit = unit.replace('µ', 'u').replace('μ', 'u')
    if unit in ('', 'uv', 'uvolt', 'uvolts', 'microvolt', 'microvolts'):
        return 1.0
    if unit in ('mv', 'millivolt', 'millivolts'):
        return 1000.0
    if unit in ('v', 'volt', 'volts'):
        return 1_000_000.0
    return 1.0


def read_canonical_with_mne(file_path, args):
    raw = mne.io.read_raw_edf(file_path, preload=False, verbose='ERROR')
    pick_canonical_channels(raw)
    if len(raw.ch_names) < args.min_valid_channels:
        raw.close()
        raise TooFewCanonicalChannels()
    raw.load_data(verbose='ERROR')
    raw.resample(args.sfreq, npad='auto', verbose='ERROR')
    raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, verbose='ERROR')
    raw.notch_filter(freqs=[args.notch_freq], verbose='ERROR')
    eeg, valid_channels = canonicalize_raw(raw)
    raw.close()
    return eeg, valid_channels


def read_canonical_with_pyedflib(file_path, args):
    import pyedflib

    reader = pyedflib.EdfReader(str(file_path))
    try:
        labels = reader.getSignalLabels()
        normalized = {}
        for idx, name in enumerate(labels):
            key = normalize_channel_name(name)
            if key in CANONICAL_CHANNELS and key not in normalized:
                normalized[key] = idx
        if len(normalized) < args.min_valid_channels:
            raise TooFewCanonicalChannels()

        picks = list(normalized.values())
        sample_freqs = [float(reader.getSampleFrequency(idx)) for idx in picks]
        if max(sample_freqs) - min(sample_freqs) > 1e-6:
            raise RuntimeError('mixed_sample_frequency')
        sample_counts = np.asarray(reader.getNSamples(), dtype=np.int64)[picks]
        if int(sample_counts.max()) != int(sample_counts.min()):
            raise RuntimeError('mixed_sample_count')

        source_sfreq = sample_freqs[0]
        n_samples = int(sample_counts[0])
        signal_uv = np.zeros((len(CANONICAL_CHANNELS), n_samples), dtype=np.float64)
        valid_channels = np.zeros(len(CANONICAL_CHANNELS), dtype=bool)
        for out_idx, channel in enumerate(CANONICAL_CHANNELS):
            src_idx = normalized.get(channel)
            if src_idx is None:
                continue
            values = np.asarray(reader.readSignal(src_idx), dtype=np.float64)
            if values.shape[0] != n_samples:
                raise RuntimeError('mixed_sample_count')
            scale = unit_scale_to_uv(reader.getPhysicalDimension(src_idx))
            signal_uv[out_idx] = values * scale
            valid_channels[out_idx] = True
    finally:
        reader.close()

    info = mne.create_info(CANONICAL_CHANNELS, sfreq=source_sfreq, ch_types='eeg')
    raw = mne.io.RawArray(signal_uv * 1e-6, info, verbose='ERROR')
    raw.resample(args.sfreq, npad='auto', verbose='ERROR')
    raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, verbose='ERROR')
    raw.notch_filter(freqs=[args.notch_freq], verbose='ERROR')
    eeg = raw.get_data(units='uV').astype(np.float32, copy=False)
    raw.close()
    return eeg, valid_channels


def compute_valid_starts(
    eeg,
    valid_channels,
    window_samples,
    stride_samples,
    min_abs_uv,
    max_abs_uv,
):
    """Return stride-aligned crop starts whose whole 30s window passes QC."""
    if eeg.shape[1] < window_samples:
        return np.empty(0, dtype=np.int64), Counter({'skip_too_short': 1})
    if window_samples % stride_samples != 0:
        raise ValueError('window_samples must be divisible by stride_samples')

    stats = Counter()
    valid_eeg = eeg[valid_channels]
    if valid_eeg.size == 0:
        return np.empty(0, dtype=np.int64), Counter({'skip_no_valid_channels': 1})

    n_chunks = eeg.shape[1] // stride_samples
    usable = n_chunks * stride_samples
    n_window_chunks = window_samples // stride_samples
    if n_chunks < n_window_chunks:
        return np.empty(0, dtype=np.int64), Counter({'skip_too_short': 1})

    chunked = valid_eeg[:, :usable].reshape(valid_eeg.shape[0], n_chunks, stride_samples)
    chunk_finite = np.isfinite(chunked).all(axis=(0, 2))
    chunk_abs_max = np.max(np.abs(chunked), axis=(0, 2))

    finite_windows = np.lib.stride_tricks.sliding_window_view(
        chunk_finite.astype(np.uint8), n_window_chunks
    ).min(axis=1).astype(bool)
    max_windows = np.lib.stride_tricks.sliding_window_view(
        chunk_abs_max, n_window_chunks
    ).max(axis=1)

    valid = finite_windows & (max_windows > min_abs_uv) & (max_windows < max_abs_uv)
    stats['candidate_windows'] = int(valid.shape[0])
    stats['reject_non_finite'] = int((~finite_windows).sum())
    stats['reject_all_zero_or_flat'] = int((finite_windows & (max_windows <= min_abs_uv)).sum())
    stats['reject_extreme'] = int((finite_windows & (max_windows >= max_abs_uv)).sum())
    stats['valid_windows'] = int(valid.sum())
    starts = np.nonzero(valid)[0].astype(np.int64) * int(stride_samples)
    return starts, stats


def process_one_file(args_tuple):
    file_path, args = args_tuple
    stats = Counter()
    montage = montage_from_path(file_path)
    if montage == 'unknown':
        stats['path_unknown_montage'] += 1
        montage = 'channel_inferred'

    try:
        if args.reader == 'pyedflib':
            try:
                eeg, valid_channels = read_canonical_with_pyedflib(file_path, args)
            except TooFewCanonicalChannels:
                stats['skip_too_few_channels'] += 1
                return None, stats
            except Exception as exc:
                if args.disable_reader_fallback:
                    raise
                stats[f'fallback_mne:{type(exc).__name__}'] += 1
                eeg, valid_channels = read_canonical_with_mne(file_path, args)
        else:
            eeg, valid_channels = read_canonical_with_mne(file_path, args)
    except TooFewCanonicalChannels:
        stats['skip_too_few_channels'] += 1
        return None, stats
    except Exception as exc:
        stats[f'error_read_or_filter:{type(exc).__name__}'] += 1
        return None, stats

    if int(valid_channels.sum()) < args.min_valid_channels:
        stats['skip_too_few_channels'] += 1
        return None, stats

    window_samples = int(args.window_seconds * args.sfreq)
    stride_samples = int(args.quality_stride_seconds * args.sfreq)
    trim_samples = int(args.trim_seconds * args.sfreq)
    if eeg.shape[1] >= window_samples + 2 * trim_samples:
        eeg = eeg[:, trim_samples:-trim_samples]

    valid_starts, qc_stats = compute_valid_starts(
        eeg=eeg,
        valid_channels=valid_channels,
        window_samples=window_samples,
        stride_samples=stride_samples,
        min_abs_uv=args.min_abs_uv,
        max_abs_uv=args.max_abs_uv,
    )
    stats.update(qc_stats)
    if valid_starts.size == 0:
        stats['skip_no_valid_windows'] += 1
        return None, stats

    record = {
        'record_id': make_record_id(file_path),
        'source_path': file_path,
        'montage': montage,
        'sfreq': args.sfreq,
        'num_channels': len(CANONICAL_CHANNELS),
        'num_samples': int(eeg.shape[1]),
        'window_seconds': args.window_seconds,
        'quality_stride_seconds': args.quality_stride_seconds,
        'canonical_channels': CANONICAL_CHANNELS,
        'valid_channels': valid_channels.astype(bool).tolist(),
        'valid_start_count': int(valid_starts.size),
        'signal': eeg.astype(np.float32, copy=False),
        'valid_starts': valid_starts,
    }
    stats['accepted_records'] += 1
    for channel, is_valid in zip(CANONICAL_CHANNELS, valid_channels):
        if not is_valid:
            stats[f'missing_channel:{channel}'] += 1
    return record, stats


class ShardWriter:
    def __init__(self, output_dir, max_shard_bytes, resume=False):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / '_logs').mkdir(exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self.manifest_path = self.output_dir / 'manifest.jsonl'
        self.shard_id = 0
        self.shard_dir = None
        self.signal_fp = None
        self.starts_fp = None
        self.records_fp = None
        self.shard_signal_values = 0
        self.shard_start_values = 0
        self.existing_sources = set()

        if resume and self.manifest_path.exists():
            self._load_resume_state()

    def _load_resume_state(self):
        max_shard = -1
        with self.manifest_path.open('r') as fp:
            for line in fp:
                if not line.strip():
                    continue
                meta = json.loads(line)
                self.existing_sources.add(meta['source_path'])
                max_shard = max(max_shard, int(meta['shard_id']))
        for shard_dir in self.output_dir.glob('shard_*'):
            try:
                max_shard = max(max_shard, int(shard_dir.name.split('_')[-1]))
            except ValueError:
                continue
        self.shard_id = max_shard + 1

    def _open_new_shard(self):
        self.close_current()
        self.shard_dir = self.output_dir / f'shard_{self.shard_id:06d}'
        while self.shard_dir.exists():
            self.shard_id += 1
            self.shard_dir = self.output_dir / f'shard_{self.shard_id:06d}'
        self.shard_dir.mkdir(parents=True, exist_ok=False)
        self.signal_fp = (self.shard_dir / 'signals.f32').open('ab')
        self.starts_fp = (self.shard_dir / 'valid_starts.i64').open('ab')
        self.records_fp = (self.shard_dir / 'records.jsonl').open('a')
        self.shard_signal_values = 0
        self.shard_start_values = 0
        self.shard_id += 1

    def close_current(self):
        for fp in (self.signal_fp, self.starts_fp, self.records_fp):
            if fp is not None:
                fp.flush()
                fp.close()
        self.signal_fp = None
        self.starts_fp = None
        self.records_fp = None

    def write_record(self, record):
        if record['source_path'] in self.existing_sources:
            return None

        signal = np.asarray(record.pop('signal'), dtype=np.float32)
        valid_starts = np.asarray(record.pop('valid_starts'), dtype=np.int64)
        record_bytes = signal.nbytes + valid_starts.nbytes
        current_bytes = self.shard_signal_values * 4 + self.shard_start_values * 8
        if self.signal_fp is None or (current_bytes > 0 and current_bytes + record_bytes > self.max_shard_bytes):
            self._open_new_shard()

        signal_offset = self.shard_signal_values
        starts_offset = self.shard_start_values
        signal.tofile(self.signal_fp)
        valid_starts.tofile(self.starts_fp)
        self.shard_signal_values += int(signal.size)
        self.shard_start_values += int(valid_starts.size)

        meta = dict(record)
        meta.update({
            'shard_id': self.shard_id - 1,
            'shard_dir': self.shard_dir.name,
            'signal_file': str(Path(self.shard_dir.name) / 'signals.f32'),
            'valid_starts_file': str(Path(self.shard_dir.name) / 'valid_starts.i64'),
            'signal_offset_values': int(signal_offset),
            'valid_starts_offset_values': int(starts_offset),
            'valid_start_count': int(valid_starts.size),
            'dtype': 'float32',
            'start_dtype': 'int64',
        })
        line = json.dumps(meta, sort_keys=True)
        self.records_fp.write(line + '\n')
        self.records_fp.flush()
        with self.manifest_path.open('a') as manifest:
            manifest.write(line + '\n')
        self.existing_sources.add(meta['source_path'])
        return meta

    def close(self):
        self.close_current()


def write_record_shards(file_paths, args):
    writer = ShardWriter(
        output_dir=args.output_dir,
        max_shard_bytes=args.max_shard_gb * 1024 ** 3,
        resume=args.resume,
    )
    aggregate = Counter()
    metas = []

    if args.resume and writer.existing_sources and args.skip_existing_files:
        before = len(file_paths)
        file_paths = [path for path in file_paths if path not in writer.existing_sources]
        aggregate['skipped_existing_files'] = before - len(file_paths)
        print(f'Skipping {aggregate["skipped_existing_files"]} existing files.')

    tasks = [(path, args) for path in file_paths]
    if args.num_workers > 1:
        pool = Pool(processes=args.num_workers, maxtasksperchild=args.maxtasksperchild)
        iterator = pool.imap_unordered(process_one_file, tasks, chunksize=args.chunksize)
    else:
        pool = None
        iterator = map(process_one_file, tasks)

    completed = False
    try:
        for record, stats in tqdm(iterator, total=len(tasks), mininterval=5):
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
        'format': 'tuh_eeg_record_shards_v1',
        'input_root': args.input_root,
        'canonical_channels': CANONICAL_CHANNELS,
        'sfreq': args.sfreq,
        'window_seconds': args.window_seconds,
        'quality_stride_seconds': args.quality_stride_seconds,
        'num_records_added': len(metas),
        'stats': dict(aggregate),
    }
    output_dir = Path(args.output_dir)
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True))
    (output_dir / '_logs' / 'preprocess_stats.json').write_text(
        json.dumps(dict(aggregate), indent=2, sort_keys=True)
    )
    return metadata


def build_argparser():
    parser = argparse.ArgumentParser(
        description='Preprocess TUH TUEG EDF files into continuous record shards'
    )
    parser.add_argument('--input_root', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--file_list', type=str, default=None,
                        help='Optional newline-delimited EDF path list.')
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--maxtasksperchild', type=int, default=4)
    parser.add_argument('--chunksize', type=int, default=1)
    parser.add_argument('--max_shard_gb', type=float, default=2.0)
    parser.add_argument('--window_seconds', type=int, default=30)
    parser.add_argument('--quality_stride_seconds', type=int, default=5)
    parser.add_argument('--sfreq', type=int, default=200)
    parser.add_argument('--reader', choices=['mne', 'pyedflib'], default='mne')
    parser.add_argument('--disable_reader_fallback', action='store_true')
    parser.add_argument('--l_freq', type=float, default=0.3)
    parser.add_argument('--h_freq', type=float, default=75.0)
    parser.add_argument('--notch_freq', type=float, default=60.0)
    parser.add_argument('--trim_seconds', type=int, default=60)
    parser.add_argument('--min_valid_channels', type=int, default=8)
    parser.add_argument('--min_abs_uv', type=float, default=1e-6)
    parser.add_argument('--max_abs_uv', type=float, default=100.0)
    parser.add_argument('--max_files', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffle_files', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--skip_existing_files', action='store_true')
    return parser


def main():
    args = build_argparser().parse_args()
    random.seed(args.seed)
    if args.file_list is not None:
        files = [
            line.strip()
            for line in Path(args.file_list).read_text().splitlines()
            if line.strip()
        ]
    else:
        files = iter_edf_files(args.input_root)
    if args.shuffle_files:
        random.shuffle(files)
    if args.max_files is not None:
        files = files[:args.max_files]
    if not files:
        raise RuntimeError(f'No EDF files found under {args.input_root}')

    print(f'Found {len(files)} EDF files')
    print(f'Writing record shards to {args.output_dir}')
    metadata = write_record_shards(files, args)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
