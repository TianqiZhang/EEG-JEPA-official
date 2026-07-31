import argparse
import hashlib
import json
import os
import pickle
import random
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import lmdb
import mne
import numpy as np
from tqdm import tqdm


CANONICAL_CHANNELS = [
    'FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ', 'PZ',
]

CHANNEL_ALIASES = {
    'T7': 'T3',
    'T8': 'T4',
    'P7': 'T5',
    'P8': 'T6',
}

MONTAGE_SUFFIX = {
    '01_tcp_ar': 'REF',
    '03_tcp_ar_a': 'REF',
    '02_tcp_le': 'LE',
}


def normalize_channel_name(name):
    name = name.upper().strip()
    name = re.sub(r'^EEG\s+', '', name)
    name = name.replace('_', '-').replace('.', '')
    parts = [p for p in re.split(r'[-\s]+', name) if p]
    if not parts:
        return ''
    elec = parts[0]
    return CHANNEL_ALIASES.get(elec, elec)


def montage_from_path(path):
    path = str(path)
    for montage in MONTAGE_SUFFIX:
        if montage in path:
            return montage
    return 'unknown'


def iter_edf_files(input_root):
    return sorted(str(p) for p in Path(input_root).rglob('*.edf'))


def canonicalize_raw(raw):
    normalized = {}
    for idx, name in enumerate(raw.ch_names):
        key = normalize_channel_name(name)
        if key in CANONICAL_CHANNELS and key not in normalized:
            normalized[key] = idx

    raw_data = raw.get_data(units='uV').astype(np.float32, copy=False)
    out = np.zeros((len(CANONICAL_CHANNELS), raw_data.shape[1]), dtype=np.float32)
    valid = np.zeros(len(CANONICAL_CHANNELS), dtype=bool)
    for out_idx, channel in enumerate(CANONICAL_CHANNELS):
        src_idx = normalized.get(channel)
        if src_idx is not None:
            out[out_idx] = raw_data[src_idx]
            valid[out_idx] = True
    return out, valid


def make_sample_key(file_path, segment_idx):
    return f'{make_file_key_prefix(file_path)}_{segment_idx:05d}'


def make_file_key_prefix(file_path):
    path = Path(file_path)
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    return f'{path.stem}_{digest}'


def load_existing_keys(env):
    with env.begin(write=False) as txn:
        raw = txn.get(b'__keys__')
        source = '__keys__'
        if raw is None:
            raw = txn.get(b'__keys_partial__')
            source = '__keys_partial__'
        if raw is None:
            return [], set(), set(), None
        keys = pickle.loads(raw)
    key_set = set(keys)
    file_prefixes = {key.rsplit('_', 1)[0] for key in keys}
    return keys, key_set, file_prefixes, source


def write_final_metadata(env, keys, args, aggregate, channel_missing, complete):
    metadata = {
        'input_root': args.input_root,
        'channel_scheme': args.channel_scheme,
        'canonical_channels': CANONICAL_CHANNELS,
        'sfreq': args.sfreq,
        'segment_seconds': args.segment_seconds,
        'stats': dict(aggregate),
        'channel_missing': dict(channel_missing),
        'num_samples': len(keys),
        'complete': bool(complete),
        'resume': bool(args.resume),
        'skip_existing_files': bool(args.skip_existing_files),
    }
    with env.begin(write=True) as txn:
        txn.put(b'__keys__', pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
        txn.put(b'__keys_partial__', pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
        txn.put(b'__len__', pickle.dumps(len(keys), protocol=pickle.HIGHEST_PROTOCOL))
        txn.put(b'__metadata__', pickle.dumps(metadata, protocol=pickle.HIGHEST_PROTOCOL))
    return metadata


def process_one_file(args_tuple):
    file_path, args = args_tuple
    stats = Counter()
    samples = []
    montage = montage_from_path(file_path)
    if montage == 'unknown':
        stats['skip_unknown_montage'] += 1
        return samples, stats

    try:
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose='ERROR')
        raw.resample(args.sfreq, npad='auto', verbose='ERROR')
        raw.filter(l_freq=args.l_freq, h_freq=args.h_freq, verbose='ERROR')
        raw.notch_filter(freqs=[args.notch_freq], verbose='ERROR')
        eeg, valid_channels = canonicalize_raw(raw)
        raw.close()
    except Exception as exc:
        stats[f'error_read_or_filter:{type(exc).__name__}'] += 1
        return samples, stats

    if int(valid_channels.sum()) < args.min_valid_channels:
        stats['skip_too_few_channels'] += 1
        return samples, stats

    segment_samples = int(args.segment_seconds * args.sfreq)
    trim_samples = int(args.trim_seconds * args.sfreq)
    if eeg.shape[1] >= segment_samples + 2 * trim_samples:
        eeg = eeg[:, trim_samples:-trim_samples]

    usable_points = (eeg.shape[1] // segment_samples) * segment_samples
    if usable_points < segment_samples:
        stats['skip_too_short'] += 1
        return samples, stats

    eeg = eeg[:, :usable_points]
    n_segments = usable_points // segment_samples
    valid_grid = np.repeat(valid_channels[:, None], args.segment_seconds, axis=1)
    record_id = Path(file_path).stem

    for seg_idx in range(n_segments):
        start = seg_idx * segment_samples
        stop = start + segment_samples
        segment = eeg[:, start:stop].reshape(
            len(CANONICAL_CHANNELS), args.segment_seconds, args.sfreq
        )
        valid_values = segment[valid_channels]
        if not np.isfinite(valid_values).all():
            stats['reject_non_finite'] += 1
            continue
        if valid_values.size == 0 or np.max(np.abs(valid_values)) <= args.min_abs_uv:
            stats['reject_all_zero_or_flat'] += 1
            continue
        if np.max(np.abs(valid_values)) >= args.max_abs_uv:
            stats['reject_extreme'] += 1
            continue

        sample = {
            'x': segment.astype(np.float32, copy=False),
            'valid_grid': valid_grid.copy(),
            'record_id': record_id,
            'montage': montage,
            'source_path': file_path,
            'sfreq': args.sfreq,
            'segment_seconds': args.segment_seconds,
            'canonical_channels': CANONICAL_CHANNELS,
            'valid_channels': valid_channels.tolist(),
        }
        samples.append((make_sample_key(file_path, seg_idx), sample))
        stats['accepted_segments'] += 1

    stats['processed_files'] += 1
    return samples, stats


def write_lmdb(file_paths, args):
    output_path = Path(args.output_lmdb)
    output_path.mkdir(parents=True, exist_ok=True)
    log_dir = output_path / '_logs'
    log_dir.mkdir(exist_ok=True)

    env = lmdb.open(
        str(output_path),
        map_size=int(args.map_size_tb * 1024 ** 4),
        subdir=True,
        lock=True,
        meminit=False,
        map_async=True,
    )
    keys = []
    existing_key_set = set()
    existing_file_prefixes = set()
    aggregate = Counter()
    channel_missing = Counter()

    if args.resume or args.finalize_only:
        keys, existing_key_set, existing_file_prefixes, source = load_existing_keys(env)
        if source is None:
            print('Resume requested, but no existing __keys__ or __keys_partial__ found.')
        else:
            print(f'Resuming from {source}: {len(keys)} existing samples.')
            aggregate['existing_samples'] = len(keys)

    if args.finalize_only:
        metadata = write_final_metadata(
            env, keys, args, aggregate, channel_missing, complete=False
        )
        env.sync()
        env.close()
        (log_dir / 'preprocess_stats.json').write_text(
            json.dumps(dict(aggregate), indent=2, sort_keys=True)
        )
        (log_dir / 'channel_missing.json').write_text(
            json.dumps(dict(channel_missing), indent=2, sort_keys=True)
        )
        (log_dir / 'preprocess_metadata.json').write_text(
            json.dumps(metadata, indent=2, sort_keys=True)
        )
        return len(keys), aggregate, channel_missing

    if args.resume and args.skip_existing_files and existing_file_prefixes:
        before = len(file_paths)
        file_paths = [
            path for path in file_paths
            if make_file_key_prefix(path) not in existing_file_prefixes
        ]
        skipped = before - len(file_paths)
        aggregate['skipped_existing_files'] = skipped
        print(f'Skipping {skipped} files with at least one committed sample.')

    tasks = [(path, args) for path in file_paths]
    iterator = tasks
    if args.num_workers > 1:
        pool = Pool(
            processes=args.num_workers,
            maxtasksperchild=args.maxtasksperchild,
        )
        iterator = pool.imap_unordered(process_one_file, tasks, chunksize=1)
    else:
        pool = None
        iterator = map(process_one_file, tasks)

    txn = None
    completed = False
    try:
        txn = env.begin(write=True)
        pending = 0
        for samples, stats in tqdm(iterator, total=len(tasks), mininterval=5):
            aggregate.update(stats)
            for key, sample in samples:
                if key in existing_key_set:
                    aggregate['skip_duplicate_key'] += 1
                    continue
                wrote = txn.put(
                    key.encode(),
                    pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL),
                    overwrite=False,
                )
                if not wrote:
                    existing_key_set.add(key)
                    aggregate['skip_duplicate_key'] += 1
                    continue
                keys.append(key)
                existing_key_set.add(key)
                pending += 1
                valid = sample['valid_channels']
                for channel, is_valid in zip(CANONICAL_CHANNELS, valid):
                    if not is_valid:
                        channel_missing[channel] += 1
                if pending >= args.commit_every:
                    txn.put(b'__keys_partial__', pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
                    txn.put(b'__len__', pickle.dumps(len(keys), protocol=pickle.HIGHEST_PROTOCOL))
                    txn.commit()
                    txn = env.begin(write=True)
                    pending = 0
        txn.put(b'__keys_partial__', pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
        txn.put(b'__len__', pickle.dumps(len(keys), protocol=pickle.HIGHEST_PROTOCOL))
        txn.commit()
        txn = None
        metadata = write_final_metadata(
            env, keys, args, aggregate, channel_missing, complete=True
        )
        completed = True
    finally:
        if txn is not None:
            try:
                txn.put(b'__keys_partial__', pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
                txn.put(b'__len__', pickle.dumps(len(keys), protocol=pickle.HIGHEST_PROTOCOL))
                txn.commit()
            except Exception:
                txn.abort()
        if pool is not None:
            if completed:
                pool.close()
            else:
                pool.terminate()
            pool.join()
        env.sync()
        env.close()

    (log_dir / 'preprocess_stats.json').write_text(
        json.dumps(dict(aggregate), indent=2, sort_keys=True)
    )
    (log_dir / 'channel_missing.json').write_text(
        json.dumps(dict(channel_missing), indent=2, sort_keys=True)
    )
    (log_dir / 'preprocess_metadata.json').write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )
    return len(keys), aggregate, channel_missing


def build_argparser():
    parser = argparse.ArgumentParser(description='Preprocess TUH TUEG EDF files into EEG-JEPA LMDB')
    parser.add_argument('--input_root', required=True)
    parser.add_argument('--output_lmdb', required=True)
    parser.add_argument('--num_workers', type=int, default=64)
    parser.add_argument('--maxtasksperchild', type=int, default=8)
    parser.add_argument('--segment_seconds', type=int, default=30)
    parser.add_argument('--sfreq', type=int, default=200)
    parser.add_argument('--channel_scheme', default='canonical19_padding',
                        choices=['canonical19_padding'])
    parser.add_argument('--l_freq', type=float, default=0.3)
    parser.add_argument('--h_freq', type=float, default=75.0)
    parser.add_argument('--notch_freq', type=float, default=60.0)
    parser.add_argument('--trim_seconds', type=int, default=60)
    parser.add_argument('--min_valid_channels', type=int, default=8)
    parser.add_argument('--min_abs_uv', type=float, default=1e-6)
    parser.add_argument('--max_abs_uv', type=float, default=100.0)
    parser.add_argument('--map_size_tb', type=float, default=6.0)
    parser.add_argument('--commit_every', type=int, default=10000)
    parser.add_argument('--max_files', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shuffle_files', action='store_true')
    parser.add_argument('--resume', action='store_true',
                        help='Append to an existing LMDB using __keys__ or __keys_partial__.')
    parser.add_argument('--skip_existing_files', action='store_true',
                        help='With --resume, skip files that already have at least one committed sample.')
    parser.add_argument('--finalize_only', action='store_true',
                        help='Only promote __keys_partial__ to __keys__/__len__/__metadata__; do not process EDFs.')
    return parser


def main():
    args = build_argparser().parse_args()
    random.seed(args.seed)
    files = iter_edf_files(args.input_root)
    if args.shuffle_files:
        random.shuffle(files)
    if args.max_files is not None:
        files = files[:args.max_files]
    if not files:
        raise RuntimeError(f'No EDF files found under {args.input_root}')

    print(f'Found {len(files)} EDF files')
    print(f'Writing LMDB to {args.output_lmdb}')
    num_samples, stats, channel_missing = write_lmdb(files, args)
    print(f'Wrote {num_samples} samples')
    print('Stats:', dict(stats))
    print('Channel missing:', dict(channel_missing))


if __name__ == '__main__':
    main()
