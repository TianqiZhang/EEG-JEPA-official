#!/usr/bin/env python3
"""Build CBraMod-style LMDB caches for downstream fine-tuning.

The generated samples follow the original CBraMod convention:
    {'sample': float array [channels, segments, 200], 'label': label}
and a pickled __keys__ dict with train/val/test keys.
"""

import argparse
import json
import os
import pickle
import shutil
from pathlib import Path

import lmdb
import mne
import numpy as np
import scipy.io
from scipy import signal


FACED_LABELS = np.array([
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4,
    4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8,
], dtype=np.int64)

MUMTAZ_CHANNELS = [
    'EEG Fp1-LE', 'EEG Fp2-LE', 'EEG F3-LE', 'EEG F4-LE',
    'EEG C3-LE', 'EEG C4-LE', 'EEG P3-LE', 'EEG P4-LE',
    'EEG O1-LE', 'EEG O2-LE', 'EEG F7-LE', 'EEG F8-LE',
    'EEG T3-LE', 'EEG T4-LE', 'EEG T5-LE', 'EEG T6-LE',
    'EEG Fz-LE', 'EEG Cz-LE', 'EEG Pz-LE',
]

SEEDV_TRIALS = {
    '1': {'start': [30, 132, 287, 555, 773, 982, 1271, 1628, 1730, 2025, 2227, 2435, 2667, 2932, 3204],
          'end': [102, 228, 524, 742, 920, 1240, 1568, 1697, 1994, 2166, 2401, 2607, 2901, 3172, 3359]},
    '2': {'start': [30, 299, 548, 646, 836, 1000, 1091, 1392, 1657, 1809, 1966, 2186, 2333, 2490, 2741],
          'end': [267, 488, 614, 773, 967, 1059, 1331, 1622, 1777, 1908, 2153, 2302, 2428, 2709, 2817]},
    '3': {'start': [30, 353, 478, 674, 825, 908, 1200, 1346, 1451, 1711, 2055, 2307, 2457, 2726, 2888],
          'end': [321, 418, 643, 764, 877, 1147, 1284, 1418, 1679, 1996, 2275, 2425, 2664, 2857, 3066]},
}
SEEDV_LABELS = {
    '1': [4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0],
    '2': [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
    '3': [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
}
PHYSIONET_TASKS = ['04', '06', '08', '10', '12', '14']
PHYSIONET_CHANNELS = [
    'Fc5.', 'Fc3.', 'Fc1.', 'Fcz.', 'Fc2.', 'Fc4.', 'Fc6.', 'C5..',
    'C3..', 'C1..', 'Cz..', 'C2..', 'C4..', 'C6..', 'Cp5.', 'Cp3.',
    'Cp1.', 'Cpz.', 'Cp2.', 'Cp4.', 'Cp6.', 'Fp1.', 'Fpz.', 'Fp2.',
    'Af7.', 'Af3.', 'Afz.', 'Af4.', 'Af8.', 'F7..', 'F5..', 'F3..',
    'F1..', 'Fz..', 'F2..', 'F4..', 'F6..', 'F8..', 'Ft7.', 'Ft8.',
    'T7..', 'T8..', 'T9..', 'T10.', 'Tp7.', 'Tp8.', 'P7..', 'P5..',
    'P3..', 'P1..', 'Pz..', 'P2..', 'P4..', 'P6..', 'P8..', 'Po7.',
    'Po3.', 'Poz.', 'Po4.', 'Po8.', 'O1..', 'Oz..', 'O2..', 'Iz..',
]


def open_lmdb(path, map_size_gb):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return lmdb.open(str(path), map_size=int(map_size_gb * (1024 ** 3)))


def put_sample(db, keys, split, key, sample, label):
    sample = np.asarray(sample, dtype=np.float32)
    payload = {'sample': sample, 'label': label}
    with db.begin(write=True) as txn:
        txn.put(key.encode(), pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    keys[split].append(key)


def finish_lmdb(db, keys, metadata, output_dir):
    with db.begin(write=True) as txn:
        txn.put('__keys__'.encode(), pickle.dumps(keys, protocol=pickle.HIGHEST_PROTOCOL))
    db.close()
    metadata['counts'] = {split: len(v) for split, v in keys.items()}
    Path(output_dir, 'metadata.json').write_text(json.dumps(metadata, indent=2))


def reset_output(output_dir, overwrite):
    output_dir = Path(output_dir)
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def build_bciciv2a(args):
    source = Path(args.data_root) / 'BCIC_IV_2a' / 'rawMat'
    output = Path(args.output_root) / 'bciciv2a_rawmat_v1'
    reset_output(output, args.overwrite)
    db = open_lmdb(output, 4)
    keys = {'train': [], 'val': [], 'test': []}
    split_subjects = {
        'train': set(range(1, 6)),
        'val': set(range(6, 8)),
        'test': set(range(8, 10)),
    }
    files = sorted(source.glob('*.mat'))
    for file in files:
        digits = ''.join(ch for ch in file.stem if ch.isdigit())
        if not digits:
            continue
        subject = int(digits)
        split = next((k for k, v in split_subjects.items() if subject in v), None)
        if split is None:
            continue
        mat = scipy.io.loadmat(file)
        x = np.asarray(mat['x'], dtype=np.float32)  # [22, 1000, trials] at 250 Hz
        y = np.asarray(mat['y']).reshape(-1).astype(np.int64)
        if x.shape[-1] != y.shape[0]:
            raise RuntimeError(f'{file}: x trials {x.shape[-1]} != labels {y.shape[0]}')
        x = signal.resample(x, 800, axis=1).astype(np.float32, copy=False)
        x = x.transpose(2, 0, 1).reshape(y.shape[0], 22, 4, 200)
        for i, (sample, label) in enumerate(zip(x, y)):
            put_sample(db, keys, split, f'{file.stem}-{i}', sample, int(label))
    finish_lmdb(db, keys, {
        'dataset': 'BCIC-IV-2a',
        'protocol': 'local rawMat, subject split 1-5/6-7/8-9 matching CBraMod subject partition intent',
        'source': str(source),
        'shape': [22, 4, 200],
        'task': 'multiclass',
        'num_classes': 4,
    }, output)
    return output


def build_faced(args):
    source = Path(args.data_root) / 'FACED' / 'Processed_data'
    output = Path(args.output_root) / 'faced_v1'
    reset_output(output, args.overwrite)
    db = open_lmdb(output, 10)
    keys = {'train': [], 'val': [], 'test': []}
    files = sorted(source.glob('*.pkl'))
    split_files = {
        'train': set(files[:80]),
        'val': set(files[80:100]),
        'test': set(files[100:]),
    }
    for file in files:
        split = next(k for k, v in split_files.items() if file in v)
        with file.open('rb') as fp:
            array = pickle.load(fp)
        eeg = signal.resample(np.asarray(array, dtype=np.float32), 6000, axis=2)
        eeg = eeg.reshape(28, 32, 30, 200)
        for trial_idx, (samples, label) in enumerate(zip(eeg, FACED_LABELS)):
            for block_idx in range(3):
                sample = samples[:, 10 * block_idx:10 * (block_idx + 1), :]
                put_sample(
                    db, keys, split, f'{file.stem}-{trial_idx}-{block_idx}',
                    sample, int(label),
                )
    finish_lmdb(db, keys, {
        'dataset': 'FACED',
        'protocol': 'CBraMod original split/files[:80]/[80:100]/[100:], 3x10s windows per trial',
        'source': str(source),
        'shape': [32, 10, 200],
        'task': 'multiclass',
        'num_classes': 9,
    }, output)
    return output


def iter_mumtaz_files(source):
    files_h, files_mdd = [], []
    for file in sorted(Path(source).glob('*.edf')):
        if 'TASK' in file.name:
            continue
        if 'MDD' in file.name:
            files_mdd.append(file)
        else:
            files_h.append(file)
    return files_h, files_mdd


def build_mumtaz(args):
    source = Path(args.data_root) / 'Mumtaz2016'
    output = Path(args.output_root) / 'mumtaz2016_v1'
    reset_output(output, args.overwrite)
    db = open_lmdb(output, 4)
    keys = {'train': [], 'val': [], 'test': []}
    files_h, files_mdd = iter_mumtaz_files(source)
    split_files = {
        'train': files_h[:40] + files_mdd[:42],
        'val': files_h[40:48] + files_mdd[42:52],
        'test': files_h[48:] + files_mdd[52:],
    }
    for split, files in split_files.items():
        for file in files:
            raw = mne.io.read_raw_edf(file, preload=True, verbose='ERROR')
            raw.pick_channels(MUMTAZ_CHANNELS, ordered=True)
            raw.resample(200, verbose='ERROR')
            raw.filter(l_freq=0.3, h_freq=75, verbose='ERROR')
            raw.notch_filter((50), verbose='ERROR')
            eeg = raw.get_data(units='uV').astype(np.float32)
            raw.close()
            usable = eeg.shape[1] // (5 * 200) * (5 * 200)
            if usable <= 0:
                continue
            eeg = eeg[:, :usable].reshape(19, -1, 5, 200).transpose(1, 0, 2, 3)
            label = 1 if 'MDD' in file.name else 0
            for i, sample in enumerate(eeg):
                put_sample(db, keys, split, f'{file.stem}-{i}', sample, int(label))
    finish_lmdb(db, keys, {
        'dataset': 'Mumtaz2016',
        'protocol': 'CBraMod original EC/EO-only split, 5s windows, 19 LE channels',
        'source': str(source),
        'shape': [19, 5, 200],
        'task': 'binary',
        'num_classes': 2,
    }, output)
    return output


def build_seedvig_local_binary(args):
    source = Path(args.data_root) / (
        'Multi-channel_EEG_recordings_during_a_sustained-attention_driving_task_6427334_v5'
    ) / 'preprocessed'
    output = Path(args.output_root) / 'seedvig_local_binary_v1'
    reset_output(output, args.overwrite)
    db = open_lmdb(output, 4)
    keys = {'train': [], 'val': [], 'test': []}
    x_files = sorted(source.glob('sub*_X.npy'))
    subjects = [int(p.stem[3:5]) for p in x_files]
    split_subjects = {
        'train': set(subjects[:15]),
        'val': set(subjects[15:19]),
        'test': set(subjects[19:]),
    }
    for x_file in x_files:
        subject = int(x_file.stem[3:5])
        split = next((k for k, v in split_subjects.items() if subject in v), None)
        if split is None:
            continue
        y_file = x_file.with_name(x_file.name.replace('_X.npy', '_y.npy'))
        x = np.load(x_file, mmap_mode='r', allow_pickle=False)
        y = np.load(y_file, mmap_mode='r', allow_pickle=False)
        for i in range(int(y.shape[0])):
            sample = np.asarray(x[i], dtype=np.float32).reshape(32, 5, 200)
            put_sample(db, keys, split, f'{x_file.stem}-{i}', sample, int(y[i]))
    finish_lmdb(db, keys, {
        'dataset': 'SEED-VIG-local-binary',
        'protocol': 'local preprocessed sustained-attention driving data; binary labels, not CBraMod perclos regression',
        'source': str(source),
        'shape': [32, 5, 200],
        'task': 'binary',
        'num_classes': 2,
        'protocol_matched_cbramod': False,
    }, output)
    return output


def build_seedv(args):
    source = Path(args.data_root) / 'SEED-V' / 'SEED-V' / 'EEG_raw'
    output = Path(args.output_root) / 'seedv_v1'
    reset_output(output, args.overwrite)
    db = open_lmdb(output, 24)
    keys = {'train': [], 'val': [], 'test': []}
    useless_ch = ['M1', 'M2', 'VEO', 'HEO']
    trial_splits = {
        'train': range(5),
        'val': range(5, 10),
        'test': range(10, 15),
    }
    all_files = sorted(source.glob('*.cnt'))
    repaired = {
        f'{p.stem.replace("_repaired", "")}{p.suffix}': p
        for p in all_files
        if '_repaired' in p.stem
    }
    files = []
    for path in all_files:
        if '_repaired' in path.stem:
            continue
        files.append(repaired.get(path.name, path))
    errors = []
    channel_adjustments = []
    for file in files:
        file_key = file.stem.replace('_repaired', '')
        session_index = file_key.split('_')[1]
        try:
            raw = mne.io.read_raw_cnt(file, preload=True, verbose='ERROR')
        except Exception as exc:
            errors.append({'file': str(file), 'error': f'{type(exc).__name__}: {exc}'})
            print(f'[seedv] skip unreadable {file}: {type(exc).__name__}: {exc}', flush=True)
            continue
        drop = [ch for ch in useless_ch if ch in raw.ch_names]
        if drop:
            raw.drop_channels(drop)
        raw.resample(200, verbose='ERROR')
        raw.filter(l_freq=0.3, h_freq=75, verbose='ERROR')
        data_matrix = raw.get_data(units='uV').astype(np.float32)
        raw.close()
        if data_matrix.shape[0] != 62:
            event = {
                'file': str(file),
                'channels_after_drop': int(data_matrix.shape[0]),
                'action': 'pad_to_62' if data_matrix.shape[0] < 62 else 'crop_to_62',
            }
            channel_adjustments.append(event)
            print(f'[seedv] {event["action"]} {file}: {data_matrix.shape[0]} channels', flush=True)
            fixed = np.zeros((62, data_matrix.shape[1]), dtype=np.float32)
            keep = min(62, data_matrix.shape[0])
            fixed[:keep] = data_matrix[:keep]
            data_matrix = fixed
        data_trials = [
            data_matrix[:, SEEDV_TRIALS[session_index]['start'][j] * 200:
                           SEEDV_TRIALS[session_index]['end'][j] * 200]
            for j in range(15)
        ]
        labels = SEEDV_LABELS[session_index]
        for split, trial_indices in trial_splits.items():
            for trial_index in trial_indices:
                data = data_trials[trial_index]
                usable = data.shape[1] // 200 * 200
                if usable <= 0:
                    continue
                data = data[:, :usable].reshape(62, usable // 200, 1, 200).transpose(1, 0, 2, 3)
                label = int(labels[trial_index])
                for i, sample in enumerate(data):
                    put_sample(db, keys, split, f'{file_key}-{trial_index}-{i}', sample, label)
    finish_lmdb(db, keys, {
        'dataset': 'SEED-V',
        'protocol': 'CBraMod original trial split 0-4/5-9/10-14, raw CNT, 62 channels, 1s windows',
        'source': str(source),
        'shape': [62, 1, 200],
        'task': 'multiclass',
        'num_classes': 5,
        'read_errors': errors,
        'channel_adjustments': channel_adjustments,
    }, output)
    return output


def build_physionet_mi(args):
    source = Path(args.data_root) / 'PhysioNet-MI'
    output = Path(args.output_root) / 'physionet_mi_v1'
    reset_output(output, args.overwrite)
    db = open_lmdb(output, 8)
    keys = {'train': [], 'val': [], 'test': []}
    subjects = sorted([p for p in source.iterdir() if p.is_dir() and p.name.startswith('S')])
    split_subjects = {
        'train': set(subjects[:70]),
        'val': set(subjects[70:89]),
        'test': set(subjects[89:109]),
    }
    for split, subject_dirs in split_subjects.items():
        for subject_dir in subject_dirs:
            for task in PHYSIONET_TASKS:
                edf = subject_dir / f'{subject_dir.name}R{task}.edf'
                if not edf.exists():
                    continue
                raw = mne.io.read_raw_edf(edf, preload=True, verbose='ERROR')
                raw.pick_channels(PHYSIONET_CHANNELS, ordered=True)
                if len(raw.info['bads']) > 0:
                    raw.interpolate_bads(verbose='ERROR')
                raw.set_eeg_reference(ref_channels='average', verbose='ERROR')
                raw.filter(l_freq=0.3, h_freq=None, verbose='ERROR')
                raw.notch_filter((60), verbose='ERROR')
                raw.resample(200, verbose='ERROR')
                events_from_annot, event_dict = mne.events_from_annotations(raw, verbose='ERROR')
                epochs = mne.Epochs(
                    raw, events_from_annot, event_dict,
                    tmin=0, tmax=4. - 1.0 / raw.info['sfreq'],
                    baseline=None, preload=True, verbose='ERROR',
                )
                data = epochs.get_data(units='uV').astype(np.float32)
                events = epochs.events[:, 2]
                raw.close()
                data = data[:, :, -800:].reshape(data.shape[0], 64, 4, 200)
                for i, (sample, event) in enumerate(zip(data, events)):
                    if int(event) == 1:
                        continue
                    label = int(event - 2 if task in ['04', '08', '12'] else event)
                    put_sample(db, keys, split, f'{subject_dir.name}R{task}-{i}', sample, label)
    finish_lmdb(db, keys, {
        'dataset': 'PhysioNet-MI',
        'protocol': 'CBraMod original subject split 70/19/20, tasks 04/06/08/10/12/14, 64ch 4s windows',
        'source': str(source),
        'shape': [64, 4, 200],
        'task': 'multiclass',
        'num_classes': 4,
    }, output)
    return output


TASK_BUILDERS = {
    'bciciv2a': build_bciciv2a,
    'faced': build_faced,
    'mumtaz2016': build_mumtaz,
    'seedvig_local_binary': build_seedvig_local_binary,
    'seedv': build_seedv,
    'physionet_mi': build_physionet_mi,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--output_root', required=True)
    parser.add_argument('--tasks', default='bciciv2a,faced,mumtaz2016')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    built = {}
    for task in [x.strip() for x in args.tasks.split(',') if x.strip()]:
        if task not in TASK_BUILDERS:
            raise ValueError(f'Unknown task {task}; choices={sorted(TASK_BUILDERS)}')
        print(f'[build] {task}', flush=True)
        built[task] = str(TASK_BUILDERS[task](args))
        print(f'[build] {task} -> {built[task]}', flush=True)
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    Path(args.output_root, 'build_summary.json').write_text(json.dumps(built, indent=2))


if __name__ == '__main__':
    main()
