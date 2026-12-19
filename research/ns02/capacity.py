"""Optimistic ceilings from EEGDash Stage 1/2 metadata, never training admission."""
from collections import Counter
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

from research.pilot import CHANNELS


def vocab(path):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'standard_1020'
                                                for t in node.targets):
            return dict(enumerate(ast.literal_eval(node.value), 1))
    raise ValueError('vocabulary')


def counts(row, names):
    ids = row['ids']
    assert len(set(ids)) == len(ids) > 0 and row['count'] > 0
    seconds = row['count'] - 1 + max(1, round(256 / len(ids)))
    channels = Counter(names[i].strip().upper() for i in ids)
    return Counter(rows=1, seconds=seconds, bytes=seconds * 200 * len(ids) * 4) + match(channels, seconds // 30)


def match(channels, windows):
    alt = dict(T3='T7', T4='T8', T5='P7', T6='P8')
    exact = all(channels[c] == 1 for c in CHANNELS)
    possible = all(channels[c] == 1 or (c in alt and channels[alt[c]] == 1)
                   for c in CHANNELS)
    return Counter(windows=windows,
                   literal=windows * exact, with_alias=windows * possible)


# Known DEV and reserved names only. This negative list cannot certify isolation.
HOLD = set("""on004148 on007181 on007172 nm000211 nm000246
on008302 on005280 on006866 on008082 nm000289 nm000179 on003522 on007827 on004602""".split())


def source(path):
    matches = [part for part in Path(path).parts if re.fullmatch('(on|nm|ds)[0-9]{6}', part)]
    if len(matches) != 1:
        return None
    return re.sub('^ds', 'on', matches[0])


def audit(base, vocabulary):
    names = vocab(vocabulary)
    raw = (base / 'manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '3b91c124a2e876475e7c8c6d492ac1aa8938d223ddc81bbb177bec80759f013b'
    totals = Counter()
    sources = Counter()
    for stem in json.loads(raw)['shards']:
        info = json.loads((base / (stem + '.json')).read_bytes())
        shard = Counter()
        for row in info['rows']:
            info_row = counts(row, names)
            shard.update(info_row)
            dataset = source(row['path'])
            if dataset is None:
                shard['unknown'] += info_row['with_alias']
            elif dataset in HOLD:
                shard['hold'] += info_row['with_alias']
            else:
                sources[dataset] += info_row['with_alias']
        assert shard['bytes'] == info['bytes'] == (base / (stem + '.f32')).stat().st_size
        totals.update(shard)
        totals['shards'] += 1
    assert sum(sources.values()) + totals['hold'] + totals['unknown'] == totals['with_alias']
    return dict(totals, remaining=sum(sources.values()),
                nonempty=sum(n > 0 for n in sources.values()),
                top5=sum(n for _, n in sources.most_common(5)))


def legacy(root):
    import h5py
    from research.ns02.inventory import OLD
    result = Counter()
    for stem in OLD:
        if stem.startswith('tuh') or stem == 'motormovementimagery':
            continue
        by_file = Counter()
        with h5py.File(root / (stem + '.hdf5'), 'r') as f:
            for key in f:
                eeg = f[key]['eeg']
                names = [str(n.decode() if isinstance(n, bytes) else n).strip().upper()
                         for n in eeg.attrs['chOrder']]
                assert eeg.attrs['rsFreq'] == 200 and len(names) == eeg.shape[0]
                by_file.update(match(Counter(names), eeg.shape[1] // 6000))
                by_file['groups'] += 1
        result.update(by_file)
        result['files'] += 1
        result['nonempty'] += int(by_file['with_alias'] > 0)
    return dict(result)


if __name__ == '__main__':
    print(json.dumps(legacy(Path(sys.argv[1])) if len(sys.argv) == 2 else audit(*map(Path, sys.argv[1:]))))
