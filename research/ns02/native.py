"""Bind DEV 2 s hashes back to the same continuous ACCEPT spans; private output."""
import os
import json
import sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np
from research.ns02.extra import DB, sha, inside, clean, ok, events, NAMES
from research.ns02.evaluate import read, atomic
from research.scales import names

SPANS = {30: 14, 5: 2}


def extract(wave, center, width):
    start = center - SPANS[width]*200
    if start < 0 or start+width*200 > wave.shape[1]:
        return None
    x = clean(wave[:, start:start+width*200])
    return x if ok(x, width*200) else None


def one(row, task, ledger, targets):
    root = Path(os.environ['DELIVERY'])
    raw = inside(root, row['admission']).read_bytes()
    assert not row['admission_sha256'] or sha(raw) == row['admission_sha256']
    report = json.loads(raw)
    b = report['binding']
    plan = b['plan']
    assert plan['relative_path'] == row['relative_path'] and plan['dataset_id'] == row['dataset_id']
    sig = plan['source_signature']
    if sig['kind'] != 'continuous':
        return []
    if task == 'words':
        info = ledger[row['delivery_id']]
        assert info['report'] == sha(raw) and sig['sfreq'] == 500
        items = [(info['candidates'][i]['y'], info['candidates'][i]['label'])
                 for pair in info['selected'] for i in pair]
    else:
        assert sig['sfreq'] == 1000
        tsv = inside(Path(os.environ['BIDS'])/'on006866',
                     row['relative_path'].rsplit('_eeg.',1)[0]+'_events.tsv')
        items = [(sample/5, label) for sample,label in events(tsv, 'picture')]
    path = inside(root, row['output'])
    st = path.stat()
    assert st.st_size == row['output_bytes'] == b['size'] and abs(st.st_mtime_ns-b['mtime_ns']) <= 100
    results = []
    with h5py.File(path, 'r') as h:
        assert h.attrs['sfreq']==200 and h.attrs['unit']=='uV' and h.attrs['complete']
        assert h.attrs['schema'] == row['output_schema']
        for seg in report['segments']:
            if seg['status']!='ACCEPT' or 'pre_record_exclusion_status' in seg:
                continue
            if not set(NAMES) <= set(names(seg['effective_channels'])):
                continue
            g = h[seg['group']]
            ch = names(g['channel_names'].asstr()[:])
            if not all(ch.count(c)==1 for c in NAMES):
                continue
            start, stop = seg['output_start'], seg['output_stop']
            if 'parent_output_start' in seg:
                pos = json.loads(g.attrs['source_position_json'])
                lo = seg['parent_output_start']
                if abs(pos['start_sample_fractional']-lo*sig['sfreq']/200) > .51:
                    continue
            else:
                lo = round(seg['start_seconds']*200)
            times = [(round(t-lo),k) for t,k in items if 200 <= round(t-lo) <= stop-start-200]
            if not times:
                continue
            wave = g['eeg'][:,start:stop][[ch.index(c) for c in NAMES]].astype('f4')
            for t,label in times:
                pair = clean(wave[:,t-200:t+200]).reshape(19,2,200).transpose(1,0,2)
                key = sha(pair.tobytes())
                if key not in targets:
                    continue
                i, y = targets[key]
                assert y == label
                results.append((i,{width:extract(wave,t,width) for width in SPANS}))
    return results


def build(task):
    x,y,who,test,_ = read(task)
    targets = {sha(v.tobytes()):(i,y[i]) for i,v in enumerate(x)}
    assert len(targets) == len(x)
    db = Path('dev')/f'records-{DB}.sqlite'
    assert sha(db.read_bytes()) == DB
    c = sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    c.row_factory = sqlite3.Row
    dataset, cond = (('on007172','words') if task=='words' else
                     ('on006866','EmotionProcessingandRegulationtask'))
    rows = list(c.execute('select * from recordings where dataset_id=? and task=? order by relative_path',
                          (dataset,cond)))
    ledger = {}
    if task=='words':
        ledger = {v['id']:v for v in json.loads(Path('dev/ns01words/ledger.json').read_bytes()) if 'selected' in v}
        rows = [r for r in rows if r['delivery_id'] in ledger]
    else:
        rows = list({r['subject']:r for r in reversed(rows)}.values())
    matched = {}
    with ThreadPoolExecutor(3) as pool:
        for n, batch in enumerate(pool.map(lambda r: one(r,task,ledger,targets),rows)):
            for i,waves in batch:
                assert i not in matched
                matched[i] = waves
            if n%20==0:
                print(task,n,len(matched),flush=True)
    print('matched',task,len(matched),len(x),flush=True)
    assert len(matched) == len(x)
    for width, offset in SPANS.items():
        ix = np.array([i for i in range(len(x)) if matched[i][width] is not None], int)
        waves = np.array([matched[i][width] for i in ix],dtype='f4').reshape(-1,19,width,200)
        np.testing.assert_array_equal(waves[:,:,offset], x[ix,-1])
        np.testing.assert_array_equal(waves[:,:,offset-1], x[ix,0])
        print(task,width,len(ix),flush=True)
        atomic(Path('native')/f'{task}-{width}.npz', ix=ix, waves=waves)


if __name__ == '__main__':
    os.umask(0o077)
    Path('native').mkdir(exist_ok=True)
    for task in ('words','picture'):
        if not all(Path('native',f'{task}-{w}.npz').exists() for w in SPANS):
            build(task)
