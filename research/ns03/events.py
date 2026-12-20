"""Read only the nominated DEV recordings. No fitting, no scoring."""
import csv
import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import h5py
import numpy as np
from scipy.io import loadmat
from research.ns02.pack import DB
from research.ns02.extra import designs
from research.ns02.evaluate import atomic
from research.shortcut_night.summarize import save
from research.pilot import inside
from .common import CH, WORK, TABLES, sha, digest, car

CANDIDATES = [('on007069','AuditoryOddball','auditory'),('on007056','VisualOddball','visual'),
              ('nm000132','MMN',None),('nm000132','P3',None),('on004574','Oddball',None)]


def code(task, value):
    if task=='auditory':
        return {'70':1,'80':0}.get(value)
    if len(value)==2 and all(c in '12345' for c in value):
        return int(value[0]==value[1])
    return None


def triggers(task, path, sig):
    tsv = path.with_name(path.name.rsplit('_eeg.',1)[0]+'_events.tsv')
    with tsv.open(encoding='utf-8-sig') as f:
        table = list(csv.DictReader(f,delimiter='\t'))
    z = loadmat(path,variable_names=['EEG','event','pnts','srate'],simplify_cells=True)
    z = z.get('EEG',z)
    if not (z['srate']==sig['sfreq']==500 and z['pnts']==sig['n_samples']
            and len(z['event'])==len(table)):
        return 'clock'
    tones = []
    for event, e in zip(z['event'],table):
        v = e['value'].strip()
        if v=='boundary':
            if float(e['onset'])>0: return 'boundary'
            continue
        k = code(task,v)
        if k is None: continue
        t = float(e['sample'])
        if (not t.is_integer() or abs(float(e['onset'])*500-t)>.51 or
                abs(float(event['latency'])-1-t)>.51 or str(event['type']).strip()!=v):
            return 'clock'
        tones.append((int(t),k))
    if any(t>=u for (t,_),(u,_) in zip(tones,tones[1:])): return 'clock'
    return [((t*2+4)//5,k) for i,(t,k) in enumerate(tones)
            if 0<i<len(tones)-1 and t-tones[i-1][0]>=250 and tones[i+1][0]-t>=250]


def inspect(row, task, root, bids):
    raw = inside(root,row['admission']).read_bytes()
    assert not row['admission_sha256'] or sha(raw)==row['admission_sha256']
    a = json.loads(raw)
    b = a['binding']
    p = b['plan']
    assert p['dataset_id']==row['dataset_id'] and p['relative_path']==row['relative_path']
    if p['source_signature']['kind']!='continuous': return 'not_continuous'
    spans = []
    for s in a['segments']:
        if s['status']!='ACCEPT' or 'pre_record_exclusion_status' in s: continue
        names = [c.upper() for c in s['effective_channels']]
        if all(names.count(c)==1 for c in CH) and s['output_stop']-s['output_start']>=160:
            spans.append(s)
    if not spans: return 'channels_or_span'
    if task is None: return 'metadata_only'
    items = triggers(task,inside(bids/row['dataset_id'],row['relative_path']),p['source_signature'])
    if isinstance(items,str): return items
    f = inside(root,row['output'])
    st = f.stat()
    assert st.st_size==row['output_bytes']==b['size'] and abs(st.st_mtime_ns-b['mtime_ns'])<=100
    candidates = []
    with h5py.File(f,'r') as h:
        assert h.attrs['sfreq']==200 and h.attrs['unit']=='uV' and h.attrs['complete']
        assert h.attrs['schema']==row['output_schema']
        for s in spans:
            g = h[s['group']]
            pos = json.loads(g.attrs['source_position_json'])
            lo = s['parent_output_start']
            if (abs(pos['start_sample_fractional']-lo*2.5)>.51 or
                    pos['achieved_output_sfreq']!=200 or g.attrs['parent_output_start']!=lo):
                return 'mapping'
            labels = [v.upper() for v in g['channel_names'].asstr()[:]]
            assert all(labels.count(c)==1 for c in CH)
            start,stop = s['output_start'],s['output_stop']
            wave = g['eeg'][:,start:stop][[labels.index(c) for c in CH]]
            for t,k in items:
                i = t-lo-start
                if i<80 or i+80>wave.shape[1]: continue
                x = car(wave[:,i-80:i+80]).reshape(15,2,80).transpose(1,0,2)
                if np.isfinite(x).all() and abs(x).max()<100 and np.ptp(x,axis=-1).min()>1e-6:
                    candidates.append((t,k,x))
    keep = []
    for label in (1,0):
        for t,k,x in sorted(candidates,key=lambda a:a[0]):
            if k==label and all(abs(t-u)>=160 for u,_,_ in keep):
                keep.append((t,k,x))
                if sum(v==label for _,v,_ in keep)==8: break
    if len(keep)!=16: return 'capacity'
    return np.stack([x for _,_,x in keep])


def main():
    root,bids = (Path(os.environ[k]).resolve() for k in ('DELIVERY','BIDS'))
    assert digest(Path('db'))==DB
    c = sqlite3.connect(Path('db').resolve().as_uri()+'?mode=ro',uri=True)
    c.row_factory = sqlite3.Row
    TABLES.mkdir(parents=True,exist_ok=True)
    (WORK/'dev').mkdir(exist_ok=True)
    result, roles = [], {}
    for d,cond,task in CANDIDATES:
        rows = list(c.execute('select * from recordings where dataset_id=? and task=?',(d,cond)))
        rows.sort(key=lambda r:sha(('NS03/'+r['subject']).encode()))
        assert len(set(r['subject'] for r in rows))==len(rows)>0
        def one(r):
            try: return inspect(r,task,root,bids)
            except Exception as ex: return 'error_'+type(ex).__name__
        with ThreadPoolExecutor(2) as pool:
            values = list(pool.map(one,rows))
        counts = Counter(v for v in values if isinstance(v,str))
        valid = {i:v for i,v in enumerate(values) if not isinstance(v,str)}
        hashes = {i:[sha(w.tobytes()) for w in v.reshape(-1,15,80)] for i,v in valid.items()}
        hits = Counter(key for arr in hashes.values() for key in arr)
        keep = [i for i in valid if all(hits[k]==1 for k in hashes[i])]
        split = np.array(keep)>=2*len(rows)//3
        fit,test = int((~split).sum()),int(split.sum())
        admit = fit>=32 and test>=20
        if admit:
            roles[task] = ({r['subject'] for r in rows},
                           {rows[i]['subject']:bool(t) for i,t in zip(keep,split)})
            x = np.pad(np.concatenate([valid[i] for i in keep]),((0,0),(0,0),(0,0),(60,60)))
            y = np.tile(np.repeat([1,0],8),len(keep))
            who = np.repeat(np.arange(len(keep)),16)
            flags = np.repeat(split,16)
            atomic(WORK/'dev'/f'{task}.npz',x=x,y=y,who=who,test=flags,**designs(who,y,flags))
        entry = dict(dataset=d,task=cond,records=len(rows),fit=fit,test=test,admitted=admit,
                     duplicates=len(valid)-len(keep),rejections=json.dumps(dict(counts),sort_keys=True))
        print(entry,flush=True)
        result.append(entry)
    save(TABLES,'events',result)
    if len(roles)==2:
        (aset,a),(vset,v) = roles.values()
        both = a.keys() & v.keys()
        save(TABLES,'family',[dict(raw_common=len(aset & vset),retained_common=len(both),
             fit_both=sum(not a[i] and not v[i] for i in both),
             test_both=sum(a[i] and v[i] for i in both),
             discordant=sum(a[i]!=v[i] for i in both))])


if __name__=='__main__':
    os.umask(0o077)
    main()
