"""Run inside private night, arguments are official datasets and BIDS root."""
import json, csv, sqlite3, sys, hashlib
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py
from research.eyes import inside,NAMES
from research.ns01_data import DB
from cache import sha

TASKS={'on003602':['REST'],'on006040':['EOOFF','ECOFF'],'nm000114':['eyesOpen','eyesClosed']}
def digest(x):
    return hashlib.sha256(x).hexdigest()

def extract(row,root,raw):
    d=row['dataset_id']
    adm=inside(root,row['admission']).read_bytes()
    assert not row['admission_sha256'] or digest(adm)==row['admission_sha256']
    a=json.loads(adm)
    b=a['binding']
    p=b['plan']
    assert p['dataset_id']==d and p['relative_path']==row['relative_path']
    assert p['source_signature']['kind']=='continuous'
    spans=[(TASKS[d].index(row['task']),0,10**10)]
    if d=='on003602':
        f=inside(raw/d,row['relative_path'].rsplit('_eeg.',1)[0]+'_events.tsv')
        with f.open(encoding='utf-8-sig') as h:
            ev=[v for v in csv.DictReader(h,delimiter='\t') if v['trial_type'].startswith(('Eyes','EndOfRest'))]
        if [v['trial_type'] for v in ev]!=['EyesClose1','EyesOpen1','EyesClose2','EyesOpen2','EndOfRest']:
            return {}
        t=[int(v['sample']) for v in ev]
        assert all(abs(float(v['onset'])*1000-i)<=.51 for i,v in zip(t,ev))
        spans=[(1-j%2,(i+4)//5+1000,k//5-1000) for j,(i,k) in enumerate(zip(t,t[1:]))]
    wide="wide" in sys.argv
    def clean(c):
        c=c.upper()
        c=c.removeprefix('EEG ').removesuffix('-LE') if d=='nm000114' else c
        return dict(T3='T7',T4='T8',T5='P7',T6='P8').get(c,c)
    ans={}
    path=inside(root,row['output'])
    st=path.stat()
    assert st.st_size==b['size']==row['output_bytes'] and abs(st.st_mtime_ns-b['mtime_ns'])<=100
    with h5py.File(path,'r') as h:
        attr=h.attrs
        assert attr['complete'] and attr['sfreq']==200 and attr['unit']=='uV' and attr['schema']==row['output_schema']
        assert attr['reference']=={'on003602':'common','nm000114':'n/a','on006040':'FCz'}[d]
        for s in a['segments']:
            if s['status']!='ACCEPT' or 'pre_record_exclusion_status' in s: continue
            cols=list(map(clean,s['effective_channels']))
            if any(cols.count(c)!=1 for c in NAMES): continue
            g=h[s['group']]
            names=list(map(clean,g['channel_names'].asstr()[:]))
            assert len(set(names))==len(names)
            lo=s['parent_output_start']
            if d=='on003602':
                pos=json.loads(g.attrs['source_position_json'])
                assert g.attrs['source_sfreq']==1000 and abs(pos['start_sample_fractional']-lo*5)<.01
            for label,i,k in spans:
                if label in ans: continue
                for j in range(max(i,lo),min(k,s['parent_output_stop'])-5999,200 if wide else 6000):
                    start=j-lo+s['output_start']
                    if j==max(i,lo):
                        buf=g['eeg'][:,start:start+min(k,s['parent_output_stop'])-j][[names.index(c) for c in NAMES]].astype('f4')
                    offset=j-max(i,lo)
                    x=buf[:,offset:offset+6000].copy()
                    assert x.shape==(19,6000)
                    if np.isfinite(x).all() and abs(x).max()<(300 if wide else 100) and np.ptp(x,axis=1).min()>1e-6:
                        ans[label]=(x,(row['delivery_id'],j,digest(x.tobytes())))
                        break
    return ans

def run(root,raw,d):
    db=Path('..')/f'records-{DB}.sqlite'
    assert sha(db)==DB
    c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    c.row_factory=sqlite3.Row
    fam={}
    if d=='on003602':
        with (raw/d/'participants.tsv').open(encoding='utf-8-sig') as f:
            fam={v['participant_id'][4:]:v['FamilyNo'] for v in csv.DictReader(f,delimiter='\t')}
    groups=defaultdict(list)
    for r in c.execute('select * from recordings where dataset_id=? order by delivery_id',(d,)):
        sid=r['subject']
        group=fam[sid] if fam else sid
        if r['task'] in TASKS[d]: groups[group].append(r)
    ids=sorted(groups,key=lambda i:digest(('guard-v1/'+d+'/'+i).encode()))
    assert len(ids)=={'on003602':63,'on006040':28,'nm000114':63}[d],len(ids)
    def pair(i):
        chosen={}
        for r in groups[i]:
            v=extract(r,root,raw)
            if fam: chosen={}
            for k,val in v.items(): chosen.setdefault(k,val)
            if len(chosen)==2: return [chosen[k] for k in range(2)]
    with ThreadPoolExecutor(4) as pool:
        pairs=list(pool.map(pair,ids))
    from collections import Counter
    counts=Counter(item[1][2] for v in pairs if v for item in v)
    duplicate=[i for i,v in enumerate(pairs) if v and any(counts[item[1][2]]>1 for item in v)]
    print('collisions',len(duplicate),flush=True)
    if d=='nm000114':
        log=Path('review/overlap'+str('wide' in sys.argv)+'.json')
        log.write_text(json.dumps(duplicate))
        for f in Path('review').glob('overlap*.json'):
            duplicate.extend(json.loads(f.read_text()))
    for i in set(duplicate): pairs[i]=None
    fit=np.array([i<2*len(ids)//3 for i,v in enumerate(pairs) if v])
    d+=('_wide' if 'wide' in sys.argv else '')
    print(d,len(ids),len(fit),fit.sum(),flush=True)
    ledger=[[x[1] for x in v] for v in pairs if v]
    assert len({x[2] for v in ledger for x in v})==2*len(fit)
    np.savez('review/'+d+'.npz',x=np.array([[x[0] for x in v] for v in pairs if v]),fit=fit,ledger=ledger)
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
