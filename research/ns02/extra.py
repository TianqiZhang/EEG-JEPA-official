"""Independent DEV admission. Run inside private workspace."""
import os,sys,csv,json,hashlib,sqlite3
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py
from scipy.signal import resample_poly
from research.eyes import NAMES,inside
from research.ns01_data import DB
from research.p01 import DRAWS

def sha(x): return hashlib.sha256(x).hexdigest()

def clean(x):
    x=x.astype(float)
    x-=x.mean(0)
    return x.astype('f4')

def ok(x,w):
    return x.shape==(19,w) and np.isfinite(x).all() and abs(x).max()<100 and np.ptp(x,axis=1).min()>1e-6

def pair(wave,i,w):
    v=wave[:,i-w:i+w]
    if ok(v[:,:w],w) and ok(v[:,w:],w):
        return np.stack([v[:,:w],v[:,w:]])

def designs(who,y,test):
    ans={}
    for b in (4,16,64,256,'all'):
        rows=[]
        for seed in DRAWS[:1] if b=='all' else DRAWS:
            rng=np.random.default_rng(seed)
            people=rng.permutation(np.unique(who[~test]))
            sets=[]
            for label in (0,1):
                indices=[rng.permutation(np.flatnonzero((who==p)&(y==label))) for p in people]
                ix=np.array([i for group in zip(*(g for g in indices if len(g))) for i in group],int)
                if b!='all' and len(ix)<b: break
                sets.append(ix if b=='all' else ix[:b])
            if len(sets)==2:
                v=np.concatenate(sets)
                assert not test[v].any() and len(v)==len(set(v))
                rows.append(v)
        if rows: ans[str(b)]=np.stack(rows)
    return ans

def emit(task,candidates):
    seen=defaultdict(list)
    for i,(test,x,y) in enumerate(candidates):
        for v in x.reshape(-1,19,x.shape[-1]):
            seen[sha(v.tobytes())].append(i)
    bad={i for ids in seen.values() if len(ids)>1 for i in ids}
    cases=[r for i,r in enumerate(candidates) if i not in bad]
    if not cases:
        print(task,'empty',flush=True)
        return
    x=np.concatenate([r[1] for r in cases])
    y=np.concatenate([r[2] for r in cases])
    test=np.concatenate([np.repeat(r[0],len(r[2])) for r in cases])
    who=np.concatenate([np.repeat(i,len(r[2])) for i,r in enumerate(cases)])
    counts=[sum(r[0]==t for r in cases) for t in (False,True)]
    by_class=[[len(set(who[(test==t)&(y==k)])) for k in (0,1)] for t in (False,True)]
    eligible=counts[0]>=32 and counts[1]>=20 and min(map(min,by_class))>=8
    print(task,'excluded',len(bad),'fit/test',counts,by_class,'score',eligible,flush=True)
    if eligible:
        np.savez(Path('ns02dev')/(task+'.npz'),x=x,y=y,test=test,who=who,**designs(who,y,test))

def order(source,ids):
    ids=sorted(ids,key=lambda i:sha(('NS02/'+source+'/'+i).encode()))
    return {p:j>=2*len(ids)//3 for j,p in enumerate(ids)}

def motor(path,short=False):
    import mne
    split=order('EEGMMIDB',sorted({v.split('/')[0] for v in (path/'RECORDS').read_text().splitlines() if v}))
    def subject(p):
        import warnings
        results={}
        for task,runs,count in [('mmeyes',[1,2],1),('execute',[3,7,11],8),('imagine',[4,8,12],8)]:
            if short:
                if task=='mmeyes': continue
                count=4
            keep=[[],[]]
            for r in runs:
                with mne.io.read_raw_edf(path/p/f'{p}R{r:02d}.edf',preload=False,verbose='ERROR') as raw:
                    if raw.info['sfreq']!=160: continue
                    ch=[c.strip('.').upper() for c in raw.ch_names]
                    if not set(NAMES)<=set(ch): continue
                    w=clean(resample_poly(raw.get_data(picks=[ch.index(c) for c in NAMES])*1e6,5,4,axis=1))
                    if r<3:
                        for j in range(0,w.shape[1]-5999,6000):
                            if ok(w[:,j:j+6000],6000):
                                keep[r-1].append(w[None,:,j:j+6000].copy())
                                break
                    else:
                        for a in raw.annotations:
                            if a['description'] not in ('T1','T2') or a['duration']<2: continue
                            u=pair(w,round(a['onset']*200),200 if short else 400)
                            if u is not None: keep[int(a['description'][1])-1].append(u)
            if min(map(len,keep))>=count:
                results[task]=(split[p],np.stack(keep[0][:count]+keep[1][:count]),np.repeat([0,1],count))
        return results
    with ThreadPoolExecutor(3) as pool:
        result=list(pool.map(subject,split))
    for task in ('mmeyes','execute','imagine'):
        if short and task=='mmeyes': continue
        emit(task,[v[task] for v in result if task in v])

def events(f,task):
    with f.open(encoding='utf-8-sig') as h:
        e=list(csv.DictReader(h,delimiter='\t'))
    codes=dict(laser=['S32','S33'],picture=['20','23'],alternate=['S20','S21'])[task]
    items=[]
    for v in e:
        k=v['value'].replace(' ','')
        if k not in codes: continue
        assert abs(float(v['sample'])-float(v['onset'])*1000)<=.51
        items.append((float(v['sample']),codes.index(k)))
    if task=='laser':
        marker=f.with_name(f.name.replace('_events.tsv','_eeg.vmrk'))
        marks=[]
        for line in marker.read_text(errors='replace').splitlines():
            if not line.startswith('Mk') or '=' not in line: continue
            fields=line.split('=',1)[1].split(',')
            k=fields[1].replace(' ','')
            if k in codes: marks.append((int(fields[2])-1,codes.index(k)))
        if marks!=items: return []
    if task=='alternate':
        if [v for _,v in items]!=[0,1]*4 or not np.allclose(np.diff([i for i,_ in items]),60000,atol=1000): return []
    return items

def acquisition_start(pos,length):
    # parent_output_start is relative to a continuous parent, which can start
    # after a BIDS boundary. TSV markers use the original sample clock.
    lo=pos['start_sample_fractional']
    assert pos['achieved_output_sfreq']==200
    assert abs(pos['start_seconds']*1000-lo)<.51
    assert abs((pos['stop_sample_fractional']-lo)/5-length)<1.01
    return lo/5


def read(root,bids,row,task,count):
    raw=inside(root,row['admission']).read_bytes()
    assert not row['admission_sha256'] or sha(raw)==row['admission_sha256']
    a=json.loads(raw)
    b=a['binding']
    p=b['plan']
    assert p['dataset_id']==row['dataset_id'] and p['relative_path']==row['relative_path']
    sig=p['source_signature']
    if sig['kind']!='continuous': return
    clinical=task in ('covid','icu')
    if not clinical:
        if sig['sfreq']!=1000: return
        items=events(inside(bids,row['relative_path'].rsplit('_eeg.',1)[0]+'_events.tsv'),task)
        if not items: return
    f=inside(root,row['output'])
    st=f.stat()
    assert st.st_size==row['output_bytes']==b['size'] and abs(st.st_mtime_ns-b['mtime_ns'])<=100
    def name(c):
        return dict(T3='T7',T4='T8',T5='P7',T6='P8').get(c.upper(),c.upper())
    keep=[[],[]]
    with h5py.File(f,'r') as h:
        assert h.attrs['sfreq']==200 and h.attrs['unit']=='uV' and h.attrs['complete'] and h.attrs['schema']==row['output_schema']
        for s in a['segments']:
            if s['status']!='ACCEPT' or 'pre_record_exclusion_status' in s: continue
            if not set(NAMES)<=set(map(name,s['effective_channels'])): continue
            g=h[s['group']]
            ch=list(map(name,g['channel_names'].asstr()[:]))
            if any(ch.count(c)!=1 for c in NAMES): continue
            idx=[ch.index(c) for c in NAMES]
            start=s['output_start']
            length=s['output_stop']-start
            if 'parent_output_start' in s:
                lo=s['parent_output_start']
                if not clinical:
                    pos=json.loads(g.attrs['source_position_json'])
                    if task=='laser':
                        lo=acquisition_start(pos,length)
                    elif abs(pos['start_sample_fractional']-lo*5)>.51:
                        continue
            else: lo=round(s['start_seconds']*200)
            if clinical:
                for j in range(0,length-5999,6000):
                    if task=='covid' and lo+j+6000>480*200: break
                    w=clean(g['eeg'][:,start+j:start+j+6000][idx])
                    if ok(w,6000): return w[None,None]
                continue
            spans=[]
            for onset,k in items:
                t=round(onset/5-lo)
                l,r=(t+1000,t+7000) if task=='alternate' else (t-200,t+200)
                if 0<=l and r<=length: spans.append((l,r,k))
            if not spans: continue
            # Read one contiguous block to avoid per-event network seeks.
            first,last=spans[0][0],spans[-1][1]
            data=g['eeg'][:,start+first:start+last][idx]
            end=0
            for l,r,k in spans:
                if l<end or len(keep[k])>=count: continue
                w=clean(data[:,l-first:r-first])
                if task=='alternate': v=w[None] if ok(w,6000) else None
                else: v=pair(w,200,200)
                if v is not None:
                    keep[k].append(v)
                    end=r
            if min(map(len,keep))==count: return keep

def platform(root,bids,task):
    d,cond,count=dict(laser=('on005280','223ByBP',2),picture=('on006866','EmotionProcessingandRegulationtask',8),
                      alternate=('on008302','rest',1),icu=('nm000289','icu',1),covid=('on008082','COVID',1))[task]
    db=Path('dev')/f'records-{DB}.sqlite'
    assert sha(db.read_bytes())==DB
    c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    c.row_factory=sqlite3.Row
    people=defaultdict(list)
    for r in c.execute('select * from recordings where dataset_id=? and task=? order by relative_path',(d,cond)):
        people[r['subject']].append(r)
    bids=bids/d
    with (bids/'participants.tsv').open(encoding='utf-8-sig') as h:
        meta={v['participant_id'][4:]:v for v in csv.DictReader(h,delimiter='\t')}
    strata=defaultdict(list)
    clinical=task in ('covid','icu')
    labels={}
    for sid in people:
        m=meta[sid]
        if task=='icu': labels[sid]=['Good','Poor'].index(m['outcome'])
        if task=='covid': labels[sid]=['Control','Covid'].index(m['group'])
        strata[m.get('hospital',''),labels.get(sid,0)].append(sid)
    split={k:v for ids in strata.values() for k,v in order(d,ids).items()}
    print(task,len(split),flush=True)
    duplicate=Counter(m.get('Pre_ID',s) for s,m in meta.items())
    def one(p):
        if duplicate[meta[p].get('Pre_ID',p)]>1: return
        rows=people[p]
        n=3 if task=='laser' else 1
        if len(rows)<n: return
        vv=[read(root,bids,r,task,count) for r in rows[:n]]
        if any(v is None for v in vv): return
        if clinical: return split[p],vv[0],np.array([labels[p]])
        return split[p],np.stack([w for k in (0,1) for v in vv for w in v[k]]),np.repeat([0,1],count*n)
    with ThreadPoolExecutor(3) as pool:
        emit(task,[v for v in pool.map(one,split) if v is not None])

if __name__=='__main__':
    os.umask(0o077)
    Path('ns02dev').mkdir(exist_ok=True)
    if sys.argv[1]=='motor': motor(Path(sys.argv[2]),'short' in sys.argv)
    else: platform(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[1])
