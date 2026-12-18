"""Aggregate audit of pool membership, isolation, training histories and resources."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
from research.ns02.evaluate import read
from research.ns02.tasks import ALL
from research.shortcut_night.summarize import save
from research.ns02.progress import snapshot

def sha(x):
    return hashlib.sha256(x).hexdigest()

def audit(out):
    locked=json.loads(Path('locked.json').read_text())
    dev=set()
    for t in ALL:
        path=Path('ns02dev')/(t+'.npz')
        if not path.exists(): continue
        x,y,who,test,d=read(t)
        if x.shape[-1]==6000:
            dev.update(sha(v.tobytes()) for v in x.reshape(-1,19,6000))
    base=Path('pool_v1')
    rows=[]
    seen=set()
    counts=Counter()
    reports=[]
    hours=sorted(map(int,locked))
    scanned=0
    for line in (base/'ledger').open():
        idx,p,r,stat,entries=json.loads(line)
        scanned=max(scanned,idx+1)
        counts.update(stat)
        for start,h in entries:
            assert h not in seen and h not in dev
            seen.add(h)
            rows.append((p,r,start))
            if len(rows)%120: continue
            level=len(rows)//120
            if level not in hours: continue
            raw=(base/f'{level}.json').read_bytes()
            assert sha(raw)==locked[str(level)]
            assert rows==list(map(tuple,json.loads(raw)['rows']))
            persons=Counter(v[0] for v in rows)
            prev=reports[-1]['groups'] if reports else 0
            reports.append(dict(hours=level,groups=len(persons),new_groups=len(persons)-prev,
                records=len(set(v[1] for v in rows)),records_scanned=scanned,unique=len(seen),
                group_minutes_median=np.median(list(persons.values()))/2,
                group_minutes_p95=np.percentile(list(persons.values()),95)/2,
                group_minutes_max=max(persons.values())/2,exact_dev_overlap=0,
                short_segments=counts['short'],channel_segments=counts['channels'],filter_segments=counts['filter'],
                peak_windows=counts['peak'],nonfinite=counts['nonfinite'],flat=counts['flat'],
                duplicates=counts['duplicate'],read_errors=sum(v for k,v in counts.items() if k.startswith('error'))))
        if len(rows)>=hours[-1]*120: break
    assert [r['hours'] for r in reports]==hours
    save(out,'pool',reports)
    training=snapshot()
    by_seed=defaultdict(set)
    for v in training:
        path=Path('runs')/v['tag']
        cfg=json.loads((path/'config.json').read_text())
        by_seed[cfg['tag'].split('.')[1]].add(cfg['init'])
        assert cfg['pool']==locked[str(v['hours'])]
        assert not v['done'] or v['target']==v['step']
        v['visits_p50'],v['visits_p95'],v['visits_max']=v.pop('visits_p50_p95_max')
    assert all(len(v)==1 for v in by_seed.values())
    save(out,'progress',training)
    resources=defaultdict(list)
    for p in Path('adapt').glob('*/*.npz'):
        cell,s,step,task,b,j,_=p.name.split('.')
        with np.load(p) as z:
            c='init' if step=='0' else cell
            resources[(p.parent.name,c,task,b)].append((float(z['seconds']),float(z['lr']),int(z['epochs']),int(not z['curve'].size)))
    adapt=[]
    for (mode,c,t,b),v in sorted(resources.items()):
        seconds,lr,epochs,fixed=np.array(v).T
        adapt.append(dict(mode=mode,cell=c,task=t,budget=b,fits=len(v),seconds=seconds.sum(),
                      fixed=int(fixed.sum()),epochs_median=np.median(epochs),
                      low=int(sum(lr==3e-5)),medium=int(sum(lr==3e-4)),high=int(sum(lr==1e-3))))
    save(out,'adapt_cost',adapt)

if __name__=='__main__':
    out=Path('tables')
    out.mkdir(exist_ok=True)
    audit(out)
