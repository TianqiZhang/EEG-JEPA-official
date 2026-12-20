"""Private fit-only plans. No reads from either Atlas validation split."""
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sqlite3
import numpy as np
from research.ns02.pack import DB
from research.shortcut_night.summarize import save
from .common import NEW, OLD, Q, WORK, TABLES, EXCLUDE, car, digest, sha, write_json

FIT = '1d8fc58bfb555fcd71ce25b30d21d4fcd48c98b25c2a5c3b7613f0889bd9cb15'
META = '434195dd4cb6112c55387d1fa7a38928f495f7f62575e3ac59151feb81befad7'
SLOTS = 'a8e1cd71637245f93cb7a434f39f1a22cfaffe4f89139ce3352c77a3dbbf3826'
TU = '8ba647be2e3d3deeb0889ad3faaef63351c9bbf8648f8b8d5054094e403e0e14'
P = WORK/'plans-v3'


def allowed(name):
    return bool(re.fullmatch('(ds|on|nm)[0-9]{6}',name)) and name[-6:] not in EXCLUDE


def independent(name):
    return allowed(name) and name[-6:] not in {d[-6:] for d in Q['exclude_family']}


def quota(caps, n):
    """Level-fill group counts, with input order as the deterministic tie-break."""
    a = np.asarray(caps,dtype=np.int64)
    if n<len(a) or n>a.sum() or a.min()<1:
        raise ValueError('insufficient unique windows')
    lo,hi = 0,int(a.max())+1
    while hi>lo+1:
        mid = (lo+hi)//2
        if np.minimum(a,mid).sum()<=n: lo=mid
        else: hi=mid
    q = np.minimum(a,lo)
    q[np.flatnonzero(q<a)[:int(n-q.sum())]] += 1
    assert q.sum()==n and (q<=a).all()
    return q


def proportional(big, n):
    if not len(big)<=n<=sum(big):
        raise ValueError('infeasible allocation')
    target = np.asarray(big)*n/sum(big)
    q = np.maximum(1,np.floor(target)).astype(int)
    diff = int(n-q.sum())
    if diff>=0:
        for i in np.argsort(q-target,kind='stable'):
            if diff==0: break
            if q[i]<big[i]:
                q[i]+=1
                diff-=1
    else:
        while diff<0:
            i = np.argmax(np.where(q>1,q-target,-np.inf))
            q[i]-=1
            diff+=1
    assert q.sum()==n and np.all(q<=big)
    return q


def paired_groups(multi, single, n):
    keys = sorted(multi,key=lambda k:sha(('NS03/'+k).encode()))
    caps = [len(multi[k]) for k in keys]
    big = quota(caps,min(sum(caps),Q['arms']['B2']))
    sizes = proportional(big,n)
    controls = sorted(single,key=lambda k:(len(single[k]),sha(('NS03/'+k).encode())))
    j = 0
    for i in np.argsort(sizes,kind='stable'):
        while j<len(controls) and len(single[controls[j]])<sizes[i]: j+=1
        if j==len(controls): raise ValueError('cannot match all group quotas')
        yield keys[i],controls[j],int(sizes[i]),int(big[i])
        j+=1


def atlas(root):
    assert digest(root/'fit.tsv')==META and digest(root/'slots.npy')==SLOTS
    assert json.loads((root/'manifest.json').read_bytes())['files']['fit.npy']==FIT
    mask = np.load(root/'slots.npy',mmap_mode='r')
    x = np.load(root/'fit.npy',mmap_mode='r')
    assert mask.shape==(1152000,16) and mask.dtype==bool
    assert x.shape==(len(mask),16,8,200) and x.dtype==np.float32
    good = mask[:,NEW].all(1)
    assert digest(Path('db'))==DB
    db = sqlite3.connect(Path('db').resolve().as_uri()+'?mode=ro',uri=True)
    lookup = {r:(t,sha(f'C02-P/{t}/{s}'.encode())) for r,t,s in db.execute(
        'select delivery_id,dataset_id,subject from recordings')}
    groups, origin, families = defaultdict(list), {}, []
    used = defaultdict(list)
    with (root/'fit.tsv').open() as f:
        for j,(dataset,person,record,start,family) in enumerate(csv.reader(f,delimiter='\t')):
            assert lookup[int(record)]==(dataset,person)
            assert int(person[:8],16)%10 != 0
            families.append(family)
            if not good[j] or not allowed(dataset): continue
            assert origin.setdefault(person,dataset)==dataset
            groups[person].append(j)
            used[record].append(int(start))
    assert len(families)==len(mask)
    for values in used.values():
        assert (np.diff(sorted(values))>=1600).all()
    return groups,origin,np.asarray(families)


def checked_mask(name, source, n):
    path = WORK/f'{name}-ok.npy'
    info = json.loads((WORK/f'{name}-ok.json').read_bytes())
    if info['source']!=source or digest(path)!=info['sha'] or info['sha']!=Q[name+'_ok']:
        raise ValueError('unregistered QC')
    valid = np.load(path,allow_pickle=False)
    assert valid.dtype==bool and valid.shape==(n,) and valid.sum()==info['valid']
    return valid


def prepare():
    P.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    multi, origin, families = atlas(Path(os.environ['ATLAS']))
    tu = Path('pool_v1/2500.json')
    assert digest(tu)==TU
    manifest = json.loads(tu.read_bytes())
    rows = manifest['rows']
    assert len(rows)==300000
    valid = checked_mask('tu',manifest['data'],900000)
    eligible = checked_mask('atlas',FIT,1152000)
    multi = {k:[j for j in v if eligible[j]] for k,v in multi.items()}
    multi = {k:v for k,v in multi.items() if v}
    assert sum(map(len,multi.values()))==eligible.sum()
    multi = {k:v for k,v in multi.items() if independent(origin[k])}
    audit = json.loads((WORK/'atlas-ok.json').read_bytes())
    save(TABLES,'capacity',[dict(tueg_raw=len(valid),tueg_ok=int(valid.sum()),
        atlas_fit=len(eligible),atlas_fixed=audit['eligible'],atlas_ok=int(eligible.sum()),
        atlas_duplicates=audit['duplicate'],independent_candidates=sum(map(len,multi.values())),
        groups=len(multi),sources=len(set(origin[k] for k in multi)))])
    single = defaultdict(list)
    for j,(person,_,_) in enumerate(rows):
        single[person].extend(k for k in range(3*j,3*j+3) if valid[k])
    rng = np.random.default_rng(303)
    pairs = list(paired_groups(multi,single,Q['arms']['B1']))
    for k in sorted(multi): rng.shuffle(multi[k])
    for k in sorted(single): rng.shuffle(single[k])
    sizes = [v[2] for v in pairs]
    arms = dict(B0=[single[b][:q] for a,b,q,_ in pairs],B1=[multi[a][:q] for a,b,q,_ in pairs])
    caps = [len(multi[a]) for a,b,q,_ in pairs]
    if sum(caps)>=Q['arms']['B2']:
        big = np.array([v[3] for v in pairs])
        assert np.all(big>=sizes)
        arms['B2'] = [multi[a][:k] for (a,b,q,_),k in zip(pairs,big)]
    info = []
    assert all(len(a)==len(b) for a,b in zip(arms['B0'],arms['B1'],strict=True))
    if 'B2' in arms:
        assert all(a==b[:len(a)] for a,b in zip(arms['B1'],arms['B2'],strict=True))
    for arm,blocks in arms.items():
        ix = np.asarray([j for part in blocks for j in part],dtype=np.int64)
        group = np.repeat(np.arange(len(blocks)),list(map(len,blocks)))
        assert len(np.unique(ix))==len(ix)==Q['arms'][arm]
        order = np.argsort(ix)
        path = P/(arm+'.npz')
        np.savez(path,ix=ix[order],group=group[order])
        sources = Counter()
        for (a,b,_,_),v in zip(pairs,blocks):
            sources['TUEG' if arm=='B0' else origin[a]] += len(v)
        fam = Counter({'clinical':len(ix)}) if arm=='B0' else Counter(families[ix])
        info.append(dict(arm=arm,windows=len(ix),hours=len(ix)/450,groups=len(blocks),
                         max_windows=max(map(len,blocks)),sources=len(sources),
                         largest_source=max(sources.values()),families=json.dumps(fam,sort_keys=True),
                         plan=digest(path)))
    save(TABLES,'pools',info)
    write_json(P/'plans.json',{r['arm']:r['plan'] for r in info})
    for r in info: print(r,flush=True)


def project(x, atlas_input):
    """Project on the channel axis and return common-average µV/100."""
    idx = NEW if atlas_input else OLD
    assert x.shape[1:]==(16 if atlas_input else 19,8,200)
    out = car(x[:,idx].reshape(len(x),15,-1)).reshape(len(x),15,8,200)
    return out if atlas_input else out/100


if __name__=='__main__':
    os.umask(0o077)
    prepare()
