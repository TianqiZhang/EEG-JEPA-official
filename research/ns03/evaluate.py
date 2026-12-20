"""CPU development checks and paired readouts. No training launched on import."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import numpy as np
import torch
from research.ns02 import evaluate as e
from research.ns02.draws import variation
from research.ns02.results import stats, save
from research.ns02.context import score
from .common import Q, OLD, WORK, TABLES, car, digest, sha, write_json
from .train import net, RUNS, revision

TASKS = Q['primary'] + Q['extra']
B = str(Q['budget'])
OUT = WORK/'eval'


# For private LAN copies the registered ID is provenance, not a receiver-side digest.
DEV_BYTES = dict(eyes=39226018,sleep=175141368,words=33210022,picture=47813382,
                 auditory=44311446,visual=41236758)


def provenance(task,path):
    if path.stat().st_mode & 0o222:
        return digest(path)  # source-side preparation
    if path.stat().st_size!=DEV_BYTES[task]:
        raise ValueError('unexpected DEV size')
    return json.loads((WORK/'dev.json').read_text())[task]


def dataset(task):
    assert task in TASKS
    path = (Path('ns02dev') if task in Q['primary'] else WORK/'dev')/(task+'.npz')
    with np.load(path) as z:
        x,y,who,test,draws = [z[k] for k in ('x','y','who','test',B)]
    assert len(x)==len(who)==len(y)==len(test) and test.dtype==bool
    if task in Q['primary']:
        assert x.shape[2]==19
        x = car(x[:,:,OLD,:])
    assert x.ndim==4 and x.shape[1]==(1 if task in e.STATES else 2)
    assert x.shape[2]==15 and x.shape[-1]==(6000 if task in e.STATES else 200)
    assert not np.intersect1d(who[test],who[~test]).size
    assert np.isfinite(x).all() and np.ptp(x,axis=-1).min()>1e-6
    for person in np.unique(who):
        assert set(y[who==person])=={0,1}
    assert draws.shape==(Q['draws'],2*Q['budget'])
    assert draws.min()>=0 and not test[draws].any() and (y[draws].sum(1)==Q['budget']).all()
    assert all(len(np.unique(ix))==len(ix) for ix in draws)
    return (x,y,who,test,{B:draws}),provenance(task,path)


def audit():
    summaries,hashes = [],{}
    seen = set()
    for task in TASKS:
        (x,y,who,test,_),hashes[task] = dataset(task)
        keys = {sha(v.tobytes()) for v in x.reshape(-1,15,x.shape[-1])}
        assert not seen.intersection(keys) and len(keys)==len(x)*x.shape[1]
        seen.update(keys)
        summaries.append(dict(task=task,fit=len(set(who[~test])),test=len(set(who[test])),
                              trials=len(x),windows=len(keys),samples=x.shape[-1],peak=float(abs(x).max())))
    TABLES.mkdir(exist_ok=True,parents=True)
    write_json(WORK/'dev.json',hashes)
    save(TABLES,'dev',summaries)
    print(summaries)


def encoder():
    return net().context_encoder


def frozen(state,data,device):
    x,y,who,test,plans = data
    model = encoder()
    model.load_state_dict(state,strict=True)
    model.eval().to(device)
    scores = {}
    with torch.no_grad():
        for j in range(x.shape[1]):
            w = x[:,j]
            long = w.shape[-1]>200
            reps = []
            for batch in torch.from_numpy(w).split(16):
                h = model(batch.to(device).reshape(len(batch),15,-1,200)/100)[-1]
                reps.append((h.mean(1) if long else h.flatten(1)).cpu().numpy())
            suffix = '' if j==x.shape[1]-1 else '_pre'
            simple = e.bands(w) if long else w.reshape(len(w),-1)
            scores['simple'+suffix] = score(simple,y,who,test,plans[B])
            z = np.concatenate(reps)
            if long:
                scores['Z'+suffix] = np.stack([e.ba(e.ridge(z[ix].astype(float),z[test].astype(float),
                    np.eye(2)[y[ix]]).argmax(1),y[test],who[test]) for ix in plans[B]])
            else:
                scores['Z'+suffix] = score(z,y,who,test,plans[B])
    return scores


def weights(cell,seed):
    arm,step = ('B0',0) if cell=='init' else (cell,Q['steps'])
    folder = RUNS/f'{arm}.{seed}'
    cfg = json.loads((folder/'complete.json').read_text())
    assert cfg['queue']==Q and cfg['arm']==arm and cfg['seed']==seed
    assert cfg['data']['plan']==Q['plans'][arm]
    ref = json.loads((RUNS/f'B0.{seed}'/'complete.json').read_text())
    assert ref['queue']==Q and ref['init']==cfg['init'] and ref['code']==cfg['code']==revision()
    assert ref['torch']==cfg['torch']
    if arm=='B1':
        assert ref['stream']==cfg['stream']
    path = folder/f'student-{step}.pt'
    key = digest(path)
    assert key==cfg['weights'][str(step)]
    return torch.load(path,map_location='cpu',weights_only=True),key


def stamp_key(key,stamp):
    return sha((key+stamp+digest(Path(__file__))+digest(Path(e.__file__))+revision()).encode())


def evaluate(cell,seed,task,mode,device):
    data,stamp = dataset(task)
    assert json.loads((WORK/'dev.json').read_text())[task]==stamp==Q['dev'][task]
    state,key = weights(cell,seed)
    token = stamp_key(key,stamp)
    name = f'{cell}.{seed}.{0 if cell=="init" else Q["steps"]}'
    OUT.mkdir(exist_ok=True)
    with (OUT/f'{name}.{task}.{mode}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest = OUT/f'{cell}.{seed}.{task}.{mode}.npz'
        if dest.exists():
            with np.load(dest) as d:
                assert d['token']==token
            return
        if mode=='frozen':
            results = frozen(state,data,device)
        else:
            assert mode=='full'
            results = {}
            for suffix in ([''] if task in e.STATES else ['','_pre']):
                # Same initialization, inner folds and budget, separately tuned heads.
                sample = (data[0][:,:1],*data[1:]) if suffix else data
                output = OUT/'negative' if suffix else OUT
                vals = []
                for j in range(Q['draws']):
                    e.adapt(name,task,mode,B,j,device,data=sample,weights=(state,token),
                            output=output,encoder_factory=encoder)
                    with np.load(output/mode/f'{name}.{task}.{B}.{j}.npz') as d:
                        vals.append(d['ba'])
                results['Z'+suffix] = np.stack(vals)
        e.atomic(dest,token=token,**results)


def family_stats(parts):
    # Independent resampling within each core task. Never pool the two PURSUE cohorts.
    rng = np.random.default_rng(9000)
    boot = []
    for v in parts:
        by_person = v.mean((0,1))
        boot.append(rng.choice(by_person,(5000,len(by_person))).mean(1))
    low,high = np.percentile(np.mean(boot,0),[2.5,97.5])
    draws = np.mean([v.mean(2) for v in parts],0)
    return dict(mean=draws.mean(),low=low,high=high,
                **{f's{k}':s.mean() for k,s in zip(Q['seeds'],draws,strict=True)},
                **variation(draws))


def aggregate(cells):
    table, core = [], {}
    hashes = json.loads((WORK/'dev.json').read_bytes())
    keys = {(a,s):weights(a,s)[1] for a in ['init',*cells] for s in Q['seeds']}
    for task in TASKS:
        assert dataset(task)[1]==hashes[task]
        for mode in ('frozen','full'):
            bank = {}
            for cell in ['init',*cells]:
                for kind in (['','_pre'] if task not in e.STATES else ['']):
                    z,base = [],[]
                    for seed in Q['seeds']:
                        with np.load(OUT/f'{cell}.{seed}.{task}.{mode}.npz') as f:
                            assert f['token']==stamp_key(keys[cell,seed],hashes[task])
                            z.append(f['Z'+kind])
                            if mode=='frozen':
                                base.append(f['simple'+kind])
                    bank[cell+kind]=np.stack(z)
                    if base:
                        np.testing.assert_array_equal(bank.setdefault('simple'+kind,np.stack(base)),base)
            if mode=='full':
                bank.update(baseline)
            else:
                baseline = {k:v for k,v in bank.items() if k.startswith('simple')}
            for a,b in [('B1','B0'),('B2','B1')]+[(a,b) for a in cells for b in ('init','simple')]:
                if a not in bank: continue
                bank[a+'-'+b] = bank[a]-bank[b]
                if a+'_pre' in bank:
                    pre = bank[a+'_pre']-bank[b+'_pre']
                    bank[a+'-'+b+'_pre'] = pre
                    bank[a+'-'+b+'_post_minus_pre'] = bank[a+'-'+b]-pre
            for k,v in bank.items():
                assert v.shape[:2]==(3,20)
                if task in Q['primary']:
                    family = 'state' if task in e.STATES else 'event'
                    core.setdefault((family,mode,k),[]).append(v)
                table.append(dict(task=task,mode=mode,contrast=k,**stats(v.mean(1)),
                                  **variation(v.mean(2))))
    assert all(len(parts)==2 for parts in core.values())
    save(TABLES,'transfer',table)
    save(TABLES,'core',[dict(family=f,mode=m,contrast=k,**family_stats(parts))
                        for (f,m,k),parts in core.items()])


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['audit','frozen','full','summary'])
    parser.add_argument('--cell',choices=['init',*Q['arms']])
    parser.add_argument('--seed',type=int,choices=Q['seeds'])
    parser.add_argument('--task',choices=TASKS)
    parser.add_argument('--b2',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action=='audit':
        audit()
    elif args.action=='summary':
        aggregate(['B0','B1','B2'] if args.b2 else ['B0','B1'])
    else:
        if not args.cell or args.seed is None or not args.task: parser.error('select cell, seed and task')
        evaluate(args.cell,args.seed,args.task,args.action,'cpu' if args.action=='frozen' else 'cuda')
