"""B1 or B2 DEV transfer trajectories using the registered NS03 heads and label draws."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import numpy as np
import torch
from . import evaluate as ev
from .common import WORK, TABLES, Q, digest
from .paired import idle

STEPS = Q['milestones'][1:-1]
ARM = 'B1'
ROOT = WORK/'curve'
PREFIX = 'curve_'


def configure(arm):
    global ARM, ROOT, PREFIX
    assert arm in ('B1','B2')
    ARM=arm
    ROOT=WORK/('curve' if arm=='B1' else 'curve_b2')
    PREFIX='curve_' if arm=='B1' else 'curve_b2_'



ORDER = ('words','picture','eyes','sleep','auditory','visual')


def cell(step,seed,task,mode):
    dest=ROOT/f'{step}.{seed}.{task}.{mode}.npz'
    folder=ev.RUNS/f'{ARM}.{seed}'
    cfg=json.loads((folder/'complete.json').read_bytes())
    assert cfg['queue']==Q and cfg['code']==ev.revision() and cfg['seed']==seed and cfg['arm']==ARM
    path=folder/f'student-{step}.pt'
    key=digest(path)
    assert cfg['weights'][str(step)]==key
    data,stamp=ev.dataset(task)
    assert Q['dev'][task]==stamp
    token=ev.stamp_key(key,stamp)
    if dest.exists():
        with np.load(dest) as z: assert z['token']==token
        return
    state=torch.load(path,map_location='cpu',weights_only=True)
    if mode=='frozen':
        results=ev.frozen(state,data,'cpu')
    else:
        assert mode=='full'
        results={}
        name=f'{ARM}.{seed}.{step}'
        for suffix in ([''] if task in ev.e.STATES else ['','_pre']):
            sample=(data[0][:,:1],*data[1:]) if suffix else data
            output=ROOT/'negative' if suffix else ROOT
            vals=[]
            for j in range(Q['draws']):
                ev.e.adapt(name,task,mode,ev.B,j,'cuda',data=sample,weights=(state,token),
                           output=output,encoder_factory=ev.encoder)
                with np.load(output/mode/f'{name}.{task}.{ev.B}.{j}.npz') as d:
                    assert d['sha']==token
                    v=d['curve']
                    assert v.shape==(28,3) and np.isfinite(v).all()
                    i,k=np.unravel_index(v.argmax(),v.shape)
                    assert d['epochs']==i+1 and d['lr']==[3e-5,3e-4,1e-3][k]
                    vals.append(d['ba'])
            results['Z'+suffix]=np.stack(vals)
    for v in results.values():
        assert v.shape==(Q['draws'],len(np.unique(data[2][data[3]])))
        assert np.isfinite(v).all() and v.min()>=0 and v.max()<=100
    ev.e.atomic(dest,token=token,**results)


def report(mode):
    rows=[]
    families={}
    for task in ORDER:
        bank={}
        for step in Q['milestones']:
            stem='init' if not step else ARM
            for suffix in ([''] if task in ev.e.STATES else ['','_pre']):
                scores=[]
                for s in Q['seeds']:
                    f=(ROOT/f'{step}.{s}.{task}.{mode}.npz' if step in STEPS else
                       ev.OUT/f'{stem}.{s}.{task}.{mode}.npz')
                    meta=json.loads((ev.RUNS/f'{ARM if step else "B0"}.{s}'/'complete.json').read_bytes())
                    with np.load(f) as z:
                        assert z['token']==ev.stamp_key(meta['weights'][str(step)],Q['dev'][task])
                        scores.append(z['Z'+suffix])
                bank[str(step)+suffix]=np.stack(scores)
        for a,b in [(k,0) for k in Q['milestones'][1:]]+[(Q['steps'],k) for k in STEPS]:
            key=f'{a}-{b}'
            bank[key]=bank[str(a)]-bank[str(b)]
            if task not in ev.e.STATES:
                bank[key+'_pre']=bank[str(a)+'_pre']-bank[str(b)+'_pre']
                bank[key+'_post_minus_pre']=bank[key]-bank[key+'_pre']
        for key,v in bank.items():
            rows.append(dict(task=task,contrast=key,**ev.stats(v.mean(1))))
            if task in Q['primary']:
                group='state' if task in ev.e.STATES else 'event'
                families.setdefault((group,key),[]).append(v)
    assert all(len(v)==2 for v in families.values())
    ev.save(TABLES,PREFIX+mode,rows)
    ev.save(TABLES,PREFIX+mode+'_core',[dict(family=g,contrast=k,**ev.family_stats(v))
                                         for (g,k),v in families.items()])


def run(gpus):
    if len(set(gpus))!=len(gpus) or not all(idle(gpu) for gpu in gpus): raise RuntimeError('assigned card busy')
    children=[]
    for mode,n in [('frozen',6),('full',3*len(gpus))]:
        for i in range(n):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpus[i%len(gpus)]) if mode=='full' else '',
                     CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTORCH_KERNEL_CACHE_PATH=str((WORK/'kernels').resolve()))
            with (ROOT/f'{mode}.{i}.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-u','-m','research.ns03.curve',
                                    '--arm',ARM,'--lane',mode,str(i),str(n)],env=env,stdout=log,stderr=subprocess.STDOUT)
            children.append((mode,p))
    for mode in ('frozen','full'):
        status=[p.wait() for m,p in children if m==mode]
        if any(status): raise RuntimeError((mode,status))
        report(mode)
        print(mode,'complete',time.ctime(),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    assert set(ORDER)==set(ev.TASKS) and not Q['open_r07']
    parser=argparse.ArgumentParser()
    parser.add_argument('--lane',nargs=3)
    parser.add_argument('--gpu',type=int,nargs='+')
    parser.add_argument('--arm',choices=['B1','B2'],default='B1')
    args=parser.parse_args()
    configure(args.arm)
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    if args.lane:
        mode,i,n=args.lane
        jobs=[(k,s,t) for t in ORDER for k in STEPS for s in Q['seeds']]
        for job in jobs[int(i)::int(n)]:
            cell(*job,mode)
            print('done',job,flush=True)
    elif args.gpu is not None:
        with (ROOT/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.gpu)
    else:
        parser.error('explicit device required')
