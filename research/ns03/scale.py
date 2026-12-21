"""B2 only. No changes to pretraining code or the closed B0/B1 evaluation."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from .common import Q, WORK, TABLES
from .train import RUNS, Masks, revision, fingerprint, load_data
from .paired import idle
from .run_eval import ORDER, check
from . import evaluate as ev

LOG=WORK/'scale'
SEEDS=Q['seeds']


def initial(seed):
    a,b=[json.loads((RUNS/f'{arm}.{seed}'/name).read_bytes())
         for arm,name in [('B1','complete.json'),('B2','config.json')]]
    assert a['arm']=='B1' and b['arm']=='B2' and a['seed']==b['seed']==seed
    assert a['init']==b['init'] and a['code']==b['code']==revision()
    assert a['torch']==b['torch'] and a['queue']==b['queue']==Q
    masks=Masks(seed,Q['batch'],0,200)
    with (RUNS/f'B1.{seed}'/'trace.jsonl').open() as ref, (RUNS/f'B2.{seed}'/'trace.jsonl').open() as new:
        for i in range(200):
            k,c,t=masks[i]
            for f in (ref,new):
                row=json.loads(f.readline())
                assert row['step']==k and math.isfinite(row['loss']) and math.isfinite(row['grad'])
                assert row['batch']==fingerprint(torch.tensor(row['samples']),c,t)
    print('matched initialization and 200 mask steps',seed,time.ctime(),flush=True)


def ready(seed):
    f=RUNS/f'B2.{seed}'/'trace.jsonl'
    if not f.exists(): return False
    with f.open('rb') as src:
        return all(src.readline().endswith(b'\n') for _ in range(200))


def launch(gpu,cmd,name):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),
             PYTORCH_KERNEL_CACHE_PATH=str((WORK/'kernels').resolve()))
    with (LOG/f'{name}.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','-m',*cmd],env=env,stdout=f,stderr=subprocess.STDOUT)
    print('start',name,gpu,p.pid,time.ctime(),flush=True)
    return p


def train(gpus):
    while not (WORK/'data'/'B2.json').is_file():
        if 'Traceback' in (WORK/'assemble.log').read_text(): raise RuntimeError('assembly failed')
        time.sleep(15)
    a,_=load_data('B2')
    print('warming shared B2 pages',time.ctime(),flush=True)
    # Touch one byte per page to avoid random faults on rotating storage.
    np.bitwise_or.reduce(a.view('u1').reshape(-1)[::4096])
    todo=[s for s in SEEDS
          if not (RUNS/f'B2.{s}'/'complete.json').exists()]
    running={}
    assigned={}
    checked=set()
    while todo or running:
        for g in gpus:
            if not todo: break
            if g not in assigned.values() and idle(g):
                s=todo.pop(0)
                assigned[s]=g
                running[s]=launch(g,['research.ns03.train','B2',str(s),'--workers','8'],f'B2.{s}')

        for s,p in list(running.items()):
            code=p.poll()
            if code not in (None,0): raise RuntimeError(f'failed seed {s}')
            if s not in checked and ready(s):
                initial(s)
                checked.add(s)
            if code==0:
                assert s in checked and (RUNS/f'B2.{s}'/'complete.json').exists()
                del running[s],assigned[s]
        time.sleep(10)
    for s in SEEDS:
        if s not in checked: initial(s)
        ev.weights('B2',s)
    print('training complete',time.ctime(),flush=True)


def lane(mode,index,count):
    jobs=[('B2',s,t) for t in ORDER for s in SEEDS]
    for job in jobs[index::count]:
        ev.evaluate(*job,mode,'cuda' if mode=='full' else 'cpu')
        check(job,mode)
        print('done',mode,*job,flush=True)


def evaluate(gpus):
    while True:
        available=[g for g in gpus if idle(g)]
        if available: break
        time.sleep(15)
    gpus=available[:3]
    children=[]
    for mode,devices in [('frozen',['']*6),('full',gpus*3)]:
        for i,g in enumerate(devices):
            children.append(launch(g,['research.ns03.scale','--lane',mode,str(i),str(len(devices))],
                                   f'{mode}.{i}'))
    codes=[p.wait() for p in children]
    if any(codes): raise RuntimeError(codes)
    ev.TABLES=TABLES/'scale'
    ev.TABLES.mkdir(exist_ok=True)
    ev.aggregate(['B0','B1','B2'])
    print('evaluation complete',time.ctime(),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    if not __debug__ or Q['open_r07']: raise RuntimeError('DEV only, assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',type=int,nargs='+')
    parser.add_argument('--lane',nargs=3)
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.lane:
        m,i,n=args.lane
        assert m in ('frozen','full') and 0<=int(i)<int(n)
        lane(m,int(i),int(n))
    elif args.gpus:
        assert len(set(args.gpus))==len(args.gpus) and min(args.gpus)>=0
        LOG.mkdir(exist_ok=True)
        with (LOG/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(args.gpus)
            evaluate(args.gpus)
    else: parser.error('explicit GPU assignment required')
