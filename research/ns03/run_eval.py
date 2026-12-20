"""Restartable DEV-only evaluation. One persistent worker per lane."""
import argparse
import fcntl
import os
import subprocess
import sys
import time

import numpy as np
import torch
from .common import Q, WORK, TABLES
from .evaluate import OUT, TASKS, aggregate, evaluate, e
from .paired import idle

CELLS = ('B0','B1','init')
ORDER = ('words','picture','eyes','sleep','auditory','visual')


def jobs():
    assert set(ORDER)==set(TASKS) and not Q['open_r07']
    return [(cell,seed,task) for task in ORDER for seed in Q['seeds'] for cell in CELLS]


def check(job,mode):
    cell,seed,task=job
    keys = {'Z','simple'} if mode=='frozen' else {'Z'}
    if task not in e.STATES:
        keys.update([k+'_pre' for k in keys])
    with np.load(OUT/f'{cell}.{seed}.{task}.{mode}.npz') as z:
        assert set(z.files)==keys|{'token'}
        for k in keys:
            a=z[k]
            assert a.shape==(Q['draws'],dict(eyes=13,sleep=16,words=26,picture=31,
                                             auditory=43,visual=39)[task])
            assert np.isfinite(a).all() and a.min()>=0 and a.max()<=100


def worker(mode,lane,count):
    torch.set_num_threads(2)
    assigned=jobs()[lane::count]
    # Visit the initial smoke cell last so its checkpoint can be reused.
    if lane==0: assigned=assigned[1:]+assigned[:1]
    for job in assigned:
        start=time.time()
        evaluate(*job,mode,'cuda' if mode=='full' else 'cpu')
        check(job,mode)
        print('done',mode,*job,round(time.time()-start,2),flush=True)


def run(gpus,cpu,streams,wait_first):
    assert cpu>0 and len(gpus)==len(set(gpus)) and min(gpus)>=0
    TABLES.mkdir(parents=True,exist_ok=True)
    cache=WORK/'kernels'
    cache.mkdir(exist_ok=True)
    children=[]
    if not all(idle(g) for g in gpus[int(wait_first):]):
        raise RuntimeError('assigned GPU already in use')
    for mode,devices in [('frozen',['']*cpu),('full',gpus*streams)]:
        lanes=list(enumerate(devices))
        if mode=='full' and wait_first:
            lanes.sort(key=lambda p:p[1]==gpus[0])
        for i,g in lanes:
            if mode=='full' and wait_first and i==0:
                while not idle(g):
                    time.sleep(10)
                print('first GPU available',flush=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                     PYTORCH_KERNEL_CACHE_PATH=str(cache.resolve()))
            with (WORK/f'{mode}-{i}.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-u','-m','research.ns03.run_eval',
                                    '--lane',mode,str(i),str(len(devices))],
                                   env=env,stdout=log,stderr=subprocess.STDOUT)
            print('start',mode,i,g,p.pid,flush=True)
            children.append(p)
    status=[p.wait() for p in children]
    if any(status):
        raise RuntimeError(f'partial queue, inspect workers and restart: {status}')
    aggregate(['B0','B1'])
    print('summary complete',time.ctime(),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    if not __debug__: raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',type=int,nargs='+')
    parser.add_argument('--cpu',type=int,default=6)
    parser.add_argument('--lane',nargs=3)
    parser.add_argument('--streams',type=int,choices=[1,2,3],default=1)
    parser.add_argument('--wait-first',action='store_true')
    args=parser.parse_args()
    if args.lane:
        m,i,n=args.lane
        assert m in ('full','frozen') and 0<=int(i)<int(n)
        worker(m,int(i),int(n))
    elif args.gpus:
        with (WORK/'evaluation.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.gpus,args.cpu,args.streams,args.wait_first)
    else:
        parser.error('explicit GPUs required')
