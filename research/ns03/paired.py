"""Run only B0/B1 in pairs on explicitly assigned, otherwise idle GPUs."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import Q, WORK
from .train import RUNS, revision


def verify(seed, n=200):
    folders = [RUNS/f'{arm}.{seed}' for arm in ('B0','B1')]
    rows = []
    for folder in folders:
        path = folder/'trace.jsonl'
        if not path.exists():
            return False
        with path.open('rb') as f:
            lines = [f.readline() for _ in range(n)]
        if not lines[-1].endswith(b'\n'):
            return False
        rows.append([json.loads(line) for line in lines])
    configs = [json.loads((p/'config.json').read_bytes()) for p in folders]
    a,b = configs
    assert a['init']==b['init'] and a['code']==b['code']==revision()
    assert a['queue']==b['queue']==Q and a['seed']==b['seed']==seed
    assert a['arm']=='B0' and b['arm']=='B1'
    for i,(x,y) in enumerate(zip(*rows,strict=True),1):
        assert i==x['step']==y['step'] and x['batch']==y['batch']
        assert all(math.isfinite(r[k]) for r in (x,y) for k in ('grad','loss'))
    return True


def idle(gpu):
    text = subprocess.check_output(['nvidia-smi','-i',str(gpu),
        '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    used,util = map(int,text.split(','))
    return used<64 and util==0


def main(gpus,workers):
    assert len(set(gpus))==len(gpus)==4 and min(gpus)>=0
    assert Q['seeds']==[42,137,3072]
    procs = {}
    verified = set()
    pending = list(Q['seeds'])
    pairs = [gpus[:2],gpus[2:]]
    while pending or procs:
        for seed,children in list(procs.items()):
            for p in children:
                if p.poll() not in (0,None):
                    raise RuntimeError(f'failed process {p.pid}, no further launches')
            if seed not in verified and verify(seed):
                print('verified paired initialization and first 200 steps',seed,flush=True)
                verified.add(seed)
            if all(p.poll()==0 for p in children):
                assert seed in verified
                seals = [json.loads((RUNS/f'{a}.{seed}'/'complete.json').read_bytes())
                         for a in ('B0','B1')]
                assert seals[0]['stream']==seals[1]['stream']
                print('completed and matched',seed,flush=True)
                del procs[seed]
        for pair in pairs:
            if not pending or (pending[0]!=42 and 42 not in verified):
                break
            if any(p.gpu in pair for children in procs.values() for p in children):
                continue
            if not all(idle(g) for g in pair):
                continue
            seed=pending.pop(0)
            children = procs[seed] = []
            for arm,gpu in zip(('B0','B1'),pair,strict=True):
                name = f'{arm}.{seed}'
                if (RUNS/name/'complete.json').exists():
                    continue
                with (WORK/f'{name}.log').open('a') as log:
                    p = subprocess.Popen([sys.executable,'-u','-m','research.ns03.train',
                            arm,str(seed),'--workers',str(workers)],
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),
                            stdout=log,stderr=subprocess.STDOUT)
                p.gpu=gpu
                children.append(p)
                print('started',name,gpu,p.pid,time.time(),flush=True)
        time.sleep(10)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',type=int,nargs=4,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    with (WORK/'paired.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args.gpus,args.workers)
