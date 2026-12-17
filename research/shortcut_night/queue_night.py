"""Finite queue, no external scheduler. Requires exclusive assignment of each selected free GPU."""
import datetime as dt
import subprocess as sp
import sys, time, os, json, shutil
from pathlib import Path

seeds = [42,137,3072]
arms = ['R','G','Q','RG','RQ','RMS']
end = dt.datetime.fromisoformat(os.environ.get('NIGHT_DEADLINE',json.loads(Path('matrix.json').read_text())['deadline'])).timestamp()

def free(gpu):
    cmd = ['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']
    return not sp.check_output(cmd,text=True).strip()

def launch(gpu,args,log):
    if not free(gpu):
        raise RuntimeError(f'device occupied {gpu}')
    if shutil.disk_usage('.').free<5*2**30:
        raise OSError('low disk')
    cmd = [sys.executable,'-u',*map(str,args)]
    print(time.strftime('%H:%M:%S'),gpu,' '.join(cmd[2:]),flush=True)
    with open(log,'a') as f:
        return sp.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=f,stderr=sp.STDOUT)

def train():
    for s in seeds:
        for a in arms:
            assert Path(f'pass/{s}-{a}.json').exists()
            if a!='RMS':
                assert Path(f'{s}-{a}/done-1000.json').exists()
    for s in seeds:
        if time.time()>end-3600:
            break
        group = []
        for gpu,a in enumerate(arms,1):
            if Path(f'{s}-{a}/done-4000.json').exists():
                continue
            if not Path(f'{s}-{a}/done-1000.json').exists():
                print('unpaired',s,a)
                continue
            if not free(gpu):
                print('occupied',gpu,s,a)
                continue
            group.append((a,launch(gpu,['night.py',s,a,4000],f'4000-{s}-{a}.log')))
        for a,p in group:
            print(s,a,p.wait(),flush=True)
        time.sleep(6)

def pending(modes,keys):
    for k in keys:
        for mode in modes:
            if not Path(f'{mode}/{k}.json').exists():
                yield mode,k

def diagnostics(gpus,keys,modes):
    jobs = list(pending(modes,keys))
    active = {}
    # Batch by mode for a single model import / pool integrity check per chunk.
    while active or jobs:
        for gpu in gpus:
            if gpu in active:
                proc,batch = active[gpu]
                if proc.poll() is None:
                    continue
                print('done',gpu,proc.returncode,batch,flush=True)
                del active[gpu]
            if not jobs or not free(gpu):
                continue
            mode = jobs[0][0]
            batch = [key for name,key in jobs if name==mode][:4]
            jobs = [(name,key) for name,key in jobs if name!=mode or key not in batch]
            args = ['probes.py'] if mode=='probe' else ['diagnose.py',mode]
            active[gpu] = (launch(gpu,args+batch,f'{mode}-{gpu}.log'),batch)
        if time.time()>end-2400:
            jobs.clear()
        if not active and jobs:
            print('no vacant device, pending',jobs)
            break
        time.sleep(5)

if __name__=='__main__':
    if sys.argv[1]=='extend':
        train()
    else:
        diagnostics(list(map(int,sys.argv[1].split(','))),sys.argv[3:],sys.argv[2].split(','))
