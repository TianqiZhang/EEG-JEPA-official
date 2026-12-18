"""Restartable, separate evaluation jobs. Never touches the pretraining scheduler."""
import os,sys,time,traceback,fcntl
from pathlib import Path
import torch
from research.ns02 import evaluate as e

SEEDS=(42,137,3072)
STEPS={'A0':4000,'A1':20000,'A2':4000,'A3':20000,'A4':20000,'A5':100000}
CORE=('eyes','words','sleep')
EXTRA=('laser','picture','mmeyes','alternate','execute','imagine','icu','covid')
ALL=CORE+EXTRA+('mi','erp')

def tags():
    for cell,step in [('A0',0),*STEPS.items(),('A5',4000),('A5',20000),('A5',50000)]:
        for s in SEEDS:
            p=Path('runs')/f'{cell}.{s}'
            if not (p/f'student-{step}.pt').exists(): continue
            if step==STEPS[cell] and not (p/'complete.json').exists(): continue
            yield f'{cell}.{s}.{step}'

def frozen_jobs():
    for jobs in [CORE,EXTRA,('mi','erp')]:
        for tag in tags():
            for task in jobs:
                if Path('ns02dev',task+'.npz').exists():
                    suffix='_pre' if task in ('words','laser','picture','execute','imagine','mi','erp') else ''
                    if not Path('frozen',tag+'.'+task+suffix+'.npz').exists():
                        yield (tag,task)

def adaptation_jobs(extended=False):
    tiers=[(CORE,'full',('init','A0','A5'),('16','64','all'),3),
           (CORE,'full',('init','A0','A5'),('16','64'),5),
           (CORE,'last',('init','A0','A5'),('16','64','all'),3),
           (CORE,'full',('A3','A4'),('16','64','all'),3),
           (CORE,'last',('A3','A4'),('16','64','all'),3)]
    if extended:
        tiers+=[(EXTRA,'full',('init','A0','A5'),('16','64','all'),3),
                (CORE,'full',('init','A0','A5'),('4','256'),3)]
    available=set(tags())
    for tasks,mode,cells,budgets,n in tiers:
        for b in budgets:
            for draw in range(1 if b=='all' else n):
                for task in tasks:
                    f=Path('ns02dev',task+'.npz')
                    if not f.exists(): continue
                    with e.np.load(f) as d:
                        if b not in d: continue
                    for s in SEEDS:
                        for cell in cells:
                            tag=f'A0.{s}.0' if cell=='init' else f'{cell}.{s}.{STEPS[cell]}'
                            if tag not in available: continue
                            if not Path('adapt',mode,f'{tag}.{task}.{b}.{draw}.npz').exists():
                                yield tag,task,mode,b,draw

def main(kind,watch=False):
    os.umask(0o077)
    torch.set_num_threads(int(os.getenv('NS_THREADS','2')))
    folder=Path('worklocks')
    folder.mkdir(exist_ok=True)
    failed=set()
    while True:
        done=0
        frozen=kind=='frozen'
        jobs=frozen_jobs() if frozen else adaptation_jobs(kind=='extended')
        for job in jobs:
            if job in failed: continue
            key='-'.join(map(str,job))
            with (folder/key).open('a') as lock:
                try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: continue
                try:
                    if frozen: e.freeze(*job,'cpu')
                    else: e.adapt(*job)
                    done+=1
                except Exception:
                    failed.add(job)
                    traceback.print_exc()
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
        if not watch: break
        if done==0: time.sleep(180)
    print('failed',sorted(failed),flush=True)

if __name__=='__main__':
    main(sys.argv[1],'watch' in sys.argv)
