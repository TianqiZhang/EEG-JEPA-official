"""Bounded private fallback queue. Never starts work on an occupied card."""
import os, time, sys
from pathlib import Path
from queue_night import free, launch, end, arms, seeds

def drive(items,deadline,devices,logdir):
    active = {}
    logdir.mkdir(exist_ok=True)
    while (items and time.time()<deadline) or active:
        for g in devices:
            if g in active:
                job,p = active[g]
                if p.poll() is None:
                    continue
                print('exit',job,p.returncode,flush=True)
                del active[g]
            if not items or time.time()>=deadline or not free(g):
                continue
            key,args = items.pop(0)
            active[g] = key,launch(g,args,logdir/f'{key}.log')
        if not active and items:
            print('No idle devices, pending',items)
            break
        time.sleep(8)
    print('not launched',items,flush=True)

if __name__=='__main__':
    mode = sys.argv[1]
    devices = list(map(int,sys.argv[2].split(',')))
    items = []
    deadline = end-2400
    if mode=='extend':
        for seed in seeds:
            for arm in ['A',*arms]:
                if not Path(f'standby/{seed}-{arm}/done.json').exists():
                    items.append((f'{seed}-{arm}',['resume_host.py',str(seed),arm]))
        deadline -= 2400
    elif mode=='fixed':
        for seed in seeds:
            if not Path(f'{seed}-Fixed/done-4000.json').exists():
                items.append((str(seed),['fixed.py',str(seed)]))
        deadline -= 2400
    else:
        for name in mode.split(','):
            keys = [k for k in sys.argv[3:] if not Path(f'{name}/{k}.json').exists()]
            for i in range(0,len(keys),3):
                batch = keys[i:i+3]
                items.append((f'{name}-{batch[0]}',['standby.py',name,*batch]))
    drive(items,deadline,devices,Path('logs'))
