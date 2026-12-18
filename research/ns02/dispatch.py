"""Supervise four independent lanes; no preemption, no overwrite of finished runs."""
import subprocess,sys,time,os,json,hashlib,fcntl
from pathlib import Path
from research.ns02.bench import free

def main():
    os.umask(0o077)
    lock=Path('dispatch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=json.loads(Path(__file__).with_name('actual.json').read_text())
    hours={v['id']:v['hours'] for v in q['cells']}
    assert q['open_r07'] is False and Path('verified.json').exists()
    (Path('kernels')).mkdir(exist_ok=True)
    lanes=q['lanes']
    tags=sum(lanes,[])
    assert len(tags)==len(set(tags))==18
    active={}
    failed=set()
    while True:
        for device,(p,tag) in list(active.items()):
            if p.poll() is not None:
                print('exit',time.time(),device,tag,p.returncode,flush=True)
                if p.returncode: failed.add(tag)
                del active[device]
        pending=[tag for tag in tags if tag not in failed and not Path('runs',tag,'complete.json').exists()]
        if not pending and not active: break
        ready=json.loads(Path('locked.json').read_text())
        for device in free() if len(active)<4 else []:
            if device in active or device>=len(lanes): continue
            available=[t for t in lanes[device] if t in pending and str(hours[t.split('.')[0]]) in ready]
            if not available: continue
            tag=min(available,key=lambda t:not t.startswith('A5.'))
            print('start',time.time(),device,tag,flush=True)
            with open(tag+'.log','a') as f:
                p=subprocess.Popen([sys.executable,'-u','-m','research.ns02.runner',tag],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),PYTORCH_KERNEL_CACHE_PATH=str(Path('kernels').resolve())),
                    stdout=f,stderr=subprocess.STDOUT)
            active[device]=(p,tag)
        time.sleep(30)
    print('failed',sorted(failed),flush=True)

if __name__=='__main__':
    main()
