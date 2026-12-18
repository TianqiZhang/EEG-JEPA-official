"""Run bounded adaptation jobs only in a vacant lane awaiting data."""
import os,sys,time,json
from pathlib import Path
from research.ns02.tasks import adaptation_jobs,e
from research.ns02.bench import free

def main():
    os.umask(0o077)
    device=int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert device==2
    while True:
        if '2500' in json.loads(Path('locked.json').read_text()) or Path('pool_v1/complete').exists():
            return
        if Path('runs/A2.3072/complete.json').exists() and device in free(): break
        time.sleep(45)
    e.torch.set_num_threads(1)
    for job in adaptation_jobs():
        if '2500' in json.loads(Path('locked.json').read_text()) or Path('pool_v1/complete').exists():
            break
        if job[1] not in ('eyes','words','sleep') or job[2]!='full' or job[3] not in ('16','64'): continue
        print(time.time(),job,flush=True)
        e.adapt(*job)
    print('yielded',flush=True)

if __name__=='__main__':
    main()
