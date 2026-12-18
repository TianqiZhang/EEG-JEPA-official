"""Larger prefetch, identical ordered StepMasks indices. CPU-only latency probe."""
import time,sys,json
from pathlib import Path
import torch
from research.train import StepMasks,fingerprint


def stream(seed,batch,cursor,stop,workers):
    loader=torch.utils.data.DataLoader(
        StepMasks(seed,batch,cursor,stop),batch_size=None,num_workers=8,
        generator=torch.Generator().manual_seed(seed),multiprocessing_context='spawn',
        prefetch_factor=6)
    return iter(loader)


def proof():
    t=time.perf_counter()
    from research.ns02.runner import Nested
    pool=Nested(100)
    trace=list(map(json.loads,Path('runs/A0.42/trace.jsonl').read_text().splitlines()[:150]))
    assert len(trace)==150
    waits=[]
    iterator=stream(42,128,0,150,4)
    for i,row in enumerate(trace,1):
        start=time.perf_counter()
        step,c,y=next(iterator)
        elapsed=time.perf_counter()-start
        ix,_=pool.sample(420000000+10*i,128)
        assert step==i and fingerprint(ix,c,y)==row['batch']
        if i>10: waits.append(elapsed)
        time.sleep(.44)
    report=dict(matches=len(trace),wait=sum(waits)/len(waits),worst=max(waits),
                old=sum(v['io'] for v in trace[10:])/140,elapsed=time.perf_counter()-t)
    print(report)
    Path('feed.json').write_text(json.dumps(report))


if __name__=='__main__':
    proof()
