"""Compute vs streaming and concurrent throughput. Never writes a formal state."""
import os, sys, time, json, subprocess
import numpy as np
import torch
from research.train import EEGJEPA, StepMasks, mask_stream, update, schedule


def bench(workers):
    torch.manual_seed(42)
    m=EEGJEPA().cuda().train()
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],weight_decay=.05)
    bank=np.memmap('pool_v1/train.f32',dtype='f4',mode='r',shape=(1280,19,30,200))
    masks=mask_stream(42,128,0,48,workers)
    _,c,t=StepMasks(42,128,0,1)[0]
    x=torch.from_numpy(bank[:128].copy()).cuda()/100
    for mode in ('resident','stream'):
        times=[]
        for i in range(24 if mode=='resident' else 48):
            tic=time.perf_counter()
            if mode=='stream':
                step,c,t=next(masks)
                assert step==i+1
                x=torch.from_numpy(bank[np.random.default_rng(i).choice(len(bank),128,False)]).cuda()/100
            batch=time.perf_counter()
            log=update(m,opt,x,c.cuda(),t.cuda(),schedule(i+1,100000),'A',0,42+i,True)
            torch.cuda.synchronize()
            if i>=5:
                times.append([time.perf_counter()-tic,batch-tic])
        elapsed,io=np.mean(times,0)
        print(json.dumps(dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],mode=mode,workers=workers,
              seconds=elapsed,io=io,windows=128/elapsed,peak=torch.cuda.max_memory_allocated(),
              loss=log['loss'])),flush=True)

def free():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'])
    return [i for i,s in enumerate(raw.decode().splitlines()) if int(s.split(',')[0])<512 and int(s.split(',')[1])<5]

if __name__=='__main__':
    if len(sys.argv)>1:
        bench(int(sys.argv[1]))
    else:
        for count in (1,4):
            devices=free()[:count]
            print('available',devices,flush=True)
            procs=[subprocess.Popen([sys.executable,'-m','research.ns02.bench','4'],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i))) for i in devices]
            print('exit',[p.wait() for p in procs],flush=True)
            time.sleep(4)
