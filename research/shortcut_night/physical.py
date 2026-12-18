"""One fixed physical regression problem per DEV source."""
import sys,os
import torch
import numpy as np
from guard_encode import ROOT,data,weights,p,sha,digest
from panel import masks
from night import hidden
from cache import CHANNELS
from summarize import save,interval,SEEDS
from pathlib import Path

def targets(x):
    power=abs(np.fft.rfft(x.astype(float)))**2
    bands=[np.log(power[...,a:b].mean(-1)+1e-12) for a,b in [(1,4),(4,8),(8,13),(13,30),(30,45)]]
    e=np.log((x.astype(float).reshape(*x.shape[:-1],2,100)**2).mean(-1)+1e-12)
    return np.stack(bands+[e[...,1]-e[...,0]],-1)

def layout(x,fit):
    from cache import graph
    graph()
    lines=Path(os.environ['ELC']).read_text().splitlines()
    v=dict(zip(map(str.upper,lines[lines.index('Labels')+1:]),lines[5:lines.index('Labels')]))
    xyz=np.array([v[c].split() for c in CHANNELS],float)
    dist=np.linalg.norm(xyz[:,None]-xyz,axis=2)
    dist/=np.median(np.sort(dist,axis=1)[:,1])
    rng=np.random.default_rng(819)
    for train,offset in [(True,500),(False,0)]:
        ids=np.flatnonzero(np.repeat(fit==train,len(x)//len(fit)))
        for b,j,c,t in masks(len(ids),offset):
            ix=ids[b:b+len(c)]
            assert torch.equal(hidden(c).bool().flatten(1).sum(1),torch.full((len(c),),t.size(1)))
            q=np.stack([rng.choice(r,8,replace=False) for r in t.numpy()])
            a=c.numpy()[:,None,:]
            d=dist[q[:,:,None]//30,a//30]+abs(q[:,:,None]%30-a%30)
            near=np.take_along_axis(np.broadcast_to(a,d.shape),d.argsort(-1)[:,:,:4],-1)
            assert not np.any(near==q[:,:,None])
            yield ix,c,q,near

@torch.no_grad()
def cache(task):
    x,fit=data(task)
    y=targets(x.reshape(len(x),570,200))
    rows=list(layout(x,fit))
    dest=ROOT/f'phys-{task}.npz'
    ids,q,n=[np.concatenate([r[i] for r in rows]) for i in (0,2,3)]
    near=y[ids[:,None,None],n]
    pos=np.concatenate([np.eye(19)[q//30],np.eye(30)[q%30]],-1)
    np.savez(dest,who=ids//(len(x)//len(fit)),position=pos,local=np.concatenate([near[:,:,0],near.mean(2)],-1),
             target=y[ids[:,None],q],fit=fit)
    model=p.EEGJEPA().context_encoder.eval()
    for s in SEEDS:
        for arm in ('Ahost','G','Q','R','init'):
            w,d=weights(s,arm)
            model.load_state_dict(w)
            path=ROOT/f'phys-{task}-{s}-{arm}.npz'
            key=sha(__file__)+digest(x.tobytes())+d
            if path.exists() and np.load(path)['key']==key: continue
            bank=[]
            for ix,c,q,near in rows:
                for a in range(0,len(ix),8):
                    sl=slice(a,a+8)
                    z=model(torch.from_numpy(x[ix[sl]])/100,hidden(c[sl]))[-1]
                    h=z[torch.arange(len(z))[:,None],c[sl]]
                    local=z[torch.arange(len(z))[:,None,None],near[sl]].mean(2)
                    bank.append(torch.cat([local,h.mean(1,True).expand_as(local)],-1).numpy())
            tmp=path.with_suffix('.part.npz')
            np.savez(tmp,key=key,z=np.concatenate(bank))
            tmp.replace(path)
            print(path,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    for task in sys.argv[1:]: cache(task)
