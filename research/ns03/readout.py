"""Matched gated heads for fixed and last-block encoders. Full fits stay immutable."""
import argparse
import copy
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from torch import nn
from . import evaluate as ev
from .common import Q, WORK, digest, sha
from .paired import idle
from .run_eval import ORDER, check

ROOT=WORK/'readout'
CELLS=('init','B0','B1','B2')
MODES=('fixed','last1')
GRID=(3e-5,3e-4,1e-3)


class Tail(nn.Module):
    def __init__(self,net,mode):
        super().__init__()
        assert mode in MODES and len(net.layers)==12
        if mode=='last1':
            self.block=copy.deepcopy(net.layers[-1])
            self.norm=copy.deepcopy(net.level_norms[-1])

    def forward(self,x):
        if hasattr(self,'block'):
            x=self.norm(self.block(x).flatten(1,2))
        return [x]


@lru_cache(60)
def head_rng(seed):
    # Reproduce the exact CPU RNG position after the old Adapt encoder factory.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        ev.encoder()
        return torch.get_rng_state()


def model_for(net,mode,seed):
    rs=head_rng(seed)
    torch.manual_seed(seed)
    torch.set_rng_state(rs)
    tail=Tail(net,mode)
    return ev.e.Adapt(tail.state_dict(),False,tail).to(next(net.parameters()).device)


@torch.no_grad()
def cache(net,x,mode,amp):
    assert not net.training and mode in MODES
    parts=[]
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=amp):
        for batch in x.split(16):
            if mode=='fixed':
                h=net(batch)[-1]
            else:
                h=net.patch_embedding(batch,None)
                for layer in list(net.layers)[:-1]:
                    h=layer(h)
            parts.append(h)
    return torch.cat(parts)


def draw_fit(net,mode,features,data,draw,seed):
    _,y,who,test,plans=data
    ix=plans[ev.B][draw]
    a,b=ev.e.split(ix,y,who)
    assert not set(who[a])&set(who[b]) and not test[ix].any()
    xtrain,xeval=features
    device=xtrain.device
    labels=torch.as_tensor(y,dtype=torch.long,device=device)
    trial=seed*10000+8100+draw

    def fit(train,valid,lr,epochs,tune):
        model=model_for(net,mode,trial)
        head=[p for k,p in model.named_parameters() if not k.startswith('net.')]
        opt=torch.optim.AdamW([dict(params=list(model.net.parameters()),lr=lr),
                               dict(params=head,lr=.001)],weight_decay=.01)
        rng=np.random.default_rng(trial)
        metrics=[]
        for epoch in range(1,epochs+1):
            model.train()
            for idx in torch.as_tensor(rng.permutation(train),device=device).split(32):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    logits=model(xtrain[idx])
                loss=nn.functional.cross_entropy(logits.float(),labels[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if tune or epoch==epochs:
                model.eval()
                with torch.no_grad():
                    pred=torch.cat([model(xeval[i]).argmax(1) for i in
                        torch.as_tensor(valid,device=device).split(16)]).cpu().numpy()
                metrics.append(ev.e.ba(pred,y[valid],who[valid]))
        return np.asarray(metrics)

    grid=GRID if mode=='last1' else (0.,)
    curve=np.stack([fit(a,b,lr,28,True).mean(1) for lr in grid],axis=1)
    assert np.isfinite(curve).all()
    t,j=np.unravel_index(curve.argmax(),curve.shape)
    ba=fit(ix,np.flatnonzero(test),grid[j],int(t)+1,False)[0]
    return dict(ba=ba,curve=curve,epochs=t+1,lr=grid[j])


def token_for(src):
    return sha((src+digest(Path(__file__))).encode())


def cell(cell,seed,task,device='cuda'):
    data,stamp=ev.dataset(task)
    assert stamp==Q['dev'][task]
    x,y,who,test,_=data
    state,key=ev.weights(cell,seed)
    src=ev.stamp_key(key,stamp)
    token=token_for(src)
    name=f'{cell}.{seed}.{task}'
    check((cell,seed,task),'full')
    with np.load(ev.OUT/f'{name}.full.npz') as old:
        assert old['token']==src
    net=ev.encoder()
    net.load_state_dict(state,strict=True)
    net.eval().to(device)
    for mode in MODES:
        dest=ROOT/f'{name}.{mode}.npz'
        if dest.exists():
            with np.load(dest) as z: assert z['token']==token
            continue
        out={}
        for k in range(x.shape[1]):
            suffix='' if k==x.shape[1]-1 else '_pre'
            X=torch.from_numpy(x[:,k].reshape(len(x),15,-1,200)).to(device)/100
            features=(cache(net,X,mode,device=='cuda'),cache(net,X,mode,False))
            # The exact same head must see the same eval tokens with either cut.
            with torch.no_grad():
                model=model_for(net,mode,seed*10000+8100).eval()
                torch.testing.assert_close(model.net(features[1][:16])[-1],net(X[:16])[-1])
            scores=[]
            for j in range(Q['draws']):
                path=ROOT/'draws'/f'{name}.{mode}{suffix}.{j}.npz'
                if not path.exists():
                    result=draw_fit(net,mode,features,data,j,seed)
                    ev.e.atomic(path,token=token,**result)
                with np.load(path) as d:
                    assert d['token']==token
                    v=d['curve']
                    assert v.shape==(28,1 if mode=='fixed' else 3) and np.isfinite(v).all()
                    t,l=np.unravel_index(v.argmax(),v.shape)
                    assert d['epochs']==t+1 and d['lr']==(0. if mode=='fixed' else GRID[l])
                    scores.append(d['ba'])
            del features
            a=np.stack(scores)
            assert a.shape==(20,len(np.unique(who[test]))) and np.isfinite(a).all()
            out['Z'+suffix]=a
        ev.e.atomic(dest,token=token,**out)
        print('done',name,mode,time.ctime(),flush=True)


def jobs():
    return [(c,s,t) for t in ORDER for c in CELLS for s in Q['seeds']]


def run(gpus,streams):
    assert len(set(gpus))==len(gpus) and min(gpus)>=0
    if not all(idle(g) for g in gpus): raise RuntimeError('GPU busy')
    devices=gpus*streams
    procs=[]
    for i,g in enumerate(devices):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                 PYTORCH_KERNEL_CACHE_PATH=str((WORK/'kernels').resolve()))
        with (ROOT/f'lane.{i}.log').open('a') as log:
            procs.append(subprocess.Popen([sys.executable,'-u','-m','research.ns03.readout',
                  '--lane',str(i),str(len(devices))],stdout=log,stderr=subprocess.STDOUT,env=env))
    status=[p.wait() for p in procs]
    if any(status): raise RuntimeError(status)
    print('readout complete',time.ctime(),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    assert not Q['open_r07'] and set(ORDER)==set(ev.TASKS)
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',type=int,nargs='+')
    parser.add_argument('--streams',type=int,default=3,choices=[1,2,3])
    parser.add_argument('--lane',nargs=2,type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    (ROOT/'draws').mkdir(exist_ok=True,parents=True)
    if args.lane:
        i,n=args.lane
        assert 0<=i<n
        for job in jobs()[i::n]: cell(*job)
    elif args.gpus:
        with (ROOT/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.gpus,args.streams)
    else: parser.error('explicit devices required')
