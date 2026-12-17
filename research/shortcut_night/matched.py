"""Secondary per-electrode matched deletion with equal feasible counts."""
import numpy as np
import torch
from geometry import edges
from cache import priority
from diagnose import predict, loss, store

def sets(c,tag,seed):
    rng = np.random.default_rng(seed)
    d = priority(c,edges(1)[tag])
    near = np.isfinite(d)
    order = np.lexsort((rng.random(c.shape),d)).argsort(1)
    orig = near & (order<c.shape[1]//4)
    chosen = np.zeros((7,*c.shape),bool)
    for ch in range(19):
        same = c//30==ch
        far = same & ~near
        n = np.minimum((orig&same).sum(1),far.sum(1))
        def take(cond,x):
            return np.where(cond,x,np.inf).argsort(1).argsort(1)<n[:,None]
        chosen[0] |= take(orig&same,order)
        for i in range(1,7):
            chosen[i] |= take(far if i<=3 else same,rng.random(c.shape))
    assert not (chosen[0]&~orig).any() and not (chosen[1:4]&near).any()
    assert (chosen.sum(-1)==chosen[0].sum(-1)).all()
    return chosen,orig.sum(1)

def compare(acc,net,x,c,t,p,y,index):
    base = loss(p,y).mean(-1)
    work = {}
    data = {}
    for tag in ('spatial','union'):
        cn = c.cpu().numpy()
        masks,n = sets(cn,tag,[20261217,index,12])
        k = masks[0].sum(1)
        data[tag] = torch.full((7,*base.shape),torch.nan,device=x.device)
        info = dict(deleted=k,available=n,budget=k/c.shape[1])
        store(acc,{a:torch.as_tensor(b,device=x.device)[None].expand(4,-1) for a,b in info.items()},tag+'_')
        for r,g in enumerate(masks):
            for i in np.flatnonzero(k):
                work.setdefault(k[i],[]).append((tag,r,i,cn[i,~g[i]]))
    for jobs in work.values():
        for start in range(0,len(jobs),64):
            items = jobs[start:start+64]
            rows = [j[2] for j in items]
            kept = torch.as_tensor(np.stack([j[3] for j in items]),device=x.device)
            h = loss(predict(net,x[rows],kept,t[rows]),y[:,rows]).mean(-1)
            for j,(tag,r,i,_) in enumerate(items):
                data[tag][r,:,i] = h[:,j]
    for tag,h in data.items():
        a,b,q = h[0],h[1:4].mean(0),h[4:].mean(0)
        store(acc,dict(loss=a,far=b,random=q,delta=a-b,against_random=a-q),tag+'_')
