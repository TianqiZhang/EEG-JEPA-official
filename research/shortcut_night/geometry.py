"""Bucket the variable contexts without padding. Distances are measured before deletion."""
from functools import lru_cache
import numpy as np
import torch
from cache import graph, sparse, priority
from night import compute_min_distances
from diagnose import predict, loss, store

@lru_cache(None)
def edges(radius):
    costs = graph(radius)
    return dict(zip(('temporal','spatial','union'),map(sparse,(*costs,costs.min(0)))))

def delete_sets(c,adj,rng):
    dist = priority(c,adj)
    near = np.isfinite(dist)
    n = near.sum(1)
    k = np.minimum(n,c.shape[1]//4)
    def select(sort):
        return sort.argsort(1)<k[:,None]
    g = select(np.lexsort((rng.random(c.shape),dist)))
    random = [select(rng.random(c.shape).argsort(1)) for _ in range(3)]
    # Within each electrode, take the first count(G) non-neighbors in random order.
    far = np.zeros_like(g)
    for j in range(19):
        ok = (c//30==j)
        need = (g & ok).sum(1)
        elig = ok & ~near
        order = np.where(elig,rng.random(c.shape),2.).argsort(1).argsort(1)
        far |= elig & (order<need[:,None])
    assert np.all(~g | near)
    return [g,*random,far],n,k,np.mean([(r & near).sum(1) for r in random],0)

def geometry(acc,net,x,c,t,p,y,index,radius):
    rng = np.random.default_rng([20261217,index,radius])
    orig = loss(p,y)
    d = compute_min_distances(t,c,30)
    dev = c.device
    store(acc,dict(loss=orig.mean(-1)),'true_')
    cn = c.cpu().numpy()
    work = {}
    data = {}
    for tag,adj in edges(radius).items():
        sets,n,k,overlap = delete_sets(cn,adj,rng)
        def four(v):
            return torch.as_tensor(v,device=dev,dtype=torch.float32)[None].expand(4,-1)
        data[tag] = torch.full((5,*orig.shape),torch.nan,device=dev)
        metrics = dict(count=four(n),deleted=four(k),budget=four(k/c.size(1)),
                       coverage=four(k)/four(n),overlap=four(overlap)/four(k))
        store(acc,metrics,tag+'_')
        for rep,g in enumerate(sets):
            for i in np.flatnonzero((k>0)&(g.sum(1)==k)):
                work.setdefault(k[i],[]).append((tag,rep,i,cn[i,~g[i]]))
    for count,jobs in work.items():
        for start in range(0,len(jobs),64):
            group = jobs[start:start+64]
            rows = [v[2] for v in group]
            kept = torch.as_tensor(np.stack([v[3] for v in group]),device=dev)
            out = loss(predict(net,x[rows],kept,t[rows]),y[:,rows])
            for j,(tag,rep,i,_) in enumerate(group):
                data[tag][rep,:,i] = out[:,j]
    for tag,v in data.items():
        g,q,far = v[0],v[1:4].mean(0),v[4]
        delta = g-q
        stats = dict(loss=g.mean(-1),random=q.mean(-1),delta=delta.mean(-1),
                     far=far.mean(-1),matched=(g-far).mean(-1))
        for k in (1,2,3):
            cond = d==k if k<3 else d>=3
            stats[f'd{k}'] = delta.masked_fill(~cond[None],torch.nan).nanmean(-1)
            stats[f'f{k}'] = cond.float().mean(1)[None].expand(4,-1)
        store(acc,stats,tag+'_')
