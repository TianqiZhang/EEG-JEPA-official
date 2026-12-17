"""Replay exact NMET batches, storing only permutations and deletion decisions."""
import os, json, time, hashlib, sys
from pathlib import Path
import numpy as np
import torch
from research.train import mask_stream, fingerprint
CHANNELS = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ".split()
from research.pool import Pool

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic(p, obj):
    p = Path(p)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(p)

def graph(radius=1):
    p = os.environ['ELC']
    assert sha(p)=='9936aa407862cc85f060e9f0c741f01cfbbd7e9ff5c75541a0622d1cb0b4d97e'
    a = Path(p).read_text().splitlines()
    v = dict(zip(map(str.upper,a[a.index('Labels')+1:]),a[5:a.index('Labels')]))
    x = np.array([v[ch].split() for ch in CHANNELS],float)
    d = np.linalg.norm(x[:,None]-x,axis=2)
    near = d.argsort(1)[:,1:2*radius+1]
    # For each visible position store costs to possible adjacent targets.
    cost = np.full((2,570,570),np.inf)
    t = np.arange(30)
    for i in range(19):
        for j in near[i]:
            cost[1,j*30+t,i*30+t] = d[i,j]/d[i,near[i,0]]
        for k in range(1,radius+1):
            u = i*30+t[:-k]
            cost[0,u,u+k] = cost[0,u+k,u] = k
    return cost

def sparse(cost):
    j = cost.argsort(1)[:,:np.isfinite(cost).sum(1).max()]
    return j,np.take_along_axis(cost,j,1)

def priority(c, adj):
    j,d = adj
    vis = np.zeros((len(c),570),bool)
    np.put_along_axis(vis,c,True,1)
    return np.where(vis[np.arange(len(c))[:,None,None],j[c]],np.inf,d[c]).min(-1)

def choices(c, adj, rng):
    p = priority(c,adj)
    count = np.isfinite(p).sum(1)
    k = min(c.shape[1]//4,int(count.min()))
    g = np.lexsort((rng.random(c.shape),p))[:,:k]
    q = rng.random(c.shape).argsort(1)[:,:k]
    return g,q,count

def prepare(seed):
    start = time.time()
    pool = Pool(Path('../pool100/manifest.json'),100)
    adj = sparse(graph().min(0))
    trace = [json.loads(s) for s in Path(f'../screen100/{seed}-A/trace.jsonl').read_text().splitlines()]
    out = Path(f'masks{seed}')
    out.mkdir(exist_ok=True)
    for step,c,t in mask_stream(seed,128,0,4000,6):
        ix,_ = pool.sample(seed*10**7+step*10,128)
        assert fingerprint(ix,c,t)==trace[step-1]['batch']
        a = np.concatenate([c.numpy(),t.numpy()],1)
        assert (np.sort(a,1)==np.arange(570)).all()
        g,q,count = choices(c.numpy(),adj,np.random.default_rng([20261217,seed,step]))
        tmp = out/'next.npy'
        np.save(tmp,np.column_stack([np.full(128,c.shape[1]),count,a,g,q]).astype('int16'))
        tmp.replace(out/f'{step}.npy')
        print(step,g.shape[1]/c.shape[1],count.mean(),time.time()-start,flush=True)
    atomic(out/'done.json',dict(seconds=time.time()-start,trace=sha(f'../screen100/{seed}-A/trace.jsonl'),code=sha(__file__)))

if __name__=='__main__':
    prepare(int(sys.argv[1]))
