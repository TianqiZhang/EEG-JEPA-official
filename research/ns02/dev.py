"""Revalidate original DEV caches and emit only task-local numeric arrays."""
import sys,json,os,hashlib
from pathlib import Path
import numpy as np
from research.shortcut_night.transfer_night import dataset,p

def export(root,out):
    out.mkdir(exist_ok=True)
    for task in ['eyes','sleep','words','mi','erp']:
        x,fit,plans,y,test=dataset(root,task)
        if task=='words':
            more=[]
            for seed in p.DRAWS:
                rng=np.random.default_rng(seed)
                people=rng.permutation(np.flatnonzero(fit))
                order=np.stack([rng.permutation(8) for _ in people])
                g=(8*people[:,None]+order)[:32].ravel()
                more.append((2*g[:,None]+np.arange(2)).ravel())
            plans['256']=np.stack(more)
        who=np.repeat(np.arange(len(fit)),len(x)//len(fit))
        assert np.array_equal(test,~fit[who])
        for k,ix in plans.items():
            assert not test[ix].any() and all(len(np.unique(i))==len(i) for i in ix)
            assert (y[ix].sum(1)==ix.shape[1]//2).all()
            assert k=='all' or ix.shape[1]==2*int(k)
        path=out/(task+'.npz')
        np.savez(path,x=x,y=y,who=who,test=test,**plans)
        print(task,x.shape,fit.sum(),(~fit).sum(),list(plans),hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':
    os.umask(0o077)
    export(*map(Path,sys.argv[1:]))
