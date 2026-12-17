"""Separate the template noise used for probe fitting from that used for held-out evaluation."""
import numpy as np
import torch
from probes import balanced,layout,location

def partition(who):
    ids = np.random.default_rng(20261219).permutation(np.unique(who))
    masks = [np.isin(who,s) for s in np.array_split(ids,3)]
    count = min(int(mask.sum(0).min()) for mask in masks)
    assert count>=2
    return [np.argsort(~m,axis=0,kind='stable')[:count] for m in masks]

@torch.no_grad()
def probe(net,x,pack):
    ref = layout(pack,'fit',64)
    test = layout(pack,'score',64)
    groups = partition(pack['who'][pack['ref']][ref[1]])
    train,_ = balanced(net,x,pack,'fit',ref)
    del _
    score,_ = balanced(net,x,pack,'score',test)
    del _
    result = {}
    for k in ('actual','prediction'):
        a,b,c = [train[k][:,ix,np.arange(570)] for ix in groups]
        v,w = a.mean(1,True),b.mean(1,True)
        for tag,u,q in [('raw',0.,0.),('shared',v,v),('separate',v,w)]:
            for name,value in location(c-u,score[k]-q).items():
                result[f'{k}_{tag}_{name}'] = value.cpu().numpy()
    result['count'] = np.array([len(groups[0]),test[0]])
    return result
