"""Independent template estimation within the reference group for position probes."""
import torch
import numpy as np
from probes import balanced,layout,location,templates

def split_indices(who):
    persons = np.random.default_rng(20261219).permutation(np.unique(who))
    mask = np.isin(who,persons[:len(persons)//2])
    n = min(int(mask.sum(0).min()),int((~mask).sum(0).min()))
    assert n>=2
    a,b = [np.argsort(~group,axis=0,kind='stable')[:n] for group in (mask,~mask)]
    assert not set(who[a,np.arange(570)].ravel()) & set(who[b,np.arange(570)].ravel())
    return a,b

@torch.no_grad()
def probe(net,x,pack):
    ref = layout(pack,'fit',64)
    test = layout(pack,'score',64)
    a,b = split_indices(pack['who'][pack['ref']][ref[1]])
    train,_ = balanced(net,x,pack,'fit',ref)
    del _
    score,_ = balanced(net,x,pack,'score',test)
    del _
    acc = {}
    # Only actual targets and predictions used the exactly centered fitting panel.
    for k in ('actual','prediction'):
        first,second = (train[k][:,ix,np.arange(570)] for ix in (a,b))
        g = templates(first.mean(1))
        for tag,h in [('raw',0.),('add',g['add'][:,None]),('joint',g['joint'][:,None])]:
            for metric,v in location(second-h,score[k]-h).items():
                acc[f'{k}_{tag}_{metric}'] = v.cpu().numpy()
    acc['count'] = np.array([len(a),test[0]])
    return acc
