"""Verify all trial summaries against saved inner selections and paired scores."""
from collections import Counter
import os
import numpy as np
from .evaluate import B, OUT, Q, TABLES, save, e
from .run_eval import jobs, check


def main():
    result=[]
    for job in jobs():
        cell,seed,task=job
        check(job,'full')
        check(job,'frozen')
        step=0 if cell=='init' else Q['steps']
        prefix=f'{cell}.{seed}.{step}.{task}.{B}'
        with np.load(OUT/f'{cell}.{seed}.{task}.full.npz') as z:
            for suffix in ([''] if task in e.STATES else ['','_pre']):
                path=(OUT/'negative' if suffix else OUT)/'full'
                counts=Counter()
                epochs=[]
                for j in range(Q['draws']):
                    with np.load(path/f'{prefix}.{j}.npz') as f:
                        assert f['sha']==z['token']
                        curve=f['curve']
                        assert curve.shape==(28,3) and np.isfinite(curve).all()
                        t,l=np.unravel_index(curve.argmax(),curve.shape)
                        assert f['epochs']==t+1 and f['lr']==[3e-5,3e-4,1e-3][l]
                        np.testing.assert_array_equal(f['ba'],z['Z'+suffix][j])
                        counts[l]+=1
                        epochs.append(t+1)
                result.append(dict(cell=cell,seed=seed,task=task+suffix,draws=len(epochs),
                                   lr_low=counts[0],lr_mid=counts[1],lr_high=counts[2],
                                   median_epochs=np.median(epochs),first=epochs.count(1),
                                   last=epochs.count(28)))
    assert sum(r['draws'] for r in result)==1800
    save(TABLES,'selection',result)
    print('verified',len(result),'blocks, 1800 draws')


if __name__=='__main__':
    os.umask(0o077)
    main()
