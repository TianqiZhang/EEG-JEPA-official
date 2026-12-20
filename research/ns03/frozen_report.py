"""Paired frozen diagnostics before full adaptation finishes, no extra fitting."""
import json
import os
import numpy as np
from .evaluate import Q, WORK, OUT, TABLES, TASKS, weights, stamp_key, stats, save, family_stats, e
from .run_eval import check, CELLS


def report():
    stamps=json.loads((WORK/'dev.json').read_text())
    assert stamps==Q['dev']
    keys={(cell,s):weights(cell,s)[1] for cell in CELLS for s in Q['seeds']}
    rows,core=[],{}
    for task in TASKS:
        bank={}
        for cell in CELLS:
            for suffix in ([''] if task in e.STATES else ['','_pre']):
                z,base=[],[]
                for s in Q['seeds']:
                    check((cell,s,task),'frozen')
                    with np.load(OUT/f'{cell}.{s}.{task}.frozen.npz') as d:
                        assert d['token']==stamp_key(keys[cell,s],stamps[task])
                        z.append(d['Z'+suffix])
                        base.append(d['simple'+suffix])
                bank[cell+suffix]=np.stack(z)
                np.testing.assert_array_equal(bank.setdefault('simple'+suffix,np.stack(base)),base)
        for other in ('B0','init','simple'):
            key='B1-'+other
            bank[key]=bank['B1']-bank[other]
            if task not in e.STATES:
                bank[key+'_pre']=bank['B1_pre']-bank[other+'_pre']
                bank[key+'_post_minus_pre']=bank[key]-bank[key+'_pre']
        for name,v in bank.items():
            rows.append(dict(task=task,contrast=name,**stats(v.mean(1))))
            if task in Q['primary']:
                family='state' if task in e.STATES else 'event'
                core.setdefault((family,name),[]).append(v)
    assert all(len(parts)==2 for parts in core.values())
    save(TABLES,'frozen_tasks',rows)
    save(TABLES,'frozen_families',[dict(family=f,contrast=k,**family_stats(parts))
                                  for (f,k),parts in core.items()])


if __name__=='__main__':
    os.umask(0o077)
    report()
