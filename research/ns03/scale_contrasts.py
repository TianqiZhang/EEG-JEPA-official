"""Post hoc diagnostic contrasts, always paired before participant resampling."""
import os
import numpy as np
from .evaluate import OUT,Q,TASKS,TABLES,stats,family_stats,save
from .run_eval import check


def main():
    table,groups=[],{}
    for task in TASKS:
        bank={}
        for mode in ('full','frozen'):
            for arm in ('B0','B1','B2'):
                scores=[]
                for seed in Q['seeds']:
                    check((arm,seed,task),mode)
                    with np.load(OUT/f'{arm}.{seed}.{task}.{mode}.npz') as f:
                        scores.append(f['Z'])
                bank[mode,arm]=np.stack(scores)
        deltas={m:bank[m,'B2']-bank[m,'B0'] for m in ('full','frozen')}
        deltas['expansion_full_minus_frozen']=(bank['full','B2']-bank['full','B1']
                                              -bank['frozen','B2']+bank['frozen','B1'])
        for k,v in deltas.items():
            table.append(dict(task=task,contrast=k,**stats(v.mean(1))))
            if task in Q['primary']:
                group='state' if task in ('eyes','sleep') else 'event'
                groups.setdefault((group,k),[]).append(v)
    assert all(len(v)==2 for v in groups.values())
    save(TABLES/'scale','posthoc',table)
    save(TABLES/'scale','posthoc_core',[dict(family=g,contrast=k,**family_stats(v))
                                        for (g,k),v in groups.items()])


if __name__=='__main__':
    os.umask(0o077)
    main()
