"""Participant-paired duration and readout comparisons on existing NS03 DEV outputs."""
import argparse
import os
import json
import numpy as np
from . import evaluate as ev, readout as ro
from .common import Q, WORK, TABLES
from .run_eval import check

OUT=TABLES/'readout'


def summarize(tasks,name):
    rows=[]
    groups={}
    for task,bank in tasks.items():
        for contrast,v in bank.items():
            assert v.shape[:2]==(3,20) and np.isfinite(v).all()
            rows.append(dict(task=task,contrast=contrast,**ev.stats(v.mean(1)),
                             **ev.variation(v.mean(2))))
            if task in Q['primary']:
                family='state' if task in ev.e.STATES else 'event'
                groups.setdefault((family,contrast),[]).append(v)
    assert len(tasks)==6 and all(len(v)==2 for v in groups.values())
    OUT.mkdir(exist_ok=True)
    ev.save(OUT,name,rows)
    ev.save(OUT,name+'_core',[dict(family=f,contrast=k,**ev.family_stats(v))
                             for (f,k),v in groups.items()])


def suffixes(task):
    return [''] if task in ev.e.STATES else ['','_pre']


def duration(mode):
    tasks={}
    for task in ev.TASKS:
        bank={}
        for arm in ('B1','B2'):
            for step in Q['milestones'][1:]:
                root=WORK/('curve' if arm=='B1' else 'curve_b2')
                for suffix in suffixes(task):
                    scores=[]
                    for seed in Q['seeds']:
                        src=root/f'{step}.{seed}.{task}.{mode}.npz'
                        if step==Q['steps']: src=ev.OUT/f'{arm}.{seed}.{task}.{mode}.npz'
                        cfg=json.loads((ev.RUNS/f'{arm}.{seed}'/'complete.json').read_bytes())
                        token=ev.stamp_key(cfg['weights'][str(step)],Q['dev'][task])
                        with np.load(src) as z:
                            assert z['token']==token
                            scores.append(z['Z'+suffix])
                    bank[arm,step,suffix]=np.stack(scores)
        result=tasks[task]={}
        for suffix in suffixes(task):
            delta={}
            for step in Q['milestones'][1:]:
                delta[step]=bank['B2',step,suffix]-bank['B1',step,suffix]
                result[f'B2-B1_{step}'+suffix]=delta[step]
            for step in (4000,20000,50000):
                result[f'interaction_100000_vs_{step}'+suffix]=delta[100000]-delta[step]
        if '_pre' in suffixes(task):
            for k in list(result):
                if k.endswith('_pre'):
                    result[k[:-4]+'_post_minus_pre']=result[k[:-4]]-result[k]
    summarize(tasks,'duration_'+mode)


def readouts():
    tasks={}
    keys={(c,s):ev.weights(c,s)[1] for c in ro.CELLS for s in Q['seeds']}
    selection=[]
    for task in ev.TASKS:
        bank={}
        for c in ro.CELLS:
            for mode in ('ridge','fixed','last1','full'):
                original=mode in ('ridge','full')
                root=ev.OUT if original else ro.ROOT
                label='frozen' if mode=='ridge' else mode
                for suffix in suffixes(task):
                    scores=[]
                    for seed in Q['seeds']:
                        name=f'{c}.{seed}.{task}'
                        src=ev.stamp_key(keys[c,seed],Q['dev'][task])
                        token=src if original else ro.token_for(src)
                        if original: check((c,seed,task),label)
                        with np.load(root/f'{name}.{label}.npz') as z:
                            assert z['token']==token
                            scores.append(z['Z'+suffix])
                            if mode=='ridge':
                                np.testing.assert_array_equal(bank.setdefault(('simple',suffix),z['simple'+suffix]),
                                                              z['simple'+suffix])
                        if not original:
                            epochs=[]
                            for j in range(Q['draws']):
                                with np.load(root/'draws'/f'{name}.{mode}{suffix}.{j}.npz') as f:
                                    assert token==f['token']
                                    v=f['curve']
                                    assert v.shape==(28,1 if mode=='fixed' else 3) and np.isfinite(v).all()
                                    i,l=np.unravel_index(v.argmax(),v.shape)
                                    assert f['epochs']==i+1 and f['lr']==(0 if mode=='fixed' else ro.GRID[l])
                                    np.testing.assert_array_equal(f['ba'],scores[-1][j])
                                    epochs.append(i+1)
                            selection.append(dict(cell=c,seed=seed,task=task+suffix,mode=mode,
                                draws=len(epochs),median=np.median(epochs),first=epochs.count(1),last=epochs.count(28)))
                    bank[c,mode,suffix]=np.stack(scores)
        result=tasks[task]={}
        for suffix in suffixes(task):
            for mode in ('ridge','fixed','last1','full'):
                for c in ro.CELLS:
                    result[f'{mode}_{c}'+suffix]=bank[c,mode,suffix]
                for a,b in [('B1','B0'),('B2','B1'),('B2','B0')]+[(c,'init') for c in ro.CELLS[1:]]:
                    result[f'{mode}_{a}-{b}'+suffix]=bank[a,mode,suffix]-bank[b,mode,suffix]
                result[f'{mode}_B2-simple'+suffix]=bank['B2',mode,suffix]-bank['simple',suffix]
            for a,b in [('fixed','ridge'),('last1','fixed'),('full','last1'),('full','fixed')]:
                for c in ro.CELLS:
                    result[f'{a}-{b}_{c}'+suffix]=bank[c,a,suffix]-bank[c,b,suffix]
                result[f'{a}-{b}_expansion'+suffix]=(result[f'{a}_B2-B1'+suffix]-result[f'{b}_B2-B1'+suffix])
        if '_pre' in suffixes(task):
            for k in list(result):
                if k.endswith('_pre'):
                    result[k[:-4]+'_post_minus_pre']=result[k[:-4]]-result[k]
    assert sum(d['draws'] for d in selection)==4800
    summarize(tasks,'heads')
    ev.save(OUT,'selection',selection)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['frozen','full','heads'])
    args=p.parse_args()
    if args.action=='heads': readouts()
    else: duration(args.action)
