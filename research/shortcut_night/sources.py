"""Combine the two DEV replications with equal source weights and independent resamples."""
from pathlib import Path
import numpy as np
from summarize import read, combine, aggregate, SEEDS, save
import sys

def equal(groups):
    # seed x participant. Each source keeps its own sample size.
    rng = np.random.default_rng(9000)
    points, draws = [],[]
    for x in groups:
        x = x[:,np.isfinite(x).all(0)]
        if not x.shape[1]:
            raise ValueError('empty stratum')
        points.append(x.mean(1))
        v = x.mean(0)
        draws.append(rng.choice(v,(2000,len(v))).mean(1))
    point = np.mean(points,0)
    lo,hi = np.quantile(np.mean(draws,0),[.025,.975])
    return dict(mean=point.mean(),low=lo,high=hi,**dict(zip(('s42','s137','s3072'),point)))

def run(root,out):
    rows = []
    wanted = dict(main=['other_delta','hother_corrected','true_loss','joint_loss','cross_delta','nn_delta'],
                  geo1=['temporal_delta','spatial_delta','union_delta'],
                  spectral=['shared_delta','independent_delta','visible_delta','shift5_delta','shift10_delta','shuffle_delta'])
    for mode,metrics in wanted.items():
        for step in (0,100,500,1000,2000,4000):
            groups = []
            for task in ['eyes','sleep']:
                who = np.load(root/f'{task}-panel.npz')['who']
                paths = [root/f'{task}-{mode}/{s}-A-{step}.npz' for s in SEEDS]
                if all(p.with_suffix('.json').exists() for p in paths):
                    groups.append([aggregate(combine(read(p),mode),who) for p in paths])
            if len(groups)<2:
                continue
            for metric in metrics:
                g = [np.stack([bank[metric][0][-1] for bank in group]) for group in groups]
                rows.append(dict(step=step,metric=metric,eyes_n=np.isfinite(g[0]).all(0).sum(),
                                 sleep_n=np.isfinite(g[1]).all(0).sum(),**equal(g)))
    save(out,'dev_equal',rows)

def states(root,out):
    rows = []
    for step in (1000,2000,4000):
        anchor = 'A' if step==1000 else 'Ahost'
        for a,b in [('G','Q'),('G',anchor),('RG','RQ'),('R',anchor),('RG',anchor),('RMS',anchor)]:
            groups = []
            for task in ('eyes','sleep'):
                def paired(s,t,arm):
                    return read(root/f'transfer/{s}-{arm}-{t}-{task}.npz')['Z12_16'].mean(0)
                groups.append(np.stack([paired(s,step,a)-paired(s,step,b) for s in SEEDS]))
            rows.append(dict(step=step,comparison=a+'-'+b,**equal(groups)))
            if a=='G' and b=='Q':
                if step==1000:
                    early = groups
                if step==4000:
                    rows.append(dict(step=step,comparison='change_G-Q',
                                     **equal([u-v for u,v in zip(groups,early)])))
    save(out,'state_paired',rows)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))

    states(Path(sys.argv[1]),Path(sys.argv[2]))
