"""Separate the numerator and denominator of out-of-sample template skill."""
from pathlib import Path
import numpy as np
import sys
from summarize import panels,read,aggregate,interval,save,SEEDS,DIFF

def compute(root,out):
    who = np.load(root/'population.npz')['who']
    banks = {}
    for seed,arm,step,path in panels(root,'probe'):
        z = read(path)
        v = {}
        for rep in ('student','teacher'):
            base = z[rep+'_global_mean_error'].astype(float)
            joint = z[rep+'_joint_error'].astype(float)
            assert base.shape==joint.shape==(1024,4)
            for k,a in [('global',base),('joint',joint),('gain',base-joint)]:
                v[rep+'_'+k] = a[None]
        agg = aggregate(v,who)
        for rep in ('student','teacher'):
            val = agg[rep+'_gain'][0][:4].mean(1)/agg[rep+'_global'][0][:4].mean(1)
            np.testing.assert_allclose(val,z[rep+'_joint_r2'],atol=2e-6)
        banks.setdefault((arm,step),{})[seed] = {k:a[0][-1] for k,a in agg.items()}
    rows = []
    for step in sorted({t for a,t in banks}):
        contrasts = {a:{a:1} for a,t in banks if t==step}
        for tag,terms in {**contrasts,**DIFF}.items():
            if any(set(banks.get((a,step),{}))!=set(SEEDS) for a in terms):
                continue
            for k in banks[next(iter(terms)),step][42]:
                d = np.stack([sum(w*banks[a,step][s][k] for a,w in terms.items()) for s in SEEDS])
                rows.append(dict(step=step,arm_or_contrast=tag,metric=k,**interval(d,SEEDS)))
    save(out,'template_gain',rows)

if __name__=='__main__':
    compute(Path(sys.argv[1]),Path(sys.argv[2]))
