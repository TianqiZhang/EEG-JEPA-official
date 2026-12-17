"""Screen locked label budget, never optimize over levels or heads."""
from pathlib import Path
import csv,sys
import numpy as np
from summarize import save

def decisions(out):
    with (out/'transfer_paired.csv').open() as f:
        raw = list(csv.DictReader(f))
    index = {(int(r['step']),r['comparison'],r['task']):np.array([float(r[k]) for k in ('s42','s137','s3072')])
             for r in raw if r['head']=='Z12' and r['budget']=='16' and r['s3072']!='NA'}
    rows = []
    for step in (1000,4000):
        base = 'Ahost' if step==4000 else 'A'
        for comp in ['R-'+base,'G-Q','RG-RQ','RG-'+base,'interaction','RMS-'+base,'G-'+base,
                     'Q-'+base,'RQ-'+base,'Fixed-Anew']:
            if (step,comp,'words') not in index:
                continue
            eyes,sleep,mi,words = [index[step,comp,k] for k in ['eyes','sleep','mi','words']]
            state = (eyes+sleep)/2
            def rule(a,b):
                return bool(min(a.min(),b.min())>0 and min(a.mean(),b.mean())>=1.)
            rows.append(dict(step=step,contrast=comp,eyes=eyes.mean(),sleep=sleep.mean(),state=state.mean(),
                             state_min_seed=state.min(),words=words.mean(),words_min_seed=words.min(),mi=mi.mean(),
                             mi_min_seed=mi.min(),state_and_words=rule(state,words),eyes_and_mi=rule(eyes,mi)))
    save(out,'screen',rows)

if __name__=='__main__':
    decisions(Path(sys.argv[1]))
