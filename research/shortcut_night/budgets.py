"""Cross-budget comparisons under a fixed readout. No tuned equivalence margins."""
from pathlib import Path
import sys
import numpy as np
from summarize import read, interval, save, SEEDS

def run(root,out):
    rows = []
    for task in ('eyes','sleep','mi','words'):
        data = {(a,s):read(root/'transfer'/f'{s}-{a}-4000-{task}.npz')
                for a in ('Q','Ahost','G') for s in SEEDS}
        contrasts = [(a,k,j) for a in ('Q','Ahost') for k,j in [('4','16'),('16','64'),('16','all')]]
        for a,k,j in contrasts+[('F','16','4')]:
            alt = ('F_' if a=='F' else 'Z12_')+j
            if alt not in data['G',42]:
                assert task=='eyes' and j=='64'
                continue
            z = np.stack([data['G',s]['Z12_'+k].mean(0)-data['G' if a=='F' else a,s][alt].mean(0)
                          for s in SEEDS])
            rows.append(dict(task=task,step=4000,G_budget=k,control=a,control_budget=j,**interval(z,SEEDS)))
    save(out,'budgets',rows)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
