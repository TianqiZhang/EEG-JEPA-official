"""Audit each planned unit. Never publish private filenames or subject keys."""
from pathlib import Path
import sys,json
import numpy as np
from summarize import panels, SEEDS, save, sha

def design():
    hist = [(s,'A',t) for s in SEEDS for t in (0,100,500,1000,2000,4000)]
    b = [(42,'B',t) for t in (100,500,1000,2000,4000)]
    new = [(s,a,t) for s in SEEDS for a in ('R','Q','G','RG','RQ','RMS') for t in (1000,2000,4000)]
    ext = [(s,a,t) for s in SEEDS for a in ('Anew','Fixed') for t in (1000,4000)]
    cont = [(s,'Ahost',t) for s in SEEDS for t in (2000,4000)]
    for s,a,t in hist+b+new+ext+cont:
        modes = ['main','probe','geo1','spectral']
        if a=='A':
            if t in (0,4000):
                modes.append('geo2')
            if t==4000:
                modes.extend(['matched','boundary'])
            for task in ('eyes','sleep'):
                modes.extend(task+'-'+m for m in ['main','probe','geo1'])
                if t in (0,4000):
                    modes.append(task+'-spectral')
        if a=='A' or (a in ('R','Q','G','RG','RQ','RMS') and t==1000):
            modes.append('disjoint')
            if t in (1000,4000):
                modes.append('triple')
        for mode in modes:
            yield s,a,t,mode
        for task in ('eyes','mi','mi_pre','sleep','words','words_pre'):
            yield s,a,t,'transfer-'+task

def check(root,out):
    banks,rows,addition = {},[],[]
    extended = [(s,'A',t,m+'-spectral') for s in SEEDS for t in (100,500,1000,2000) for m in ('eyes','sleep')]
    for s,a,t,m in list(design())+extended:
        if m.startswith('transfer-'):
            task = m.split('-')[1]
            p = root/'transfer'/f'{s}-{a}-{t}-{task}.npz'
        else:
            if m not in banks:
                banks[m] = {(i,b,j):f for i,b,j,f in panels(root,m)}
            p = banks[m].get((s,a,t))
        status = 'missing'
        seconds = np.nan
        if p and p.exists() and p.with_suffix('.json').exists():
            meta = json.loads(p.with_suffix('.json').read_text())
            assert sha(p)==meta['output'],(s,a,t,m)
            seconds = meta['seconds']
            if m.startswith('transfer-'):
                with np.load(p) as d:
                    assert all(np.isfinite(d[k]).all() and d[k].shape[1]==dict(
                        eyes=13,sleep=16,words=26,words_pre=26,mi=12,mi_pre=12)[task] for k in d.files)
                    assert 'Z12_16' in d
            status = 'verified'
        target = addition if (s,a,t,m) in extended else rows
        target.append(dict(seed=s,arm=a,step=t,unit=m,status=status,elapsed_s=seconds))
    save(out,'dev_extra',addition)
    save(out,'coverage',rows)
    missing = [r for r in rows if r['status']!='verified']
    print(len(rows),'total',len(missing),'missing')
    if missing and '--strict' in sys.argv:
        raise ValueError(missing[:5])

if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
