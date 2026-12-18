"""Only aggregate contrasts and resource counts are eligible for publication."""
import sys,json,csv
from pathlib import Path
import numpy as np
from research.ns02.tasks import SEEDS, CORE, EXTRA, STEPS, ALL
from research.ns02.evaluate import read,CLINICAL
from research.shortcut_night.summarize import save

CELLS={'init':('A0',0),**{c:(c,s) for c,s in STEPS.items()},
       **{'A5k'+str(s//1000):('A5',s) for s in [4000,20000,50000]}}
COMPARE=[('A5','A0'),('A4','A3'),('A3','A1'),('A5','A4'),('A2','A0'),
         ('A1','A0'),('A3','A2'),('A5','A5k4'),('A5','A5k20'),('A5','A5k50'),
         ('A5k4','A2'),('A5k20','A4')]

def stats(v,labels=None):
    assert v.ndim==2 and len(v)==3 and np.isfinite(v).all()
    n=v.shape[1]
    rng=np.random.default_rng(9000)
    groups=[np.arange(n)] if labels is None else [np.flatnonzero(labels==k) for k in (0,1)]
    point=np.mean([v[:,g].mean(1) for g in groups],0)
    avg=v.mean(0)
    boot=np.mean([avg[rng.choice(g,(5000,len(g)))].mean(1) for g in groups],0)
    lo,hi=np.percentile(boot,[2.5,97.5])
    return dict(n=n,mean=point.mean(),low=lo,high=hi,s42=point[0],s137=point[1],s3072=point[2])

def contrasts(bank):
    result=dict(bank)
    for a,b in COMPARE+[(a,b) for a in CELLS for b in ('init','simple') if a!=b]:
        if a in bank and b in bank:
            result[a+' minus '+b]=bank[a]-bank[b]
    for cell in CELLS:
        k='fusion_'+cell
        if k in bank:
            for b in ['simple','fusion_init']:
                if b in bank and k!=b: result[k+' minus '+b]=bank[k]-bank[b]
    return result

def tag(cell,s):
    c,t=CELLS[cell]
    return f'{c}.{s}.{t}'

def collect(task,out):
    base=task.removesuffix('_pre')
    x,y,who,test,plans=read(base)
    people=np.unique(who[test])
    labels=np.array([y[who==i][0] for i in people]) if base in CLINICAL else None
    data={}
    for cell in CELLS:
        files=[Path('frozen')/f'{tag(cell,s)}.{task}.npz' for s in SEEDS]
        if not all(p.exists() for p in files): continue
        data[cell]=[dict(np.load(p)) for p in files]
    if not data: return
    for b,indices in plans.items():
        freeze={}
        for cell,arr in data.items():
            for key in ['Z','fusion','simple','bands','csp']:
                if key+'_'+b not in arr[0]: continue
                name=cell if key=='Z' else 'fusion_'+cell if key=='fusion' else key
                v=np.stack([d[key+'_'+b] for d in arr])
                if name in freeze: np.testing.assert_array_equal(freeze[name],v)
                freeze[name]=v
        def append(mode,n,bank):
            for name,v in contrasts(bank).items():
                out.append(dict(task=task,budget=b,readout=mode,draws=n,contrast=name,
                                **stats(v[:,:n].mean(1),labels)))
        append('frozen',len(indices),freeze)
        if task!=base: continue
        for mode in ['full','last']:
            for n in [1] if b=='all' else [3,5]:
                bank={}
                for cell in ('init','A0','A5','A3','A4'):
                    files=[Path('adapt')/mode/f'{tag(cell,s)}.{task}.{b}.{j}.npz'
                           for s in SEEDS for j in range(n)]
                    if not all(p.exists() for p in files): continue
                    v=np.stack([np.load(p)['ba'] for p in files]).reshape(3,n,-1)
                    bank[cell]=v
                    if cell in freeze:
                        bank[cell+'_vs_frozen']=v-freeze[cell][:,:n]
                if not bank: continue
                if 'simple' in freeze: bank['simple']=freeze['simple'][:,:n]
                if 'A5_vs_frozen' in bank and 'A0_vs_frozen' in bank:
                    bank['adaptation_interaction']=bank['A5_vs_frozen']-bank['A0_vs_frozen']
                append(mode,n,bank)

def main():
    out=Path('tables')
    out.mkdir(exist_ok=True)
    results,coverage=[],[]
    for task in ALL:
        if not Path('ns02dev',task+'.npz').is_file(): continue
        x,y,who,test,plans=read(task)
        for b,ix in plans.items():
            coverage.append(dict(task=task,budget=b,fit=len(set(who[~test])),test=len(set(who[test])),
                draws=len(ix),n0=int((y[ix[0]]==0).sum()),n1=int(y[ix[0]].sum()),
                mean_people=np.mean([len(set(who[i])) for i in ix]),
                signal_seconds=len(ix[0])*x.shape[-1]/200))
        collect(task,results)
        if x.shape[1]==2: collect(task+'_pre',results)
    save(out,'coverage',coverage)
    for mode in ('frozen','full','last'):
        save(out,mode,[v for v in results if v['readout']==mode])
    print('aggregate',len(results))

if __name__=='__main__':
    main()
