"""Held-out prediction skill. One paired observation per test participant."""
import numpy as np
from guard_encode import ROOT
from summarize import save,SEEDS,interval

def predict(blocks,y,tr,alpha=1.):
    design=[]
    for x in blocks:
        sd=x[tr].std(0)
        v=(x-x[tr].mean(0))/np.where(sd>1e-10,sd,1.)
        design.append(v/np.sqrt((v[tr]**2).sum(1).mean()*len(blocks)))
    m=np.concatenate(design,1)
    a=m[tr]
    return m[~tr]@np.linalg.solve(a.T@a+alpha*np.eye(a.shape[1]),a.T@y[tr])

def evaluate(task):
    d=np.load(ROOT/f'phys-{task}.npz')
    who=np.repeat(d['who'],8)
    fit=d['fit']
    tr=fit[who]
    test=who[~tr]
    def flat(x): return x.reshape(len(who),-1).astype(float)
    y=flat(d['target'])
    y=(y-y[tr].mean(0))/y[tr].std(0)
    pos,local=flat(d['position']),flat(d['local'])
    assert not set(test)&set(who[tr])
    truth=y[~tr]
    def by_person(v):
        a=np.stack([v[test==i].mean(0) for i in np.unique(test)])
        return np.column_stack([a,a[:,:5].mean(1)])
    denom=by_person(truth**2)
    values={}
    for s in SEEDS:
        bank={'position':[pos],'local':[pos,local]}
        for arm in ('Ahost','Q','G','R','init'):
            z=flat(np.load(ROOT/f'phys-{task}-{s}-{arm}.npz')['z'])
            bank[arm]=[pos,z]
            bank['plus_'+arm]=[pos,local,z]
        errors={k:by_person((truth-predict(v,y,tr))**2) for k,v in bank.items()}
        errors['local_alpha15']=by_person((truth-predict([pos,local],y,tr,1.5))**2)
        for k,v in errors.items():
            values.setdefault(k,[]).append(denom-v)
        for a,b in [('G','Ahost'),('G','Q'),('G','init'),('R','Ahost'),('plus_G','local'),
                    ('plus_G','plus_Ahost'),('plus_G','plus_Q'),('plus_G','plus_init'),('plus_R','local'),
                    ('plus_R','plus_Ahost'),('plus_R','plus_init'),('plus_G','local_alpha15'),
                    ('plus_R','local_alpha15')]:
            values.setdefault(a+' minus '+b,[]).append(errors[b]-errors[a])
    rows=[]
    for name,v in values.items():
        for j,metric in enumerate(['1-4','4-8','8-13','13-30','30-45','energy_change','bands']):
            rows.append(dict(task=task,model=name,target=metric,train_patches=int(tr.sum()),test_patches=len(test),
                        **interval(np.stack(v)[:,:,j],SEEDS,np.tile(denom[:,j],(3,1)))))
    return rows

if __name__=='__main__':
    import sys
    for t in sys.argv[1:]:
        save(ROOT/'tables','physical_'+t,evaluate(t))
