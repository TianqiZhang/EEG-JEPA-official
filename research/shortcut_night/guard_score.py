"""Participant-paired transfer and spectral cross-fitting, fixed alpha."""
from pathlib import Path
import numpy as np
from guard_encode import ROOT,data,p
from research import ns01 as ns
from research.transfer import ridge
from summarize import save,interval,SEEDS,read

def spectral(x):
    v=x.astype(float).reshape(len(x),19,15,400).transpose(0,2,1,3)
    power=abs(np.fft.rfft(v))**2
    a=np.concatenate([power[...,2*i:2*j].mean(-1) for i,j in [(1,4),(4,8),(8,13),(13,30),(30,45)]],2)
    return np.log(a.mean(1)+1e-12),np.log(a+1e-12).reshape(len(x),-1)

def residual(f,z,person,fit):
    out=np.zeros_like(z,dtype=float)
    folds=np.array_split(np.random.default_rng(412).permutation(np.flatnonzero(fit)),5)
    for ids in folds+[np.flatnonzero(~fit)]:
        te=np.isin(person,ids)
        tr=fit[person]&~te
        out[te]=z[te]-ns.solve(ns.kernel(f,tr,te),z[tr].astype(float))
    return out

def contrasts(task,group,vals):
    rows=[]
    for k,x in vals.items():
        rows.append(dict(task=task,design=group,metric=k,**interval(np.array(x),SEEDS)))
    return rows

def evaluate(task):
    x,fit=data(task)
    reps=len(x)//len(fit)//2
    who=np.repeat(np.arange(len(fit)),2*reps)
    test=~fit[who]
    y=np.tile(np.repeat([0,1],reps),len(fit))
    draws=p.designs('sleep' if task=='sleep' else 'eyes',fit)['16']
    F,T=spectral(x)
    vals={}
    def add(k,z): vals.setdefault(k,[]).append(z)
    for s in SEEDS:
        z={a:np.load(ROOT/f'{task}-{s}-{a}.npz')['z'].astype(float) for a in ['G','Ahost','Q','init']}
        def score(block,extra=None,alpha=1):
            scores=[]
            for ix in draws:
                u=ns.kernel(block,ix,test)
                if extra is not None: u=ns.mix(u,ns.kernel(extra,ix,test))
                scores.append((ns.predict(u,y[ix],alpha)==y[test]).reshape((~fit).sum(),-1).mean(1)*100)
            return np.mean(scores,0)
        f=score(F)
        add('F',f)
        if task not in ("eyes","sleep"):
            raw=x.astype(float).reshape(len(x),19,-1)
            amplitude=np.column_stack([abs(raw).max((1,2)),abs(raw).mean((1,2)),raw.std((1,2))])
            add("amplitude",score(amplitude))
        for a,h in z.items():
            q=p.score(h,fit,reps,draws).mean(0)
            mix=score(F,h)
            add(a,q)
            add('F+'+a,mix)
            if task in ('eyes','sleep'):
                key=f'{s}-'+('A-0' if a=='init' else a+'-4000')
                old=read(ROOT.parent/'transfer'/f'{key}-{task}.npz')
                for k,b in [('Z12',q),('H12',mix),('F',f)]:
                    np.testing.assert_allclose(old[k+'_16'].mean(0),b,atol=1e-6)
        if task not in ('eyes','sleep'):
            src,sfit=data('eyes')
            for a in z:
                srcz=np.load(ROOT/f'eyes-{s}-{a}.npz')['z']
                iz=p.designs('eyes',sfit)['16']
                for name,train,ext in [(a,srcz,z[a]),('F',spectral(src)[0],F)]:
                    if name=='F' and a!='G': continue
                    labels=np.arange(len(train))%2
                    u,order=[],[]
                    for ix in iz:
                        scores=ridge(train[ix].astype(float),ext[test],np.eye(2)[labels[ix]])
                        pred=scores.argmax(1)
                        delta=np.diff((scores[:,1]-scores[:,0]).reshape(-1,2),axis=1).ravel()
                        order.append(50*(1+np.sign(delta)))
                        u.append((pred==y[test]).reshape(-1,2).mean(1)*100)
                    add('direct_'+name,np.mean(u,0))
                    add('order_'+name,np.mean(order,0))
        else:
            for name,b in [('bands',F),('blocks',T)]:
                base=score(b)
                add(name,base)
                add(name+'_alpha2',score(b,alpha=2)-base)
                rand=np.random.default_rng(s).normal(size=z['G'].shape)
                projection=(b-b[fit[who]].mean(0))@np.random.default_rng(s).normal(size=(b.shape[1],200))
                for a,h in {**z,'noise':rand,'projection':projection}.items():
                    r=residual(b,h,who,fit)
                    add(name+'_res_'+a,score(b,r)-base)
                    add(name+'_only_'+a,p.score(r,fit,reps,draws).mean(0)-base)
                add(name+'_projection',score(b,projection)-base)
                add(name+'_raw_G',score(b,z['G'])-base)
    vals={k:np.array(v) for k,v in vals.items()}
    for a,b in [('G','Ahost'),('G','Q'),('G','F'),('F+G','F'),('F+G','F+Ahost'),('F+G','F+init'),('F+init','F'),
                ('direct_G','direct_Ahost'),('direct_G','direct_Q'),('direct_G','direct_F'),('order_G','order_F'),('order_G','order_init'),
                ('order_G','order_Ahost'),('order_G','order_Q')]:
        if a in vals: vals[a+' minus '+b]=vals[a]-vals[b]
    for prefix in ('bands_res_','blocks_res_'):
        if prefix+'G' in vals:
            for a in ['Ahost','Q','init','noise']:
                vals[prefix+'G minus '+a]=vals[prefix+'G']-vals[prefix+a]
    return contrasts(task,'16',vals)

def duration():
    rows=[]
    for task in ('eyes','sleep'):
        v={}
        for t in (1000,2000,4000):
            def get(a):
                return np.stack([read(Path(f'transfer/{s}-{a}-{t}-{task}.npz'))['Z12_16'].mean(0) for s in SEEDS])
            a=get('A' if t==1000 else 'Ahost')
            g,q=get('G'),get('Q')
            v[t]={'G-A':g-a,'Q-A':q-a,'G-Q':g-q,'A':a,'G':g,'Q':q}
            rows+=contrasts(task,t,v[t])
        change={k:v[4000][k]-v[1000][k] for k in v[1000]}
        np.testing.assert_allclose(change['G-A']-change['Q-A'],change['G-Q'],atol=1e-10)
        rows+=contrasts(task,'change',change)
        for t,d in [('last',v[4000]),('change',change)]:
            for k,x in d.items():
                for j,s in enumerate(SEEDS):
                    rows.append(dict(task=task,design=t+'_omit'+str(s),metric=k,
                       **interval(np.delete(x,j,0),np.delete(SEEDS,j))))
    return rows

if __name__=='__main__':
    from pathlib import Path
    import sys
    out=ROOT/'tables'
    out.mkdir(exist_ok=True)
    save(out,'duration',duration())
    for task in sys.argv[1:]:
        save(out,task,evaluate(task))
