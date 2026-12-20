"""Independent, participant-paired DEV endpoint evaluation. Outputs remain private."""
import hashlib,json,os,time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from research import ns01 as ns
from research.train import EEGJEPA
from research.transfer import ridge

STATES=('sleep','eyes','mmeyes','alternate','icu','covid')
MOTOR=('execute','imagine','mi')
CLINICAL=('icu','covid')

def csp(x,y,ix):
    from scipy.linalg import eigh
    u=x.astype(float)-x.mean(-1,keepdims=True,dtype=float)
    cov=u@u.transpose(0,2,1)
    cov/=np.maximum(1e-12,np.trace(cov,axis1=1,axis2=2))[:,None,None]
    a,b=[cov[ix[y[ix]==k]].mean(0) for k in (0,1)]
    _,basis=eigh(a,(a+b)+np.eye(19)*1e-5)
    z=basis[:,[0,1,2,-3,-2,-1]].T@u
    return np.log((z*z).mean(-1)+1e-12)


def checkpoint(tag):
    cell,seed,step=tag.split('.')
    folder=Path('runs')/f'{cell}.{seed}'
    path=folder/f'student-{step}.pt'
    s=torch.load(path,map_location='cpu',weights_only=True)
    return s,hashlib.sha256(path.read_bytes()).hexdigest()

def read(task):
    d=dict(np.load(Path('ns02dev')/f'{task}.npz'))
    x,y,who,test=[d.pop(k) for k in ('x','y','who','test')]
    assert len(x)==len(y)==len(who)==len(test)
    assert not np.intersect1d(who[test],who[~test]).size
    for k,v in d.items():
        assert not test[v].any()
        if k=='all' and task in CLINICAL:
            assert np.array_equal(np.sort(v[0]),np.flatnonzero(~test))
        else:
            assert (y[v].sum(1)*2==v.shape[1]).all()
    if task not in ('icu','covid'):
        for i in np.unique(who):
            assert set(y[who==i])=={0,1}
    return x,y,who,test,d

def ba(pred,y,who):
    correct=(pred==y)
    return np.array([np.mean([correct[(who==i)&(y==c)].mean() for c in np.unique(y[who==i])])
                      for i in np.unique(who)])*100

def bands(x):
    width=min(x.shape[-1],400)
    power=np.abs(np.fft.rfft(x.astype(float).reshape(len(x),x.shape[1],-1,width)))**2
    f=np.fft.rfftfreq(width,1/200)
    return np.log(np.column_stack([power[...,(f>=a)&(f<b)].mean(-1).mean(-1)
                        for a,b in [(1,4),(4,8),(8,13),(13,30),(30,45)]])+1e-12)

def atomic(path,**values):
    tmp=path.with_suffix('.part.npz')
    np.savez(tmp,**values)
    tmp.replace(path)

@torch.no_grad()
def freeze(tag,task,device):
    start=time.time()
    state,digest=checkpoint(tag)
    net=EEGJEPA().context_encoder
    net.load_state_dict(state,strict=True)
    net.to(device).eval()
    x,y,who,test,plans=read(task)
    path=Path('frozen')
    path.mkdir(exist_ok=True)
    for j in reversed(range(x.shape[1])):
        name=task if j==x.shape[1]-1 else task+'_pre'
        dest=path/f'{tag}.{name}.npz'
        if dest.exists():
            assert np.load(dest)['sha']==digest
            continue
        b=x[:,j]
        z=[]
        for v in torch.from_numpy(b).split(16):
            h=net(v.reshape(len(v),19,-1,200).to(device)/100)[-1]
            z.append((h.mean(1) if task in STATES else h.flatten(1)).cpu().numpy())
        z=np.concatenate(z)
        f=bands(b)
        state_task=task in STATES
        simple=f if state_task else b.reshape(len(b),-1)
        result={}
        for k,draws in plans.items():
            for ix in draws:
                a=ns.kernel(simple,ix,test)
                u=ns.kernel(z,ix,test)
                predictions=dict(simple=ns.predict(a,y[ix]),fusion=ns.predict(ns.mix(a,u),y[ix]),
                                 Z=ns.predict(u,y[ix]))
                if state_task:
                    predictions['Z']=ridge(z[ix].astype(float),z[test].astype(float),
                                           np.eye(2)[y[ix]]).argmax(1)
                else:
                    predictions['bands']=ns.predict(ns.kernel(f,ix,test),y[ix])
                if task in MOTOR:
                    predictions['csp']=ns.predict(ns.kernel(csp(b,y,ix),ix,test),y[ix])
                for key,pred in predictions.items():
                    result.setdefault(key+'_'+k,[]).append(ba(pred,y[test],who[test]))
        atomic(dest,sha=digest,seconds=time.time()-start,**result)
        print('frozen',tag,name,round(time.time()-start,2),flush=True)

class Adapt(nn.Module):
    def __init__(self,state,partial,encoder=None):
        super().__init__()
        self.net=EEGJEPA().context_encoder if encoder is None else encoder
        self.net.load_state_dict(state,strict=True)
        if partial:
            self.net.requires_grad_(False)
            self.net.layers[-2:].requires_grad_(True)
            self.net.level_norms[-1].requires_grad_(True)
        self.gate=nn.Linear(200,128)
        self.value=nn.Linear(200,128)
        self.score=nn.Linear(128,1)
        self.out=nn.Sequential(nn.Linear(200,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,2))

    def forward(self,x):
        h=self.net(x)[-1]
        a=self.score(self.gate(h).sigmoid()*self.value(h).tanh()).softmax(1)
        return self.out((a*h).sum(1))

def split(ix,y,who):
    people=np.random.default_rng(819).permutation(np.unique(who[ix]))
    if len(people)<2: return None
    n=max(1,round(len(people)/5))
    if len(np.unique(who[ix]))==len(ix):
        for k in range(len(people)):
            val=np.isin(who[ix],np.roll(people,k)[:max(2,n)])
            train,valid=ix[~val],ix[val]
            if all(set(y[side])=={0,1} for side in (train,valid)): return train,valid
        return None
    paired=[p for p in people if len(set(y[ix[who[ix]==p]]))==2]
    if paired:
        people=np.asarray(paired)
        n=min(n,len(paired))
    for k in range(len(people)):
        val=np.isin(who[ix],np.roll(people,k)[:n])
        train,valid=ix[~val],ix[val]
        if all(set(y[side])=={0,1} for side in [train,valid]) and all(
            set(y[valid[who[valid]==g]])=={0,1} for g in np.unique(who[valid])):
            return train,valid
    return None

def adapt(tag,task,mode,budget,draw,device='cuda',*,data=None,weights=None,
          output=Path('adapt'),encoder_factory=None):
    start=time.time()
    x,y,who,test,plans=read(task) if data is None else data
    if budget not in plans or draw>=len(plans[budget]): return
    state,digest=checkpoint(tag) if weights is None else weights
    path=output/mode
    path.mkdir(exist_ok=True,parents=True)
    dest=path/f'{tag}.{task}.{budget}.{draw}.npz'
    if dest.exists():
        assert np.load(dest)['sha']==digest
        return
    ix=plans[budget][draw]
    seed=int(tag.split('.')[1])*10000+8100+draw
    X=torch.from_numpy(x[:,-1].reshape(len(x),x.shape[2],-1,200)).to(device)/100
    Y=torch.as_tensor(y,dtype=torch.long,device=device)
    def fit(train,valid,lr,epochs,tune):
        torch.manual_seed(seed)
        model=Adapt(state,mode=='last',encoder_factory() if encoder_factory else None).to(device)
        head=[p for k,p in model.named_parameters() if not k.startswith('net.')]
        opt=torch.optim.AdamW([dict(params=[p for p in model.net.parameters() if p.requires_grad],lr=lr),
                               dict(params=head,lr=.001)],weight_decay=.01)
        rng=np.random.default_rng(seed)
        metrics=[]
        for epoch in range(1,epochs+1):
            model.train()
            for idx in torch.as_tensor(rng.permutation(train),device=device).split(32):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    logits=model(X[idx])
                loss=nn.functional.cross_entropy(logits.float(),Y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if tune or epoch==epochs:
                model.eval()
                with torch.no_grad():
                    pred=torch.cat([model(X[i]).argmax(1) for i in
                        torch.as_tensor(valid,device=device).split(16)]).cpu().numpy()
                metrics.append(ba(pred,y[valid],who[valid]))
        return np.array(metrics)
    fold=split(ix,y,who)
    grid=[3e-5,3e-4,1e-3]
    if fold:
        def objective(v):
            if task not in CLINICAL: return v.mean(1)
            labels=[y[who==p][0] for p in np.unique(who[fold[1]])]
            return np.mean([v[:,np.array(labels)==c].mean(1) for c in (0,1)],0)
        curve=np.stack([objective(fit(*fold,lr,28,True)) for lr in grid],axis=1)
        ep,j=np.unravel_index(curve.argmax(),curve.shape)
        lr,epochs=grid[j],int(ep)+1
    else:
        curve=np.array([])
        lr,epochs=3e-4,28
    scores=fit(ix,np.flatnonzero(test),lr,epochs,False)[0]
    atomic(dest,sha=digest,ba=scores,lr=lr,epochs=epochs,curve=curve,seconds=time.time()-start)
    print('adapt',dest.name,round(time.time()-start,2),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='freeze': freeze(*sys.argv[2:])
    else: adapt(*sys.argv[2:6],int(sys.argv[6]))
