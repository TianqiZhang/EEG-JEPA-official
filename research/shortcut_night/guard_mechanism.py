"""Channel-template stress and coordinate-aligned hidden replacement on the eyes DEV."""
from guard_encode import ROOT,data,p,sha
from diagnose import target,loss,predict,gather,templates
from night import hidden
from panel import masks,donors
from aligned import coordinates
from summarize import interval,save,SEEDS
import torch
import numpy as np
import sys
from pathlib import Path

def center(v):
    return v-v.mean(-2,keepdim=True)

def features(net,x):
    return torch.cat([torch.stack(net.context_encoder(b)).float() for b in x.split(8)],1)

def spatial(net,x,fit):
    rng=np.random.default_rng(135)
    copy=rng.integers(19,size=len(x))
    permutations=np.stack([rng.permutation(19) for _ in x])
    original=features(net,x)
    template=center(original[:,fit].mean(1).reshape(4,19,30,200).mean(2))
    def compare(tag,z):
        grid=z.reshape(4,-1,19,30,200)
        mu=grid[:,fit].mean((1,3))
        c=center(mu)
        f=grid[:,~fit]
        total=(f-mu.mean(1)[:,None,None,None]).square().mean((2,3,4))
        error=(f-mu[:,None,:,None]).square().mean((2,3,4))
        y=center(f.mean(3))
        direction=torch.nn.functional.cosine_similarity(template.flatten(1),c.flatten(1),dim=1)
        acc[tag+'_direction']=direction.numpy()
        acc[tag+'_template_rms']=c.square().mean((1,2)).sqrt().numpy()
        acc[tag+'_gain']=(total-error).reshape(4,-1,2).mean(-1).numpy()
        acc[tag+'_total']=total.reshape(4,-1,2).mean(-1).numpy()
        acc[tag+'_projection']=((y*template[:,None]).mean((2,3))/template.square().mean((1,2))[:,None]).reshape(4,-1,2).mean(-1).numpy()
    acc={}
    compare('real',original)
    compare('zero',features(net,torch.zeros_like(x[:1])).expand(-1,len(x),-1,-1))
    compare('copy',features(net,x[np.arange(len(x)),copy][:,None].expand_as(x).contiguous()))
    compare('permute',features(net,x[np.arange(len(x))[:,None],permutations]))
    return acc

def reverse(net,x,fit,arm):
    ref=torch.cat([target(net,b) for b in x[fit].split(8)],1)
    mu=templates(ref.mean(1))['add'][:,None]
    ratio=((ref-mu).square().mean((1,2,3))/ref.square().mean((1,2,3))).sqrt()[:,None,None,None]
    ids=np.flatnonzero(~fit)
    diff,_=donors(ids,np.arange(len(x))//2,np.zeros(len(x)),np.arange(len(x)),ids,np.random.default_rng(20261217))
    per_mask=[]
    assert len(ids)<=32
    for _,_,c,t in masks(len(ids)):
        records=[]
        for start in range(0,len(ids),8):
            sl=slice(start,start+8)
            v=x[ids[sl]]
            u=gather(mu.expand(-1,len(v),-1,-1),t[sl])
            pred=predict(net,v,c[sl],t[sl])
            y=gather(target(net,v),t[sl])
            a,z=coordinates(arm,pred,y,u,ratio)
            parts=[]
            for j in range(3):
                mixed=torch.where(hidden(c[sl]).bool()[...,None],x[diff[sl,j]],v)
                b=gather(target(net,mixed),t[sl])-u
                def effect(p):
                    return (loss(p,b)-loss(p,z)).mean(-1)
                parts.append(torch.stack([effect(a),effect(a)-effect(torch.zeros_like(a)),(b-z).square().mean((-1,-2)).sqrt()]))
            records.append(torch.stack(parts).mean(0))
        v=torch.cat(records,2).reshape(3,4,-1,2).mean(-1)
        per_mask.append(v)
    assert len(per_mask)==4
    v=torch.stack(per_mask).mean(0)
    return {k:t.numpy() for k,t in zip(['raw','corrected','distance'],v)}

@torch.no_grad()
def run():
    x,fit=data('eyes')
    x=torch.from_numpy(x)/100
    fit=fit.repeat(2)
    model=p.EEGJEPA().eval()
    for s in SEEDS:
        for a in ['Ahost','R','G','Q','RMS','RQ','RG']:
            path=Path(f'backup/standby/{s}-{"A" if a=="Ahost" else a}/step-4000.pt')
            dest=ROOT/f'allmasks-{s}-{a}.npz'
            key=sha(path)+sha(__file__)
            if dest.exists() and np.load(dest)['key']==key: continue
            obj=torch.load(path,map_location='cpu',weights_only=False)
            assert obj['step']==4000
            model.load_state_dict(obj['model'])
            v=reverse(model,x,fit,a)
            if a in ('Ahost','R'): v.update(spatial(model,x,fit))
            tmp=dest.with_suffix('.part.npz')
            np.savez(tmp,key=key,**v)
            tmp.replace(dest)
            print(dest,flush=True)

def report():
    rows=[]
    bank={}
    for arm in ('Ahost','R','Q','G','RMS','RQ','RG'):
        files=[np.load(ROOT/f'allmasks-{s}-{arm}.npz') for s in SEEDS]
        bank[arm]={k:np.stack([d[k] for d in files]) for k in files[0] if k!='key'}
    for a,b in [('R','Ahost'),('G','Q'),('RG','RQ')]:
        bank[a+'-'+b]={k:v-bank[b][k] for k,v in bank[a].items()}
    for arm,metrics in bank.items():
        for k,x in metrics.items():
            for j,l in enumerate([3,6,9,12,'mean']):
                v=x[:,j] if j<4 else x.mean(1)
                if v.ndim==1:
                    result=dict(n='NA',mean=v.mean(),low='NA',high='NA',**dict(zip(['s42','s137','s3072'],v)))
                else:
                    result=interval(v,SEEDS)
                    if k.startswith('zero_'):
                        result.update(n='NA',low='NA',high='NA')
                rows.append(dict(arm=arm,layer=l,metric=k,**result))
    save(ROOT/'tables','mechanism',rows)

if __name__=='__main__':
    torch.set_num_threads(4)
    run()
    report()
