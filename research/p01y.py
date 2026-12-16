"""P01-Y: offline fixed-head diagnostics on frozen P01-X development caches."""
import csv
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from research import p01 as p
from research.p01 import check, sha
from research.p01x import probe, stats

TASKS = ("sleep","eyes")
STEPS = (0,4000)
K = (1,3,5,9,15)
SETS = {k:np.array(list(itertools.combinations(range(15),k))) for k in K}
OLD = {"SS":"S","MM":"M","JJ":"J","SJ":"SJ","JS":"JS"}
CAL = ("SM","MS","MJ","JM")
DIG = dict(eyes="18c2acb6b93f5acdd3d0cf204455fe4f3e2938b8f591e4ac0c9c281b57cbaceb",
           sleep="eb60790eafe130e06345197741ad0da744520b692815da407f29015e20d70124",
           paired="d681f8bf881e5e1b83564530a5e43fee039ac0e3ae46a9b00ad402e11814b39c")


def fingerprint(paths):
    return sha("".join(f.name+" "+sha(f.read_bytes())+"\n" for f in sorted(paths)).encode())


def load(root,out):
    x,old = root/"x2",root/"p01"
    f = x/"455c860aba665d9ca58ba57fe5536cbd0e581b84e2c4ec5319b9c11d1fdf85a0.json"
    check(sha(f.read_bytes())==f.stem,"ledger")
    ledger = json.loads(f.read_bytes())
    check(ledger["code"]["p01x.py"]==sha((p.HERE/"p01x.py").read_bytes()),"X2 code")
    check(fingerprint([x/f"{t}-paired.npz" for t in TASKS])==DIG["paired"],"paired digest")
    check((x/"x2.csv").read_bytes()==(p.HERE/"p01x_x2.csv").read_bytes(),"old CSV")
    freeze = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  env=[platform.platform(),sys.version,np.__version__,str(torch.__version__),
                       torch.get_num_threads(),torch.get_num_interop_threads()],
                  code={k:sha((p.HERE/k).read_bytes()) for k in
                        ["P01Y.md","p01y.py","p01.py","p01x.py","transfer.py","p01x_x2.csv"]},
                  ledger=f.stem,groups=DIG)
    tasks = {}
    for task in TASKS:
        m = ledger[task]
        w,fit = p.dataset(root,task)
        r = w.shape[2]
        ids = p.designs(task,fit)["16"]
        check(m==json.loads((old/"manifest.json").read_bytes())[task] and
              sha((root/task/"ledger.json").read_bytes())==m["ledger"] and
              sha(w.tobytes())==m["x"] and sha(fit.tobytes())==m["fit"] and
              sha(ids.tobytes())==m["indices"]["16"] and
              np.array_equal(ids,np.load(old/f"{task}-indices.npz")["16"]),"data")
        freeze[task] = dict(inputs=m,ids=ids.tolist())
        files = [x/f"{task}-{s}-{t}{suffix}.npz" for t in STEPS for s in p.SEEDS
                 for suffix in ("","-short")]
        check(fingerprint(files)==DIG[task],"feature digest")
        with np.load(x/f"{task}-paired.npz") as z:
            ref = dict(z)
        n = int((~fit).sum())
        check(len(ref)==23 and all(v.shape==(2,3,20,n) and np.isfinite(v).all()
              for v in ref.values()) and np.array_equal(ref["P7"],ref["S"]),"paired")
        features = []
        for t,s in itertools.product(STEPS,p.SEEDS):
            with np.load(x/f"{task}-{s}-{t}.npz") as z, np.load(x/f"{task}-{s}-{t}-short.npz") as q:
                check(set(z.files)=={"J","J8"} and set(q.files)=={"M","R","J8",*[f"P{i}" for i in range(15)]}
                      and np.array_equal(z["J8"],q["J8"]),"keys")
                a = {**z,**q}
            check(all(v.shape==(len(fit)*2*r,200) and v.dtype==np.float32 and np.isfinite(v).all()
                      for v in a.values()),"features")
            check(np.array_equal(a["J"],np.load(old/f"{s}-{t}-{task}.npz")["mean"]),"J")
            parts = np.stack([a[f"P{i}"] for i in range(15)],1)
            mean = torch.cat([v.transpose(0,1).contiguous().mean(0)
                              for v in torch.from_numpy(parts).split(4)]).numpy()
            check(np.array_equal(mean,a["M"]),"M")
            features.append(dict(P=parts.astype(float),S=parts[:,7].astype(float),
                                 J=a["J"].astype(float),M=a["M"].astype(float)))
        tasks[task] = w.reshape(-1,19,6000),fit,r,ids,ref,features
    buf = json.dumps(freeze,sort_keys=True).encode()
    (out/(sha(buf)+".json")).write_bytes(buf)
    print("freeze",sha(buf),freeze["code"],freeze["env"],flush=True)
    return tasks


class Head:
    def __init__(self,x,y):
        self.mu = x.mean(0)
        sd = x.std(0)
        self.zeros = int((sd==0).sum())
        self.sd = np.where(sd>0,sd,1.)
        self.x = (x-self.mu)/self.sd
        target = np.eye(2)[y]
        self.offset = target.mean(0)
        self.dual = np.linalg.solve(self.x@self.x.T+np.eye(len(x)),target-self.offset)
        w = self.x.T@self.dual
        self.l1 = np.abs((w[:,1]-w[:,0])/self.sd).sum()
        self.scale = self(x).std()

    def __call__(self,x,center=None,scale=None):
        mu = self.mu if center is None else center
        sd = self.sd if scale is None else scale
        v = (((x-mu)/sd)@self.x.T)@self.dual+self.offset
        return v[...,1]-v[...,0]


def per_person(v,r):
    return np.asarray(v).reshape(-1,2,r).mean((1,2))


def ba(scores,y,r):
    return per_person(100.*((scores>0)==y),r)


def replay(task,data,out):
    _,fit,r,ids,ref,features = data
    y = np.tile(np.repeat([0,1],r),len(fit))
    test = ~fit.repeat(2*r)
    runs = []
    for a in features:
        for i in ids:
            heads = {h:Head(a[h][i],y[i]) for h in "SMJ"}
            runs.append((a,heads,{k:heads[k[0]](a[k[1]][test]) for k in OLD}))
    for name,key in OLD.items():
        b = np.stack([ba(v[name],y[test],r) for _,_,v in runs]).reshape(ref[key].shape)
        check(np.array_equal(b,ref[key]),"old "+name)
    np.savez(out/f"{task}-heads.npz",**{h+"_"+key:np.stack([getattr(d[h],key) for _,d,_ in runs])
             for h in "SMJ" for key in ("mu","sd","x","offset","dual","zeros","scale")})
    print(task,"5 exact",flush=True)
    return runs,y[test],test


def counts(d,y,k):
    """Number of correct subsets per window, computed in bounded blocks."""
    total = np.zeros(len(d),int)
    ix = SETS[k]
    for i in range(0,len(ix),256):
        s = d[:,ix[i:i+256]].mean(-1)
        total += ((s>0)==y[:,None]).sum(1)
    return total


def deletion(d,y):
    good = (d.mean(1)>0)==y
    leave = np.stack([np.delete(d,i,axis=1).mean(1) for i in range(15)],1)
    ok = (leave>0)==y[:,None]
    flip = ok!=good[:,None]
    any_flip = flip.any(1)
    trimmed = (np.sort(d,axis=1)[:,1:-1].mean(1)>0)==y
    return dict(flip=flip.mean(1),any=any_flip,harm=good&any_flip,help=~good&any_flip,
                trim=trimmed,**{f"drop{i}":ok[:,i] for i in range(15)})


def coverage(d,y,r):
    good = (d>0)==y[:,None]
    v = {f"P{i}":good[:,i] for i in range(15)}
    v["A"] = good.mean(1)
    for k in K:
        v[f"k{k}"] = counts(d,y,k)/len(SETS[k])
    v.update(deletion(d,y))
    for name,idx in [("near",np.arange(15).reshape(5,3)),("far",np.arange(15).reshape(3,5).T)]:
        v[name] = ((d[:,idx].mean(-1)>0)==y[:,None]).mean(1)
    check(np.array_equal(v["A"],v["k1"]),"k1")
    return {k:per_person(100.*val,r) for k,val in v.items()}


def analyze(a,heads,raw,test,y,r):
    v = {}
    for pair in CAL:
        h,b = pair
        src,dst = heads[h],heads[b]
        z = a[b][test]
        raw[pair] = src(z)
        middle = src(z,dst.mu)
        check(np.ptp(middle-raw[pair])<=1e-9,"center shift")
        v["center_"+pair] = ba(middle,y,r)
        v["scale_"+pair] = ba(src(z,dst.mu,dst.sd),y,r)
    v.update({k:ba(s,y,r) for k,s in raw.items() if len(k)==2 and k[1] in "SMJ"})
    parts = a["P"][test]
    avg = parts.mean(1)
    diag = []
    for h in "MS":
        head = heads[h]
        d = raw[h+"P"] = head(parts)
        mean = d.mean(1)
        check(np.allclose(mean,head(avg),atol=1e-9,rtol=1e-9),"affine")
        m = raw[h+"M"]
        bound = np.max(abs(avg-a["M"][test]),1)*head.l1
        check(np.all(abs(mean-m)<=bound+1e-9*(1+abs(mean))),"roundoff")
        diag.append([np.sum((mean>0)!=(m>0)),np.max(abs(mean-m)),np.max(bound)])
        v.update({h+"_"+k:w for k,w in coverage(d,y,r).items()})
        correct = (m>0)==y
        single = ((d>0)==y[:,None]).mean(1)
        for c in (0,1):
            for k,w in dict(rescue=100*correct*(1-single),damage=100*(~correct)*single,
                            sd=d.std(1),positive=100*(d>0).mean(1)).items():
                v[f"{h}_{c}_{k}"] = w[y==c].reshape(-1,r).mean(1)
    return v,diag


def derive(z):
    z["D"] = z["MM"]-z["SS"]
    for h in "MSJ":
        z[h+"_JminusM"] = z[h+"J"]-z[h+"M"]
    for h in "MS":
        a = z[h+"_A"]
        z["C"+h] = z[h+"M"]-a
        z["L"+h] = a-z[h+"S"]
        z["F"+h] = z["M"+h]-z["S"+h]
        z[h+"_span"] = z[h+"_far"]-z[h+"_near"]
        z[h+"_round"] = z[h+"_k15"]-z[h+"M"]
        for k in ["trim",*[f"k{k}" for k in K]]:
            z[h+"_gain_"+k] = z[h+"_"+k]-a
        balance = sum(z[f"{h}_{c}_rescue"]-z[f"{h}_{c}_damage"] for c in (0,1))/2
        np.testing.assert_allclose(balance,z["C"+h],atol=1e-10,rtol=0)
    for h,b in ("MS","SM"):
        error = z["C"+h]+z["L"+h]+z["F"+b]-z["D"]
        check(max(abs(error).max(),abs(error[1]-error[0]).max())<=1e-10,"paths")
    for k in "CLF":
        z[k+"_avg"] = (z[k+"M"]+z[k+"S"])/2
    z["interaction"] = z["FM"]-z["FS"]
    for pair in CAL:
        for name in (pair,"center_"+pair,"scale_"+pair):
            z[name+"_vs_refit"] = z[name]-z[pair[1]*2]


def resample(n):
    return np.random.default_rng(9000).integers(n,size=(5000,n))


def summarize(task,k,w):
    check(w.shape[:3]==(2,3,20) and np.isfinite(w).all(),k)
    n = w.shape[-1]
    a,b = w
    d = b-a
    per = d.mean((0,1))
    lo,hi = np.quantile(per[resample(n)].mean(1),[.025,.975])
    seeds = d.mean((1,2))
    leave = (per.sum()-per)/(n-1)
    held = (seeds.sum()-seeds)/2
    row = dict(task=task,metric=k,people=n,start=a.mean(),end=b.mean(),delta=d.mean(),
               low=lo,high=hi,drop_person_min=leave.min(),drop_person_max=leave.max(),
               drop_seed_min=held.min(),drop_seed_max=held.max())
    for j,s in enumerate(p.SEEDS):
        row[f"start_{s}"],row[f"end_{s}"],row[f"delta_{s}"] = a[j].mean(),b[j].mean(),seeds[j]
        row[f"p10_{s}"],row[f"p90_{s}"] = np.quantile(d[j].mean(1),[.1,.9])
    return row


def correlations(d,weights):
    # d = run, person, same-class window, position. Resample whole people.
    batch,n,r,_ = d.shape
    i,j = np.triu_indices(15,1)
    mask = (j-i==1)|(j-i>=10)
    i,j = i[mask],j[mask]
    q = d-d.mean((1,2),keepdims=True)
    moments = np.concatenate([q.mean(2),(q*q).mean(2),(q[...,i]*q[...,j]).mean(2)],2)
    for start in range(0,len(weights),100):
        x = weights[start:start+100]@moments
        mu = x[:,:,:15]
        var = np.maximum(0,x[:,:,15:30]-mu**2)
        sd = np.sqrt(var[:,:,i]*var[:,:,j])
        valid = sd>0
        corr = np.divide(x[:,:,30:]-mu[:,:,i]*mu[:,:,j],sd,out=np.zeros_like(sd),where=valid)
        result = []
        for sel in [j-i==1,j-i>=10]:
            count = valid[:,:,sel].sum(2)
            result.extend([np.divide(corr[:,:,sel].sum(2),count,out=np.full(count.shape,np.nan),
                                     where=count>0),count])
        yield np.stack(result,2)


def corr_rows(task,h,d,n,r):
    weights = np.vstack([np.ones(n),*[np.bincount(i,minlength=n) for i in resample(n)]])/n
    for c in (0,1):
        data = d.reshape(120,n,2,r,15)[:,:,c]
        values = np.concatenate(list(correlations(data,weights)),1).reshape(2,60,len(weights),4)
        for k,label in [(0,"adjacent"),(2,"distant")]:
            v = values[:,:,:,k]
            cnt = values[:,:,0,k+1]
            means = np.nanmean(v,1)
            delta = means[1]-means[0]
            lo,hi = np.nanquantile(delta[1:],[.025,.975])
            yield dict(task=task,head=h,label=c,distance=label,start=means[0,0],end=means[1,0],
                       delta=delta[0],low=lo,high=hi,pairs_start=cnt[0].sum(),pairs_end=cnt[1].sum(),
                       min_pairs=cnt.min(),valid_boot=np.isfinite(delta[1:]).sum())


def classic(task,data,z):
    w,fit,r,ids,_,features = data
    methods = dict(zip(("bandS","bandM","covS","covM","covJ"),
                       [np.stack(v) for v in zip(*(stats(x) for x in w))]))
    with (p.HERE/"p01x_x2.csv").open() as f:
        old = {a["contrast"]:a for a in csv.DictReader(f) if a["task"]==task and a["table"]=="classic"}
    for norm in (False,True):
        prefix = "unit_" if norm else "orig_"
        vals = {}
        for name,x in methods.items():
            score = probe(x,fit,r,ids,normalized=norm)
            vals[name] = np.broadcast_to(score,z["SS"].shape)
        for h in "SMJ":
            vals["model"+h] = (np.stack([probe(a[h],fit,r,ids,normalized=True) for a in features])
                               .reshape(z["SS"].shape) if norm else z[h+h])
        if not norm:
            for k,ref in old.items():
                name,a,b = k.replace("bands","band").split("_")
                row = p.comparison("classic",task,"16",k,vals[name+a][0],vals[name+b][0])
                for key in row:
                    if key not in ("task","table","contrast"):
                        check(abs(float(row[key])-float(ref[key]))<1e-9,"classic "+key)
            check(len(old)==4,"old classic rows")
        for name in ("model","band","cov"):
            vals[name+"_coverage"] = vals[name+"M"]-vals[name+"S"]
        for name in ("band","cov"):
            for h in ("S","M","_coverage"):
                vals["vs_"+name+h] = vals["model"+h]-vals[name+h]
        vals["vs_covJ"] = vals["modelJ"]-vals["covJ"]
        vals["covJminusM"] = vals["covJ"]-vals["covM"]
        z.update({prefix+k:v for k,v in vals.items()})


def main(root,out):
    start = time.monotonic()
    check(out.is_relative_to(root) and not root.is_relative_to(p.HERE.parent),"private output")
    out.mkdir(mode=0o700)
    tasks = load(root,out)
    saved = {task:replay(task,t,out) for task,t in tasks.items()}
    rows,cor,diagnostics,levels = [],[],[],[]
    for task,data in tasks.items():
        _,fit,r,_,ref,_ = data
        n = int((~fit).sum())
        runs,y,test = saved[task]
        records,diag = zip(*(analyze(a,h,raw,test,y,r) for a,h,raw in runs))
        z = {k:np.stack([v[k] for v in records]).reshape(2,3,20,n) for k in records[0]}
        raw = {k:np.stack([v[k] for _,_,v in runs]) for k in runs[0][2]}
        np.savez(out/f"{task}-scores.npz",**raw)
        derive(z)
        check(np.array_equal(z["D"],ref["M"]-ref["S"]),"D")
        for i,h in enumerate("MSJ"):
            heads = [heads[h] for _,heads,_ in runs]
            zeros = [v.zeros for v in heads]
            diagnostics.append(dict(task=task,head=h,zero_columns=sum(zeros),max_zero=max(zeros),
                degenerate=sum(v.scale==0 for v in heads),flips=int(np.sum(np.array(diag)[:,i,0])) if i<2 else "NA",
                max_error=np.max(np.array(diag)[:,i,1]) if i<2 else "NA",
                max_bound=np.max(np.array(diag)[:,i,2]) if i<2 else "NA"))
            if h!="J":
                cor.extend(corr_rows(task,h,raw[h+"P"],n,r))
        classic(task,data,z)
        np.savez(out/f"{task}-people.npz",**z)
        rows.extend(summarize(task,k,z[k]) for k in sorted(z))
        for k in sorted(z):
            if k.startswith(("orig_","unit_")):
                levels.append(summarize(task,k,np.stack([np.zeros_like(z[k][1]),z[k][1]])))
        print(task,"complete",time.monotonic()-start,flush=True)
    for name,table in [("levels",levels),("metrics",rows),("correlations",cor),("checks",diagnostics)]:
        p.write(out/f"p01y_{name}.csv",table)
    print("seconds",time.monotonic()-start,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
