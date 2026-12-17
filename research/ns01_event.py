"""Paired visual ERP diagnostics, gated before any model scoring."""
import json
import numpy as np
import torch

from research import ns01 as ns
from research.p01 import DRAWS, check, sha, write
from research.p01x import students


def plans(fit):
    train = np.flatnonzero(fit)
    draws = {k:[] for k in ("4","16","64","all")}
    for seed in DRAWS:
        rng = np.random.default_rng(seed)
        p = rng.permutation(train)
        order = np.stack([rng.permutation(8) for _ in p])
        groups = 8*p[:,None]+order
        for k,g in zip(draws,[groups[:4,:1],groups[:16,:1],groups[:16,:4],groups]):
            if k!="all" or not draws[k]:
                draws[k].append((2*g.ravel()[:,None]+np.arange(2)).ravel())
    return {k:np.stack(v) for k,v in draws.items()}


def swaps(n):
    signs = np.random.default_rng(20261217).integers(2,size=(n//2,1000))
    return np.stack([signs,1-signs],1).reshape(n,-1)


def fixed(x,ids,test,labels,norm=True,perm=None):
    scores,null = [],[]
    for i in ids:
        k = ns.kernel(x,i,test,norm)
        pred = ns.predict(k,labels[i])
        scores.append((pred==labels[test]).reshape(-1,16).mean(1)*100)
        if perm is not None:
            # Each column solves a distinct balanced binary problem, shared Gram.
            margins = ns.solve(k,2.*perm[i]-1.)
            null.append(((margins>0)==perm[test]).mean(0)*100)
    return ns.broadcast(np.stack(scores)),np.mean(null,0) if null else None


def controls(x,meta,ids,test,labels,out):
    pre,post = x[:,0],x[:,1]
    raw = post.reshape(len(x),-1)
    shift = np.random.default_rng(20261218).integers(200,size=(len(x),1,1))
    shifted = np.take_along_axis(post,(np.arange(200)-shift)%200,axis=2)
    perm = swaps(len(x))
    cache,nulls = {},{}
    for k,v in dict(post=raw,pre=pre.reshape(len(x),-1),history=meta,
                    shifted=shifted.reshape(len(x),-1),original=raw,
                    **{f"Q{i}":a.reshape(len(x),-1) for i,a in enumerate(np.split(post,4,axis=2))}).items():
        cache[k],nulls[k] = fixed(v,ids,test,labels,k!="original",perm)
    cache["chance"] = np.full_like(cache["post"],50.)
    pairs = [("post","pre"),("post","shifted")]+[(k,"chance") for k in ("post","pre","history")]
    rows = ns.table("words","16",cache,pairs)
    write(out/"ns01_control.csv",rows)
    nullrows = []
    for k,a in nulls.items():
        obs = cache[k].mean()
        nullrows.append(dict(feature=k,observed=obs,mean=a.mean(),sd=a.std(),
                             lower=np.quantile(a,.025),upper=np.quantile(a,.975),
                             p=(1+np.sum(a>=obs-1e-10))/1001))
    write(out/"ns01_null.csv",nullrows)
    np.savez(out/"controls.npz",**cache,swaps=perm)
    gates = {row["contrast"]:row["low"] for row in rows}
    ok = (gates["post-pre"]>0 and gates["post-chance"]>0 and
          max(gates["pre-chance"],gates["history-chance"])<=0 and nullrows[0]["p"]<=.05)
    print("control gate",ok,flush=True)
    return ok,cache["post"]


@torch.no_grad()
def extract(root,out,x):
    models = {"mean":{},"flat":{}}
    for key,net in students(root,out):
        z = torch.cat([net(b.reshape(-1,19,1,200)/100)[-1]
                       for b in torch.from_numpy(x).split(4)])
        check(z.shape==(len(x),19,200) and torch.isfinite(z).all(),"L12")
        models["mean"][key] = z.mean(1).numpy()
        models["flat"][key] = z.flatten(1).numpy()
        print(key,flush=True)
    return models


def words(root,out):
    path = root/"ns01words"
    ledger = (path/"ledger.json").read_bytes()
    logs = [l for l in json.loads(ledger) if "selected" in l]
    logs.sort(key=lambda l:l["group"])
    with np.load(path/"data.npz") as d:
        x,fit,meta = d["x"],d["fit"],d["meta"]
    check(fit.sum()>=32 and (~fit).sum()>=20 and
          x.shape==(len(fit),8,2,2,19,200) and np.isfinite(x).all() and abs(x).max()<100 and
          np.ptp(x,axis=-1).min()>1e-6,"admission")
    seen = set()
    for i,l in enumerate(logs):
        check(fit[i]==(l["group"]<66) and l["group"] not in seen,"split")
        seen.add(l["group"])
        for j,pair in enumerate(l["selected"]):
            for c,index in enumerate(pair):
                e = l["candidates"][index]
                check(e["hashes"]==[sha(a.tobytes()) for a in x[i,j,c]] and e["label"]==c
                      and e["block"]==j//4 and e["qc"]=="ok" and
                      np.array_equal(meta[i,j,c],[e[k] for k in ("block","pos","dt","dt2")]),"pair")
    check(len(seen)==len(fit),"group")
    plan = plans(fit)
    ns.freeze(out,["ns01_event.py","ns01_data.py","ns01_words.py","NS01_VISUAL.md"],plan,
              [sha(ledger),sha(x.tobytes()),sha(meta.tobytes()),sha(fit.tobytes())])
    x = x.reshape(-1,2,19,200)
    labels = np.arange(len(x))%2
    test = ~fit.repeat(16)
    passed,raw16 = controls(x,meta.reshape(-1,4),plan["16"],test,labels,out)
    if not passed:
        return
    post = x[:,1].copy()
    models = extract(root,out,post)
    power = abs(np.fft.rfft(post.astype(float)))**2
    bands = np.log(np.concatenate([power[:,:,a:b].mean(2) for a,b in
                                    [(1,4),(4,8),(8,13),(13,30),(30,45)]],1)+1e-12)
    rows = []
    for b,ids in plan.items():
        z = {"bands":fixed(bands,ids,test,labels)[0]}
        pairs = []
        for h,features in models.items():
            v = ns.evaluate(post.reshape(len(post),-1),labels,ids,test,int((~fit).sum()),8,features)
            for k,value in v.items():
                z[h+k if k[0] in "ZH" else k] = value
            pairs.extend([(h+a,h+b2 if not b2.startswith("F") else b2) for a,b2 in ns.PAIRS])
            pairs.append((h+"Z4","F1"))
        if b=="16":
            check(np.array_equal(z["F1"],raw16),"raw replay")
        pairs.extend([("flatZ4","meanZ4"),("flatZ0","meanZ0"),("F1","bands")])
        rows.extend(ns.table("words",b,z,pairs))
        rows.append(ns.p.comparison("interaction","words",b,"flat-mean",
                                    z["flatZ0"]-z["meanZ0"],z["flatZ4"]-z["meanZ4"]))
        np.savez(out/f"words-{b}.npz",**z)
    write(out/"ns01_event.csv",rows)


if __name__=="__main__":
    ns.run(words)
