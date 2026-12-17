"""NS01 common kernel comparisons and sleep experiment."""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from research import p01 as p, p01y as y
from research.p01 import check, sha
from research.p01x import stats


def freeze(out,files,plans,extra):
    d = dict(env=[platform.platform(),sys.version,np.__version__,str(y.torch.__version__)],
             code={k:sha((p.HERE/k).read_bytes()) for k in
                   ["NS01.md","ns01.py","p01.py","p01x.py","p01y.py","transfer.py"]+files},
             plans={k:v.tolist() for k,v in plans.items()},extra=extra)
    buf = json.dumps(d,sort_keys=True).encode()
    (out/(sha(buf)+".json")).write_bytes(buf)
    print("freeze",sha(buf),d["code"]["ns01.py"],flush=True)


def kernel(x,ids,test,norm=True):
    a,b = x[ids].astype(float),x[test].astype(float)
    mu,sd = a.mean(0),a.std(0)
    sd[sd==0]=1
    a,b = (a-mu)/sd,(b-mu)/sd
    k = a@a.T
    d = k.trace()/len(a) if norm else 1.
    check(np.isfinite(d) and d>0 and np.isfinite(b).all(),"trace")
    return k/d,b@a.T/d


def mix(a,b):
    return tuple((u+v)*.5 for u,v in zip(a,b,strict=True))


def solve(pair,labels,alpha=1.):
    k,q = pair
    offset = labels.mean(0)
    return q@np.linalg.solve(k+np.eye(len(k))*alpha,labels-offset)+offset


def predict(pair,labels,alpha=1.):
    return solve(pair,np.eye(2)[labels],alpha).argmax(1)


def table(task,budget,z,contrasts):
    rows = []
    for k,v in z.items():
        rows.append(p.comparison("level",task,budget,k,np.zeros_like(v),v))
    for a,b in contrasts:
        rows.append(p.comparison("paired",task,budget,a+"-"+b,z[b],z[a]))
    return rows


def broadcast(v):
    return np.broadcast_to(v,(3,*v.shape))


def evaluate(features,labels,ids,test,n,r,models,ref=None):
    check(not test[ids].any() and np.all(labels[ids].sum(1)*2==ids.shape[1]),"indices")
    base,bank = [],[]
    def ba(k,i,alpha=1.):
        return (predict(k,labels[i],alpha)==labels[test]).reshape(n,2*r).mean(1)*100
    for i in ids:
        f = kernel(features,i,test)
        np.testing.assert_allclose(solve(mix(f,f),labels[i]),solve(f,labels[i]),atol=1e-10)
        base.append([ba(f,i),ba(f,i,2),ba(mix(f,f),i)])
        bank.append(f)
    z = {k:broadcast(v) for k,v in zip(["F1","F2","FF"],np.array(base).transpose(1,0,2))}
    check(np.array_equal(z["FF"],z["F1"]),"repeat")
    if ref is not None:
        check(np.array_equal(z["F1"],ref["unit_bandM"][0]),"F replay")
    for t in (0,4000):
        a = np.array([[ba(kernel(models[s,t],i,test),i) for i in ids] for s in p.SEEDS])
        z[f"Z{t//1000}"] = a
        if ref is not None:
            check(np.array_equal(a,ref["unit_modelM"][int(t>0)]),"model replay")
    if ref is not None:
        print("unit blocks matched",flush=True)
    for t in (0,4000):
        z[f"H{t//1000}"] = np.array([[ba(mix(f,kernel(models[s,t],i,test)),i)
                                       for i,f in zip(ids,bank)] for s in p.SEEDS])
    return z


PAIRS = [("H4","F1"),("H4","F2"),("H4","H0"),("H0","F1"),("Z4","Z0")]


def sleep(root,out):
    w,fit = p.dataset(root,"sleep")
    m = json.loads((root/"p01/manifest.json").read_bytes())["sleep"]
    plans = {k:v for k,v in p.designs("sleep",fit).items() if not k.startswith("D")}
    f = root/"p01y/63ba3e9d413b01b912b035dccbb5b36f64adc724af0b7e76860f834f848c1a30.json"
    check(sha(f.read_bytes())==f.stem and json.loads(f.read_bytes())["sleep"]["inputs"]==m,"Y freeze")
    check(sha(w.tobytes())==m["x"] and sha(fit.tobytes())==m["fit"]
          and sha((root/"sleep/ledger.json").read_bytes())==m["ledger"],"data")
    for k,v in plans.items():
        check(sha(v.tobytes())==m["indices"][k] and
              np.array_equal(v,np.load(root/"p01/sleep-indices.npz")[k]),"ids")
    files = sorted((root/"x2").glob("sleep-[0-9]*.npz"))
    check(len(files)==12 and y.fingerprint(files)==y.DIG["sleep"],"features")
    path = root/"p01y/sleep-people.npz"
    freeze(out,[],plans,[m,y.DIG["sleep"],sha(path.read_bytes()),f.stem])
    models = {}
    for t in y.STEPS:
        for s in p.SEEDS:
            with np.load(root/f"x2/sleep-{s}-{t}-short.npz") as q:
                parts = y.torch.from_numpy(np.stack([q[f"P{i}"] for i in range(15)],1))
                mean = y.torch.cat([b.transpose(0,1).contiguous().mean(0) for b in parts.split(4)])
                check(np.array_equal(mean.numpy(),q["M"]),"M")
                models[s,t] = q["M"]
    features = np.stack([stats(row)[1] for row in w.reshape(-1,19,6000)])
    labels = np.tile(np.repeat([0,1],4),len(fit))
    rows = []
    with np.load(path) as ref:
        for b in ("16","4","64","all"):
            z = evaluate(features,labels,plans[b],~fit.repeat(8),16,4,models,ref if b=="16" else None)
            if b=="16":
                for name,key in [("F1","unit_bandM"),("Z4","unit_modelM")]:
                    import csv
                    with (p.HERE/"p01y_metrics.csv").open() as f:
                        row = next(r for r in csv.DictReader(f) if r["task"]=="sleep" and r["metric"]==key)
                    check(abs(float(row["end"])-z[name].mean())<1e-9,"published")
            rows.extend(table("sleep",b,z,PAIRS))
            np.savez(out/f"sleep-{b}.npz",**z)
    p.write(out/"ns01_sleep.csv",rows)


def run(fn):
    os.umask(0o077)
    start = time.monotonic()
    root,out = [Path(v).resolve() for v in sys.argv[1:]]
    check(out.is_relative_to(root) and not root.is_relative_to(p.HERE.parent),"private")
    out.mkdir(mode=0o700)
    fn(root,out)
    print("seconds",time.monotonic()-start)


if __name__=="__main__":
    run(sleep)
