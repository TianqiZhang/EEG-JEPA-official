"""X1 scoring from a specific frozen admission ledger."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from research.p01x_lemon import eligible, eyes
from research.p01x import check, freeze, p, probe, sha, stack, students


def score(root, digest):
    out = root/"x1"
    raw = (out/f"{digest}.json").read_bytes()
    check(sha(raw)==digest,"ledger")
    doc = json.loads(raw)
    kept = [l for l in doc["logs"] if l["selected"]]
    fit = np.array([l["fit"] for l in kept],bool)
    check(eligible(fit),"below gate")
    closed = np.array([l["selected"]%2==1 for l in kept])
    ids = {k:np.array(v) for k,v in doc["indices"].items()}
    with np.load(out/"pairs.npz") as data:
        x = data["x"]
        check(np.array_equal(data["fit"],fit) and np.array_equal(data["closed"],closed)
              and all(np.array_equal(v,data[k]) for k,v in ids.items()),"index")
    check(x.shape==(2*len(kept),19,6000) and x.dtype==np.float32,"pairs")
    for l,windows in zip(kept,x.reshape(-1,2,19,6000),strict=True):
        i = l["selected"]
        for j,w in zip((i+i%2,i+1-i%2),windows):
            b = l["blocks"][str(j)]
            check(b["digest"]==sha(w.tobytes()) and b["status"]=="pass","binding")
    freeze(root,"x1",dict(ledger=digest,x=sha(x.tobytes())))
    cache = {}
    for key,net in students(root,out):
        features = p.extract(net,x,True)
        cache[key] = {k:probe(features["mean"],fit,1,v) for k,v in ids.items()}
        cache[key]["std"] = probe(features["std"],fit,1,ids["16"])
        cache[key]["norm"] = probe(features["mean"],fit,1,ids["16"],normalized=True)
        print(key,time.ctime(),flush=True)
    scores = stack(cache)
    mean = scores["16"]
    rows = [p.comparison("A" if k=="16" else "B","lemon",k,"mean",*scores[k]) for k in ids]
    rows.extend([p.comparison("C","lemon","16","std",*scores["std"]),
                 p.comparison("C","lemon","16","U",*(scores["std"]-mean))])
    for direction,label in [(True,"closed_first"),(False,"open_first")]:
        mask = closed[~fit]==direction
        if mask.sum()>=2:
            rows.append(p.comparison("direction","lemon","16",label,*mean[...,mask]))
        else:
            print("insufficient subgroup",label,mask.sum())
    both = dict(eyes.features(x))["bands_cov"]
    for norm in (False,True):
        for name,v in [("bands",both[:,:95]),("cov",both[:,95:]),("both",both)]:
            baseline = probe(v,fit,1,ids["16"],normalized=norm)
            table = "unit" if norm else "original"
            scores[table+"_"+name] = baseline
            model = scores["norm" if norm else "16"][1]
            rows.append(p.comparison(table,"lemon","16",name,
                                     np.broadcast_to(baseline,model.shape),model))
    np.savez(out/"paired.npz",**scores)
    p.write(out/"x1.csv",rows)


if __name__=="__main__":
    os.umask(0o077)
    start = time.monotonic()
    score(Path(sys.argv[1]).resolve(),sys.argv[2])
    print("seconds",time.monotonic()-start)
