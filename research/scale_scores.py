"""Paired frozen readout across visual and stage tasks. First encoder is control."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from research.eyes import encode,features
from research.transfer import EVAL,interval,scores


def evaluate(path,models):
    d = np.load(path)
    samples = d["x"]
    n,classes,reps,windows,channels,length = samples.shape
    if classes!=2 or channels!=19 or min(d["fit"].sum(),(~d["fit"]).sum())<2:
        raise ValueError("insufficient complete pairs")
    fit = d["fit"].repeat(classes*reps)
    ids = np.arange(n).repeat(classes*reps)
    labels = np.tile(np.repeat([0,1],reps),n)
    print(json.dumps(dict(fit=int(d["fit"].sum()),test=int((~d["fit"]).sum()),samples_per_class=reps)))
    for i in range(windows):
        x = samples[:,:,:,i].reshape(-1,19,length)
        ref = None
        for key in models+["bands_cov","raw"]:
            z = encode(x,key) if isinstance(key,Path) else dict(features(x))[key]
            result = {}
            for b in EVAL["labels_per_class"]:
                row = scores(z,labels,ids,fit,b)
                if row is None:
                    continue
                r = row["by_person"]
                result[str(b)] = float(r.mean())
                if b==16:
                    if ref is None:
                        ref = r
                    diff = interval((r-ref)[None],.95)
                    result["ci"] = diff["ci"].tolist()
                    result["delta"] = float(diff["mean"])
            print(json.dumps(dict(window=i,name=key.stem if isinstance(key,Path) else key,
                                  **result),allow_nan=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("models",nargs="+",type=Path)
    args = p.parse_args()
    os.umask(0o077)
    evaluate(args.dataset,args.models)
