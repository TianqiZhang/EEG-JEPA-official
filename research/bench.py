"""R01 single-GPU feasibility checks and matched baseline throughput."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def trace(path):
    return [json.loads(line) for line in (path/"trace.jsonl").read_text().splitlines()]


def verify(a,b):
    x,y = trace(a),trace(b)
    if len(x)!=20 or len(y)!=20:
        raise ValueError("incomplete replay")
    for p,q in zip(x,y):
        for key in ("step","samples","batch","lr","ctx","reg","ema","targets"):
            if p[key]!=q[key]:
                raise ValueError("replay mismatch "+key)
    diff = max(abs(p["loss"]-q["loss"]) for p,q in zip(x,y))
    c,d = [torch.load(path/"last.pt",map_location="cpu",weights_only=False) for path in (a,b)]
    delta = max(float((v-d["model"][k]).abs().max()) for k,v in c["model"].items())
    print("replay",dict(max_loss=diff,max_parameter=delta),flush=True)
    if diff>1e-6 or delta>1e-6:
        raise ValueError("FP32 replay tolerance exceeded")
    for key in ("rng","cuda"):
        if not torch.equal(c[key],d[key]):
            raise ValueError("RNG mismatch "+key)
    torch.testing.assert_close(c["optimizer"]["state"],d["optimizer"]["state"],rtol=0,atol=1e-6)


def summary(path):
    rows = trace(path)
    if len(rows)!=520:
        raise ValueError("incomplete benchmark")
    steps = rows[20:]
    sec = [r["seconds"] for r in steps]
    return dict(batch=len(rows[0]["samples"]),windows_per_second=sum(len(r["samples"]) for r in steps)/sum(sec),
                seconds=sum(sec),p50=np.median(sec),p95=np.percentile(sec,95),
                peak_GiB=max(r["peak"] for r in rows)/2**30,
                io_mean=np.mean([r["io"] for r in steps]),loss=rows[-1]["loss"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    root = args.output.resolve()
    root.mkdir()
    def train(name,batch,*flags,pilot=False):
        out = root/name
        cmd = [sys.executable,"-m","research.train",
               str(root/"pilot.npy" if pilot else args.manifest),str(out),
               "--device","cuda","--batch",str(batch),"--memory-fraction","0.48"]
        if not pilot:
            cmd += ["--stage","benchmark","--bf16"]
        with (root/(name+".log")).open("a") as log:
            subprocess.run(cmd+list(flags),check=True,stdout=log,stderr=subprocess.STDOUT)
        row = trace(out)[-1]
        print(name,row["step"],row["loss"],row["peak"]/2**30,flush=True)
        return out
    from research.pool import Pool
    pool = Pool(args.manifest,100)
    np.save(root/"pilot.npy",pool.sample(7,24)[1].numpy())
    a = train("direct",2,pilot=True)
    b = train("replay",2,"--until","10",pilot=True)
    train("replay",2,"--resume",pilot=True)
    verify(a,b)
    for batch in (128,64,256):
        name = "probe"+str(batch)
        try:
            train(name,batch,"--until","3","--calibrate")
        except subprocess.CalledProcessError:
            if "out of memory" not in (root/(name+".log")).read_text().lower():
                raise
            print(name,"OOM within allocation cap",flush=True)
    # Prefer 128 if feasible. Keep headroom for later interventions.
    batch = next(b for b in (128,64) if (root/f"probe{b}"/"step-3.pt").exists())
    path = train("baseline",batch)
    print(json.dumps(summary(path)),flush=True)


if __name__=="__main__":
    main()
