"""Sequential single-device screening. Explicit resume rechecks every finished arm."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import torch
from research.bench import trace
from research.smoke import check_gpu, paired
from research.edf_pool import digest


def calibrate(rows):
    result = {}
    for arm in "CD":
        for i in range(0,len(rows),200):
            block = rows[i:i+20]
            if len(block)!=20:
                raise ValueError("incomplete calibration")
            ratios = [x[arm]["ratio"] for x in block]
            if not all(math.isfinite(v) and v>=0 for v in ratios):
                raise ValueError("invalid gradient ratio")
            if arm=="D" and not all(x[arm]["active"] for x in block):
                continue
            med = statistics.median(ratios)
            result[arm] = dict(start=i+1,median=med,weight=.05/med if med>1e-4 else None)
            break
        result.setdefault(arm,dict(weight=None))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    root = args.output.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("private output only")
    root.mkdir(exist_ok=args.resume)
    ref = json.loads(args.reference.read_text())
    manifest = json.loads(args.manifest.read_text())
    if (hashlib.sha256(args.manifest.read_bytes()).hexdigest()!=ref["cfg"]["train"] or
            digest(args.manifest.parent/"audit.jsonl")!=manifest["audit_sha256"]):
        raise ValueError("pool provenance changed")
    sha = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    locked = None
    for seed in (42,137,3072):
        for arm in ("ABCD" if seed==42 else "ACD"):
            weight = 0 if arm in "AB" else locked[arm]["weight"]
            if weight is None:
                print("skip inactive",seed,arm,flush=True)
                continue
            path = root/f"{seed}-{arm}"
            if not (path/"step-4000.pt").exists():
                if shutil.disk_usage(root).free < (20<<30):
                    raise OSError("storage headroom")
                check_gpu()
                cmd = [sys.executable,"-u","-m","research.train",str(args.manifest),str(path),
                       "--stage","screen100","--seed",str(seed),"--arm",arm,
                       "--weight",str(weight),"--batch","128","--device","cuda",
                       "--memory-fraction","0.42","--bf16","--mask-workers","8"]
                if arm=="A":
                    cmd.append("--calibrate")
                if path.exists():
                    if not args.resume or not (path/"last.pt").exists():
                        raise ValueError("inspect incomplete run before retry")
                    cmd.append("--resume")
                print(time.time(),"start",seed,arm,flush=True)
                with path.with_suffix(".log").open("a") as f:
                    subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
            cfg = json.loads((path/"config.json").read_text())
            c = cfg["cfg"]
            if (c["git"],c["train"],c["seed"],c["arm"],c["weight"])!=(sha,ref["cfg"]["train"],seed,arm,weight):
                raise ValueError("contract mismatch")
            r = trace(path)
            if len(r)!=4000 or not all(x["step"]==i and math.isfinite(x["loss"]+x["grad"])
                                        for i,x in enumerate(r,1)):
                raise ValueError("failed run")
            if arm=="A":
                baseline,init = r,cfg["init"]
                if seed==42:
                    locked = calibrate(r)
                    lockpath = root/"weights.json"
                    if lockpath.exists() and json.loads(lockpath.read_text())!=locked:
                        raise ValueError("calibration changed")
                    lockpath.write_text(json.dumps(locked))
                    print("calibration",locked,flush=True)
            else:
                paired(baseline,r)
                if cfg["init"]!=init:
                    raise ValueError("initialization mismatch")
            state = torch.load(path/"step-4000.pt",map_location="cpu",weights_only=False)
            if state["step"]!=4000 or state["cfg"]["git"]!=sha:
                raise ValueError("checkpoint")
            export = root/"encoders"
            export.mkdir(exist_ok=True)
            torch.save({k:v for k,v in state["model"].items() if k.startswith("context_encoder.")},
                       export/(path.name+".pt"))
            del state
            print(time.time(),"verified",seed,arm,flush=True)
    print("complete",flush=True)


if __name__=="__main__":
    main()
