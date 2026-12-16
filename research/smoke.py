"""Run the 100 h stability cohort sequentially after R01 validation."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from research.bench import trace, summary
from research.train import PLAN


def weights(rows):
    out = {}
    for arm in ("C","D"):
        ratios = [r[arm]["ratio"] for r in rows]
        if len(rows)!=20 or not all(math.isfinite(v) and v>=0 for v in ratios):
            raise ValueError("invalid calibration")
        median = statistics.median(ratios)
        out[arm] = dict(positive=sum(v>0 for v in ratios),median=median,
                        weight=PLAN["extra"]["initial_gradient_ratio"]/median
                        if median>1e-4 else None)
    return out


def check_gpu():
    idx = os.environ["CUDA_VISIBLE_DEVICES"]
    if not idx.isdigit():
        raise ValueError("one device per run")
    for attempt in range(20):
        raw = subprocess.check_output(["nvidia-smi","-i",idx,
            "--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
        free,util = map(int,raw.strip().split(","))
        if free>=60000 and util<=5:
            return
        time.sleep(30)
    raise RuntimeError("GPU busy")


def paired(a,b):
    for r,s in zip(a,b,strict=True):
        if any(r[k]!=s[k] for k in ("batch","samples","lr","ema","ctx","reg","step","targets")):
            raise ValueError("pairing failure")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("benchmark",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    os.umask(0o077)
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    out = args.out.resolve()
    out.mkdir()
    bench = args.benchmark
    reference = json.loads((bench/"config.json").read_text())
    batch = reference["cfg"]["batch"]
    print("R01",summary(bench),flush=True)
    def run(arm, *flags):
        check_gpu()
        cmd = [sys.executable,"-m","research.train",str(args.manifest),str(out/arm),
               "--device","cuda","--memory-fraction","0.48","--bf16",
               "--stage","smoke","--arm",arm,"--batch",str(batch),
               "--mask-workers","8",*flags]
        print(time.time(),arm,flags,flush=True)
        with (out/(arm+".log")).open("a") as f:
            subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
        config = json.loads((out/arm/"config.json").read_text())
        if config["init"]!=reference["init"] or config["cfg"]["train"]!=reference["cfg"]["train"]:
            raise ValueError("initialization or data mismatch")
        return trace(out/arm)

    # Separate calibration run, same A stream. All throughput runs omit this work.
    cal = run("A","--calibrate","--until","20")
    if any(x["batch"]!=y["batch"] for x,y in zip(cal,trace(bench)[:20],strict=True)):
        raise ValueError("serial mismatch")
    weights_by_arm = weights(cal)
    print("calibration",weights_by_arm,flush=True)
    (out/"weights.json").write_text(json.dumps(weights_by_arm))
    (out/"A").rename(out/"calibration")
    (out/"A.log").rename(out/"calibration.log")
    a = run("A")
    paired(a[:20],cal)
    if len(a)!=2000 or any(x["batch"]!=y["batch"] for x,y in zip(a[:520],trace(bench),strict=True)):
        raise ValueError("serial stream mismatch")
    for arm in "BCD":
        weight = 0 if arm=="B" else weights_by_arm[arm]["weight"]
        if weight is None:
            print("no effective intervention",arm,flush=True)
            continue
        other = run(arm,"--weight",str(weight))
        paired(a,other)
    print("complete",time.time(),flush=True)


if __name__=="__main__":
    main()
