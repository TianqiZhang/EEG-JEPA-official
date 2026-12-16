"""Recompute masks without touching models or signal arrays."""
import argparse
import json
from pathlib import Path
import time
import torch
from research.train import mask_stream, fingerprint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--steps",type=int,default=100)
    args = p.parse_args()
    cfg = json.loads((args.run/"config.json").read_text())["cfg"]
    t = time.perf_counter()
    stream = mask_stream(cfg["seed"],cfg["batch"],0,args.steps,args.workers)
    elapsed = []
    for step,ctx,tgt in stream:
        elapsed.append(time.perf_counter()-t)
        while True:
            rows = (args.run/"trace.jsonl").read_text().splitlines()
            if len(rows)>=step:
                break
            if time.perf_counter()-t>1800:
                raise TimeoutError("serial run")
            time.sleep(2)
        row = json.loads(rows[step-1])
        if row["step"]!=step or row["batch"]!=fingerprint(torch.tensor(row["samples"]),ctx,tgt):
            raise ValueError(f"mismatch at {step}")
        if step%10==0:
            print("matched",step,flush=True)


if __name__=="__main__":
    main()
