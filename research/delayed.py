"""Matched continuation with a common teacher, optimizer history and input stream."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from research.train import EEGJEPA, Pool, fingerprint, mask_stream, update

WEIGHTS = {"A":0., "C":.05/.6423418521881104, "D":.05/6.7191643714904785}


def branches(state,device):
    result = {}
    for name in WEIGHTS:
        model = EEGJEPA().to(device).train()
        model.load_state_dict(state["model"])
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],weight_decay=.05)
        opt.load_state_dict(copy.deepcopy(state["optimizer"]))
        result[name] = model,opt
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("private output required")
    out.mkdir(exist_ok=args.resume)
    torch.cuda.set_per_process_memory_fraction(.42)
    pool = Pool(args.manifest,100)
    state = torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    cfg = state["cfg"]
    if (cfg["train"],cfg["seed"],cfg["arm"],cfg["batch"],state["step"])!=(pool.digest,7,"A",128,2000):
        raise ValueError("wrong parent")
    contract = dict(parent=cfg["git"],train=pool.digest,weights=WEIGHTS,
                    init=fingerprint(*state["model"].values()),torch=str(torch.__version__),
                    git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    models = branches(state,"cuda")
    del state
    cursor = 0
    log = out/"trace.jsonl"
    if args.resume:
        saved = torch.load(out/"step-100.pt",map_location="cpu",weights_only=False)
        if saved["contract"]!=contract or (out/"step-300.pt").exists():
            raise ValueError("cannot resume")
        cursor = saved["cursor"]
        for name,(model,opt) in models.items():
            model.load_state_dict(saved[name]["model"])
            opt.load_state_dict(saved[name]["optimizer"])
        random.setstate(saved["python"])
        np.random.set_state(saved["numpy"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda"])
        log.rename(out/f"interrupted-{time.time_ns()}.jsonl")
        log.write_text(saved["trace"])
        del saved
    else:
        (out/"contract.json").write_text(json.dumps(contract))
    with log.open("a") as f:
        for index,c,t in mask_stream(7,128,2040+cursor,2340,8):
            step = index-2040
            stream = 7*10**7+index*10
            ix,x = pool.sample(stream,128)
            row = dict(step=step,batch=fingerprint(ix,c,t),samples=ix.tolist(),targets=t.numel())
            x,c,t = x.cuda()/100,c.cuda(),t.cuda()
            names = list(models)
            shift = (step-1)%3
            for name in names[shift:]+names[:shift]:
                model,opt = models[name]
                torch.cuda.synchronize()
                start = time.perf_counter()
                weight = WEIGHTS[name]*min(step/30,1.)
                metrics = update(model,opt,x,c,t,dict(lr=1e-5,ctx=.5,ema=1.,reg=1.),
                                 name,weight,stream+2,bf16=True)
                torch.cuda.synchronize()
                row[name] = dict(**metrics,weight=weight,seconds=time.perf_counter()-start)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if step%25==0:
                print(step,torch.cuda.max_memory_allocated(),flush=True)
            if step in (100,300):
                data = {k:dict(model=m.state_dict(),optimizer=o.state_dict()) for k,(m,o) in models.items()}
                data.update(contract=contract,cursor=step,trace=log.read_text(),rng=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
                torch.save(data,out/"next.pt")
                (out/"next.pt").replace(out/f"step-{step}.pt")
    (out/"encoders").mkdir()
    for name,(m,_) in models.items():
        torch.save({"context_encoder."+k:v.cpu() for k,v in m.context_encoder.state_dict().items()},
                   out/"encoders"/(name+".pt"))
    print("complete",flush=True)


if __name__=="__main__":
    main()
