"""Fresh training draws at fixed A2000. No parameter update or downstream labels."""
import json
import math
from pathlib import Path
import statistics
import sys
import torch

from research.train import (EEGJEPA, Pool, indices_to_binary_mask, mask_stream,
                            compute_structured_latent_loss, PLAN)
from research.objectives import paired, supply, vc


def measure(h,z,base,seed):
    valid = torch.ones(h.shape[:2],dtype=torch.bool,device=h.device)
    x,y = paired(h.float(),z.float(),valid,seed)
    d,metrics = supply(x,y)
    gen = torch.Generator(device=h.device).manual_seed(seed+1)
    order = torch.randperm(len(y),device=h.device,generator=gen)
    _,null = supply(x.detach(),y[order])
    metrics["shuffled_transfer"] = null["transfer"]
    grad = torch.autograd.grad(base,h)[0].float().flatten()
    norm = grad.norm()
    if not torch.isfinite(norm) or norm<=0:
        raise ValueError("invalid reference gradient")
    for arm,term in [("C",vc(x)),("D",d)]:
        g = torch.autograd.grad(term,h,retain_graph=arm=="C")[0].float().flatten()
        metrics[arm] = (g.norm()/norm).item()
        metrics[arm+"_cos"] = torch.nn.functional.cosine_similarity(g,grad,dim=0).item()
    return metrics


def main(manifest,checkpoint):
    torch.cuda.set_per_process_memory_fraction(.35)
    pool = Pool(manifest,100)
    state = torch.load(checkpoint,map_location="cpu",weights_only=False)
    if state["cfg"]["train"]!=pool.digest or state["cfg"]["arm"]!="A" or state["step"]!=2000:
        raise ValueError("expected A2000")
    net = EEGJEPA()
    net.load_state_dict(state["model"])
    net.cuda().train()
    del state
    rows = []
    for index,c,t in mask_stream(7,128,2020,2040,6):
        seed = 7*10**7+10*index
        _,x = pool.sample(seed,128)
        x,c,t = x.cuda()/100,c.cuda(),t.cuda()
        mask = indices_to_binary_mask(t,*x.shape[:3])
        torch.manual_seed(seed+2)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out,h,_ = net(x,c,t,mask,research_features=True)
        outputs = [[v.float() for v in group] for group in out]
        torch.manual_seed(seed+3)
        reg = PLAN["predictor_vcreg"]
        base = compute_structured_latent_loss(*outputs,c,t,30,.5,lambda_var=reg["variance"],
                                              lambda_cov=reg["covariance"])[0]
        row = measure(h,outputs[0][-1],base,seed+4)
        if not all(math.isfinite(v) for v in row.values()):
            raise ArithmeticError("nonfinite")
        print(json.dumps(dict(draw=index,**row)),flush=True)
        rows.append(row)
        del out,h,outputs,base,_
    print(json.dumps(dict(medians={k:statistics.median(r[k] for r in rows) for k in rows[0]},
                          active=sum(r["active"] for r in rows),
                          above_null=sum(r["transfer"]>r["shuffled_transfer"] for r in rows))))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
