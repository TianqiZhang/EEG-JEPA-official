"""Held-out engineering diagnostics. No downstream labels."""
import json
from pathlib import Path
import sys
import torch
import numpy as np
from research.train import EEGJEPA, NMETTargetSupportCollator, MASK, indices_to_binary_mask
from research.objectives import supply


def spectrum(x):
    x = x.double()
    y = x - x.mean(0)
    fraction = float(y.square().sum()/x.square().sum().clamp_min(1e-300))
    if fraction <= 1e-12:
        return dict(degenerate=True, rank=0., normalized=0., centered=fraction)
    s = torch.linalg.eigvalsh(y@y.T if len(y)<y.size(1) else y.T@y).clamp_min(0).flip(0)
    p = s/s.sum()
    rank = (-torch.special.xlogy(p,p).sum()).exp()
    unit = torch.nn.functional.normalize(x)
    cosine = (unit.sum(0).square().sum()-unit.square().sum())/(len(x)*(len(x)-1))
    return dict(degenerate=False, rank=float(rank), normalized=float(rank/min(len(x)-1,x.size(1))),
                participation=float(1/p.square().sum()), top1=float(p[0]), top10=float(p[:10].sum()),
                centered=float(y.square().sum()/x.square().sum()), cosine=float(cosine))


def cka(x,y):
    x, y = x-x.mean(0), y-y.mean(0)
    denom = (x.T@x).norm()*(y.T@y).norm()
    return float((x.T@y).square().sum()/denom) if denom else None


def controls(x):
    yield "real", x
    yield "zero", torch.zeros_like(x)
    noise = torch.randn_like(x)
    yield "noise", noise*(x.norm(dim=-1,keepdim=True)/noise.norm(dim=-1,keepdim=True))
    yield "samples", x[...,torch.randperm(200)]
    xf = torch.fft.rfft(x.flatten(2))
    phase = torch.rand_like(xf.real)*(2*torch.pi)
    phase[...,0] = phase[...,-1] = 0
    yield "phase", torch.fft.irfft(xf*torch.exp(1j*phase)).reshape_as(x)
    yield "channels", x[:,torch.randperm(19)]
    yield "blocks", x[:,:,torch.randperm(30)]


@torch.no_grad()
def evaluate(model, x):
    torch.manual_seed(704)
    _, c, t = NMETTargetSupportCollator(**MASK)([x[0]])
    c, t = c[0].expand(len(x),-1), t[0].expand(len(x),-1)
    mask = indices_to_binary_mask(t,*x.shape[:3])
    results = {}
    for name, u in controls(x):
        outputs,h,student = model(u,c,t,mask,research_features=True)
        ctx,tgt,teacher,_ = outputs
        z = ctx[-1]
        layers = model.context_encoder(u)
        features = dict(H=h,Z=z,patch=model.context_encoder.patch_embedding(u,None).flatten(1,2))
        for prefix, values in zip(("deploy","masked","teacher_ctx","pred_ctx","pred_tgt"),
                                  (layers,student,teacher,ctx,tgt)):
            features.update({prefix+str(i):v for i,v in zip((3,6,9,12),values)})
        if name == "real":
            ref = features
        row = {}
        for key,v in features.items():
            flat = v.flatten(0,1)
            target = ref[key].flatten(0,1)
            row[key] = dict(all=spectrum(flat), fixed=spectrum(v[:,0]),
                            distance=float((target-flat).norm()/target.norm()),cka=cka(flat,target))
        a,b = h.flatten(0,1),z.flatten(0,1)
        row["paired"] = supply(a,b)[1]
        row["shuffled"] = supply(a,b[torch.randperm(len(b))])[1]
        row["hz_cka"] = cka(a,b)
        grid = layers[-1].reshape(len(u),19,30,-1)
        row["spatial"] = spectrum(grid[0,:,0])
        row["temporal"] = spectrum(grid[0,0])
        results[name] = row
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    x = torch.tensor(np.load(root/"pilot2/pilot.npy")[16:])/100
    model = EEGJEPA().eval()
    for run in ("init","base1","b","c"):
        state = torch.load(root/("base1/init.pt" if run=="init" else run+"/last.pt"),
                           map_location="cpu", weights_only=False)
        model.load_state_dict(state if run=="init" else state["model"])
        result = evaluate(model,x)
        (root/(run+".json")).write_text(json.dumps(result, allow_nan=False))
        for name in ("real","zero"):
            r = result[name]
            print(run,name,r["deploy12"]["all"]["rank"],r["deploy12"]["fixed"]["rank"],
                  r["paired"]["transfer"],r["shuffled"]["transfer"],flush=True)
