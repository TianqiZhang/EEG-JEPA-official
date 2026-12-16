"""Equal-width pooled feature checks, conditional on the development splits."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from research.train import EEGJEPA
from research.eyes import score
from research.transfer import interval, scores


def pools(x):
    z = x.reshape(len(x),19,-1,200)
    t = z.size(2)
    out = dict(mean=z.mean((1,2)),std=z.std((1,2),unbiased=False),
               sides=(z[:,:16:2]-z[:,1:16:2]).mean((1,2)))
    if t>=2:
        out["time"] = z[:,:,-(t//2):].mean((1,2))-z[:,:,:t//2].mean((1,2))
    return out


@torch.no_grad()
def read(net,x):
    values = defaultdict(list)
    patch = []
    handle = net.patch_embedding.register_forward_hook(lambda m,i,o: patch.append(o))
    try:
        for batch in torch.from_numpy(x).split(4):
            layers = net(batch.reshape(len(batch),19,-1,200)/100)
            for depth,layer in zip([0,3,6,9,12],[patch.pop()]+layers,strict=True):
                for head,feat in pools(layer).items():
                    values[f"{depth}_{head}"].append(feat)
    finally:
        handle.remove()
    return {k:torch.cat(v).numpy() for k,v in values.items()}


def classify(task,x,fit,net):
    result = {}
    n,_,reps,_,length = x.shape
    labels = np.tile(np.repeat([0,1],reps),n)
    ids = np.arange(n).repeat(2*reps)
    for key,z in read(net,x.reshape(-1,19,length)).items():
        if task=="eyes":
            result[key] = score(z,fit)["16"]
        else:
            result[key] = scores(z,labels,ids,fit.repeat(2*reps),16)["by_person"]
    return result


def main(root):
    models = []
    for path in ["eval2000/init.pt","delayed300/A.pt"]:
        net = EEGJEPA().eval().context_encoder
        state = torch.load(root/path,map_location="cpu",weights_only=True)
        net.load_state_dict({k.removeprefix("context_encoder."):v for k,v in state.items()})
        models.append(net)
    for task in ["mi","erp","eyes","sleep"]:
        d = np.load(root/task/("mi.npz" if task=="mi" else "pairs.npz"))
        x,fit = d["x"],d["fit"]
        if task=="eyes":
            x = x[:,:,None,None]
        for i in range(x.shape[3]):
            label = task if i==x.shape[3]-1 else task+"_pre"
            init,a = [classify(task,x[:,:,:,i],fit,net) for net in models]
            np.savez(root/(label+"-pooled.npz"),**{"init"+k:v for k,v in init.items()},**a)
            for key in a:
                ref = key.split("_")[0]+"_mean"
                gap = (a[key]-a[ref])-(init[key]-init[ref])
                print(json.dumps(dict(task=label,feature=key,random=float(init[key].mean()),
                      trained=float(a[key].mean()),delta=float(gap.mean()),
                      ci=interval(gap[None],.95)["ci"].tolist() if key!=ref else None)),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    main(Path(sys.argv[1]))
