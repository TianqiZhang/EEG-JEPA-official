"""Paired joint vs separate half-window regression, SIGNAL.md."""
from pathlib import Path
import sys
import numpy as np
import torch

from research.train import EEGJEPA
from research.transfer import EVAL,ridge
from research.probe import targets


def compare(y,joint,separate,reps):
    def sums(x):
        return x.reshape(-1,reps,x.shape[1]).sum(1)
    n = len(y)//reps
    rng = np.random.default_rng(EVAL["bootstrap_seed"])
    w = np.stack([np.bincount(rng.choice(n,n),minlength=n)
                  for _ in range(EVAL["bootstrap_repeats"])])
    w = np.vstack([np.ones(n),w])
    ss = w@sums(y*y)-(w@sums(y))**2/(n*reps)
    if not (ss>0).all():
        raise ValueError("zero variance")
    a,b = [(1-w@sums((x-y)**2)/ss).mean(1) for x in (joint,separate)]
    delta = a-b
    return a[0],b[0],delta[0],*np.quantile(delta[1:],[.025,.975])


@torch.no_grad()
def encode(net,x,joint):
    out = []
    for b in torch.from_numpy(x).split(4):
        b = b.reshape(-1,19,30,200)/100
        if joint:
            z = net(b)[-1].reshape(len(b),19,30,200)
            a,c = [v.mean((1,2)) for v in z.chunk(2,2)]
        else:
            a,c = [net(v.contiguous())[-1].mean(1) for v in b.chunk(2,2)]
        out.append(c-a)
    return torch.cat(out).double().numpy()


def main(root):
    net = EEGJEPA().eval().context_encoder
    for task in ("eyes","sleep"):
        with np.load(root/task/"pairs.npz") as data:
            x = data["x"].reshape(-1,19,6000)
            fit = data["fit"]
        reps = len(x)//len(fit)
        fit = fit.repeat(reps)
        y = targets(x)["change"]
        for arm,path in (("init","eval2000/init.pt"),("A","delayed300/A.pt")):
            state = torch.load(root/path,map_location="cpu",weights_only=True)
            net.load_state_dict({k.removeprefix("context_encoder."):v for k,v in state.items()})
            pred = []
            for joint in (True,False):
                feats = encode(net,x,joint)
                pred.append(ridge(feats[fit],feats[~fit],y[fit]))
            print(task,arm,*compare(y[~fit],*pred,reps),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
