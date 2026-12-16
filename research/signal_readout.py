"""Paired transfer of signal descriptors on 30 s development windows."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

from research.probe import targets
from research.readout import read
from research.train import EEGJEPA
from research.transfer import ridge


def entropy(wave):
    y = wave.reshape(-1,4).mean(1,dtype="f8")
    series = np.lib.stride_tricks.sliding_window_view(y,3)
    counts = []
    for m in (2,3):
        tree = cKDTree(series[:,:m])
        pairs = (tree.count_neighbors(tree,.2*y.std(),p=np.inf)-len(series))//2
        counts.append(pairs)
    return np.log((counts[0]+1)/(counts[1]+1))


def descriptors(x):
    output = targets(x)
    output["sampen"] = np.array([[entropy(w) for w in row] for row in x])
    i,j = np.triu_indices(19,1)
    output["cov"] = np.stack([np.cov(row)[i,j] for row in x])
    return output


def probe(x,fit,y):
    x = x.astype("f8")
    pred = ridge(x[fit],x[~fit],y[fit])
    ss = ((y[~fit]-y[~fit].mean(0))**2).sum(0)
    if not (ss>0).all() or not np.isfinite(pred).all():
        raise ValueError("invalid regression")
    return (1-((y[~fit]-pred)**2).sum(0)/ss).mean()


def main(root):
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["task","encoder","feature","target","r2"])
    net = EEGJEPA().eval().context_encoder
    for task in ("eyes","sleep"):
        with np.load(root/task/"pairs.npz") as data:
            x = data["x"].reshape(-1,19,6000)
            fit = data["fit"]
        fit = fit.repeat(len(x)//len(fit))
        desc = descriptors(x)
        for arm in ("init","A","C","D"):
            path = "eval2000/init.pt" if arm=="init" else f"delayed300/{arm}.pt"
            weights = torch.load(root/path,map_location="cpu",weights_only=True)
            net.load_state_dict({k.removeprefix("context_encoder."):v for k,v in weights.items()})
            values = read(net,x)
            for feature in ("3_mean","3_time","12_mean","12_time"):
                for target,y in desc.items():
                    writer.writerow([task,arm,feature,target,f"{probe(values[feature],fit,y):.6f}"])
            sys.stdout.flush()


if __name__=="__main__":
    main(Path(sys.argv[1]))
