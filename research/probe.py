"""Exploratory whole-window probes. Never use these tiny splits for selection."""
import sys
from pathlib import Path
import numpy as np
import torch
from research.train import EEGJEPA
from research.transfer import ridge


def targets(x):
    y = x.reshape(len(x),19,-1).astype("f8")
    f = np.fft.rfftfreq(y.shape[-1],1/200)
    power = np.abs(np.fft.rfft(y))**2
    band = (f>=1)&(f<=40)
    p = power[:,:,band]
    p = p/p.sum(-1,keepdims=True)
    d = np.diff(y)
    mob = d.std(-1)/y.std(-1)
    return dict(rms=np.sqrt(np.mean(y*y,-1)), amplitude=np.ptp(y,axis=-1),
                length=np.abs(d).mean(-1), mobility=mob,
                complexity=np.diff(d).std(-1)/d.std(-1)/mob,
                peak=f[band][p.argmax(-1)], entropy=-(p*np.log(p+1e-30)).sum(-1),
                alpha=np.log(power[:,:,(f>=8)&(f<13)].mean(-1)+1e-30),
                change=np.log(y[:,:,3000:].var(-1)/y[:,:,:3000].var(-1)))


@torch.no_grad()
def main(root):
    x = np.load(root/"pilot2/pilot.npy")
    labels = targets(x)
    model = EEGJEPA().eval()
    for run in ("init","base1","b","c"):
        state = torch.load(root/("base1/init.pt" if run=="init" else run+"/last.pt"),
                           map_location="cpu", weights_only=False)
        model.load_state_dict(state if run=="init" else state["model"])
        vectors = []
        for batch in torch.tensor(x).split(4):
            vectors.append(torch.stack([h.mean(1) for h in model.context_encoder(batch/100)]))
        for layer, feats in zip((3,6,9,12), torch.cat(vectors,1).double().numpy()):
            results = {}
            for key,y in labels.items():
                y = y.mean(1,keepdims=True)
                pred = ridge(feats[:16],feats[16:],y[:16])
                results[key] = round(float(1-((pred-y[16:])**2).sum() /
                                           ((y[16:]-y[16:].mean())**2).sum()),4)
            print(run,layer,results,flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
