from pathlib import Path
import json,sys
import numpy as np
import torch
from research import p01 as p
from guard_data import digest
from cache import sha

ROOT=Path('review')
def data(task):
    if task in ('eyes','sleep'):
        x,fit=p.dataset(Path('..'),task)
        m=json.loads(Path('../p01/manifest.json').read_text())[task]
        assert digest(x.tobytes())==m['x'] and digest(fit.tobytes())==m['fit']
    else:
        z=np.load(ROOT/(task+'.npz'))
        x,fit=z['x'],z['fit']
        assert fit.sum()>=16 and (~fit).sum()>=5
    return x.reshape(-1,19,30,200),fit

def weights(s,a):
    if a=='init':
        w=Path(f'full/{s}-A-0.pt')
    else:
        w=Path(f'exports/{s}-{a}-4000.pt')
    assert sha(w)==json.loads(w.with_suffix('.json').read_text())['output']
    h=torch.load(w,map_location='cpu',weights_only=True)
    if a=='init':
        h={k[16:]:v for k,v in h.items() if k.startswith('context_encoder.')}
    return h,sha(w)

@torch.no_grad()
def run(task,arms):
    x,fit=data(task)
    h=digest(x.tobytes())
    model=p.EEGJEPA().context_encoder.eval()
    for s in p.SEEDS:
        for arm in arms:
            w,d=weights(s,arm)
            model.load_state_dict(w)
            f=ROOT/f'{task}-{s}-{arm}.npz'
            key=h+d+sha(__file__)
            if f.exists() and np.load(f)['key']==key: continue
            z=[]
            for b in torch.from_numpy(x).split(4):
                v=model(b/100)
                z.append(v[-1].mean(1).numpy())
            tmp=f.with_suffix('.part.npz')
            np.savez(tmp,key=key,z=np.concatenate(z))
            tmp.replace(f)
            print(f,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    for task in sys.argv[1:]:
        run(task,['G','Ahost','Q','init'])
