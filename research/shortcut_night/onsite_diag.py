"""Aggregate mechanism diagnostics inside the computation host, with no weight export."""
from pathlib import Path
import sys,json
import numpy as np
from summarize import diagnostics,probes,panels,save,sha

def run(root,out):
    import torch
    panel = torch.load(root/'panel.pt',map_location='cpu',weights_only=False)
    who = panel['who'][panel['ids']]
    assert len(who)==1024 and len(np.unique(who))==479
    np.savez(root/'population.npz',who=who)
    out.mkdir(exist_ok=True)
    rows = []
    for mode in ('main','geo1','spectral','probe','aligned','triple'):
        for s,a,t,path in panels(root,mode):
            d = json.loads(path.with_suffix('.json').read_text())
            assert sha(path)==d['output'] and d['panel']==sha(root/'panel.pt')
            rows.append(dict(seed=s,arm=a,step=t,unit=mode,status='verified',elapsed_s=d['seconds']))
        if mode in ('probe','triple'):
            probes(root,out,'train',mode)
        else:
            diagnostics(root,out,'train',mode)
    save(out,'diagnosed',rows)

if __name__=='__main__':
    run(Path('.'),Path(sys.argv[1]))
