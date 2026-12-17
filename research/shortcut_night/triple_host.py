"""Independent-template check on the continuation host."""
from pathlib import Path
import torch,sys,time,json
import numpy as np
from standby import inputs,state
from night import EEGJEPA,sha
from diagnose import finish
from triple import probe

@torch.no_grad()
def run(keys):
    pack,pool = inputs()
    x = torch.from_numpy(np.array(pool.data)).cuda()/100
    net = EEGJEPA().cuda().eval()
    out = Path('triple')
    out.mkdir(exist_ok=True)
    for key in keys:
        start = time.time()
        h,digest = state(key)
        net.load_state_dict(h)
        dest = out/f'{key}.npz'
        meta = dict(code=sha(__file__),module=sha('triple.py'),weights=digest,panel=sha('panel.pt'),
                    runtime=str(torch.__version__))
        if dest.exists() and dest.with_suffix('.json').exists():
            old = json.loads(dest.with_suffix('.json').read_text())
            if all(old[k]==v for k,v in meta.items()) and sha(dest)==old['output']:
                continue
        z = probe(net,x,pack)
        finish(dest,z,dict(**meta,seconds=time.time()-start))
        print(key,time.time()-start,flush=True)

if __name__=='__main__':
    run(sys.argv[1:])
