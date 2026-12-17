"""Frozen reference check for evaluating residual-target predictors in compatible coordinates."""
import time,sys,json
from pathlib import Path
import torch
import numpy as np
from diagnose import full_teacher, templates, gather, predict, loss, cos, store, finish
from night import EEGJEPA,sha

def coordinates(arm,p,y,add,ratio):
    if arm in ('RMS','Fixed'):
        p = p*ratio
    elif arm not in ('R','RQ','RG'):
        assert arm in ('A','Ahost','Anew','G','Q','B')
        p = p-add
    return p,y-add

@torch.no_grad()
def run(keys):
    from standby import inputs,state
    pack,pool = inputs()
    x = torch.from_numpy(np.array(pool.data)).cuda()/100
    ids,refs = pack['ids'],pack['ref']
    _,inv,n = np.unique(pack['who'][refs],return_inverse=True,return_counts=True)
    w = torch.as_tensor(1/n[inv]/len(n),dtype=torch.float32,device=x.device)
    net = EEGJEPA().cuda().eval()
    folder = Path('aligned')
    folder.mkdir(exist_ok=True)
    for key in keys:
        start = time.time()
        h,digest = state(key)
        net.load_state_dict(h)
        path = folder/f'{key}.npz'
        meta = dict(weights=digest,code=sha(__file__),panel=sha('panel.pt'),runtime=str(torch.__version__))
        if path.exists() and path.with_suffix('.json').exists():
            old = json.loads(path.with_suffix('.json').read_text())
            if all(old[k]==v for k,v in meta.items()) and old['output']==sha(path):
                continue
        ref = full_teacher(net,x[refs])
        add = templates(torch.einsum('lbtd,b->ltd',ref,w))['add'][:,None]
        def energy(v):
            return (v.square().mean((2,3))@w).view(4,1,1,1)
        ratio = (energy(ref-add)/energy(ref)).sqrt()
        del ref
        original = full_teacher(net,x[ids])
        acc = {}
        for b,j,c,t in pack['score']:
            c,t = c.cuda(),t.cuda()
            sl = slice(b,b+len(c))
            y = gather(original[:,sl],t)
            u = gather(add.expand(-1,len(c),-1,-1),t)
            p = predict(net,x[ids[sl]],c,t)
            a,z = coordinates(key.split('-')[1],p,y,u,ratio)
            store(acc,dict(true_loss=loss(a,z).mean(-1),true_center=cos(a,z),
                           zero_loss=loss(torch.zeros_like(a),z).mean(-1),
                           ratio=ratio[:,:,0,0].expand(-1,len(c))))
        data = {k:torch.cat(v).reshape(4,len(ids),4).cpu().numpy() for k,v in acc.items()}
        finish(path,data,dict(**meta,seconds=time.time()-start))
        print(key,time.time()-start,flush=True)

if __name__=='__main__':
    run(sys.argv[1:])
