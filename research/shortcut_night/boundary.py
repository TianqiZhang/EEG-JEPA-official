"""Post-pilot falsification: same donor, tapered transitions and zero collars."""
import numpy as np
import torch
from pathlib import Path
import time, sys
from night import EEGJEPA, load, hidden, sha, checkpoint
from diagnose import read_panel, target, full_teacher, predict, loss, gather, store, finish
from panel import donors

def mask_ramp(m,width):
    # Only taper at hidden/visible transitions inside the 30 s record.
    a = m[...,0]
    left,right = a.clone(),a.clone()
    left[:,:,0] = False
    right[:,:,-1] = False
    left[:,:,1:] &= ~a[:,:,:-1]
    right[:,:,:-1] &= ~a[:,:,1:]
    u = torch.arange(200,device=m.device)/width
    gain = .5-.5*torch.cos(torch.pi*u.clamp(max=1))
    w = torch.where(left[...,None],gain,1.)*torch.where(right[...,None],gain.flip(0),1.)
    return w*m,left|right

def jump(a,edges):
    return ((a[:,:,1:,0]-a[:,:,:-1,-1]).abs()*edges).sum((1,2))/edges.sum((1,2))

def compare(net,x,d,t,m,p,u,y):
    def advantage(a):
        return loss(p,a)-loss(u,a)
    orig = advantage(y)
    edges = m[:,:,1:,0]!=m[:,:,:-1,0]
    def record(tag,v,ref):
        delta = advantage(gather(target(net,v),t))-ref
        out[tag] = delta.mean(-1)
        out[tag+'_deep'] = delta.masked_fill(~inside,torch.nan).nanmean(-1)
        out[tag+'_jump'] = jump(v,edges)[None].expand(4,-1)
    out = {}
    for width in (20,50):
        w,edge = mask_ramp(m,width)
        inside = ~edge.flatten(1).gather(1,t)[None]
        if width==20:
            record('hard',torch.where(m,d,x),orig)
            out['deep_frac'] = inside.float().mean(-1).expand(4,-1)
        blend = x+w*(d-x)
        record(f'blend{width}',blend,orig)
        base = x.masked_fill(m,0)
        baseline = advantage(gather(target(net,base+w*x),t))
        record(f'zero{width}',base+w*d,baseline)
    return out

@torch.no_grad()
def run(jobs):
    cpu = jobs[0]=='--cpu'
    if cpu:
        jobs = jobs[1:]
        torch.set_num_threads(6)
    net = EEGJEPA().to('cpu' if cpu else 'cuda').eval()
    portable = jobs[0]=='--portable'
    if cpu:
        from night import Pool, POOL
        pack = torch.load('panel.pt',weights_only=False)
        pool = Pool(POOL,100)
        assert pool.digest==pack['pool']
        X = torch.from_numpy(np.array(pool.data))/100
    elif portable:
        from standby import inputs,state
        jobs = jobs[1:]
        pack,pool = inputs()
        X = torch.from_numpy(np.array(pool.data)).cuda()/100
    else:
        pack,X = read_panel()
    path = Path('boundary')
    path.mkdir(exist_ok=True)
    who = pack['who'][pack['ref']]
    _,inv,n = np.unique(who,return_inverse=True,return_counts=True)
    weights = torch.tensor(1/n[inv]/len(n),device=X.device,dtype=torch.float32)
    ids = pack['ids']
    more,_ = donors(ids,pack['who'],np.zeros(len(X)),pack['dig'],pack['allowed'],np.random.default_rng(20261218))
    for key in jobs:
        start = time.time()
        s,a,i = key.split('-')
        seed,step = int(s),int(i)
        if portable:
            params,digest = state(key)
            net.load_state_dict(params)
        else:
            load(net,seed,a,step)
            digest = sha(checkpoint(seed,a,step))
        ref = full_teacher(net,X[pack['ref']])
        mu = torch.einsum('lbtd,b->ltd',ref,weights)
        y = full_teacher(net,X[ids])
        acc = {}
        for b,j,c,t in pack['score']:
            c,t = c.to(X.device),t.to(X.device)
            sl = slice(b,b+len(c))
            x = X[ids[sl]]
            p = predict(net,x,c,t)
            m = hidden(c).bool()[...,None]
            u = gather(mu[:,None].expand(-1,len(c),-1,-1),t)
            z = gather(y[:,sl],t)
            stats = []
            for r in range(3):
                d = X[pack['other'][sl,r]]
                stats.append(compare(net,x,d,t,m,p,u,z))
                other = X[more[sl,r]]
                stats[-1]['extra_delta'] = (loss(predict(net,other,c,t),z)-loss(p,z)).mean(-1)
            store(acc,{k:torch.stack([v[k] for v in stats]).mean(0) for k in stats[0]})
        values = {k:torch.cat(v).reshape(4,len(ids),4).cpu().numpy() for k,v in acc.items()}
        finish(path/f'{key}.npz',values,dict(seconds=time.time()-start,code=sha(__file__),
              weights=digest,panel=sha('panel.pt')))
        print(key,time.time()-start,flush=True)

if __name__=='__main__':
    run(sys.argv[1:])
