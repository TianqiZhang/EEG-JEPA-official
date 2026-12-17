"""Run from the private run directory with the baseline repository on PYTHONPATH."""
from pathlib import Path
import time, json, sys
import numpy as np
import torch
import torch.nn.functional as F
from cache import sha, atomic, Pool, fingerprint
from research.train import EEGJEPA, PLAN, MASK, update, schedule
from models.eeg_jepa import indices_to_binary_mask as binary, compute_min_distances

POOL = Path('../pool100/manifest.json')
STEPS = (100,500,1000,2000,4000)
SPEC = json.loads(Path('matrix.json').read_text())

def origin(seed,arm='A'):
    return Path(f'../screen100/{seed}-{arm}')

def checkpoint(seed,arm,step):
    home = origin(seed,arm) if arm in ('A','B') else Path(f'{seed}-{arm}')
    return home/(f'step-{step}.pt' if step else 'init.pt')

def load(net,seed,arm,step):
    p = checkpoint(seed,arm,step)
    obj = torch.load(p,map_location='cpu',weights_only=False)
    if step:
        assert obj['step']==step
        state = obj['model']
    else:
        state = obj
    assert all(t.dtype==state[k].dtype and t.shape==state[k].shape for k,t in net.state_dict().items())
    net.load_state_dict(state,strict=True)
    return obj.get('cfg')

def inventory():
    start = time.time()
    known = {(int(s),int(i)):h for s,i,h in (r.split() for r in Path('known').read_text().splitlines())}
    net = EEGJEPA()
    rows = []
    pool = Pool(POOL,100)
    for seed,arm in [(s,'A') for s in SPEC['seeds']]+[(42,'B')]:
        info = json.loads((origin(seed,arm)/'config.json').read_text())
        cfg = info['cfg']
        assert (cfg['seed'],cfg['arm'],cfg['batch'],cfg['git'],cfg['train'],cfg['bf16'])==(seed,arm,128,SPEC['history'],pool.digest,True)
        assert cfg['plan']==PLAN and cfg['mask']==json.loads(json.dumps(MASK))
        for step in (0,*STEPS):
            got = load(net,seed,arm,step)
            digest = sha(checkpoint(seed,arm,step))
            if step:
                assert json.loads(json.dumps(got))==cfg
            else:
                assert info['init']==fingerprint(*net.state_dict().values())
            if arm=='A':
                assert digest==known[seed,step], (digest,known[seed,step])
            rows.append([seed,arm,step,digest,fingerprint(*net.context_encoder.state_dict().values()),len(net.state_dict())])
            print(seed,arm,step,'ok',flush=True)
    atomic('inventory.json',dict(rows=rows,pool=pool.digest,seconds=time.time()-start,code=sha(__file__)))

def pick(h,i):
    return h.gather(1,i[...,None].expand(-1,-1,h.size(-1)))

def hidden(c):
    return 1-binary(c,len(c),19,30)

def teacher(net,x):
    return [F.layer_norm(h,(h.shape[-1],)) for h in net.target_encoder(x,None)]

def student(net,x,c,t):
    h = net.context_encoder(x,hidden(c))
    z = pick(net.fusion_mlp(h),c)
    return net.predictor(z,c,t)

@torch.no_grad()
def residual(h,scale=False):
    x = h.float().unflatten(1,(19,30))
    y = x-x.mean((0,2),keepdim=True)-x.mean((0,1),keepdim=True)+x.mean((0,1,2),keepdim=True)
    if scale:
        y = y*(x.square().mean()/y.square().mean().clamp_min(1e-12)).sqrt()
    return y.flatten(1,2)

class Treatment(torch.nn.Module):
    def __init__(self,net,arm):
        super().__init__()
        self.net,self.arm = net,arm

    def update_target_encoder(self,m):
        self.net.update_target_encoder(m)

    def forward(self,x,c,t,mask,research_features):
        cp,tp = student(self.net,x,c,t)
        with torch.no_grad():
            h = teacher(self.net,x)
            hc = [pick(v,c) for v in h]
            if self.arm.startswith('R'):
                h = [residual(v,self.arm=='RMS') for v in h]
            ht = [pick(v,t) for v in h]
            self.rms = torch.stack([v.float().square().mean().sqrt() for v in ht])
        return (cp,tp,hc,ht),None,None

def batch(seed,step,arm,dev='cuda'):
    p = Path(f'masks{seed}/{step}.npy')
    for _ in range(300):
        if p.exists():
            break
        time.sleep(1)
    a = torch.from_numpy(np.load(p).astype('int64'))
    n = int(a[0,0])
    c,t = a[:,2:2+n],a[:,2+n:572]
    old = c.to(dev)
    if arm[-1] in ('G','Q'):
        g,q = a[:,572:].chunk(2,dim=1)
        keep = torch.ones_like(c,dtype=torch.bool).scatter_(1,g if arm[-1]=='G' else q,False)
        c = c[keep].view(len(c),-1)
    return old,c.to(dev),t.to(dev)

def erank(x):
    z = x.double()-x.double().mean(0)
    w = torch.linalg.eigvalsh(z.T@z).clamp_min(0)
    if w.sum()<1e-15:
        return 0.
    p = w/w.sum()
    return (-torch.special.xlogy(p,p).sum()).exp().item()

@torch.no_grad()
def health(net,x):
    net.eval()
    z = net.context_encoder(x,None)[-1].float()[:,285]
    net.train()
    return [F.cosine_similarity(z,z.roll(1,0)).mean().item(),erank(z)]

def train(seed,arm,end,test=False):
    start = time.time()
    torch.cuda.set_per_process_memory_fraction(.6)
    pool = Pool(POOL,100)
    info = json.loads((origin(seed)/'config.json').read_text())
    assert info['cfg']['train']==pool.digest
    trace = [json.loads(r) for r in (origin(seed)/'trace.jsonl').read_text().splitlines()]
    net = EEGJEPA().cuda().train()
    load(net,seed,'A',0)
    assert fingerprint(*net.state_dict().values())==info['init']
    model = Treatment(net,arm)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],weight_decay=.05)
    out = Path(('test-' if test else '')+f'{seed}-{arm}')
    out.mkdir(exist_ok=True)
    cfg = dict(seed=seed,arm=arm,pool=pool.digest,init=info['init'],code=sha(__file__),cache=sha('cache.py'),contract=sha('matrix.json'),torch=str(torch.__version__))
    last = max([i for i in STEPS if (out/f'step-{i}.pt').exists()]+[0])
    if last:
        state = torch.load(out/f'step-{last}.pt',map_location='cpu',weights_only=False)
        assert state['cfg']==cfg and state['step']==last
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        del state
    if last>=end:
        return
    path = out/'trace.jsonl'
    if path.exists():
        rows = path.read_bytes().splitlines(True)
        assert len(rows)>=last
        path.rename(out/f'interrupted-{time.time_ns()}')
        path.write_bytes(b''.join(rows[:last]))
    if not test:
        assert (Path('pass')/f'{seed}-{arm}.json').exists()
    hx = pool.sample(20261217,128)[1].cuda()/100
    with path.open('a') as f:
        for i in range(last+1,end+1):
            tick = time.time()
            stream = seed*10**7+i*10
            ix,x = pool.sample(stream,128)
            old,c,t = batch(seed,i,arm)
            digest = fingerprint(ix,old,t)
            assert digest==trace[i-1]['batch']
            sched = schedule(i,4000)
            w = [compute_min_distances(v,t,30).float().rsqrt().mean() for v in (old,c)]
            try:
                row = update(model,opt,x.cuda()/100,c,t,sched,'A',0,stream+2,True)
            except Exception:
                atomic(out/'failure.json',dict(step=i,**cfg))
                raise
            row.update(step=i,batch=digest,delete=1-c.size(1)/old.size(1),rms=model.rms.tolist(),
                       weights=[v.item() for v in w],peak=torch.cuda.max_memory_allocated(),seconds=time.time()-tick)
            if arm=='A':
                row['diff'] = abs(row['loss']-trace[i-1]['loss'])
                print(i,row['diff'],row['grad'])
            if test:
                assert torch.isfinite(next(net.target_encoder.parameters())).all()
                if i==2:
                    saved = out/'resume.pt'
                    torch.save((net.state_dict(),opt.state_dict()),saved)
                if i==3:
                    sig = {k:v.clone() for k,v in net.state_dict().items()}
                    state,optimizer = torch.load(saved,map_location='cpu',weights_only=False)
                    net.load_state_dict(state)
                    opt.load_state_dict(optimizer)
                    replay = update(model,opt,x.cuda()/100,c,t,sched,'A',0,stream+2,True)
                    row['resume_max'] = torch.stack([(v-sig[k]).abs().max().float() for k,v in net.state_dict().items()]).max().item()
                    row['resume_loss'] = abs(row['loss']-replay['loss'])
                    print('resume',row['resume_max'],row['resume_loss'])
                    assert row['resume_loss']<1e-5 and row['resume_max']<1e-5
                    saved.unlink()
            if i in STEPS:
                row['health'] = health(net,hx)
                load(anchor:=EEGJEPA().cuda(),seed,'A',i)
                row['anchor'] = health(anchor,hx)
                del anchor
                row['flag'] = row['health'][0]>.99 and row['health'][1]<.2*row['anchor'][1]
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if i in STEPS:
                tmp = out/'next.pt'
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),cfg=cfg,step=i,
                                rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),tmp)
                tmp.replace(out/f'step-{i}.pt')
                flags = [json.loads(l)['flag'] for l in path.read_text().splitlines() if '"flag"' in l]
                if len(flags)>=3 and all(flags[-3:]):
                    raise RuntimeError('collapse review')
            if i%100==0:
                print(i,row['loss'],row['grad'],time.time()-start,flush=True)
    if test and arm=='A':
        assert max(json.loads(l)['diff'] for l in path.read_text().splitlines())<1e-4
    done = dict(**cfg,seconds=time.time()-start,cursor=end,trace=sha(path))
    if test:
        Path('pass').mkdir(exist_ok=True)
        atomic(Path('pass')/f'{seed}-{arm}.json',done)
    else:
        atomic(out/f'done-{end}.json',done)

if __name__=='__main__':
    if len(sys.argv)==1:
        inventory()
    else:
        train(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),len(sys.argv)>4)
