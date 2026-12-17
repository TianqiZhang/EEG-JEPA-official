"""Location probes and representation health. Uniform position counts and distinct windows."""
from night import *
from diagnose import target, predict, gather, templates, finish, read_panel

def layout(pack,key,n):
    rows = pack[key]
    ids = pack['ids' if key=='score' else 'ref']
    # First mask that targets the location, at most once per window.
    seen = np.zeros((len(ids),570),bool)
    assignments = []
    for b,j,c,t in rows:
        local = np.arange(len(c))[:,None]+b
        a = t.numpy()
        keep = ~seen[local,a]
        seen[local,a] = True
        assignments.append(keep)
    count = min(n,int(seen.sum(0).min()))
    if count<2:
        raise ValueError('position not covered')
    rng = np.random.default_rng(20261217)
    rank = np.where(seen,rng.random(seen.shape),2.).argsort(0).argsort(0)
    dest = []
    sampled = np.full((count,570),-1)
    for keep,(b,j,c,t) in zip(assignments,rows):
        w,v = np.where(keep)
        pos = t.numpy()[w,v]
        slot = rank[w+b,pos]
        ok = slot<count
        sampled[slot[ok],pos[ok]] = w[ok]+b
        dest.append((w[ok],v[ok],slot[ok],pos[ok]))
    assert (sampled>=0).all()
    return count,sampled,dest

def balanced(net,x,pack,key,layout):
    count,sampled,dest = layout
    ids = pack['ids' if key=='score' else 'ref']
    bank = {k:torch.empty(4,count,570,200,device=x.device) for k in ('teacher','student','actual','prediction')}
    full = {}
    for b in range(0,len(ids),32):
        a = x[ids[b:b+32]]
        for k,z in [('teacher',target(net,a)),('student',torch.stack(net.context_encoder(a,None)).float())]:
            full.setdefault(k,[]).append(z)
    full = {k:torch.cat(v,1) for k,v in full.items()}
    for k,z in full.items():
        bank[k][:] = z[:,sampled,np.arange(570)]
    bank['actual'][:] = bank['teacher']
    for (b,j,c,t),(w,v,slot,pos) in zip(pack[key],dest):
        if len(w):
            y = predict(net,x[ids[b:b+len(c)]],c.to(x.device),t.to(x.device))
            bank['prediction'][:,slot,pos] = y[:,w,v]
    return bank,full

def rank(x):
    z = x-x.mean(-2,True)
    g = z.transpose(-1,-2)@z if z.size(-2)>z.size(-1) else z@z.transpose(-1,-2)
    eig = torch.linalg.eigvalsh(g.double()).clamp_min(0)
    den = eig.sum(-1,True)
    p = eig/den
    return (-torch.special.xlogy(p,p).sum(-1)).exp().masked_fill(den.squeeze(-1)<1e-14,0.)

def health(v):
    same = (v*v.roll(1,1)).sum(-1)/(v.norm(dim=-1)*v.roll(1,1).norm(dim=-1))
    return dict(norm=v.norm(dim=-1).mean((1,2)),std=v.std(1,unbiased=False).mean((1,2)),
                cosine=same.nanmean((1,2)),fixed=rank(v.transpose(1,2)).mean(1),
                pooled=rank(v.flatten(1,2)))

def location(a,b):
    n,m = a.shape[1],b.shape[1]
    a,b = a.flatten(1,2).double(),b.flatten(1,2).double()
    mu,sd = a.mean(1,True),a.std(1,unbiased=False,keepdim=True)
    a,b = [(v-mu)/sd.masked_fill(sd<1e-12,1) for v in (a,b)]
    ids = torch.arange(570,device=a.device)
    y = torch.cat([F.one_hot(ids//30),F.one_hot(ids%30)],1).double().repeat(n,1)
    order = np.random.default_rng(20261217).permutation(len(y))
    labels = torch.cat([y,y[order]],1)
    at = a.transpose(1,2)
    gram = at@a+torch.eye(a.shape[-1],device=a.device)
    rhs = at@(labels-labels.mean(0))
    if a.device.type=='cpu':
        # SPD ridge system. Avoid the threaded LU path on the compute host.
        w = torch.cholesky_solve(rhs,torch.linalg.cholesky(gram))
        torch.testing.assert_close(gram@w,rhs,atol=1e-7,rtol=1e-7)
    else:
        w = torch.linalg.solve(gram,rhs)
    scores = b@w+labels.mean(0)
    result = {}
    for i,kind in enumerate(('channel','time','shuffle_c','shuffle_t')):
        sl = [slice(0,19),slice(19,49),slice(49,68),slice(68,98)][i]
        truth = (ids//30 if i%2==0 else ids%30).repeat(m)
        # Every class has identical support.
        result[kind] = (scores[...,sl].argmax(-1)==truth).float().mean(-1)
    return result

def weighted(pack,key,device):
    who = pack['who'][pack[key]]
    _,inv,n = np.unique(who,return_inverse=True,return_counts=True)
    return torch.as_tensor(1/n[inv]/len(n),device=device,dtype=torch.float32)

@torch.no_grad()
def probe(net,x,pack):
    ref = layout(pack,'fit',64)
    test = layout(pack,'score',64)
    # Full representations sample different positions independently of masking.
    train,fit_grid = balanced(net,x,pack,'fit',ref)
    score,test_grid = balanced(net,x,pack,'score',test)
    acc = {}
    for k in train:
        if k in fit_grid:
            for bank,grid,n in [(train,fit_grid,ref[0]),(score,test_grid,test[0])]:
                idx = np.random.default_rng(20261218).random((grid[k].size(1),570)).argsort(0)[:n]
                bank[k] = grid[k][:,idx,np.arange(570)]
            mu = torch.einsum('lbtd,b->ltd',fit_grid[k],weighted(pack,'ref',x.device))
            g = templates(mu)
            def err(h):
                return (test_grid[k]-h[:,None]).square().mean((2,3))
            denom = err(g['global_mean'])
            for tag,v in g.items():
                e = err(v)
                acc[f'{k}_{tag}_error'] = e.cpu().numpy().T
                acc[f'{k}_{tag}_r2'] = (1-(e@weighted(pack,'ids',x.device))/(denom@weighted(pack,'ids',x.device))).cpu().numpy()
        else:
            g = templates(train[k].mean(1))
        for metric,v in health(score[k]).items():
            acc[f'{k}_{metric}'] = v.cpu().numpy()
        for tag,h in [('raw',0.),('add',g['add'][:,None]),('joint',g['joint'][:,None])]:
            for metric,v in location(train[k]-h,score[k]-h).items():
                acc[f'{k}_{tag}_{metric}'] = v.cpu().numpy()
    acc.update(count=np.array([ref[0],test[0]]))
    return acc

if __name__=='__main__':
    net = EEGJEPA().cuda().eval()
    pack,x = read_panel()
    Path('probe').mkdir(exist_ok=True)
    for key in sys.argv[1:]:
        s,a,i = key.split('-')
        p = Path('probe')/f'{key}.npz'
        meta = p.with_suffix('.json')
        info = dict(code=sha(__file__),weights=sha(checkpoint(int(s),a,int(i))),panel=sha('panel.pt'))
        if meta.exists():
            old = json.loads(meta.read_text())
            if all(old[k]==v for k,v in info.items()) and old['output']==sha(p):
                continue
        start = time.time()
        load(net,int(s),a,int(i))
        acc = probe(net,x,pack)
        finish(p,acc,dict(**info,seconds=time.time()-start))
        print(key,time.time()-start,acc['count'],acc['teacher_fixed'],flush=True)
