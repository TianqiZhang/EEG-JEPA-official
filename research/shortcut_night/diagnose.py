"""Fixed-teacher diagnostics. Tensor convention layer x window x position x feature."""
from night import *
from panel import nearest

def target(net,x):
    return torch.stack(teacher(net,x)).float()

def predict(net,x,c,t):
    return torch.stack(student(net,x,c,t)[1]).float()

def gather(z,t):
    return z.gather(2,t[None,:,:,None].expand(len(z),-1,-1,z.shape[-1]))

def templates(mu):
    h = mu.unflatten(1,(19,30))
    c,t,g = h.mean(2,True),h.mean(1,True),h.mean((1,2),True)
    return {k:v.expand_as(h).flatten(1,2) for k,v in dict(global_mean=g,channel=c,time=t,add=c+t-g,joint=h).items()}

def loss(p,y):
    return F.smooth_l1_loss(p,y,reduction='none').mean(-1)

def cos(p,y):
    z = (p*y).sum(-1)/(p.norm(dim=-1)*y.norm(dim=-1))
    return z.nanmean(-1)

def stats(p,y,u,base):
    return dict(loss=loss(p,y).mean(-1),cos=cos(p,y),center=cos(p-u,y-u),
                change=(p-base).square().mean((-1,-2)).sqrt())

def average(items):
    return {k:torch.stack([d[k] for d in items]).mean(0) for k in items[0]}

def full_teacher(net,x):
    return torch.cat([target(net,b) for b in x.split(32)],1)

def reverse(net,x,d,m,t,p,y,u):
    delta = lambda z: loss(z,ym).mean(-1)-loss(z,y).mean(-1)
    mix = torch.where(m,d,x)
    ym = gather(target(net,mix),t)
    yf = gather(target(net,d),t)
    dist = lambda a,b: (a-b).square().mean((-1,-2)).sqrt()
    cp = (m[:,:,1:,0]!=m[:,:,:-1,0])
    def jump(a):
        return ((a[:,:,1:,0]-a[:,:,:-1,-1]).abs()*cp).sum((1,2))/cp.sum((1,2))
    return dict(raw=delta(p),corrected=delta(p)-delta(u),distance=dist(ym,y),
                whole=dist(yf,y),jump=jump(mix)[None].expand(4,-1),natural=jump(x)[None].expand(4,-1)),yf

def phase(x,share,gen):
    f = torch.fft.rfft(x)
    shape = list(f.shape)
    if share:
        shape[1] = 1
    a = torch.rand(shape,device=x.device,generator=gen)*6.283185307179586
    a[...,0] = a[...,-1] = 0
    return torch.fft.irfft(f*torch.polar(torch.ones_like(a),a),n=x.size(-1))

def transforms(x,m,gen):
    z = x.flatten(2)
    for k in (5,10):
        yield f'shift{k}',z.roll(k*200,-1).view_as(x)
    for share in [True,False]:
        yield 'shared' if share else 'independent',phase(z,share,gen).view_as(x)
    idx = torch.rand((len(x),30),device=x.device,generator=gen).argsort(1)
    yield 'shuffle',x.gather(2,idx[:,None,:,None].expand_as(x))
    yield 'visible',phase(x.masked_fill(m,0),False,gen)

def store(acc,d,tag='',valid=None):
    for k,v in d.items():
        if valid is not None:
            v = v.masked_fill(~valid[None],float('nan'))
        acc.setdefault(tag+k,[]).append(v.T.contiguous())

def evaluate(net,X,data,mode,nn=None):
    pilot = mode=='pilot'
    core = mode in ('main','mini','pilot')
    size = 128 if mode in ('pilot','mini') else len(data['ids'])
    masks = 2 if mode in ('pilot','mini') else 4
    ref = full_teacher(net,X[data['ref']])
    # Equal weights per person, then per window within person.
    who = data['who'][data['ref']]
    _,inv,n = np.unique(who,return_inverse=True,return_counts=True)
    weights = torch.as_tensor(1/n[inv]/len(n),device=X.device,dtype=torch.float32)
    grid = templates(torch.einsum('lbtd,b->ltd',ref,weights))
    del ref
    original = full_teacher(net,X[data['ids'][:size]])
    acc = {}
    for index,(b,j,c,t) in enumerate(data['score']):
        if b>=size or j>=masks:
            continue
        c,t = c.to(X.device),t.to(X.device)
        sl = slice(b,b+len(c))
        x = X[data['ids'][sl]]
        m = hidden(c).bool()[...,None]
        y = gather(original[:,sl],t)
        p = predict(net,x,c,t)
        u = gather(grid['joint'][:,None].expand(-1,len(c),-1,-1),t)
        gen = torch.Generator(device=X.device).manual_seed(20261217+index)
        if mode=='spectral':
            for k,z in transforms(x,m,gen):
                store(acc,stats(predict(net,z,c,t),y,u,p),k+'_')
            store(acc,stats(p,y,u,p),'true_')
            continue
        if mode=='matched':
            from matched import compare
            compare(acc,net,x,c,t,p,y,index)
            continue
        if mode.startswith('geo'):
            from geometry import geometry
            geometry(acc,net,x,c,t,p,y,index,int(mode[-1]))
            continue
        assert core
        store(acc,stats(p,y,u,p),'true_')
        store(acc,stats(predict(net,torch.zeros_like(x),c,t),y,u,p),'zero_')
        for k,g in grid.items():
            v = gather(g[:,None].expand(-1,len(c),-1,-1),t)
            store(acc,dict(loss=loss(v,y).mean(-1)),k+'_')
        donors = dict(other=data['other'][sl])
        if not pilot:
            donors.update(far=data['far'][sl],nn=nn[index][0])
            if 'cross' in data:
                donors['cross'] = data['cross'][sl]
            for k,v in zip(('match','random'),nn[index][1:]):
                store(acc,dict(distance=torch.tensor(v.mean(1),device=x.device)[None].expand(4,-1)),k+'_')
        for name,idx in donors.items():
            ok = torch.tensor(idx[:,0]>=0,device=x.device)
            for r in range(3):
                d = X[idx[:,r].clip(min=0)]
                q = predict(net,d,c,t)
                scores = stats(q,y,u,p)
                scores['amp'] = (x.abs().mean((1,2,3))-d.abs().mean((1,2,3))).abs()[None].expand(4,-1)
                store(acc,scores,f'{name}{r}_',ok)
                if not pilot and name in ('other','far'):
                    rev,yf = reverse(net,x,d,m,t,p,y,u)
                    rev['symmetric'] = ((loss(q,y)-loss(p,y))+(loss(p,yf)-loss(q,yf))).mean(-1)/2
                    store(acc,rev,f'h{name}{r}_',ok)
                    if name=='other' and c.size(1)>=t.size(1):
                        vis = c.gather(1,torch.rand(c.shape,device=c.device,generator=gen).argsort(1)[:,:t.size(1)])
                        vm = binary(vis,len(c),19,30).bool()[...,None]
                        v = gather(target(net,torch.where(vm,d,x)),t)
                        vs = (v-y).square().mean((-1,-2)).sqrt()
                    elif name=='other':
                        vs = torch.full_like(rev['distance'],torch.nan)
                    if name=='other':
                        store(acc,dict(distance=vs),f'visible{r}_')
    return {k:torch.cat(v).reshape(masks,size,4).cpu().numpy() for k,v in acc.items()}

def finish(path,values,info):
    tmp = path.with_suffix('.part.npz')
    np.savez(tmp,**values)
    tmp.replace(path)
    atomic(path.with_suffix('.json'),dict(**info,output=sha(path)))

def read_panel():
    data = torch.load('panel.pt',map_location='cpu',weights_only=False)
    pool = Pool(POOL,100)
    assert pool.digest==data['pool']
    return data,torch.from_numpy(np.array(pool.data)).cuda()/100

@torch.no_grad()
def run(mode,jobs):
    torch.manual_seed(20261217)
    net = EEGJEPA().cuda().eval()
    data,x = read_panel()
    out = Path(mode)
    out.mkdir(exist_ok=True)
    nn = None
    if mode in ('main','mini'):
        if not Path('nn.pt').exists():
            nn = nearest(data,x)
            torch.save(nn,'nn.partial')
            Path('nn.partial').replace('nn.pt')
        nn = torch.load('nn.pt',weights_only=False)
    for key in jobs:
        s,arm,i = key.split('-')
        seed,step = int(s),int(i)
        path = out/f'{key}.npz'
        start = time.time()
        info = dict(code=sha(__file__),weights=sha(checkpoint(seed,arm,step)),panel=sha('panel.pt'))
        if mode.startswith('geo'):
            info['geo'] = sha('geometry.py')
        if path.exists() and path.with_suffix('.json').exists():
            old = json.loads(path.with_suffix('.json').read_text())
            if all(old[k]==v for k,v in info.items()) and old['output']==sha(path):
                continue
        load(net,seed,arm,step)
        values = evaluate(net,x,data,mode,nn)
        finish(path,values,dict(**info,seconds=time.time()-start))
        print(key,round(time.time()-start,1),{k:round(float(np.nanmean(v)),6) for k,v in values.items()
              if k in ('joint_loss','true_loss','other0_loss','other0_cos','hother0_corrected','union_delta')},flush=True)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
