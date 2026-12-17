"""Controlled-host fallback using the same waveform and original, hashed permutations."""
from night import *
from diagnose import evaluate, finish
from probes import probe
from replay_masks import checksum

def inputs():
    assert sha(POOL)=='d7075bf98d58453434a6e8734e74026e0a521a0d7908bdfbf0cb9ab4745cbd9f'
    assert sha(POOL)==sha('portable/manifest.json')
    data = torch.load('panel.pt',map_location='cpu',weights_only=False)
    pool = Pool(POOL,100)
    assert json.loads(POOL.read_text())['original']==data['pool']
    assert len(pool.groups)==718
    return data,pool

def state(key):
    w = Path('full')/f'{key}.pt'
    if w.exists():
        assert sha(w)==json.loads(w.with_suffix('.json').read_text())['output']
        return torch.load(w,map_location='cpu',weights_only=True),sha(w)
    s,a,t = key.split('-')
    if a=='Ahost':
        a = 'A'
    if t=='1000' and a not in ('Fixed','Anew'):
        w = Path('bridge')/f'{s}-{a}.pt'
        assert sha(w)==w.with_suffix('.sha').read_text().strip()
    else:
        w = Path('standby')/f'{s}-{a}'/f'step-{t}.pt'
    return torch.load(w,map_location='cpu',weights_only=False)['model'],sha(w)

@torch.no_grad()
def score(mode,keys):
    torch.manual_seed(20261217)
    net = EEGJEPA().cuda().eval()
    pack,pool = inputs()
    x = torch.from_numpy(np.array(pool.data)).cuda()/100
    nn = torch.load('nn.pt',map_location='cpu',weights_only=False)
    folder = Path(mode)
    folder.mkdir(exist_ok=True)
    for key in keys:
        start = time.time()
        h,digest = state(key)
        net.load_state_dict(h)
        meta = dict(weights=digest,code=sha(__file__),panel=sha('panel.pt'),runtime=str(torch.__version__),
                    device=torch.cuda.get_device_name(),mode=mode)
        p = folder/f'{key}.npz'
        if p.exists() and p.with_suffix('.json').exists():
            old = json.loads(p.with_suffix('.json').read_text())
            if all(old[k]==v for k,v in meta.items()) and old['output']==sha(p):
                continue
        if mode=='disjoint':
            from disjoint import probe as independent
            out = independent(net,x,pack)
        else:
            out = probe(net,x,pack) if mode=='probe' else evaluate(net,x,pack,mode,nn)
        finish(p,out,dict(**meta,seconds=time.time()-start))
        print(mode,key,time.time()-start,torch.cuda.max_memory_allocated(),flush=True)

def bench(seed):
    # Synthetic timing and memory preflight only. No scores or persisted weights.
    torch.cuda.set_per_process_memory_fraction(.85)
    net = EEGJEPA().train().cuda()
    net.load_state_dict(state(f'{seed}-A-0')[0])
    model = Treatment(net,'RG')
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], weight_decay=.05)
    x = torch.randn(128,19,30,200,device='cuda')*.1
    c = torch.arange(225,device='cuda')[None].repeat(128,1)
    t = torch.arange(258,570,device='cuda')[None].repeat(128,1)
    for i in range(1,8):
        start = time.time()
        update(model,opt,x,c,t,schedule(i,4000),'A',0,seed+i,True)
        torch.cuda.synchronize()
        print(i,time.time()-start,torch.cuda.max_memory_allocated(),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='bench':
        bench(42)
    else:
        score(sys.argv[1],sys.argv[2:])
