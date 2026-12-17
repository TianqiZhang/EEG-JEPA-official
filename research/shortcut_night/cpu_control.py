"""Optional controls on spare CPU cores alongside independent accelerator jobs."""
from night import *
from diagnose import evaluate, finish

@torch.no_grad()
def run(mode,keys):
    torch.set_num_threads(6)
    torch.manual_seed(20261217)
    pack = torch.load('panel.pt',map_location='cpu',weights_only=False)
    pool = Pool(POOL,100)
    assert pool.digest==pack['pool']
    x = torch.from_numpy(np.array(pool.data))/100
    net = EEGJEPA().eval()
    out = Path(mode)
    out.mkdir(exist_ok=True)
    for key in keys:
        s,a,i = key.split('-')
        seed,step = int(s),int(i)
        start = time.time()
        load(net,seed,a,step)
        p = out/f'{key}.npz'
        info = dict(code=sha(__file__),module=sha('diagnose.py'),weights=sha(checkpoint(seed,a,step)),
                    panel=sha('panel.pt'),device='cpu')
        if p.exists() and p.with_suffix('.json').exists():
            old = json.loads(p.with_suffix('.json').read_text())
            if all(old[k]==v for k,v in info.items()) and old['output']==sha(p):
                continue
        finish(p,evaluate(net,x,pack,mode),dict(**info,seconds=time.time()-start))
        print(key,time.time()-start,flush=True)

if __name__=='__main__':
    assert sys.argv[1] in ('matched','geo2','spectral')
    run(sys.argv[1],sys.argv[2:])
