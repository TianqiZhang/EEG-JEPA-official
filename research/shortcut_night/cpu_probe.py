"""Spare-CPU path on the trusted training host. Independent check of GPU probe outputs."""
from night import *
from probes import probe
from diagnose import finish

def run(keys):
    torch.set_num_threads(6)
    torch.manual_seed(20261217)
    pack = torch.load('panel.pt',weights_only=False)
    pool = Pool(POOL,100)
    assert pool.digest==pack['pool']
    x = torch.from_numpy(np.array(pool.data))/100
    net = EEGJEPA().eval()
    if keys[0]=='triple':
        keys = keys[1:]
        from triple import probe as compute
        out = Path('triple')
    elif keys[0]=='disjoint':
        keys = keys[1:]
        from disjoint import probe as compute
        out = Path('disjoint')
    else:
        compute = probe
        out = Path('probe_cpu')
    out.mkdir(exist_ok=True)
    for key in keys:
        s,a,i = key.split('-')
        seed,step = int(s),int(i)
        start = time.time()
        load(net,seed,a,step)
        p = out/f'{key}.npz'
        info = dict(code=sha(__file__),module=sha('probes.py'),weights=sha(checkpoint(seed,a,step)),panel=sha('panel.pt'))
        if p.exists() and p.with_suffix('.json').exists():
            old = json.loads(p.with_suffix('.json').read_text())
            if all(old[k]==v for k,v in info.items()) and old['output']==sha(p):
                continue
        finish(p,compute(net,x,pack),dict(**info,seconds=time.time()-start))
        print(key,time.time()-start,flush=True)

if __name__=='__main__':
    run(sys.argv[1:])
