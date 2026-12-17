"""Local independent DEV replication using continuous recordings only."""
import os, hashlib
from panel import donors, masks, nearest
from diagnose import evaluate, finish
from night import *
from research import p01

def build(task):
    root = Path('..')
    other = 'sleep' if task=='eyes' else 'eyes'
    x,fit = p01.dataset(root,task)
    w,split = p01.dataset(root,other)
    reps = 2*x.shape[2]
    extra = w[~split].reshape(-1,19,30,200)
    x = x.reshape(-1,19,30,200)
    ledger = json.loads((root/task/'ledger.json').read_text())
    who = np.arange(len(fit)).repeat(reps)
    if task=='eyes':
        assert all(a[0]==b[0] and a[1]!=b[1] for a,b in zip(ledger[::2],ledger[1::2]))
        assert all(hashlib.sha256(z).hexdigest()==l[-1] for z,l in zip(x,ledger))
        times = np.zeros(len(x))
    else:
        times = np.array([row[-1] for row in ledger]).ravel()
        assert len(times)==len(x) and (times%7680==0).all()
    ids,ref = (np.flatnonzero(v.repeat(reps)) for v in (~fit,fit))
    data = np.concatenate([x,extra])
    dig = np.array([hashlib.sha256(a).digest() for a in data])
    assert len(set(dig))==len(dig)
    rng = np.random.default_rng(20261217)
    diff,far = donors(ids,who,times,dig,ids,rng)
    cross = np.stack([rng.choice(len(extra),3,replace=False) for i in ids])+len(x)
    if task=='eyes':
        assert (far==-1).all()
        far = np.repeat((ids^1)[:,None],3,1)  # only one other record, also opposite condition
    else:
        assert (far>=0).all()
    pack = dict(ids=ids,ref=ref,allowed=ids,other=diff,far=far,cross=cross,who=who,
                score=masks(len(ids)),fit=masks(len(ref),500),dig=dig)
    X = torch.from_numpy(data)/100
    return pack,X,nearest(pack,X)

@torch.no_grad()
def run(modes,jobs):
    torch.set_num_threads(4)
    torch.manual_seed(20261217)
    os.environ['ELC']='standard_1020.elc'
    net = EEGJEPA().eval()
    data = {t:build(t) for t in ('eyes','sleep')}
    for t,(pack,X,_) in data.items():
        np.savez(f'{t}-panel.npz',who=pack['who'][pack['ids']],dig=pack['dig'])
    for mode in modes:
        for key in jobs:
            w = Path('full')/f'{key}.pt'
            assert sha(w)==json.loads(w.with_suffix('.json').read_text())['output']
            net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
            for task,(pack,x,nn) in data.items():
                folder = Path(f'{task}-{mode}')
                folder.mkdir(exist_ok=True)
                path = folder/f'{key}.npz'
                meta = path.with_suffix('.json')
                info = dict(weights=sha(w),input=hashlib.sha256(x.numpy()).hexdigest(),code=sha(__file__),
                            runtime=str(torch.__version__),module=sha(Path(__file__).with_name('diagnose.py')))
                if path.exists() and meta.exists():
                    old = json.loads(meta.read_text())
                    if all(old[k]==v for k,v in info.items()) and old['output']==sha(path):
                        continue
                start = time.time()
                if mode=='probe':
                    from probes import probe
                    values = probe(net,x,pack)
                else:
                    values = evaluate(net,x,pack,mode,nn)
                finish(path,values,dict(**info,seconds=time.time()-start))
                print(folder,key,round(time.time()-start,2),flush=True)

if __name__=='__main__':
    run(sys.argv[1].split(','),sys.argv[2:])
