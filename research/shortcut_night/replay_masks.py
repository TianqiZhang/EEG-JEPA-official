"""Regenerate a bit-checked cache on a compatible standby host, without patient keys."""
from cache import *
import collections

def checksum(s):
    h = hashlib.sha256()
    for i in range(1,4001):
        h.update(Path(f'masks{s}/{i}.npy').read_bytes())
    return h.hexdigest()

def regenerate(s):
    start = time.time()
    path = Path(f'masks{s}')
    path.mkdir(exist_ok=True)
    header = json.loads(Path('portable/manifest.json').read_text())
    groups = collections.defaultdict(list)
    for i,(p,rec,t) in enumerate(header['rows']):
        assert p==rec
        groups[p].append(i)
    groups = list(groups.values())
    assert len(groups)==718
    trace = json.loads(Path(f'portable/{s}.json').read_text())['trace']
    adj = sparse(graph().min(0))
    for i,c,t in mask_stream(s,128,0,4000,5):
        rng = np.random.default_rng(s*10**7+i*10)
        ix = []
        for j in rng.choice(len(groups),128,replace=False):
            rng.integers(1)
            ix.append(groups[j][rng.integers(len(groups[j]))])
        assert fingerprint(torch.tensor(ix),c,t)==trace[i-1]['batch'],i
        g,q,count = choices(c.numpy(),adj,np.random.default_rng([20261217,s,i]))
        np.save(path/f'{i}.npy',np.column_stack([np.full(128,c.shape[1]),count,c,t,g,q]).astype('int16'))
        if i%100==0:
            print(i,time.time()-start,flush=True)
    digest = checksum(s)
    assert digest==json.loads(Path('portable/masks.json').read_text())[str(s)]
    atomic(path/'done.json',dict(seconds=time.time()-start,mask=digest,code=sha(__file__)))

if __name__=='__main__':
    if len(sys.argv)==1:
        atomic('portable/masks.json',{s:checksum(s) for s in (42,137,3072)})
    else:
        regenerate(int(sys.argv[1]))
