"""Build the paired within-train panel; all IDs, masks and neighbors stay private."""
from night import *
from research.train import StepMasks
import hashlib

def draw(groups,n,rng):
    return np.array([i for row in zip_round([rng.permutation(g[0]) for g in groups]) for i in row][:n])

def zip_round(rows):
    for j in range(max(map(len,rows))):
        yield [a[j] for a in rows if j<len(a)]

def donors(ids,who,times,digest,allowed,rng):
    other,far = [],[]
    def sample(opts):
        if not len(opts):
            return [-1]*3
        return rng.choice(opts,3,replace=len(opts)<3)
    for i in ids:
        ok = allowed[digest[i]!=digest[allowed]]
        other.append(sample(ok[who[ok]!=who[i]]))
        far.append(sample(ok[(who[ok]==who[i]) & (abs(times[ok]-times[i])>=12000)]))
    return np.stack(other),np.stack(far)

def masks(n,offset=0):
    result = []
    for j in range(4):
        for b in range(0,n,32):
            _,c,t = StepMasks(20261217,min(32,n-b),offset+100*j+b//32,offset+100*j+b//32+1)[0]
            assert torch.equal(hidden(c),binary(t,len(t),19,30))
            result.append((b,j,c,t))
    return result

def prepare():
    start = time.time()
    rng = np.random.default_rng(20261217)
    pool = Pool(POOL,100)
    groups = [pool.groups[i] for i in rng.permutation(len(pool.groups))]
    assert all(len(g)==1 for g in groups)
    k = len(groups)//3
    ref = draw(groups[:k],512,rng)
    ids = draw(groups[k:],1024,rng)
    allowed = np.concatenate([g[0] for g in groups[k:]])
    who = np.array([pool.people[i] for i in range(len(pool.data))])
    times = np.array([row[2] for row in json.loads(POOL.read_text())['rows']])
    dig = np.array([hashlib.sha256(x).digest() for x in pool.data])
    assert not set(who[ref]) & set(who[allowed])
    assert not set(dig[ref]) & set(dig[allowed])
    other,far = donors(ids,who,times,dig,allowed,rng)
    assert (other>=0).all()
    pack = dict(ref=ref,ids=ids,who=who,other=other,far=far,allowed=allowed,dig=dig,
                score=masks(len(ids)),fit=masks(len(ref),500),pool=pool.digest)
    torch.save(pack,'partial.pt')
    Path('partial.pt').replace('panel.pt')
    print(len(ref),len(ids),len(set(who[ids])),(far[:,0]>=0).sum(),time.time()-start,flush=True)
    atomic('panel.json',dict(input=pool.digest,code=sha(__file__),output=sha('panel.pt'),seconds=time.time()-start))

def nearest(pack,x):
    # Candidate power is masked with the QUERY mask before any spatial/temporal pooling.
    device = x.device
    bands = [(1,4),(4,8),(8,13),(13,30),(30,45)]
    def fft(a):
        p = torch.fft.rfft(a.flatten(1,2)).abs().square()
        return torch.stack([p[...,i:j].mean(-1) for i,j in bands],0)
    power = torch.cat([fft(a) for a in x.split(256)],1)
    out = []
    ids,who,dig = [pack[k] for k in ('ids','who','dig')]
    allowed = pack['allowed']
    for b,j,c,t in pack['score']:
        rows = ids[b:b+len(c)]
        vis = (1-hidden(c)).flatten(1).to(device).float()
        bp = (vis@power.transpose(1,2)/c.size(1)+1e-12).log()
        q = bp[:,torch.arange(len(c)),rows]
        dist = (bp-q[...,None]).square().sum(0).sqrt()
        bad = (who[rows,None]==who[allowed]) | (dig[rows,None]==dig[allowed])
        d = dist[:,allowed].masked_fill(torch.as_tensor(bad,device=device),torch.inf)
        dd,ix = d.topk(3,largest=False)
        rd = dist[torch.arange(len(c))[:,None],pack['other'][b:b+len(c)]]
        assert torch.isfinite(dd).all()
        out.append((allowed[ix.cpu().numpy()],dd.cpu().numpy(),rd.cpu().numpy()))
    return out

if __name__=='__main__':
    prepare()
