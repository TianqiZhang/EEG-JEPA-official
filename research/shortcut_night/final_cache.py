"""Reconstruct the locked physical panel, retaining individual visible neighbors."""
import sys
import torch
import numpy as np
from guard_encode import ROOT, data, weights, p, sha, digest
from physical import targets, layout, hidden
from summarize import SEEDS

OUT = ROOT / 'final'
ARMS = ('Ahost','init','G')


def groups(q, c):
    q = q[..., None]
    v = c[:, None, :]
    assert not (v == q).any()
    return np.stack([np.ones(np.broadcast_shapes(v.shape,q.shape),bool),
                     v//30 == q//30, v%30 == q%30], -2)


def aggregate(x, mask):
    # x has shape batch x visible x features. Empty groups produce exact zeros.
    w = mask / np.maximum(1, mask.sum(-1,keepdims=True))
    return w.astype(x.dtype) @ x[:,None]


def panel(task):
    x, fit = data(task)
    rows = list(layout(x,fit))
    ids,q,n = [np.concatenate([r[i] for r in rows]) for i in (0,2,3)]
    old = dict(np.load(ROOT/f'phys-{task}.npz'))
    assert np.array_equal(fit,old['fit'])
    assert np.array_equal(ids//(len(x)//len(fit)),old['who'])
    y = targets(x.reshape(-1,570,200))
    near = y[ids[:,None,None],n]
    np.testing.assert_array_equal(old['target'],y[ids[:,None],q])
    np.testing.assert_array_equal(old['local'],np.concatenate([near[:,:,0],near.mean(2)],-1))
    np.testing.assert_array_equal(old['position'],np.concatenate([np.eye(19)[q//30],np.eye(30)[q%30]],-1))
    pooled,counts = [],[]
    for ix,c,t,k in rows:
        mask = groups(t,c.numpy())
        assert np.all(np.isin(k, c.numpy()))  # exact per-row check below
        assert all(np.isin(a,b).all() for a,b in zip(k,c.numpy()))
        pooled.append(aggregate(y[ix[:,None],c.numpy()],mask))
        counts.append(mask.sum(-1))
    e = np.log((x.astype(float).reshape(-1,570,2,100)**2).mean(-1)+1e-12)
    np.savez(OUT/f'{task}.npz', **old, q=q, n=n, near=near, halves=e[ids[:,None,None],n],
             pooled=np.concatenate(pooled), counts=np.concatenate(counts))
    return x,rows


@torch.no_grad()
def run(task):
    x,rows = panel(task)
    model = p.EEGJEPA().context_encoder.eval()
    for s in SEEDS:
        for a in ARMS:
            w,d = weights(s,a)
            path = OUT/f'{task}-{s}-{a}.npz'
            key = sha(__file__)+d+digest(x.tobytes())+sha(OUT/f'{task}.npz')
            if path.exists() and np.load(path)['key']==key:
                continue
            model.load_state_dict(w)
            raw,pool = [],[]
            for ix,c,q,k in rows:
                for start in range(0,len(ix),8):
                    j = slice(start,start+8)
                    z = model(torch.from_numpy(x[ix[j]])/100,hidden(c[j]))[-1].numpy()
                    i = np.arange(len(z))
                    v = z[i[:,None],c[j].numpy()]
                    raw.append(z[i[:,None,None],k[j]])
                    pool.append(aggregate(v,groups(q[j],c[j].numpy())))
            r,b = np.concatenate(raw),np.concatenate(pool)
            orig = np.load(ROOT/f'phys-{task}-{s}-{a}.npz')['z']
            np.testing.assert_allclose(np.concatenate([r.mean(2),b[:,:,0]],-1),orig,atol=1e-5)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp,key=key,raw=r,pool=b,orig=orig)
            tmp.replace(path)
            print(path,flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    for task in sys.argv[1:]:
        assert task in ('eyes','sleep')
        run(task)
