"""Participant-held-out ridge comparisons. No tuning on outer test participants."""
import os
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from final_cache import OUT, ARMS
from cache import graph, CHANNELS
from summarize import SEEDS, save, interval


def flat(x):
    return x.reshape(-1,*x.shape[2:]).astype(float)


def geometry(q,n):
    graph()
    lines = Path(os.environ['ELC']).read_text().splitlines()
    v = dict(zip(map(str.upper,lines[lines.index('Labels')+1:]),lines[5:lines.index('Labels')]))
    xyz = np.array([v[c].split() for c in CHANNELS],float)
    dist = np.linalg.norm(xyz[:,None]-xyz,axis=2)
    dist /= np.median(np.sort(dist,axis=1)[:,1])
    dt = n%30-q[:,None]%30
    return np.sign(dt), np.stack([abs(dt),dist[q[:,None]//30,n//30]],-1)


def directions(sign,train,repeat,keep_same=False):
    labels = sign.copy()
    if repeat:
        for j,side in enumerate((train,~train)):
            rng = np.random.default_rng(17800+repeat*10+j)
            order = rng.random(sign[side].shape).argsort(1)
            if keep_same:
                for i,perm in zip(np.flatnonzero(side),order):
                    labels[i,sign[i]!=0] = sign[i,perm[sign[i,perm]!=0]]
            else:
                labels[side] = np.take_along_axis(sign[side],order,axis=1)
    return labels[:,None,:] == np.array([-1,1,0])[None,:,None]


def grouped(v,mask):
    count = mask.sum(2)
    means = (mask @ v)/np.maximum(1,count[...,None])
    delta = (means[:,1]-means[:,0])*(count[:,:2]>0).all(1)[:,None]
    return np.column_stack([means.reshape(len(v),-1),delta])


def unit(x,tr):
    a = x[tr]
    sd = a.std(0)
    z = (x-a.mean(0))/np.where(sd>1e-10,sd,1.)
    return z / np.sqrt(np.square(z[tr]).sum(1).mean())


def risks(blocks,z,y,tr,te,who,weights):
    # Cross-products computed once per split, then rescaled for each kernel weight.
    y = (y-y[tr].mean(0))/y[tr].std(0)
    base = np.column_stack([unit(b,tr) for b in blocks])/np.sqrt(len(blocks))
    d = base.shape[1]
    m = np.column_stack([base,unit(z,tr)]) if z is not None else base
    a,b = m[tr],m[te]
    gram = a.T@a
    rhs = a.T@y[tr]
    errors = {}
    ids = who[te]
    for w in weights:
        if w==0:
            g = gram[:d,:d].copy()
            diag = np.ones(d)
        else:
            g = gram.copy()
            diag = np.where(np.arange(len(g))<d,1/(1-w),1/w)
        g.flat[::len(g)+1] += diag
        beta = solve(g,rhs[:len(g)],assume_a='pos',overwrite_a=True,check_finite=False)
        err = ((y[te]-b[:,:len(g)]@beta)**2).mean(1)
        errors[w] = np.array([err[ids==i].mean() for i in np.unique(ids)])
    return errors


def select(blocks,z,y,train,who):
    equal = 1/(1+len(blocks))
    grid = [0.,.02,.10,equal,.50]
    people = np.random.default_rng(819).permutation(np.unique(who[train]))
    cv = []
    for val in np.array_split(people,5):
        te = np.isin(who,val)
        assert not np.any(te & ~train)
        r = risks(blocks,z,y,train & ~te,te,who,grid)
        cv.append(np.stack([r[w] for w in grid]))
    scores = np.concatenate(cv,1).mean(1)
    return equal,grid[np.argmin(scores)],scores


def evaluate(task,mode):
    d = dict(np.load(OUT/f'{task}.npz'))
    who = np.repeat(d['who'],8)
    train = d['fit'][who]
    y = flat(d['target'])[:, :5 if mode=='bands' else 6]
    if mode=='time':
        y = y[:,5:]
    pos,local = flat(d['position']),flat(d['local'])
    base = [pos,local]
    test_ids = np.unique(who[~train])
    assert not np.intersect1d(test_ids,who[train]).size
    norm = (y-y[train].mean(0))/y[train].std(0)
    denom = np.array([(norm[who==i]**2).mean() for i in test_ids])
    baseline,bank,cv,summary = {},{},[],[]

    def reference(name,blocks):
        baseline[name] = risks(blocks,None,y,train,~train,who,[0])[0]

    def compare(name,blocks,z,seed):
        eq,w,scores = select(blocks,z,y,train,who)
        r = risks(blocks,z,y,train,~train,who,sorted({eq,w}))
        cv.append(dict(task=task,target=mode,model=name,seed=seed,equal=eq,selected=w,
                       **dict(zip(['zero','w02','w10','equal_mse','w50'],scores))))
        for rule,key in [('fixed',eq),('cv',w)]:
            bank.setdefault((rule,name),[]).append(r[key])

    reference('B',base)
    if mode=='bands':
        counts = flat(d['counts'])
        extra = np.column_stack([flat(d['pooled']).reshape(len(who),-1),counts,counts==0])
        enhanced = base+[extra]
        reference('wide',enhanced)
    else:
        sign,dist = geometry(flat(d['q']).astype(int),flat(d['n']).astype(int))
        halves,near = flat(d['halves']),flat(d['near'])
        raw = np.concatenate([halves,near[:,:,-1:]],-1)
        raw_base = [pos,np.column_stack([raw[:,0],raw.mean(1)])]
        reference('energy_mean',raw_base)
        masks,blocks = [],[]
        for j in range(4):
            mask = directions(sign,train,j)
            masks.append(mask)
            count = mask.sum(2)
            geo = np.column_stack([grouped(dist,mask),count,count==0])
            # Geometry enters each fit exactly once, shared by both modalities.
            reference(f'energy{j}',raw_base+[np.column_stack([geo,grouped(raw,mask)])])
            if j:
                locked = directions(sign,train,j,keep_same=True)
                locked_geo = np.column_stack([grouped(dist,locked),count,count==0])
                reference(f'keep{j}',raw_base+[np.column_stack([locked_geo,grouped(raw,locked)])])
            block = np.column_stack([geo,halves.mean(1),grouped(np.concatenate([near,halves],-1),mask)])
            blocks.append(base+[block])
            reference(f'dir{j}',blocks[j])
            for split,side in [('fit',train),('test',~train)]:
                summary.append(dict(task=task,split=split,repeat=j,patches=int(side.sum()),
                    past=float((count[side,0]>0).mean()),future=float((count[side,1]>0).mean()),
                    same=float((count[side,2]>0).mean()),both=float((count[side,:2]>0).all(1).mean()),
                    moved=float((mask[side]!=masks[0][side]).any((1,2)).mean())))
        for k in ['dir','energy','keep']:
            baseline[k+'_shuffle'] = np.mean([baseline[k+str(j)] for j in range(1,4)],0)

        control = interval(np.tile(baseline['energy_shuffle']-baseline['energy0'],(3,1)),
                           SEEDS,np.tile(denom,(3,1)))
        print(task,'raw positive control',control,flush=True)

    for s in SEEDS:
        for arm in ARMS:
            with np.load(OUT/f'{task}-{s}-{arm}.npz') as f:
                z = flat(f['orig'])
                if mode=='bands':
                    pool = flat(f['pool'])
                    match = np.column_stack([z,pool[:,1:].reshape(len(z),-1)])
                else:
                    raw_z = flat(f['raw'])
            compare('B+'+arm,base,z,s)
            if mode=='bands':
                compare('wide+old_'+arm,enhanced,z,s)
                compare('wide+'+arm,enhanced,match,s)
            else:
                compare('dir0+old_'+arm,blocks[0],z,s)
                for j,mask in enumerate(masks):
                    directed = np.column_stack([z,grouped(raw_z,mask)])
                    compare(f'dir{j}+'+arm,blocks[j],directed,s)
                    if j:
                        compare(f'onlyZ{j}+'+arm,blocks[0],directed,s)
            print(task,mode,s,arm,flush=True)

    results = []
    for rule in ('fixed','cv'):
        err = {k:np.tile(v,(3,1)) for k,v in baseline.items()}
        err.update({k:np.stack(v) for (r,k),v in bank.items() if r==rule})
        pairs = []
        if mode=='time':
            pairs += [('energy0','energy_shuffle'),('energy0','energy_mean'),('energy0','keep_shuffle'),('dir0','dir_shuffle'),('dir0','B')]
            for a in ARMS:
                for k in ('dir','onlyZ'):
                    err[k+'_shuffle+'+a] = np.mean([err[f'{k}{j}+'+a] for j in range(1,4)],0)
                pairs += [('dir0+'+a,k+a) for k in ['dir_shuffle+','onlyZ_shuffle+','dir0+old_','B+']]
            name = 'dir0'
        else:
            pairs.append(('wide','B'))
            name = 'wide'
        for a in ARMS:
            pairs += [('B+'+a,'B'),(name+'+'+a,name),(name+'+old_'+a,name)]
            if mode=='bands':
                pairs.append(('wide+'+a,'wide+old_'+a))
        for a in ['Ahost','G']:
            pairs += [(prefix+a,prefix+'init') for prefix in ('B+',name+'+',name+'+old_')]
        pairs.append((name+'+G',name+'+Ahost'))
        metrics = {k:denom-v for k,v in err.items()}
        metrics.update({a+' minus '+b:err[b]-err[a] for a,b in pairs})
        for k,v in metrics.items():
            assert np.isfinite(v).all() and v.shape==(3,len(test_ids))
            results.append(dict(task=task,target=mode,rule=rule,model=k,
                                **interval(v,SEEDS,np.tile(denom,(3,1)))))
    root = OUT/'tables'
    root.mkdir(exist_ok=True)
    save(root,task+'_'+mode,results)
    save(root,task+'_'+mode+'_cv',cv)
    if summary:
        save(root,task+'_groups',summary)


if __name__=='__main__':
    for task in sys.argv[1:]:
        for mode in ('bands','time'):
            evaluate(task,mode)
