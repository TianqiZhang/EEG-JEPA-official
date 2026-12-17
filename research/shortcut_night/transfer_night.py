"""Local-only DEV extraction, checks against historical paired arrays before any new scoring."""
import json, time, sys, shutil, os
from pathlib import Path
import numpy as np
import torch
from research import p01 as p, ns01 as ns, ns01_event as ev
from research.p01x import stats

def sha(path):
    return p.sha(path.read_bytes())

def commit(path,summary):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(summary,allow_nan=False))
    tmp.replace(path)

def dataset(root,task):
    if task=='words':
        path = root/'ns01words'
        with np.load(path/'data.npz') as d:
            x,fit,meta = d['x'],d['fit'],d['meta']
        logs = sorted([l for l in json.loads((path/'ledger.json').read_text()) if 'selected' in l],key=lambda l:l['group'])
        assert len(set(l['group'] for l in logs))==len(logs)==len(fit)
        assert x.shape==(len(fit),8,2,2,19,200) and np.isfinite(x).all()
        for i,l in enumerate(logs):
            assert (l['group']<66)==fit[i]
            for j,pair in enumerate(l['selected']):
                for c,index in enumerate(pair):
                    e = l['candidates'][index]
                    assert e['hashes']==[p.sha(a.tobytes()) for a in x[i,j,c]] and e['qc']=='ok'
                    assert e['label']==c and np.array_equal(meta[i,j,c],[e[k] for k in ('block','pos','dt','dt2')])
        design = ev.plans(fit)
        y = np.arange(16*len(fit))%2
    else:
        x,fit = p.dataset(root,task)
        manifest = json.loads((root/'p01/manifest.json').read_text())[task]
        design = {k:v for k,v in p.designs(task,fit).items() if not k.startswith('D')}
        assert p.sha(x.tobytes())==manifest['x'] and p.sha(fit.tobytes())==manifest['fit']
        assert all(p.sha(v.tobytes())==manifest['indices'][k] for k,v in design.items())
        y = np.tile(np.repeat([0,1],x.shape[2]),len(fit))
    x = x.reshape(-1,*x.shape[-3:])
    test = ~fit.repeat(len(y)//len(fit))
    for ids in design.values():
        assert not test[ids].any() and (y[ids].sum(1)*2==ids.shape[1]).all()
    return x,fit,design,y,test

@torch.no_grad()
def encode(net,a,flat):
    z = [[] for _ in range(4)]
    for b in torch.from_numpy(a).split(4):
        for l,v in enumerate(net(b.reshape(-1,19,a.shape[-1]//200,200)/100)):
            z[l].append((v.flatten(1) if flat else v.mean(1)).numpy())
    return np.stack([np.concatenate(v) for v in z])

def score(task,a,z,fit,plans,y,test):
    raw = a.reshape(len(a),-1) if task in ('words','mi') else np.stack([stats(w)[1] for w in a])
    result = {}
    for k,ids in plans.items():
        def ba(kern,i):
            return (ns.predict(kern,y[i])==y[test]).reshape((~fit).sum(),-1).mean(1)*100
        bank = [ns.kernel(raw,i,test) for i in ids]
        result['F_'+k] = np.stack([ba(f,i) for f,i in zip(bank,ids)])
        for l,v in zip((3,6,9,12),z):
            kern = [ns.kernel(v,i,test) for i in ids]
            unit = np.stack([ba(h,i) for h,i in zip(kern,ids)])
            result[f'U{l}_{k}'] = unit
            result[f'Z{l}_{k}'] = unit if task=='words' else p.score(v,fit,p.SPEC[task][2],ids)
            result[f'H{l}_{k}'] = np.stack([ba(ns.mix(f,h),i) for f,h,i in zip(bank,kern,ids)])
    return result

def replay(root,key,task,res):
    s,arm,step = key.split('-')
    if arm!='A' or int(step) not in (0,4000):
        return
    seed = p.SEEDS.index(int(s))
    for k in ['4','16','64','all']:
        if 'Z12_'+k not in res:
            continue
        if task=='words':
            with np.load(root/f'ns01score/words-{k}.npz') as old:
                for h in ['Z','H','F']:
                    name = 'F1' if h=='F' else f'flat{h}{int(step)//1000}'
                    assert np.array_equal(res[h+('12' if h!='F' else '')+'_'+k],old[name][seed]),(key,k,h)
        elif task!='words_pre':
            with np.load(root/'p01/paired.npz') as old:
                assert np.array_equal(res['Z12_'+k],old[f'{task}_{k}_mean'][int(int(step)>0),seed]),(key,k,task)

def run(root,jobs):
    torch.set_num_threads(4)
    out = root/'night'
    results = out/'transfer'
    results.mkdir(exist_ok=True)
    shutil.copyfile(root/'p01/init.stream',out/'init.stream')
    weights = {f'{s}-A-{t}':v for (s,t),v in p.weights(root,out).items()}
    tasks = {task:dataset(root,task) for task in ('eyes','mi','sleep','words')}
    net = p.EEGJEPA().eval().context_encoder
    code = {f.name:sha(f) for f in [Path(__file__),*[p.HERE/f for f in ('p01.py','ns01_event.py','ns01.py','p01x.py','transfer.py')]]}
    for key in jobs:
        if key not in weights:
            assert (results/'42-A-4000-words.json').exists()
        w = weights.get(key,out/'exports'/f'{key}.pt')
        digest = sha(w)
        if key not in weights:
            assert digest==json.loads(w.with_suffix('.json').read_text())['output']
        state = torch.load(w,map_location='cpu',weights_only=True)
        net.load_state_dict({k.removeprefix('context_encoder.'):v for k,v in state.items()},strict=True)
        for task,(data,fit,plans,y,test) in tasks.items():
            for i in reversed(range(data.shape[1])):
                name = task if i==data.shape[1]-1 else task+'_pre'
                path = results/f'{key}-{name}.npz'
                meta = path.with_suffix('.json')
                x = data[:,i].copy()
                spec = dict(code=code,x=p.sha(x.tobytes()),fit=p.sha(fit.tobytes()),weight=digest,
                            layers=[3,6,9,12],preprocess='uV / 100',task=name,torch=str(torch.__version__),
                            design={k:p.sha(v.tobytes()) for k,v in plans.items()})
                if meta.exists():
                    tag = json.loads(meta.read_text())
                    if spec==tag['spec'] and tag['output']==sha(path):
                        continue
                start = time.time()
                z = encode(net,x,task=='words')
                assert np.isfinite(z).all()
                res = score(task,x,z,fit,plans,y,test)
                replay(root,key,name,res)
                temp = path.with_suffix('.part.npz')
                np.savez(temp,**res)
                temp.replace(path)
                commit(meta,dict(spec=spec,seconds=time.time()-start,output=sha(path),features=p.sha(z.tobytes())))
                print(key,name,time.time()-start,res['Z12_16'].mean(),flush=True)

if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2:])
