"""Compute the additional Fixed/Anew comparison locally to the training host.
Only summary statistics and a verification ledger are needed outside the host.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
from transfer_night import dataset, encode, score, p, commit, sha
from summarize import transfer, read, save

TASKS = ['eyes','mi','sleep','words']
def setup(root):
    summary = {}
    for task in TASKS:
        if task=='words':
            continue
        x,fit = p.dataset(root,task)
        summary[task] = dict(x=p.sha(x.tobytes()),fit=p.sha(fit.tobytes()),
                indices={k:p.sha(v.tobytes()) for k,v in p.designs(task,fit).items() if not k.startswith('D')})
    (root/'p01').mkdir(exist_ok=True)
    commit(root/'p01/manifest.json',summary)

def digest(data):
    h = {}
    for k,(x,fit,plans,y,test) in data.items():
        h[k] = [p.sha(a.tobytes()) for a in (x,fit,y,test,*[plans[b] for b in sorted(plans)])]
    return p.sha(json.dumps(h,sort_keys=True).encode())

def run(root,expected,keys):
    torch.set_num_threads(4)
    tasks = {t:dataset(root,t) for t in TASKS}
    signature = digest(tasks)
    if expected=='digest':
        print(signature)
        return
    assert signature==expected
    net = p.EEGJEPA().eval().context_encoder
    out = root/'transfer'
    out.mkdir(exist_ok=True)
    for key in keys:
        w = Path('exports')/f'{key}.pt'
        checksum = sha(w)
        assert json.loads(w.with_suffix('.json').read_text())['output']==checksum
        net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
        for task,(x,fit,plans,y,test) in tasks.items():
            for i in reversed(range(x.shape[1])):
                name = task if i==x.shape[1]-1 else task+'_pre'
                dest = out/f'{key}-{name}.npz'
                tag = dest.with_suffix('.json')
                spec = dict(input=signature,weight=checksum,task=name,code=sha(Path(__file__)),
                            head=sha(Path(__file__).with_name('transfer_night.py')),torch=str(torch.__version__),
                            numpy=np.__version__,layers=[3,6,9,12],preprocess='uV / 100')
                if tag.exists() and json.loads(tag.read_text())['spec']==spec:
                    read(dest)
                    continue
                start = time.time()
                z = encode(net,x[:,i].copy(),task=='words')
                assert np.isfinite(z).all()
                scores = score(task,x[:,i].copy(),z,fit,plans,y,test)
                assert all(np.isfinite(a).all() for a in scores.values())
                tmp = dest.with_suffix('.part.npz')
                np.savez(tmp,**scores)
                tmp.replace(dest)
                commit(tag,dict(spec=spec,features=p.sha(z.tobytes()),output=sha(dest),seconds=time.time()-start))
                print(key,name,time.time()-start,flush=True)

def publish(root):
    out = root/'public'
    out.mkdir(exist_ok=True)
    transfer(root,out)
    rows = []
    for f in sorted((root/'transfer').glob('*.npz')):
        s,a,t,task = f.stem.split('-')
        if a not in ('Fixed','Anew'):
            continue
        assert 'Z12_16' in read(f)
        d = json.loads(f.with_suffix('.json').read_text())
        rows.append(dict(seed=s,arm=a,step=t,unit='transfer-'+task,status='verified',elapsed_s=d['seconds']))
    assert len(rows)==72
    save(out,'coverage',rows)

if __name__=='__main__':
    root = Path(sys.argv[1])
    if sys.argv[2]=='setup':
        setup(root)
    elif sys.argv[2]=='publish':
        publish(root)
    else:
        run(root,sys.argv[2],sys.argv[3:])
