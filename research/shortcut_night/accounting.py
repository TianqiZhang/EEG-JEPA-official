"""Anonymous inventory, exact accounting and training safety checks from private traces."""
from pathlib import Path
import json, sys
import numpy as np
from summarize import save,sha,SEEDS

def history(root,out):
    rows = []
    inv = json.loads((root/'inventory.json').read_text())
    for seed,arm,t,digest,student,n in inv['rows']:
        full = root/f'full/{seed}-{arm}-{t}.pt'
        if arm=='B' and t==0:
            full = root/'full/42-A-0.pt'
        if arm=='A' or t:
            tag = json.loads(full.with_suffix('.json').read_text())
            assert tag['input']==digest and sha(full)==tag['output']
        rows.append(dict(arm=arm,seed=seed,step=t,keys=n,strict=True,file_sha256=digest,
                         student_tensor_sha256=student,prior_file_hash=arm=='A',local_student_prior=arm=='A' and t in (0,4000),
                         local_full_export=arm=='A' or t>0))
    assert len(rows)==24
    save(out,'inventory',rows)

def chunk(v):
    cols = ('pred','context','vc','grad','loss','delete','seconds','rms','weights')
    row = {k:np.mean([r[k] for r in v],axis=0) for k in cols}
    row.update(step=v[-1]['step'],peak=max(r['peak'] for r in v),clip=np.mean([r['grad']>1 for r in v]))
    return row

def training(root,out):
    d = json.loads((root/'training.json').read_text())['arms']
    chunks,health,tests = [],[],[]
    def entry(key,host,records,monitor):
        seed,a = key.split('-')
        if host=='3090' and a=='A':
            a = 'Ahost'
        key = dict(seed=seed,arm=a,device=host)
        for r in records:
            chunks.append(dict(**key,step=r['step'],loss=r['loss'],pred=r['pred'],context=r['context'],vc=r['vc'],
              grad=r['grad'],clip=r['clip'],delete=r['delete'],weight_orig=r['weights'][0],weight_kept=r['weights'][1],
              **{f'rms{l}':v for l,v in zip([3,6,9,12],r['rms'])},seconds_per_step=r['seconds'],
              windows_per_s=128/r['seconds'],peak_GiB=r['peak']/2**30))
        for step,(h,b,flag) in monitor.items():
            health.append(dict(**key,step=step,cos=h[0],rank=h[1],history_cos=b[0],history_rank=b[1],flag=flag))
    for key,v in d.items():
        if key.startswith('test-'):
            s,a = key.split('-')[1:]
            tests.append(dict(seed=s,arm=a,device='A800',steps=v['steps'],repeat_max=v['resume'],
                              loss_delta=v['resume_loss'],history_loss_max=v['diff'] if a=='A' else 'NA'))
        elif 'chunks' in v:
            assert v['steps']==1000
            entry(key,'A800',v['chunks'],v['health'])
    for path in sorted((root/'backup/standby').glob('*/done.json')):
        folder = path.parent
        done = json.loads(path.read_text())
        trace = folder/'trace.jsonl'
        assert done['trace']==sha(trace)
        logs = [json.loads(l) for l in trace.read_text().splitlines()]
        s,a = folder.name.split('-')
        start = 0 if a in ('Anew','Fixed') else 1000
        ref = json.loads((root/f'portable/{s}.json').read_text())['trace']
        assert len(logs)==4000-start and all(r['step']==i+1 and r['batch']==ref[i]['batch']
                                                for i,r in enumerate(logs,start))
        h = {r['step']:[r['health'],r['anchor'],r['flag']] for r in logs if 'flag' in r}
        entry(folder.name,'3090',[chunk(logs[i:i+100]) for i in range(0,len(logs),100)],h)
        test = root/'backup/smoke'/folder.name
        if test.exists():
            f = test/'trace.jsonl'
            assert sha(f)==json.loads((test/'done.json').read_text())['trace']
            v = [json.loads(l) for l in f.read_text().splitlines()]
            assert len(v)==20
            tests.append(dict(seed=s,arm=a if a!='A' else 'Ahost',device='3090',steps=20,
                              repeat_max=max(r.get('resume_max',0) for r in v),loss_delta='pass',
                              history_loss_max=max(r.get('diff',0) for r in v) if a in ('A','Anew') else 'NA'))
    assert all(not r['flag'] for r in health)
    for s in SEEDS:
        for step in range(100,4001,100):
            z = {r['arm']:r for r in chunks if r['step']==step and r['seed']==str(s)}
            if {'G','Q','RG','RQ'} <= z.keys():
                assert len({z[k]['delete'] for k in ['G','Q','RG','RQ']})==1
                for k in ['G','Q']:
                    assert z[k]['weight_kept']==z['R'+k]['weight_kept']
    save(out,'train100',chunks)
    save(out,'health',health)
    save(out,'smoke',tests)

def population(root,out):
    z = np.load(root/'population.npz')
    rows = []
    for k in ['other','far','nn']:
        a = z[k]
        good = a[:,0]>=0
        values = a[good].ravel()
        _,counts = np.unique(values,return_counts=True)
        rows.append(dict(mapping=k,unit='mask_window' if k=='nn' else 'window',queries=len(a),
                         eligible=good.sum(),assignments=len(values),unique=len(counts),
                         reuse=1-len(counts)/len(values),max_reuses=counts.max(),
                         distinct_three=np.mean([len(set(r))==3 for r in a[good]])))
    save(out,'donors',rows)

if __name__=='__main__':
    for fn in (history,training,population):
        fn(Path(sys.argv[1]),Path(sys.argv[2]))
