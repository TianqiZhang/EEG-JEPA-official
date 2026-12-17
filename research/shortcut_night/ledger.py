"""Build a local private ledger for audit. No subject/record names or paths in exports."""
from night import *
from cache import graph, CHANNELS

def ledger():
    p = torch.load('panel.pt',weights_only=False)
    a = p['ids']
    ref = p['ref']
    nn = torch.load('nn.pt',weights_only=False)
    data = dict(who=p['who'][a],ref=p['who'][ref],dig=p['dig'],other=p['other'],far=p['far'],
                nn=np.concatenate([row[0] for row in nn]),axes=np.isfinite(graph()[1,::30,::30]))
    np.savez('population.npz',**data)
    master = {}
    for s in SPEC['seeds']:
        for arm in (['A','B'] if s==42 else ['A']):
            path = origin(s,arm)
            cfg = json.loads((path/'config.json').read_text())['cfg']
            base = json.loads((origin(s)/'config.json').read_text())['cfg']
            diff = {k:cfg[k] for k in cfg if base[k]!=cfg[k]}
            trace = [json.loads(r) for r in (path/'trace.jsonl').read_text().splitlines()]
            master[f'{s}-{arm}'] = dict(changes=diff,seconds=sum(r['seconds'] for r in trace),
                    samples=[r['batch'] for r in trace],init=json.loads((path/'config.json').read_text())['init'])
    for s in SPEC['seeds']:
        for arm in ['A','R','G','Q','RQ','RG','RMS','Fixed']:
            for test in [True,False]:
                key = ('test-' if test else '')+f'{s}-{arm}'
                folder = Path(key)
                trace = folder/'trace.jsonl'
                if not trace.exists():
                    continue
                rows = [json.loads(l) for l in trace.read_text().splitlines()]
                assert all(r['step']==i+1 and r['batch']==master[f'{s}-A']['samples'][i] for i,r in enumerate(rows))
                cols = ('pred','context','vc','grad','loss','seconds','peak','delete','rms','weights')
                chunks = []
                for i in range(0,len(rows),100):
                    batch_rows = rows[i:i+100]
                    values = {k:np.mean([r[k] for r in batch_rows],axis=0).tolist() for k in cols}
                    values.update(step=i+len(batch_rows),clip=np.mean([r['grad']>1 for r in batch_rows]),
                                  peak=max(r['peak'] for r in batch_rows))
                    chunks.append(values)
                checkpoints = {r['step']:[r['health'],r['anchor'],r['flag']] for r in rows if 'flag' in r}
                master[key] = dict(chunks=chunks,health=checkpoints,steps=len(rows),trace=sha(trace),
                       seconds=sum(r['seconds'] for r in rows),resume=max(r.get('resume_max',0) for r in rows),
                       diff=max(r.get('diff',0) for r in rows),resume_loss=max(r.get('resume_loss',0) for r in rows))
    for k in ['A','B']:
        assert len(master['42-'+k]['samples'])==4000
    same = master['42-A']['samples']==master['42-B']['samples']
    for v in master.values():
        v.pop('samples',None)
    atomic('training.json',dict(pairB=same,arms=master))
    print(same,master['42-B']['changes'],len(master))

if __name__=='__main__':
    ledger()
