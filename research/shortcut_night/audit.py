"""Independent checks using the private per-window and per-draw arrays, no training access."""
from pathlib import Path
import csv, json, sys
import numpy as np

def check(root,out):
    population = np.load(root/'population.npz')
    who = population['who']
    assert not set(who)&set(population['ref'])
    assert len(set(population['dig']))==12000
    for task in ('eyes','sleep'):
        assert not set(np.load(root/f'{task}-panel.npz')['dig']) & set(population['dig'])
    table = list(csv.DictReader((out/'main.csv').open()))
    effects = []
    for seed in (42,137,3072):
        with np.load(root/f'main/{seed}-A-4000.npz') as d:
            loss = d['true_loss'].astype(float)
            mismatch = np.mean([d[f'other{i}_loss'].astype(float) for i in range(3)],axis=0)
        effects.append([np.mean(mismatch[:,who==p])-np.mean(loss[:,who==p]) for p in sorted(set(who))])
    def verify(rows,raw):
        assert len(rows)==1
        v = np.mean(raw,0)
        rng = np.random.default_rng(9000)
        boot = np.array([rng.choice(v,len(v)).mean() for i in range(2000)])
        actual = np.r_[v.mean(),np.quantile(boot,[.025,.975])]
        public = np.array([float(rows[0][k]) for k in ('mean','low','high')])
        err = abs(actual-public).max()
        assert err<1e-6
        return [*actual,err]
    first = verify([r for r in table if (r['metric'],r['arm'],r['step'],r['layer'])==
                    ('other_delta','A','4000','mean')],effects)
    second = []
    for seed in (42,137,3072):
        a,b = [np.load(root/f'transfer/{seed}-{k}-1000-sleep.npz')['Z12_16'] for k in ('R','A')]
        second.append((a-b).mean(0))
    rows = list(csv.DictReader((out/'transfer_paired.csv').open()))
    replay = verify([r for r in rows if (r['task'],r['comparison'],r['head'],r['budget'],r['step'])==
                     ('sleep','R-A','Z12','16','1000')],second)
    print('E1',first,'E6',replay)
    ledger = json.loads((root/'training.json').read_text())
    assert ledger['pairB'] and ledger['arms']['42-A']['init']==ledger['arms']['42-B']['init']
    for s in (42,137,3072):
        for a in ('A','R','Q','G','RG','RQ','RMS'):
            smoke = ledger['arms'][f'test-{s}-{a}']
            assert smoke['steps']==20 and smoke['resume']<1e-5 and smoke['diff']<1e-4
        for i in range(10):
            rows = [ledger['arms'][f'{s}-{k}']['chunks'][i] for k in ('G','Q','RG','RQ')]
            assert len(set(r['delete'] for r in rows))==1
            assert rows[0]['weights']==rows[2]['weights'] and rows[1]['weights']==rows[3]['weights']
    for mode in ('pilot','geo1'):
        path = Path(mode)/'42-A-4000.npz'
        x,y = np.load(root/path),np.load(root/'backup'/path)
        name = 'union_delta' if mode=='geo1' else 'true_loss'
        np.testing.assert_allclose(x[name],y[name],atol=1e-5,rtol=1e-4)
        print(mode,name,float(abs(x[name]-y[name]).max()))

if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
