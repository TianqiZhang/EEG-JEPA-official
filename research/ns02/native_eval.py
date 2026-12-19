"""Paired true-context controls, only in admitted DEV intersections."""
from pathlib import Path
import os
import sys
import numpy as np
import torch
from research.ns02 import evaluate as e
from research.ns02.context import CELLS, TASKS, readout, score
from research.ns02.native import SPANS
from research.ns02.results import tag, stats, save, SEEDS
from research.p01 import DRAWS


def eligible(y, person):
    return np.intersect1d(person[y==0], person[y==1])


def plans(y, person, test):
    ids = np.unique(person[~test])
    assert not np.intersect1d(ids, person[test]).size
    draws = []
    for seed in DRAWS:
        rng = np.random.default_rng(seed)
        selected = rng.permutation(ids)[:16]
        ix = np.array([rng.choice(np.flatnonzero((person==i) & (y==c)))
                       for i in selected for c in (0,1)])
        assert len(ix)==32 and not test[ix].any() and y[ix].sum()==16
        draws.append(ix)
    assert len(draws)==20
    return np.stack(draws)


@torch.inference_mode()
def run(net, waves, pos, fill):
    out = {k:[] for k in ('isolated','real','zero','fixed')}
    for batch in torch.from_numpy(waves).split(16):
        x = batch.cuda()
        out['isolated'].append(readout(net,x[:,:,pos:pos+1].contiguous(),0).cpu().numpy())
        out['real'].append(readout(net,x,pos).cpu().numpy())
        x[:,:,pos] = 0.
        out['zero'].append(readout(net,x,pos).cpu().numpy())
        x[:,:,pos] = fill
        out['fixed'].append(readout(net,x,pos).cpu().numpy())
    return {k:np.concatenate(v) for k,v in out.items()}


def evaluate(task, width, idx, waves, y, person, test):
    pos = SPANS[width]
    design = plans(y,person,test)
    fill = torch.tensor(np.memmap('pool_v1/train.f32',mode='r',dtype='f4',
                                  shape=(19,30,200))[:,14].copy(),device='cuda')
    by_cell = {}
    for cell in CELLS:
        paths = []
        for seed in SEEDS:
            name = tag(cell,seed)
            dst = Path('native')/f'{task}-{width}-{name}.npz'
            state,digest = e.checkpoint(name)
            if not dst.exists():
                net = e.EEGJEPA().context_encoder
                net.load_state_dict(state,strict=True)
                z = run(net.eval().cuda(),waves,pos,fill)
                scores = {k:score(v,y,person,test,design) for k,v in z.items()}
                e.atomic(dst,sha=digest,idx=idx,design=design,**scores)
            with np.load(dst) as d:
                assert d['sha']==digest
                np.testing.assert_array_equal(d['idx'],idx)
                np.testing.assert_array_equal(d['design'],design)
                paths.append({k:d[k] for k in ('isolated','real','zero','fixed')})
            print(task,width,name,flush=True)
        vals = {k:np.stack([p[k] for p in paths]) for k in paths[0]}
        for k in ('isolated','zero','fixed'):
            vals['real-'+k] = vals['real'] - vals[k]
        for k in ('zero','fixed'):
            vals[k+'-chance'] = vals[k] - 50.
        by_cell[cell] = vals
    for ref in ('init','A0','A4'):
        by_cell['A5-'+ref] = {k:v-by_cell[ref][k] for k,v in by_cell['A5'].items()
                              if 'chance' not in k}
    return [dict(task=task,width=width,model=c,arm=k,**stats(v.mean(1)))
            for c,vals in by_cell.items() for k,v in vals.items()]


def main(tasks):
    for task in tasks:
        assert task in TASKS
        x,y,who,test,_ = e.read(task)
        coverage, table = [], []
        for width,pos in SPANS.items():
            with np.load(f'native/{task}-{width}.npz') as data:
                ix, waves = data['ix'], data['waves']
            np.testing.assert_array_equal(waves[:,:,pos],x[ix,-1])
            people = eligible(y[ix],who[ix])
            keep = np.isin(who[ix],people)
            idx = ix[keep]
            fit,n = [len(np.unique(who[idx][test[idx]==t])) for t in (False,True)]
            passed = fit>=32 and n>=20
            row = dict(task=task,width=width,total=len(x),accepted=len(ix),paired=len(idx),
                       fit=fit,test=n,admitted=passed)
            print(row,flush=True)
            coverage.append(row)
            save(Path('tables'),task+'_native_coverage',coverage)
            if passed:
                table.extend(evaluate(task,width,idx,waves[keep],y[idx],who[idx],test[idx]))
                save(Path('tables'),task+'_native',table)


if __name__=='__main__':
    os.umask(0o077)
    torch.set_num_threads(2)
    main(sys.argv[1:] or TASKS)
