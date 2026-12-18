"""Check exact raw-window overlaps and inclusion counts. Never export digests."""
import json
import numpy as np
from guard_encode import data, digest, ROOT
from summarize import save


def audit():
    pool = np.load('population.npz')['dig']
    assert pool.shape == (12000,) and pool.dtype.itemsize == 32
    seen = {v.tobytes().hex() for v in pool.view('V32')}
    assert len(seen) == 12000
    for task in ('eyes', 'sleep'):
        x, _ = data(task)
        other = {digest(w.tobytes()) for w in x}
        assert len(other) == len(x) and not seen.intersection(other)
        seen.update(other)
    excluded = set()
    for flag in (False, True):
        excluded.update(json.loads((ROOT / f'overlap{flag}.json').read_text()))
    assert len(excluded) == 4
    rows = []
    for name, units in [('on003602', 63), ('nm000114', 63), ('on006040', 28)]:
        source = set()
        for suffix in ('', '_wide'):
            task = name + suffix
            with np.load(ROOT / f'{task}.npz') as d:
                x, fit, ledger = d['x'], d['fit'], d['ledger']
            assert x.shape == (len(fit), 2, 19, 6000)
            assert np.isfinite(x).all() and abs(x).max() < (300 if suffix else 100)
            assert np.ptp(x, axis=-1).min() > 1e-6
            hashes = [digest(w.tobytes()) for w in x.reshape(-1,19,6000)]
            assert hashes == ledger[..., -1].ravel().tolist()
            assert len(set(hashes)) == len(hashes) and not seen.intersection(hashes)
            source.update(hashes)
            peaks = abs(x).max((2,3))
            eligible = fit.sum() >= 16 and (~fit).sum() >= 5
            rows.append(dict(task=task, candidates=units, fit=fit.sum(), test=(~fit).sum(),
                             duplicate_union=len(excluded) if name=='nm000114' else 0,
                             cross_source_exact=0, scored=int(eligible),
                             median_open_uv=float(np.median(peaks[:,0])) if eligible else 'NA',
                             median_closed_uv=float(np.median(peaks[:,1])) if eligible else 'NA'))
        seen.update(source)
    save(ROOT / 'tables', 'audit', rows)


def check_states():
    import torch
    from guard_encode import weights
    from summarize import SEEDS
    for s in SEEDS:
        for arm in ('Ahost', 'R', 'Q', 'G', 'RMS', 'RQ', 'RG'):
            state = ROOT.parent / 'backup' / 'standby' / f'{s}-{"A" if arm=="Ahost" else arm}' / 'step-4000.pt'
            bank = torch.load(state, map_location='cpu', weights_only=False)['model']
            student = {k.removeprefix('context_encoder.'):v for k,v in bank.items()
                       if k.startswith('context_encoder.')}
            exported, _ = weights(s, arm)
            assert student.keys() == exported.keys() and student
            assert all(torch.equal(v, exported[k]) for k,v in student.items())


if __name__ == '__main__':
    audit()
    check_states()
