"""Verify sealed plans, DEV inputs and sampled projections on CPU without fitting."""
import json
import os
from pathlib import Path
import numpy as np
from research.shortcut_night.summarize import save
from .common import TABLES, WORK, Q, digest, sha
from .evaluate import TASKS, dataset
from .pools import P, TU, FIT, checked_mask
from .stage import read_plan, select
from .tu_check import valid


def verify():
    base = Path('pool_v1')
    assert digest(base/'2500.json')==TU
    source = json.loads((base/'2500.json').read_bytes())['data']
    ok = [checked_mask('tu',source,900000), checked_mask('atlas',FIT,1152000)]
    arrays = [np.memmap(base/'train.f32',dtype='f4',mode='r',shape=(300000,19,30,200)),
              np.load(Path(os.environ['ATLAS'])/'fit.npy',mmap_mode='r')]
    assert set(Q['plans'])==set(Q['arms'])
    report, groups, indices = [],{},{}
    for arm in Q['plans']:
        ix = indices[arm] = read_plan(arm)
        with np.load(P/f'{arm}.npz') as plan:
            groups[arm] = plan['group']
        atlas = int(arm!='B0')
        assert ok[atlas][ix].all()
        ids = ix[np.linspace(0,len(ix)-1,32,dtype=int)]
        y = select(arrays[atlas],ids,atlas)
        assert valid(y).all() and y.shape==(32,15,8,200)
        err = float(abs(y.mean(1)).max())
        assert err<1e-5
        report.append(dict(arm=arm,checked=len(ix),sample=len(y),car_error=err,
                           sample_hash=sha(y.tobytes())))
    np.testing.assert_array_equal(np.bincount(groups['B0']),np.bincount(groups['B1']))
    if 'B2' in indices:
        pos = np.searchsorted(indices['B2'],indices['B1'])
        np.testing.assert_array_equal(indices['B2'][pos],indices['B1'])
        np.testing.assert_array_equal(groups['B2'][pos],groups['B1'])
    hashes = json.loads((WORK/'dev.json').read_bytes())
    assert hashes==Q['dev'] and source==Q['tu_source']
    for task in TASKS:
        assert dataset(task)[1]==hashes[task]
    save(TABLES,'preflight',report)
    print('CPU preflight passed',list(indices),TASKS,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    verify()
