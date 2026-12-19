"""NS02 post-audit sensitivity, primary budget only. Private working directory."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from research.ns02 import evaluate
from research.ns02.results import tag, stats, save
from research.ns02.tasks import CORE, SEEDS

CELLS = ('init', 'A0', 'A5')


def jobs():
    for j in range(20):
        for task in CORE:
            for seed in SEEDS:
                for cell in CELLS:
                    yield tag(cell, seed), task, 'full', '16', j


def run(rank, count):
    assert 0 <= rank < count
    torch.set_num_threads(2)
    for i, job in enumerate(jobs()):
        if i % count == rank:
            evaluate.adapt(*job)
    print('complete', rank, flush=True)


def variation(delta):
    """Descriptive population RMS around the grand mean, crossed seeds by draws."""
    assert delta.ndim == 2 and delta.shape[0] == 3 and np.isfinite(delta).all()
    draws = delta.mean(axis=0)
    seeds = delta.mean(axis=1)
    residual = delta - seeds[:, None] - draws + delta.mean()
    parts = dict(draw_sd=draws.std(), seed_sd=seeds.std(),
                 residual_rms=np.sqrt(np.mean(residual**2)))
    np.testing.assert_allclose(sum(v*v for v in parts.values()), delta.var(), atol=1e-10)
    return dict(**parts, positive=int((draws > 0).sum()), negative=int((draws < 0).sum()),
                minimum=draws.min(), median=np.median(draws), maximum=draws.max())


def load_bank(task, n):
    bank = {}
    for cell in CELLS:
        fits, frozen, simple = [], [], []
        for seed in SEEDS:
            name = tag(cell, seed)
            with np.load(Path('frozen') / f'{name}.{task}.npz') as z:
                digest = z['sha']
                frozen.append(z['Z_16'][:n])
                simple.append(z['simple_16'][:n])
            scores = []
            for j in range(n):
                with np.load(Path('adapt/full') / f'{name}.{task}.16.{j}.npz') as z:
                    np.testing.assert_array_equal(z['sha'], digest)
                    scores.append(z['ba'])
            fits.append(scores)
        bank[cell] = np.asarray(fits)
        bank[cell + '_frozen'] = np.asarray(frozen)
        if 'simple' in bank:
            np.testing.assert_array_equal(bank['simple'], simple)
        bank['simple'] = np.asarray(simple)
    np.testing.assert_array_equal(bank['simple'][0], bank['simple'][1])
    np.testing.assert_array_equal(bank['simple'][0], bank['simple'][2])
    assert all(v.shape == bank['A5'].shape and v.shape[:2] == (3, n) for v in bank.values())
    return bank


def summarize(n=20):
    assert n in (5, 20)
    rows, detail = [], []
    for task in CORE:
        bank = load_bank(task, n)
        for ref in ('init', 'A0', 'simple', 'A5_frozen'):
            v = bank['A5'] - bank[ref]
            for j, values in enumerate(v.mean(axis=2).T):
                detail.append(dict(task=task, ref=ref, draw=j, A5=bank['A5'][:, j].mean(),
                                   baseline=bank[ref][:, j].mean(), mean=values.mean(),
                                   **{f's{s}': val for s, val in zip(SEEDS, values)}))
            for start, end in [(0, 3), (0, 5), (5, 20), (0, 20)]:
                if end > n:
                    continue
                d = v[:, start:end]
                rows.append(dict(task=task, ref=ref, start=start, stop=end,
                                 A5=bank['A5'][:, start:end].mean(),
                                 baseline=bank[ref][:, start:end].mean(),
                                 **stats(d.mean(axis=1)), **variation(d.mean(axis=2))))
    if n == 20:
        save(Path('tables'), 'draw_summary', rows)
        save(Path('tables'), 'draw_detail', detail)
    return rows


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['summary']:
        summarize()
    else:
        run(*map(int, sys.argv[1:]))
