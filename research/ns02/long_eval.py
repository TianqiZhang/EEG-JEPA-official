"""Collect the registered A6 contrasts only once all paired files exist."""
from pathlib import Path
import os
import time
import numpy as np
import torch
from research.ns02.results import SEEDS, tag, save, stats
from research.ns02.tasks import CORE
from research.ns02.evaluate import freeze


def collect():
    rows = []
    for task in CORE + ('picture',):
        values = {}
        for cell in ('A3','A4','A5','A6'):
            scores = []
            for seed in SEEDS:
                name = tag(cell, seed) if cell != 'A6' else f'A6.{seed}.100000'
                with np.load(Path('frozen') / f'{name}.{task}.npz') as z:
                    scores.append(z['Z_16'])
            values[cell] = np.stack(scores)
        values['A5-A6'] = values['A5'] - values['A6']
        values['A6-A3'] = values['A6'] - values['A3']
        values['A4-A3'] = values['A4'] - values['A3']
        values['interaction'] = values['A5-A6'] - values['A4-A3']
        for key, a in values.items():
            assert a.shape[:2] == (3,20)
            rows.append(dict(task=task, contrast=key, **stats(a.mean(1))))
    save(Path('tables'), 'long500', rows)


if __name__ == '__main__':
    os.umask(0o077)
    torch.set_num_threads(2)
    done = set()
    while len(done) < len(SEEDS):
        for seed in SEEDS:
            if seed in done or not Path('runs',f'A6.{seed}','complete.json').is_file():
                continue
            for task in CORE + ('picture',):
                freeze(f'A6.{seed}.100000',task,'cpu')
            done.add(seed)
        if len(done) < len(SEEDS):
            time.sleep(120)
    collect()
    print('complete', flush=True)
