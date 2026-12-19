"""NS02 post-audit sensitivity, primary budget only. Private working directory."""
import os, sys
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


if __name__ == '__main__':
    os.umask(0o077)
    run(*map(int, sys.argv[1:]))
