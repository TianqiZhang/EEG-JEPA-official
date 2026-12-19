"""Fixed-center DEV control with shared, label-independent templates."""
import os
from pathlib import Path
import numpy as np
import torch
from research.ns02 import evaluate as e
from research.ns02.results import SEEDS, tag, stats, save
from research.ns02.core import Nested

CELLS = ('init', 'A0', 'A4', 'A5')
TASKS = ('words', 'picture')


def readout(net, x, center):
    h = net(x / 100)[-1]
    return h.reshape(len(x), 19, x.shape[2], -1)[:, :, center].flatten(1)


@torch.inference_mode()
def features(net, x, template):
    result = []
    for event in torch.from_numpy(x).split(16):
        wave = event.to(next(net.parameters()).device).reshape(len(event), 19, 1, 200)
        if template is None:
            z = readout(net, wave, 0)
        else:
            batch = template.expand(len(event), -1, -1, -1).clone()
            batch[:, :, 14:15] = wave
            z = readout(net, batch, 14)
        result.append(z.cpu().numpy())
    return np.concatenate(result)


def score(z, y, who, test, draws):
    return np.stack([e.ba(e.ns.predict(e.ns.kernel(z, ix, test), y[ix]),
                          y[test], who[test]) for ix in draws])


def summarize(task, scores):
    rows = []
    for name, v in scores.items():
        rows.append(dict(task=task, contrast=name, **stats(v.mean(1))))
    return rows


def main():
    pool = Nested(500)
    templates = torch.from_numpy(pool.data[[0, 20000, 40000]].copy()).cuda()
    out = Path('context')
    out.mkdir(exist_ok=True)
    table = []
    for task in TASKS:
        x, y, who, test, plans = e.read(task)
        draws = plans['16']
        assert len(draws) == 20
        bank = {}
        for cell in CELLS:
            scores = []
            for seed in SEEDS:
                name = tag(cell, seed)
                dest = out / f'{name}.{task}.npz'
                state, digest = e.checkpoint(name)
                with np.load(Path('frozen') / f'{name}.{task}.npz') as ref:
                    assert ref['sha'] == digest
                    expected = ref['Z_16']
                if not dest.exists():
                    net = e.EEGJEPA().context_encoder
                    net.load_state_dict(state, strict=True)
                    net.eval()
                    cpu = score(features(net, x[:, -1], None), y, who, test, draws)
                    np.testing.assert_array_equal(cpu, expected)
                    net.cuda()
                    baseline = score(features(net, x[:, -1], None), y, who, test, draws)
                    print("GPU deviations", task, name, int((baseline != expected).sum()), baseline.size, flush=True)
                    values = [baseline]
                    for bg in templates:
                        with torch.inference_mode():
                            control = readout(net, bg.expand(2, -1, -1, -1).contiguous(), 14)
                            torch.testing.assert_close(control[0], control[1])
                        # Constant features have zero trace. Balanced intercept predicts one class.
                        np.testing.assert_allclose(e.ba(np.zeros_like(y[test]), y[test], who[test]), 50)
                        values.append(score(features(net, x[:, -1], bg), y, who, test, draws))
                    e.atomic(dest, sha=digest, cpu=cpu, scores=np.stack(values))
                with np.load(dest) as d:
                    assert d['sha'] == digest
                    np.testing.assert_array_equal(d['cpu'], expected)
                    scores.append(d['scores'])
                print(task, name, 'ok', flush=True)
            a = np.stack(scores)
            bank[cell] = a[:, 0]
            bank[cell+'_ctx'] = a[:, 1:].mean(1)
            bank[cell+'_change'] = bank[cell+'_ctx'] - bank[cell]
            for j in range(3):
                bank[f'{cell}_t{j}'] = a[:, j+1]
        for ref in ('init','A0','A4'):
            for suffix in ('', '_ctx', '_change', '_t0', '_t1', '_t2'):
                bank[f'A5-{ref}{suffix}'] = bank['A5'+suffix] - bank[ref+suffix]
        table.extend(summarize(task, bank))
        save(Path('tables'), 'context', table)


if __name__ == '__main__':
    os.umask(0o077)
    torch.set_num_threads(2)
    main()
