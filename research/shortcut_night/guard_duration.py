"""Post-hoc trajectory on the only eligible strict external source."""
from pathlib import Path
import json
import numpy as np
import torch
from guard_encode import data, p, ROOT, sha
from guard_score import contrasts
from summarize import save, SEEDS


@torch.no_grad()
def run():
    task = 'nm000114'
    x, fit = data(task)
    draws = p.designs('eyes', fit)['16']
    net = p.EEGJEPA().context_encoder.eval()
    rows, history = [], {}
    for t in (1000, 2000, 4000):
        def get(arm):
            scores = []
            for seed in SEEDS:
                if t == 4000:
                    z = np.load(ROOT/f'{task}-{seed}-{arm}.npz')['z']
                else:
                    file = Path(f'exports/{seed}-{arm}-{t}.pt')
                    assert sha(file) == json.loads(file.with_suffix('.json').read_text())['output']
                    net.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
                    z = torch.cat([net(v/100)[-1].mean(1) for v in torch.from_numpy(x).split(4)]).numpy()
                scores.append(p.score(z, fit, 1, draws).mean(0))
            return np.stack(scores)
        a, g, q = get('A' if t == 1000 else 'Ahost'), get('G'), get('Q')
        history[t] = {'G-A':g-a, 'Q-A':q-a, 'G-Q':g-q, 'A':a, 'G':g, 'Q':q}
        rows.extend(contrasts(task, t, history[t]))
        print(t, flush=True)
    change = {k:v-history[1000][k] for k,v in history[4000].items()}
    np.testing.assert_allclose(change['G-A']-change['Q-A'], change['G-Q'], atol=1e-10)
    rows.extend(contrasts(task, 'change', change))
    save(ROOT/'tables', 'duration_external', rows)


if __name__ == '__main__':
    torch.set_num_threads(2)
    run()
