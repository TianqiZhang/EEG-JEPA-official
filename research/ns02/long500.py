"""A6 uses exactly A3's data, A5's schedule and the frozen NS02 training implementation."""
import json
import os
from pathlib import Path
import sys
from research.ns02 import core, feed


def register():
    q = core.QUEUE
    assert q['seeds'] == [42, 137, 3072] and q['batch'] == 128 and q['arm'] == 'A'
    cells = {c['id']: c for c in q['cells']}
    cell = dict(cells['A3'], id='A6', steps=cells['A5']['steps'])
    assert cell == dict(id='A6', hours=500, windows=60000, steps=100000)
    core.QUEUE = dict(q, cells=[*cells.values(), cell])
    core.mask_stream = feed.stream


def main(seed):
    register()
    assert seed in core.QUEUE['seeds']
    assert json.loads(Path('feed.json').read_text())['matches'] == 150
    target = f'A6.{seed}'
    assert not Path('runs', target, 'complete.json').exists()
    a3, a5 = [json.loads(Path('runs', f'{name}.{seed}', 'complete.json').read_text())
              for name in ('A3', 'A5')]
    assert a3['pool'] == json.loads(Path('locked.json').read_text())['500']
    assert a3['init'] == a5['init'] and a3['code'] == a5['code'] == core.sha(Path(core.__file__).read_bytes())
    core.train(target)
    cfg = json.loads(Path('runs', target, 'complete.json').read_text())
    assert cfg['init'] == a3['init'] and cfg['pool'] == a3['pool']
    print('complete', target, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main(int(sys.argv[1]))
