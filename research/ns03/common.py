"""NS03 private workspace layout, geometry and read-only contracts."""
import hashlib
import json
from pathlib import Path
import numpy as np
from research.ns02.capacity import HOLD
from research.pilot import CHANNELS

HERE = Path(__file__).resolve().parent
Q = json.loads((HERE / 'queue.json').read_bytes())
WORK = Path('ns03')
TABLES = WORK/'tables'
CH = Q['channels']
ATLAS = 'FP1 FP2 F3 F4 FZ C3 C4 CZ P3 P4 PZ O1 O2 F7 F8 OZ'.split()
OLD = [CHANNELS.index(c) for c in CH]
NEW = [ATLAS.index(c) for c in CH]
EXCLUDE = {k[-6:] for k in HOLD.union(Q['reserve'])}
assert not Q['open_r07'] and Q['scope']=='DEV' and len(set(CH))==15 and set(NEW)==set(range(15))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def car(x):
    # Last two axes are channels and flattened time.
    assert x.shape[-2]==15
    return (x-x.mean(-2,keepdims=True,dtype=np.float64)).astype('f4')


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,sort_keys=True,allow_nan=False))
    tmp.replace(path)
