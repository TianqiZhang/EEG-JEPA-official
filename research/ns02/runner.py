"""Select the validated input stream for newly launched trajectories."""
import os,sys,json
from pathlib import Path
from research.ns02 import core
from research.ns02.core import Nested, equal
from research.ns02.feed import stream

if __name__=='__main__':
    os.umask(0o077)
    tag=sys.argv[1]
    if tag=='seal':
        core.seal(int(sys.argv[2]))
    elif tag=='verify':
        core.verify()
    else:
        proof=Path('feed.json')
        if proof.exists():
            assert json.loads(proof.read_text())['matches']==150
            core.mask_stream=stream
            print('validated 8-worker prefetch',flush=True)
        core.train(tag)
