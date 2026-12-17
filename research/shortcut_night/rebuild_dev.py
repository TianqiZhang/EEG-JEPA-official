"""Reconstruct only the four admitted DEV caches on a host with the official snapshot."""
from pathlib import Path
import sys
from research import eyes, imagery, scales, ns01_data

def build(private,root,bids,task):
    db = private/f'records-{ns01_data.DB}.sqlite'
    assert db.is_file() and not private.is_relative_to(Path(eyes.__file__).resolve().parents[1])
    if task=='words':
        ns01_data.main(private,root,bids/'on007172',private/'ns01words')
        return
    out = private/task
    out.mkdir(mode=0o700)
    if task=='eyes':
        eyes.extract(db,root,out)
    if task=='mi':
        imagery.extract(db,root,bids/'nm000246',out)
    if task=='sleep':
        scales.extract(task,db,root,bids,out)

if __name__=='__main__':
    assert sys.argv[4] in ('eyes','mi','sleep','words')
    build(*(Path(v).resolve() for v in sys.argv[1:4]),sys.argv[4])
