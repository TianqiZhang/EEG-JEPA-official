"""Rebuild DEV in place on the authorized training machine, no cache transfer."""
from pathlib import Path
import os,sys
from research import eyes,scales,imagery,ns01_data,p01
from research.ns02.dev import export

def main(platform,bids):
    private=Path('dev').resolve()
    private.mkdir(exist_ok=True)
    db=private/f'records-{ns01_data.DB}.sqlite'
    if not db.exists():
        src=platform/'training/snapshots/records-20261215-234144.sqlite'
        db.write_bytes(src.read_bytes())
    assert p01.sha(db.read_bytes())==ns01_data.DB
    root=platform/'datasets'
    for task in ('eyes','sleep','mi','erp','ns01words'):
        out=private/task
        if (out/('data.npz' if task=='ns01words' else 'mi.npz' if task=='mi' else 'pairs.npz')).exists():
            continue
        if task!='ns01words': out.mkdir(exist_ok=True)
        if task=='eyes': eyes.extract(db,root,out)
        elif task=='mi': imagery.extract(db,root,bids/'nm000246',out)
        elif task=='ns01words': ns01_data.main(private,root,bids/'on007172',out)
        else: scales.extract(task,db,root,bids,out)
    (private/'p01').mkdir(exist_ok=True)
    p01.audit(private,bids,private/'p01')
    export(private,Path('ns02dev'))

if __name__=='__main__':
    os.umask(0o077)
    main(*[Path(v).resolve() for v in sys.argv[1:]])
