"""Sequential, read-only verification of fit. Never open Atlas validation data."""
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from .common import WORK, digest, write_json
from .pools import atlas, FIT, project
from .tu_check import valid


def main():
    root = Path(os.environ['ATLAS'])
    groups,_,_ = atlas(root)
    n = 1152000
    ok = np.zeros(n,dtype=bool)
    for ids in groups.values():
        ok[ids]=True
    before = int(ok.sum())
    path = root/'fit.npy'
    a = np.load(path,mmap_mode='r')
    assert a.flags.c_contiguous
    h = hashlib.sha256()
    seen = set()
    duplicate = 0
    start = time.monotonic()
    with path.open('rb') as f:
        h.update(f.read(a.offset))
        for i in range(0,n,256):
            raw = f.read(256*16*1600*4)
            h.update(raw)
            ids = np.flatnonzero(ok[i:i+256])
            if len(ids):
                y = project(np.frombuffer(raw,dtype='f4').reshape(-1,16,8,200)[ids],True)
                ok[i+ids] = valid(y)
                for j,w in zip(i+ids,y):
                    if not ok[j]: continue
                    key = hashlib.sha256(w.tobytes()).digest()
                    if key in seen:
                        duplicate += 1
                        ok[j] = False
                    seen.add(key)
            if i%51200==0: print(i,round(time.monotonic()-start,1),flush=True)
        assert not f.read(1)
    assert h.hexdigest()==FIT and ok.sum()==len(seen)
    dst = WORK/'atlas-ok.npy'
    np.save(dst,ok)
    info = dict(total=n,eligible=before,valid=int(ok.sum()),duplicate=duplicate,
                sha=digest(dst),source=FIT)
    write_json(WORK/'atlas-ok.json',info)
    print(info,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    main()
