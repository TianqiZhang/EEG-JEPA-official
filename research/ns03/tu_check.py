"""Check the full NS02 parent once for valid 8-second positions, no GPU."""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from .common import WORK, OLD, car, digest, write_json
from .pools import TU


def valid(y):
    ptp = np.ptp(y.reshape(len(y),15,1600),axis=2)
    return (np.isfinite(ptp) & (ptp>=.001) & (ptp<=5)).all(1)


def release(f):
    if hasattr(os,'posix_fadvise'):
        end = f.tell()
        os.posix_fadvise(f.fileno(),max(0,end-134217728),min(end,134217728),os.POSIX_FADV_DONTNEED)


def main():
    base = Path('pool_v1')
    assert digest(base/'2500.json')==TU
    source = json.loads((base/'2500.json').read_bytes())['data']
    h = hashlib.sha256()
    eligible = []
    start = time.monotonic()
    with (base/'train.f32').open('rb') as f:
        for i in range(0,300000,128):
            buf = f.read(min(128,300000-i)*456000)
            h.update(buf)
            block = np.frombuffer(buf,dtype='f4').reshape(-1,19,30,200)
            x = block[:,OLD,:24].reshape(len(block),15,3,1600).transpose(0,2,1,3)
            y = car(x.reshape(-1,15,1600))/100
            eligible.append(valid(y))
            if i%25600==0: print(i,round(time.monotonic()-start,1),flush=True)
            release(f)
    ok = np.concatenate(eligible)
    assert h.hexdigest()==source and len(ok)==900000
    path=WORK/'tu-ok.npy'
    np.save(path,ok)
    info=dict(total=len(ok),valid=int(ok.sum()),sha=digest(path),source=source)
    write_json(WORK/'tu-ok.json',info)
    print(info,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    main()
