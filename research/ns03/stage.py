"""Build an immutable training array in the private workspace. No validation splits."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
from .common import Q, WORK, digest, write_json, sha
from .tu_check import valid, release
from .pools import P, TU, FIT, project

DATA = WORK/'data'
COUNTS = {True:1152000,False:300000}


def read_plan(arm):
    path = P/f'{arm}.npz'
    if digest(path)!=Q['plans'][arm]: raise ValueError('plan hash')
    with np.load(path) as z:
        ix = z['ix']
    assert len(ix)==Q['arms'][arm] and np.all(np.diff(ix)>0) and ix[0]>=0
    return ix


def select(block, ids, atlas):
    if atlas:
        return project(block[ids],True)
    # Advanced indexing of only the chosen 8 s spans, never the 6 s remainder.
    times = ids[:,None]%3*8+np.arange(8)
    x = block[ids[:,None]//3,:,times,:].transpose(0,2,1,3)
    return project(x,False)


def materialize(arm, ix, src, dst, expected):
    """One sequential source pass, including the NPY header in the Atlas hash."""
    atlas = arm!='B0'
    shape = (16,8,200) if atlas else (19,30,200)
    count = COUNTS[atlas]
    cols = int(np.prod(shape))
    data = np.lib.format.open_memmap(dst,mode='w+',dtype='f4',shape=(len(ix),15,8,200))
    source_hash, output_hash = hashlib.sha256(), hashlib.sha256()
    seen = set()
    written = 0
    with src.open('rb') as f:
        offset = src.stat().st_size-4*count*cols
        if atlas:
            source = np.load(src,mmap_mode='r')
            assert source.shape==(count,*shape) and source.dtype==np.float32
            assert source.flags.c_contiguous and offset==source.offset
        else:
            assert offset==0
        source_hash.update(f.read(offset))
        output_hash.update(header(dst,data.offset))
        for start in range(0,count,128):
            n = min(count-start,128)
            raw = f.read(n*cols*4)
            if not atlas: release(f)
            source_hash.update(raw)
            block = np.frombuffer(raw,dtype='f4').reshape(n,*shape)
            factor = 1 if atlas else 3
            stop = int(np.searchsorted(ix,(start+n)*factor))
            ids = ix[written:stop]-start*factor
            if len(ids):
                y = select(block,ids,atlas)
                if not valid(y).all():
                    raise ValueError('8 s QC failure')
                data[written:stop] = y
                output_hash.update(y.tobytes())
                seen.update(sha(v.tobytes()) for v in y)
                written = stop
            if start%25600==0: print(arm,start,written,flush=True)
        assert not f.read(1)
    data.flush()
    assert source_hash.hexdigest()==expected and len(seen)==written==len(data)
    return output_hash.hexdigest()


def header(path,n):
    with path.open('rb') as f:
        return f.read(n)


def stage(arm):
    DATA.mkdir(parents=True,exist_ok=True)
    final = DATA/f'{arm}.npy'
    seal = DATA/f'{arm}.json'
    ix = read_plan(arm)
    if final.exists() or seal.exists():
        raise FileExistsError('refuse to overwrite a staged arm')
    if shutil.disk_usage(DATA).free < len(ix)*96000+(40<<30):
        raise OSError('insufficient workspace')
    if arm=='B0':
        m = Path('pool_v1/2500.json')
        assert digest(m)==TU
        src,expected = m.parent/'train.f32',json.loads(m.read_text())['data']
    else:
        src,expected = Path(os.environ['ATLAS'])/'fit.npy',FIT
    part = DATA/f'{arm}.{Q["plans"][arm][:10]}.part.npy'
    part.touch(exist_ok=False)
    output = materialize(arm,ix,src,part,expected)
    assert digest(part)==output
    part.replace(final)
    record = dict(arm=arm,plan=Q['plans'][arm],source=expected,data=output,
                  windows=len(ix),channels=Q['channels'],unit='uV/100')
    write_json(seal,record)
    print('sealed',record,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('arm',choices=Q['arms'])
    args = parser.parse_args()
    with (WORK/'stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage(args.arm)
