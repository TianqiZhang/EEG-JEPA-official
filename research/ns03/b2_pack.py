"""Send only the additional B2 windows; retain the registered B2 row order."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from .common import Q, WORK, write_json
from .stage import DATA, FIT, materialize, read_plan

BASE=Q['arms']['B1']
TOTAL=Q['arms']['B2']
SIZE=96000
PART=DATA/'extension.npy'
MAP=DATA/'from_b1.npy'
META=DATA/'extension.json'


def nesting(small,big):
    pos=np.searchsorted(big,small)
    assert np.all(np.diff(pos)>0) and np.array_equal(big[pos],small)
    mask=np.zeros(len(big),bool)
    mask[pos]=True
    return mask


def pack():
    small,big=read_plan('B1'),read_plan('B2')
    mask=nesting(small,big)
    if any(p.exists() for p in (PART,MAP,META)):
        raise FileExistsError('extension already started')
    np.save(MAP,mask)
    value=materialize('B2',big[~mask],Path(os.environ['ATLAS'])/'fit.npy',PART,FIT)
    assert PART.stat().st_size==(TOTAL-BASE)*SIZE+128
    write_json(META,dict(arm='B2',source=FIT,plan=Q['plans']['B2'],base=Q['plans']['B1'],
                         channels=Q['channels'],unit='uV/100',windows=TOTAL,extension=value))
    print('complete',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    with (WORK/'stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pack()


def stream(offset):
    """Only completed rows may be sent. Final chunk requires a successful source seal."""
    log=WORK/'extension.log'
    total=(TOTAL-BASE)*SIZE+128
    assert 0<=offset<=total
    with PART.open('rb',buffering=0) as f:
        f.seek(offset)
        while offset<total:
            lines=log.read_text().splitlines()
            if 'Traceback' in '\n'.join(lines): raise RuntimeError('source packing failed')
            done=META.exists()
            bound=total if done else min(total-1,128+SIZE*max(
                [int(line.split()[2]) for line in lines if line.startswith('B2 ')]+[0]))
            if bound<=offset:
                time.sleep(3)
                continue
            while offset<bound:
                chunk=f.read(min(2**20,bound-offset))
                if not chunk: raise EOFError
                sys.stdout.buffer.write(chunk)
                offset+=len(chunk)


def merge_chunk(mask,base,extra):
    assert mask.dtype==bool and mask.ndim==1
    assert mask.sum()==len(base) and len(mask)==len(base)+len(extra)
    assert base.shape[1:]==extra.shape[1:]==(15,8,200)
    assert base.dtype==extra.dtype==np.float32
    out=np.empty((len(mask),15,8,200),dtype='f4')
    out[mask]=base
    out[~mask]=extra
    return out


def assemble():
    """Merge streamed prefixes into an unpublished file. Never expose a partial arm."""
    from .train import load_data
    from .tu_check import valid
    base,seal=load_data('B1')
    mask=np.load(DATA/'layout.npy',allow_pickle=False)
    assert mask.shape==(TOTAL,) and mask.dtype==bool and mask.sum()==BASE
    tmp=DATA/'B2.pending.npy'
    final=DATA/'B2.npy'
    assert not final.exists() and not (DATA/'B2.json').exists()
    tmp.touch(exist_ok=False)
    data=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(TOTAL,15,8,200))
    source=PART if PART.exists() else DATA/'extension.incoming'
    with source.open('rb',buffering=0) as src:
        version=np.lib.format.read_magic(src)
        assert version==(1,0)
        shape,order,dtype=np.lib.format.read_array_header_1_0(src)
        assert not order and shape==(TOTAL-BASE,15,8,200) and dtype==np.float32
        assert src.tell()==128
        b=0
        for start in range(0,TOTAL,512):
            take=mask[start:start+512]
            count=int(take.sum())
            length=(len(take)-count)*SIZE
            while os.fstat(src.fileno()).st_size<src.tell()+length:
                time.sleep(3)
            raw=src.read(length)
            assert len(raw)==length
            extra=np.frombuffer(raw,dtype='f4').reshape(-1,15,8,200)
            block=merge_chunk(take,base[b:b+count],extra)
            if not valid(block).all(): raise ValueError(f'invalid merged EEG near {start}')
            data[start:start+len(take)]=block
            b+=count
            if start%25600==0: print('merged',start+len(take),flush=True)
        assert b==BASE and src.tell()==128+(TOTAL-BASE)*SIZE
        while not PART.exists(): time.sleep(2)
        assert os.path.samestat(os.fstat(src.fileno()),PART.stat())
        assert PART.stat().st_size==src.tell()
    assert np.array_equal(mask,np.load(MAP,allow_pickle=False))
    record=json.loads(META.read_bytes())
    assert record['arm']=='B2' and record['source']==FIT and record['plan']==Q['plans']['B2']
    assert record['base']==seal['plan'] and record['channels']==Q['channels']
    assert record['unit']=='uV/100' and record['windows']==TOTAL
    record['base_data']=seal['data']
    data.flush()
    assert tmp.stat().st_size==data.offset+data.nbytes
    tmp.chmod(0o400)
    tmp.rename(final)
    write_json(DATA/'B2.json',record)
    print('ready',time.ctime(),flush=True)
