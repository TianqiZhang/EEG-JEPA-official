"""Only if the first pass is exhausted: rotate over unselected QC-passing windows."""
import json,sys,time,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from research.ns02.pack import ordered,read,sha,DB
from research.ns02.release import main as release

def fetch(pair):
    row,offset=pair
    return read(row,offset)

def main():
    base=Path('pool_v1')
    while not (base/'complete').exists(): time.sleep(60)
    first=int((base/'complete').read_text())
    if first>=300000: return
    assert sha(Path('db').read_bytes())==DB
    files=list(ordered(Path('db')))
    entries=list(map(json.loads,(base/'ledger').read_text().splitlines()))
    assert len(entries)>=len(files)
    originals=entries[:len(files)]
    assert sum(len(v[-1]) for v in originals)==first
    seen={d for v in entries for _,d in v[-1]}
    counts=[v[3].get('pass',0) for v in originals]
    assert len(seen)==sum(len(v[-1]) for v in entries)
    done={(v[0],v[3]['offset']) for v in entries[len(files):]}
    with (base/'train.f32').open('ab+') as f,(base/'ledger').open('a') as log,ProcessPoolExecutor(6) as pool:
        assert f.tell()>=len(seen)*456000
        f.truncate(len(seen)*456000)
        for offset in range(30,max(counts),30):
            ids=[i for i,n in enumerate(counts) if n>offset and (i,offset) not in done]
            for j in range(0,len(ids),48):
                if len(seen)>=300000: break
                batch=ids[j:j+48]
                for i,(stat,wins) in zip(batch,pool.map(fetch,[(files[i],offset) for i in batch])):
                    assert stat['pass']==counts[i]
                    _,person,record,_,_=originals[i]
                    assert files[i]['delivery_id']==record
                    new=[]
                    duplicate=0
                    for start,w in wins:
                        k=sha(w)
                        if k in seen:
                            duplicate+=1
                            continue
                        f.write(w.tobytes())
                        new.append((start,k))
                        seen.add(k)
                        if len(seen)==300000: break
                    f.flush()
                    print(json.dumps([i,person,record,dict(offset=offset,duplicate=duplicate),new]),file=log,flush=True)
                    if len(seen)==300000: break
                print('rotation',offset,j,len(seen),flush=True)
            if len(seen)>=300000: break
    assert len(seen)==300000
    (base/'rotated').write_text(str(len(seen)-first))
    release()

if __name__=='__main__':
    os.umask(0o077)
    main()
