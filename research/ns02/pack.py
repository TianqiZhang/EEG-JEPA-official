"""Stream a single, deterministic nested TUEG array to private local storage."""
import hashlib, io, json, os, random, shutil, sqlite3, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import h5py
from research.pilot import inside, group, CHANNELS, check

DB='5ac1881b92de66f8ea02e901f8a43c4f4e66435100d272a46eb28dcc482cafda'
NAMES=['EEG '+c+'-REF' for c in CHANNELS]
def sha(b):
    return hashlib.sha256(b).hexdigest()

def ordered(db):
    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    con.row_factory=sqlite3.Row
    groups=defaultdict(list)
    for r in con.execute("select * from recordings where dataset_id='TUEG' and relative_path like '%/01_tcp_ar/%' order by delivery_id"):
        if r['relative_path'].split('/')[-2]=='01_tcp_ar':
            groups[group(r)].append(dict(r))
    keys=sorted(groups,key=lambda p:sha(('NS02/'+p).encode()))
    for k in keys:
        groups[k].sort(key=lambda r:sha(r['relative_path'].encode()))
    while keys:
        for k in keys:
            yield groups[k].pop()
        keys=[k for k in keys if groups[k]]

def read(row,offset=0):
    root=Path(os.environ['DELIVERY'])
    raw=inside(root,row['admission']).read_bytes()
    check(row['admission_sha256'] is None or sha(raw)==row['admission_sha256'],'admission')
    a=json.loads(raw)
    b=a['binding']
    p=b['plan']
    check(p['dataset_id']=='TUEG' and p['relative_path']==row['relative_path'] and
          p['source_signature']['kind']=='continuous' and a['schema']=='converterv2-admission/1','binding')
    stats=Counter()
    blocks=[]
    for s in a['segments']:
        if s['status']!='ACCEPT' or 'pre_record_exclusion_status' in s: continue
        if not set(NAMES)<=set(s['effective_channels']):
            stats['channels']+=1
            continue
        pos=s['source_position']
        lo=round(pos['start_seconds']*200)
        check(pos['achieved_output_sfreq']==200 and abs(pos['start_seconds']*200-lo)<.01,'clock')
        length=min(s['output_stop']-s['output_start'],int(pos['stop_seconds']*200+1e-6)-lo)
        trim=12000 if length>=30000 else 0
        if length-2*trim>=6000:
            blocks.append((s,lo,trim,length))
        else: stats['short']+=1
    items=[]
    if not blocks: return stats,items
    f=inside(root,row['output'])
    st=f.stat()
    check(st.st_size==b['size']==row['output_bytes'] and abs(st.st_mtime_ns-b['mtime_ns'])<=100,'changed')
    stats['bytes']=st.st_size
    with h5py.File(io.BytesIO(f.read_bytes()),'r') as h:
        a=h.attrs
        check(a['complete'] and a['schema']==row['output_schema'] and a['sfreq']==200 and a['unit']=='uV','format')
        if a['reference']!='unknown_preserved':
            stats['reference']+=1
            return stats,[]
        end=-1
        for s,lo,trim,length in sorted(blocks,key=lambda v:v[1]):
            g=h[s['group']]
            if g.attrs['applied_highpass_hz']!=.1 or g.attrs['applied_lowpass_hz']!=75:
                stats['filter']+=1
                continue
            ch=g['channel_names'].asstr()[:].tolist()
            check(len(ch)==len(set(ch)) and end<=lo,'overlap')
            end=lo+length
            i=s['output_start']
            x=g['eeg'][:,i+trim:i+length-trim][[ch.index(c) for c in NAMES]].astype('f4')
            check(x.shape==(19,length-2*trim),'short')
            for j in range(0,x.shape[1]-5999,6000):
                w=x[:,j:j+6000]
                if not np.isfinite(w).all(): stats['nonfinite']+=1
                elif np.ptp(w,axis=1).min()<=1e-6: stats['flat']+=1
                elif abs(w).max()>=100: stats['peak']+=1
                else: items.append((lo+trim+j,w.copy()))
    random.Random(row['relative_path']).shuffle(items)
    stats['pass']=len(items)
    return stats,items[offset:offset+30]

def safe_read(row):
    try:
        return read(row)
    except Exception as e:
        return Counter({'error_'+type(e).__name__+'_'+str(e)[:60]:1}),[]

def main():
    os.umask(0o077)
    check(sha(Path('db').read_bytes())==DB,'snapshot')
    files=list(ordered(Path('db')))
    print(len(files),len(set(map(group,files))),sum(r['usable_duration_seconds'] for r in files)/3600,flush=True)
    out=Path('pool_v1')
    out.mkdir(exist_ok=True)
    check(not (out/'complete').exists(),'finished')
    raw=out/'train.f32'
    rows=[]
    seen=set()
    counts=Counter()
    log=out/'ledger'
    if log.exists():
        for line in log.read_text().splitlines():
            index,person,record,stat,entries=json.loads(line)
            check(files[index]['delivery_id']==record,'order')
            counts.update(stat)
            for start,d in entries:
                seen.add(d)
                rows.append((person,record,start))
    cursor=sum(1 for _ in log.open()) if log.exists() else 0
    check(shutil.disk_usage(out).free>(300000-len(rows))*456000+(40<<30),'space')
    t=time.monotonic()
    initial=counts['bytes']
    with raw.open('ab+') as f,log.open('a') as l,ProcessPoolExecutor(10) as workers:
        check(f.tell()>=len(rows)*456000,'partial')
        f.truncate(len(rows)*456000)
        for base in range(cursor,len(files),160):
            for index,(stat,items) in enumerate(workers.map(safe_read,files[base:base+160]),base):
                r=files[index]
                person=group(r)
                record=r['delivery_id']
                entries=[]
                for start,w in items:
                    d=sha(w)
                    if d in seen:
                        stat['duplicate']+=1
                        continue
                    if len(rows)>=300000: break
                    seen.add(d)
                    rows.append((person,record,start))
                    entries.append((start,d))
                    f.write(w.tobytes())
                counts.update(stat)
                f.flush()
                print(json.dumps([index,person,record,stat,entries]),file=l,flush=True)
                if len(rows) in (12000,60000,300000) and entries: print('tier',len(rows),flush=True)
                if len(rows)>=300000: break
            print(index+1,len(rows),round((counts['bytes']-initial)/1e6/(time.monotonic()-t),2),dict(counts),flush=True)
            if len(rows)>=300000: break
            if index>=159 and not rows: raise RuntimeError('empty pilot')
    (out/'complete').write_text(str(len(rows)))

if __name__=='__main__':
    main()
